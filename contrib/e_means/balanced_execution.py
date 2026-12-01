# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Balanced device workspace, graph execution and retirement on private model state."""

import json
import sys

import torch

_FIRST_PLAN_STEP = 5
_EXACT_ROUNDS_WORK = 2**38


def _get_balanced_cuda_helpers():
    try:
        from . import balanced_triton
    except ImportError as error:
        raise ImportError("Balanced CUDA training requires Triton (FusedCap/FusedBias/gather_rows)") from error
    return balanced_triton


def _device_workspace(model, device):
    helpers = _get_balanced_cuda_helpers()

    recipe = model.recipe
    batch = recipe["batch_size"]
    steps = [model._schedule(s) for s in range(recipe["total_steps"])]
    table = torch.tensor([[s, a, 1.0 - a] for _, s, a, _ in steps], dtype=torch.float32,
                         device=device)
    caps = torch.tensor([c for _, _, _, c in steps], dtype=torch.int64, device=device)
    model._inplace_device = torch.zeros((), dtype=torch.int64, device=device)
    model._check_splits = torch.zeros((), dtype=torch.int64, device=device)
    step = torch.zeros(1, dtype=torch.int64, device=device)
    model._cap_plan = dict(first="pair", round=["pair"] * model.cap_rounds,
                          bucket=[0] * model.cap_rounds, second="labels")
    model._cap_plans = [(0, model._cap_plan)]
    return dict(
        rows=torch.empty((batch, model.d), dtype=model._input_dtype, device=device),
        row_norm=torch.empty(batch, dtype=torch.float32, device=device),
        codes=torch.empty(batch, dtype=torch.int64, device=device),
        dist=torch.empty(batch, dtype=torch.float32, device=device),
        second_d=torch.empty(batch, dtype=torch.float32, device=device),
        second_l=torch.empty(batch, dtype=torch.int32, device=device),
        fused=helpers.FusedCap(batch, model.k, device, recipe["total_steps"], step),
        bias=helpers.FusedBias(batch, model.k, device, lower_factor=recipe["lower_factor"],
                       upper_factor=recipe["upper_factor"]),
        table=table, caps=caps[:, None],
        step=step,
        position=torch.zeros(1, dtype=torch.int64, device=device),
        index=torch.empty(batch, dtype=torch.int64, device=device),
    )


def _launch(model, source, batches, training, revive, state):
    if batches is not None:  # Resident: exactly the original fused gather/norm.
        helpers = _get_balanced_cuda_helpers()

        torch.index_select(batches, 0, state["position"], out=state["index"].unsqueeze(0))
        helpers.gather_rows(source, state["index"], state["rows"], state["row_norm"])
    row = state["table"].index_select(0, state["step"])[0]
    state["decay"] = row[2]
    cap = state["caps"].index_select(0, state["step"])[0]
    codes = model._train_step(state["rows"], training, row[0], row[1], cap, revive, state)
    state["position"].add_(1)
    state["step"].add_(1)
    return codes


def _capture(model, source, batches, training, revive, state):
    backend = model._execution_backend
    current = torch.cuda.current_stream(model._centroids.device)
    stream = torch.cuda.Stream(device=model._centroids.device)
    graph, pool = torch.cuda.CUDAGraph(), torch.cuda.MemPool()
    if training:
        backend.invalidate_assignment()
    cached = backend.capture_state(frozen=not training)
    captured = False
    try:
        stream.wait_stream(current)
        with torch.cuda.stream(stream):
            backend.initialize_capture()
            graph.capture_begin(pool=pool.id, capture_error_mode="thread_local")
            try:
                codes = _launch(model, source, batches, training, revive, state)
            finally:
                graph.capture_end()
        captured = True
        current.wait_stream(stream)
    finally:
        if training:
            backend.finish_capture(cached, captured)
        if not captured:
            graph.reset()
    if training:
        backend.invalidate_assignment()
    return dict(graph=graph, pool=pool, codes=codes, cached=cached,
                bindings=backend.capture_bindings(cached), source=source, batches=batches)


def run_batch(model, rows, batches=None, position=0):
    """One shared eager/capture/replay decision; rows are acquired before algorithm work."""
    step = model._step
    training, scale, alpha, cap = model._schedule(step)
    revive = model._revives(step)
    if model._batch_state is None:
        model._device_mode = (rows.device.type == "cuda" and
                              model._input_dtype in (torch.bfloat16, torch.float16))
        state = _device_workspace(model, rows.device) if model._device_mode else None
        starts, used = set(), 0
        for count in model.recipe["epoch_rows"]:
            starts.add(used // model.recipe["batch_size"])
            used += count
        model._batch_state = dict(workspace=state, graphs={}, signature=None,
                                  pass_starts=starts, plan_from=0, identity=False)
        model._exact_rounds = (model._device_mode and model._execution_backend.name == "cute" and
                              model.cap_mode == "rounds" and
                              model.recipe["batch_size"] * model.k * model.d >= _EXACT_ROUNDS_WORK)
        if model._exact_rounds:
            model._cap_plan = dict(model._cap_plan, bucket=[-1] * model.cap_rounds)
            model._cap_plans = [(0, model._cap_plan)]
    execution = model._batch_state
    state, graphs = execution["workspace"], execution["graphs"]
    if state is None:
        index = None if batches is None else batches[position]
        prepared = model._prepare_rows(rows if index is None else rows[index])
        codes = model._train_step(prepared, training, scale, alpha, cap, revive, None)
    else:
        codes, index = _run_device_batch(model, rows, batches, position, step, training, revive)
    if model._cap_active(training) and cap < model.recipe["batch_size"]:
        model.cap_stats["steps"] += 1
    return codes, index


def _run_device_batch(model, rows, batches, position, step, training, revive):
    execution = model._batch_state
    state, graphs = execution["workspace"], execution["graphs"]
    # Caller: one fused conversion/gather/norm into final graph-bound workspace.
    # Graph replay does not read or retain the caller's changing allocation.
    if batches is None:
        helpers = _get_balanced_cuda_helpers()

        if not execution["identity"]:
            torch.arange(len(rows), out=state["index"])
            execution["identity"] = True
        helpers.gather_rows(rows, state["index"], state["rows"], state["row_norm"])
        rows.record_stream(torch.cuda.current_stream(rows.device))
        source, signature = None, None
    else:
        source = rows
        signature = (rows.data_ptr(), rows.dtype, rows.shape, rows.stride(),
                     batches.data_ptr(), batches.shape, batches.stride())
    if signature != execution["signature"]:
        retire_batches(model)
        execution["signature"] = signature
    if position == 0:
        state["position"].zero_()
    if step == _FIRST_PLAN_STEP or (step > 0 and step in execution["pass_starts"]):
        before = model._cap_plan
        model._update_cap_plan(state, execution["plan_from"], step)
        execution["plan_from"] = step
        if model._cap_plan != before:
            retire_batches(model)
    kind = (training, revive, json.dumps(model._cap_plan, sort_keys=True))
    first_polish = step == model.recipe["train_steps"]
    exact = -1 in model._cap_plan["bucket"]
    if (not model.cuda_graphs or exact or step == 0 or first_polish or kind not in graphs):
        if model.cuda_graphs and step > 0 and not first_polish and not exact:
            graphs[kind] = None
        codes = _launch(model, source, batches, training, revive, state)
    else:
        entry = graphs[kind]
        if entry is None:
            entry = graphs[kind] = _capture(model, source, batches, training, revive, state)
        if training:
            model._execution_backend.validate_capture(entry["cached"])
        entry["graph"].replay()
        torch.autograd.graph.increment_version((model._centroids, model._usage))
        codes = entry["codes"]
    return codes, state["index"]


def retire_batches(model, *, release=False):
    """Reset before dropping graph owners; preserve primary execution failures."""
    execution = model._batch_state
    if execution is None or execution.get("retirement_failed", False):
        return
    failure, error = sys.exc_info()[1] if model._failed else None, None
    if model._failed and execution["workspace"] is not None:
        try:
            torch.cuda.current_stream(model._centroids.device).synchronize()
        except BaseException as exc:
            error = exc
    for entry in execution["graphs"].values():
        if entry is not None:
            try:
                entry["graph"].reset()
            except BaseException as exc:
                if error is None:
                    error = exc
    if error is None:
        try:
            model._execution_backend.invalidate_assignment(release=release)
        except BaseException as exc:
            error = exc
    if error is not None:
        # Retain failed graph/cache/binding owners; outer handlers must not
        # retry retirement or rewrite the first cleanup exception's chain.
        execution["retirement_failed"] = True
        model._failed = True
        model.assignments = None
        if failure is not None:
            if error is failure or error is failure.__cause__:
                raise failure
            original = failure.__cause__
            if original is None and not failure.__suppress_context__:
                original = failure.__context__
            error.__cause__ = original
            raise failure from error
        raise error
    execution["graphs"].clear()
    if release:
        model._batch_state = None
