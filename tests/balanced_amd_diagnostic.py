# Copyright (c) Meta Platforms, Inc. and affiliates.
# This source code is licensed under the MIT license found in the LICENSE file.
"""Temporary PR6000 ROCm diagnostic AFTER the original quality measurement.

Replay epoch copies/launch observations are separate instrumentation. The oracle
rounds operands to BF16, keeps the FP32 centroid norm basis, contracts in FP64.
Near-tie ID differences are reported, never used to relax the original gate.
"""
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import subprocess
import sys
import traceback
from unittest import mock

import faiss
import numpy as np
import torch
from faiss.contrib.e_means.e_means_balanced import EmeansBalanced

OUT = Path(os.environ.get("FAISS_BALANCED_DIAGNOSTIC_OUTPUT", "test-results/balanced-amd-diagnostic"))
CHUNK = 512  # Independent matrix oracle only; assignment uses its original recipe.


def enabled():
    # Private test switch validates on H100 without pretending the device is HIP.
    return bool(torch.version.hip or os.environ.get("FAISS_BALANCED_AMD_DIAGNOSTIC"))


def capture(model, distance, labels):
    # After the original measurement: CPU-only state, no retained GPU model/cache.
    return dict(centroids=model.centroids.detach().cpu().clone(), bias=model.bias.detach().cpu().clone(),
                distances=distance.detach().cpu().clone(), labels=labels.detach().cpu().clone(),
                recipe=dict(model.recipe), iterations=list(model.iteration_stats),
                splits=model.n_splits, inplace=model.n_inplace)


class LaunchWitness:
    """Record actual assignment launch parameters; invoke the original JIT object."""

    def __init__(self, name, kernel):
        self.name, self.kernel = name, kernel

    def __getattr__(self, name):
        return getattr(self.kernel, name)

    def __getitem__(self, grid):
        launch = self.kernel[grid]

        def record(*args, **kwargs):
            try:
                values = dict(zip(self.kernel.arg_names, args))
                values.update(kwargs)
                parameters = {k: v for k, v in values.items()
                              if isinstance(v, (int, float, bool, str))}
                operands = {k: dict(shape=list(v.shape), stride=list(v.stride()),
                                    dtype=str(v.dtype), pointer=v.data_ptr())
                            for k, v in values.items() if isinstance(v, torch.Tensor)}
                actual_grid = grid(kwargs) if callable(grid) else grid
                with (OUT / "launches.jsonl").open("a") as stream:
                    stream.write(json.dumps(dict(kernel=self.name, grid=actual_grid,
                                                 parameters=parameters, operands=operands)) + "\n")
            except Exception as error:
                # Observing a launch must never prevent the original launch.
                if "recording_error" not in self.__dict__:
                    self.recording_error = repr(error)
                    try:
                        print("BALANCED_AMD_DIAGNOSTIC launch recording failed:", self.name, repr(error), flush=True)
                        with (OUT / "launch-errors.jsonl").open("a") as stream:
                            stream.write(json.dumps(dict(kernel=self.name, error=repr(error))) + "\n")
                    except Exception:
                        pass
            return launch(*args, **kwargs)

        return record


def digest(tensor):
    value = tensor.detach().contiguous().cpu()
    if value.dtype is torch.bfloat16:
        value = value.view(torch.int16)
    return hashlib.sha256(value.numpy().tobytes()).hexdigest()


def oracle(rows, centers, bias):
    # Use the declared represented FP32 norm basis; contraction/reference is FP64.
    x = rows.bfloat16().double()
    c = centers.bfloat16()
    norms = c.float().square().sum(1).double()
    dot = x @ c.double().t()
    plain = norms[None] - 2 * dot + x.square().sum(1)[:, None]
    ranking = plain - bias.double()[None]
    order = torch.argsort(ranking, dim=1, stable=True)
    return plain, ranking, order


def selected_errors(distance, labels, plain, ranking, order, rank):
    index = torch.arange(len(labels), device=labels.device)
    ids = labels.long()
    valid = (ids >= 0) & (ids < plain.shape[1])
    safe = ids.clamp(0, plain.shape[1] - 1)
    expected = order[:, rank]
    selected = ranking[index, safe]
    wanted = ranking[index, expected]
    true_distance = plain[index, safe]
    excess = selected - wanted
    return dict(
        rows=len(ids), invalid_ids=int((~valid).sum()),
        differing_ids=int((ids != expected).sum()),
        max_rank_excess=float(excess.max()), mean_rank_excess=float(excess.mean()),
        max_distance_error=float((distance.double() - true_distance).abs().max()),
        mean_distance_error=float((distance.double() - true_distance).abs().mean()),
        repeated_best_ids=int((ids == order[:, 0]).sum()) if rank == 1 else None,
    )


def aggregate(parts):
    total = sum(p["rows"] for p in parts)
    result = dict(rows=total)
    for key in parts[0]:
        if key == "rows" or parts[0][key] is None:
            continue
        if key.startswith("max_"):
            result[key] = max(p[key] for p in parts)
        elif key.startswith("mean_"):
            result[key] = sum(p[key] * p["rows"] for p in parts) / total
        else:
            result[key] = sum(p[key] for p in parts)
    return result


def provenance():
    from faiss.contrib.e_means import triton_assignment
    root = Path(__file__).resolve().parents[1]
    expected = json.loads(Path(__file__).with_suffix(".json").read_text())
    package = Path(triton_assignment.__file__).parent
    errors, source, differences = {}, {}, []
    names = set(expected["python_sha256"]) | {path.name for path in package.glob("*.py")}
    for name in sorted(names):
        path = package / name
        try:
            actual = hashlib.sha256(path.read_bytes()).hexdigest()
        except Exception as error:
            actual = None
            errors[name] = repr(error)
        wanted = expected["python_sha256"].get(name)
        source[name] = dict(path=str(path), sha256=actual, baseline_sha256=wanted,
                            matches_baseline=actual == wanted and actual is not None)
        if not source[name]["matches_baseline"]:
            differences.append(name)
    receipt = os.environ.get("FAISS_BALANCED_DIAGNOSTIC_SOURCE_RECEIPT")
    identity = {}
    if receipt:
        try:
            identity = json.loads(Path(receipt).read_text())
        except Exception as error:
            errors["source_receipt"] = repr(error)
    else:
        for name, arg in (("head", "HEAD"), ("tree", "HEAD^{tree}"), ("native_tree", "HEAD:faiss")):
            try:
                identity[name] = subprocess.check_output(
                    ["git", "-C", str(root), "rev-parse", arg], text=True, stderr=subprocess.STDOUT).strip()
            except Exception as error:
                errors["git_" + name] = repr(error)
    native_match = identity.get("native_tree") == expected["native_tree"]
    if not native_match:
        differences.append("native_git_tree")
    result = dict(identity, identity_origin=receipt or "actual Git checkout", baseline=expected["baseline"],
                  baseline_native_tree=expected["native_tree"], matches_baseline=not differences,
                  differences=differences, source=source, native={}, errors=errors,
                  scope="matches baseline" if not differences else "CHANGED OR UNVERIFIED SOURCE: diagnostic evidence only",
                  python=sys.version, executable=sys.executable, torch=torch.__version__,
                  cuda=torch.version.cuda, hip=torch.version.hip,
                  ci={key: os.environ.get(key) for key in ("GITHUB_SHA", "GITHUB_RUN_ID", "GITHUB_RUN_ATTEMPT",
                      "GITHUB_JOB", "RUNNER_NAME", "ROCM_PATH", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")})
    for name, module in list(sys.modules.items()):
        path = getattr(module, "__file__", None)
        if name.startswith("faiss") and path and (path.endswith(".so") or "swigfaiss" in name):
            try:
                result["native"][name] = dict(path=path, sha256=hashlib.sha256(Path(path).read_bytes()).hexdigest())
            except Exception as error:
                errors[name] = repr(error)
    try:
        result["libraries"] = sorted({line.split()[-1] for line in Path("/proc/self/maps").read_text().splitlines()
            if any(word in line for word in ("libfaiss", "libamdhip", "librocblas", "libcuda"))})
        device = torch.cuda.current_device()
        result.update(device=torch.cuda.get_device_name(device), device_index=device,
                      visible_devices=torch.cuda.device_count(), properties=str(torch.cuda.get_device_properties(device)),
                      triton=importlib.metadata.version("triton"), compile_options=faiss.get_compile_options(),
                      test_sha256=hashlib.sha256((root/"tests/torch_test_e_means_balanced.py").read_bytes()).hexdigest(),
                      helper_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    except Exception as error:
        errors["runtime_metadata"] = repr(error)
    return result


def run(rows, snapshots, mse, capture_errors):
    """Report instrumentation failures without replacing the original assertion."""
    OUT.mkdir(parents=True, exist_ok=True)
    result = dict(original_mse=mse, original_ratio=max(mse.values())/min(mse.values()),
                  original_gate=1.02, original={}, replay={}, status="started",
                  capture_errors=capture_errors)
    def save():
        (OUT / "diagnostic.json").write_text(json.dumps(result, indent=2) + "\n")
    save()
    try:
        result["rows_sha256"] = digest(rows)
        for backend, state in snapshots.items():
            np.savez_compressed(OUT / (backend + "-original.npz"),
                                **{key: state[key].numpy() for key in ("centroids", "bias", "distances", "labels")})
            result["original"][backend] = {key: value for key, value in state.items()
                                            if not isinstance(value, torch.Tensor)}
        save()
        from faiss.contrib.e_means import balanced_triton, triton_assignment
        try:
            result["runtime"] = provenance()
        except Exception:
            result["runtime"] = dict(matches_baseline=False, scope="UNVERIFIED SOURCE: diagnostic evidence only",
                                     provenance_error=traceback.format_exc())
        save()
        # All instrumentation begins after BOTH original fits and quality gates.
        with mock.patch.multiple(triton_assignment, **{
                name: LaunchWitness(name, getattr(triton_assignment, name))
                for name in ("_assign_kernel", "_assign_split_k_kernel", "_reduce_split_k_kernel", "_resolve_second_kernel")}), \
             mock.patch.multiple(balanced_triton, **{
                name: LaunchWitness(name, getattr(balanced_triton, name))
                for name in ("_masked_assign_kernel", "_unpack_kernel")}):
            try:
                result["first_batch_primitives"] = first_batch_primitives(rows)
            except Exception:
                result["first_batch_primitives"] = dict(error=traceback.format_exc())
            save()
            for backend, state in snapshots.items():
                model = EmeansBalanced(32, 256, nepochs=6, polish_epochs=2, seed=2,
                                       assignment_backend=backend)
                model.begin(len(rows), state["centroids"].to(rows.device))
                model.bias.copy_(state["bias"].to(rows.device))
                model.finalize()
                result["original"][backend]["queries"] = public_queries(model, rows, backend)
                result["original"][backend]["top2"] = shared_state(rows, model.centroids, model.bias, backend)
                save()
            # Same fixture and seeds. Copies observe completed epochs in a separate
            # replay fit, without an extra random draw or changed graph admission.
            for backend in ("native", "triton"):
                model = EmeansBalanced(32, 256, nepochs=6, polish_epochs=2, seed=2,
                                       assignment_backend=backend)
                end_epoch = model.end_epoch
                epochs = []
                def observe():
                    end_epoch()
                    epoch = len(epochs)
                    centers, bias = model._centroids.detach().cpu(), model.bias.detach().cpu()
                    np.savez_compressed(OUT / (backend + "-epoch-%d.npz" % epoch),
                                        centroids=centers.numpy(), bias=bias.numpy())
                    epochs.append(dict(stat=dict(model.iteration_stats[-1]),
                                       centers_sha256=digest(centers), bias_sha256=digest(bias)))
                with mock.patch.object(model, "end_epoch", new=observe):
                    model.train(rows)
                d, lb = model.assign(rows)
                result["replay"][backend] = dict(epochs=epochs, recipe=dict(model.recipe),
                    mse=float(d.mean()), labels_sha256=digest(lb), centers_sha256=digest(model.centroids),
                    bias_sha256=digest(model.bias))
                save()
        torch.cuda.synchronize()
        result["status"] = "incomplete-capture" if capture_errors else "complete"
    except Exception:
        result["status"] = "diagnostic-error"
        result["error"] = traceback.format_exc()
    finally:
        save()
        print("BALANCED_AMD_DIAGNOSTIC " + json.dumps(dict(status=result["status"], path=str(OUT))), flush=True)


def ema_reference(centers, usage, stats, alpha, decay):
    """Independent CPU FP32 sequence, including untouched usage decay."""
    centers, usage, stats = centers.cpu(), usage.cpu(), stats.cpu()
    alpha, decay = torch.as_tensor(alpha).cpu().float(), torch.as_tensor(decay).cpu().float()
    counts = stats[:, -1]
    touched = counts > 0
    mean = stats[:, :-1].clone().masked_fill_(~touched[:, None], 0)
    mean /= torch.where(touched, counts, 1)[:, None]
    retained = usage * decay
    mass = retained + alpha * counts
    weight = alpha * counts / torch.where(touched, mass, 1)
    position = mean - centers
    position.mul_(weight[:, None]).add_(centers)
    position = torch.where((weight == 1)[:, None], mean, position)
    return torch.where(touched[:, None], position, centers), torch.where(touched, mass, retained)


def tensor_errors(actual, expected):
    actual, expected = actual.detach().cpu(), expected.detach().cpu()
    delta = (actual.double() - expected.double()).abs()
    return dict(equal=torch.equal(actual, expected), different=int((actual != expected).sum()),
                nonfinite=int((~torch.isfinite(actual)).sum()), max_abs=float(delta.max()))


def first_batch_primitives(rows):
    """One actual first batch plus one exact lattice, same-code stats/EMA controls.

    No training driver/RNG policy changes. This runs separately after the original
    measurement; rates and strided count views match device training. Per-backend
    failures are recorded and do not prevent remaining controls/replay.
    """
    from faiss.contrib.e_means import triton_assignment
    from faiss.contrib.e_means.base import _epoch_seed
    from faiss.contrib.e_means.e_means_torch import _torch_generator
    from faiss.contrib.e_means.e_means_balanced import cap_reference
    from faiss.contrib.e_means.torch_backend import TorchBackend, TritonBackend

    n, k, d = 256, 256, 32
    model = EmeansBalanced(d, k, nepochs=6, polish_epochs=2, seed=2,
                           assignment_backend="native")
    model._resolve_input_dtype(rows)
    model._resolve_assignment_backend(rows)
    centers = model._draw_initial_centroids(rows)
    model.begin(len(rows), centers)
    indices = torch.randperm(len(rows), device=rows.device,
                            generator=_torch_generator(rows.device, _epoch_seed(2, 0)))[:n]
    batch = model._prepare_rows(rows[indices])
    _, _, alpha, cap = model._schedule(0)
    plain, ranking, order = oracle(batch, centers, model.bias)
    # The common codes isolate statistics/EMA from assignment/cap differences.
    row_norm = batch.bfloat16().double().square().sum(1)
    codes = cap_reference(ranking - row_norm[:, None], cap, model.cap_rounds).to(rows.device)
    result = dict(initial_sha256=digest(centers), indices_sha256=digest(indices),
                  rows_sha256=digest(batch), cap=cap, alpha=alpha, decay=1.0-alpha,
                  code_source="represented FP64 pre-row-norm cap_reference, shared by both statistics arms; not actual FusedCap codes",
                  initial_assignment={}, cases={})
    np.savez_compressed(OUT / "first-batch-input.npz", indices=indices.cpu().numpy(),
                        rows=batch.float().cpu().numpy(), centroids=centers.cpu().numpy(),
                        usage=model._usage.cpu().numpy(), codes=codes.cpu().numpy())
    for backend in ("native", "triton"):
        try:
            probe = EmeansBalanced(d, k, nepochs=6, polish_epochs=2, seed=2,
                                   assignment_backend=backend)
            probe._resolve_input_dtype(rows)
            probe._resolve_assignment_backend(rows)
            probe.begin(len(rows), centers)
            view = probe._execution_backend.prepare_assignment(centers, batch.dtype, model.bias)
            d1, l1, d2, l2 = probe._assign_chunk(batch, view)
            result["initial_assignment"][backend] = dict(
                best=selected_errors(d1, l1, plain, ranking, order, 0),
                second=selected_errors(d2, l2, plain, ranking, order, 1))
            np.savez_compressed(OUT / ("first-batch-" + backend + "-assignment.npz"),
                                best_ids=l1.cpu().numpy(), best_distances=d1.cpu().numpy(),
                                second_ids=l2.cpu().numpy(), second_distances=d2.cpu().numpy())
        except Exception:
            result["initial_assignment"][backend] = dict(error=traceback.format_exc())
    r = torch.arange(n, device=rows.device)
    columns = torch.arange(d, device=rows.device)
    exact_rows = (((r[:, None] + 3 * columns[None]) % 17 - 8) / 8).bfloat16()
    exact_codes = torch.cat((r[:128], 128 + r[:128] // 2))  # 64 untouched clusters.
    exact_centers = ((torch.arange(k*d, device=rows.device).reshape(k, d) % 11 - 5) / 4).float()
    exact_counts = torch.bincount(exact_codes, minlength=k).float()
    exact_usage = torch.where(exact_counts > 0, exact_counts, 2**-16)
    cases = (("actual", batch, codes, centers, model._usage, alpha, 1.0-alpha, ("device",)),
             ("exact", exact_rows, exact_codes, exact_centers, exact_usage, 0.5, 0.5, ("device", "host")))
    for name, values, labels, initial, usage, a, decay, rate_kinds in cases:
        truth = torch.zeros((k, d+1), dtype=torch.float32)
        payload = torch.cat((values.float().cpu(), torch.ones((n, 1))), 1)
        truth.index_add_(0, labels.cpu(), payload)
        entry = result["cases"][name] = dict(backends={})
        np.savez_compressed(OUT / ("primitive-" + name + "-input.npz"),
                            rows=values.float().cpu().numpy(), labels=labels.cpu().numpy(),
                            centroids=initial.cpu().numpy(), usage=usage.cpu().numpy(), stats=truth.numpy())
        for backend, cls in (("native", TorchBackend), ("triton", TritonBackend)):
            record = entry["backends"][backend] = {}
            routes = record["primitive_returns"] = dict(accumulate_segments=[], ema_update=[])
            segment_call, ema_call = triton_assignment.accumulate_segments, triton_assignment.ema_update
            def observe_segments(*args, **kwargs):
                value = segment_call(*args, **kwargs)
                routes["accumulate_segments"].append(value)
                return value
            def observe_ema(*args, **kwargs):
                value = ema_call(*args, **kwargs)
                routes["ema_update"].append(value)
                return value
            with mock.patch.multiple(triton_assignment, **{
                    kernel: LaunchWitness("primitive/" + name + "/" + kernel, getattr(triton_assignment, kernel))
                    for kernel in ("_segment_sums_kernel", "_ema_update_kernel")},
                    accumulate_segments=observe_segments, ema_update=observe_ema):
                adapter = cls(4096)
                stats = initial.new_zeros((k, d+1))
                try:
                    adapter.begin_batch(stats, n)
                    adapter.accumulate(values, labels, stats, n)
                    record["statistics"] = dict(sums=tensor_errors(stats[:, :-1], truth[:, :-1]),
                        counts=tensor_errors(stats[:, -1], truth[:, -1]), count_sum=float(stats[:, -1].sum()))
                    np.savez_compressed(OUT / ("primitive-" + name + "-" + backend + "-stats.npz"),
                                        stats=stats.cpu().numpy())
                except Exception:
                    record["statistics"] = dict(error=traceback.format_exc())
                for kind in rate_kinds:
                    c, u = initial.clone(), usage.clone()
                    common = truth.to(rows.device).clone()  # Each arm receives pristine identical statistics.
                    aa, dd = (c.new_tensor(a), c.new_tensor(decay)) if kind == "device" else (a, decay)
                    expected_c, expected_u = ema_reference(initial, usage, truth, aa, dd)
                    try:
                        sums, counts = common[:, :-1], common[:, -1]
                        record[kind] = dict(sum_stride=list(sums.stride()), count_stride=list(counts.stride()),
                            stats_storage=common.untyped_storage().data_ptr(), centroid_storage=c.untyped_storage().data_ptr(),
                            usage_storage=u.untyped_storage().data_ptr(), alpha=float(aa), decay=float(dd))
                        adapter.update(c, u, None, sums, counts, aa, dd, False)
                        record[kind].update(centroids=tensor_errors(c, expected_c), usage=tensor_errors(u, expected_u),
                            input_stats_unchanged=torch.equal(common.cpu(), truth),
                            dead_count=int((u < u.sum() * 0.1 / k).sum()),
                            expected_dead_count=int((expected_u < expected_u.sum() * 0.1 / k).sum()))
                        np.savez_compressed(OUT / ("primitive-" + name + "-" + backend + "-" + kind + "-ema.npz"),
                                            centroids=c.cpu().numpy(), usage=u.cpu().numpy(),
                                            expected_centroids=expected_c.numpy(), expected_usage=expected_u.numpy())
                    except Exception:
                        record[kind] = dict(error=traceback.format_exc())
    return result


def public_queries(model, rows, output):
    result = {}
    centers, bias = model.centroids.clone(), model.bias.clone()
    for backend in ("native", "triton"):
        model.assignment_backend = backend
        model._query_backend = None
        for biased in (False, True):
            distance, labels = model.assign(rows, biased=biased)
            parts = []
            for begin in range(0, len(rows), CHUNK):
                end = min(begin + CHUNK, len(rows))
                plain, ranking, order = oracle(rows[begin:end], centers, bias if biased else torch.zeros_like(bias))
                parts.append(selected_errors(distance[begin:end], labels[begin:end],
                                             plain, ranking, order, 0))
            result[backend + ("-biased" if biased else "-plain")] = dict(errors=aggregate(parts), mse=float(distance.mean()),
                                   labels_sha256=digest(labels), distance_sha256=digest(distance),
                                   recipe=dict(model.assignment_recipe))
            assert torch.equal(model.centroids, centers) and torch.equal(model.bias, bias)
            np.savez_compressed(OUT / (output + "-" + backend + ("-biased" if biased else "-plain") + ".npz"),
                                labels=labels.cpu().numpy(), distances=distance.cpu().numpy())
    return result


def shared_state(rows, centers, bias, output):
    from faiss.contrib.e_means import balanced_triton
    result = {}
    # Use one bounded slice from the exact fixture on each original fitted state.
    rows = rows[:4096].bfloat16()
    shift = bias.max()
    for backend in ("native", "triton"):
        model = EmeansBalanced(32, 256, nepochs=6, polish_epochs=2, seed=2,
                               assignment_backend=backend)
        model.begin(40000, centers)
        model._resolve_input_dtype(rows)
        model._resolve_assignment_backend(rows)
        model.bias.copy_(bias)
        view = model._execution_backend.prepare_assignment(
            model._centroids, rows.dtype, shift - bias)
        d1, l1, d2, l2 = model._assign_chunk(rows, view)
        distance_only = torch.empty_like(d2)
        model._assign_chunk(rows, view, out=(torch.empty_like(d1), torch.empty_like(l1), distance_only, None))
        best_parts, second_parts = [], []
        for begin in range(0, len(rows), CHUNK):
            end = min(begin + CHUNK, len(rows))
            plain, ranking, order = oracle(rows[begin:end], centers, bias)
            # Assignment reports biased distance including shift; remove its offset.
            best_parts.append(selected_errors(d1[begin:end] - shift + bias[l1[begin:end].clamp(0, 255)],
                                               l1[begin:end], plain, ranking, order, 0))
            second_parts.append(selected_errors(d2[begin:end] - shift + bias[l2[begin:end].long().clamp(0, 255)],
                                                 l2[begin:end], plain, ranking, order, 1))
        # Isolate the lazy masked runner-up using independently selected exclusions.
        exclusions = []
        for begin in range(0, len(rows), CHUNK):
            _, _, order = oracle(rows[begin:begin + CHUNK], centers, bias)
            exclusions.append(order[:, 0])
        exclude = torch.cat(exclusions).contiguous()
        positions = torch.arange(len(rows), dtype=torch.int32, device=rows.device)
        count = torch.tensor([len(rows)], dtype=torch.int32, device=rows.device)
        packed = torch.full((len(rows),), torch.iinfo(torch.int64).max,
                            dtype=torch.int64, device=rows.device)
        represented = view.represented_rows[:, :32]
        balanced_triton._masked_search(rows, positions, count, represented,
                                        view.ranking_norms, None, packed, len(rows),
                                        exclude=exclude)
        lazy_labels = torch.empty(len(rows), dtype=torch.int64, device=rows.device)
        lazy_scores = torch.empty(len(rows), dtype=torch.float32, device=rows.device)
        balanced_triton._unpack_kernel[((len(rows) + 255) // 256,)](
            packed, count, lazy_labels, lazy_scores, len(rows), BLOCK=256)
        lazy_parts = []
        for begin in range(0, len(rows), CHUNK):
            end = min(begin + CHUNK, len(rows))
            plain, ranking, order = oracle(rows[begin:end], centers, bias)
            row_norm = rows[begin:end].float().square().sum(1)
            true = lazy_scores[begin:end] + row_norm - shift + bias[lazy_labels[begin:end].clamp(0, 255)]
            lazy_parts.append(selected_errors(true, lazy_labels[begin:end],
                                               plain, ranking, order, 1))
        np.savez_compressed(OUT / (output + "-" + backend + "-top2.npz"),
                            best_ids=l1.cpu().numpy(), best_distances=d1.cpu().numpy(),
                            second_ids=l2.cpu().numpy(), second_distances=d2.cpu().numpy(),
                            lazy_ids=lazy_labels.cpu().numpy(), lazy_scores=lazy_scores.cpu().numpy())
        result[backend] = dict(best=aggregate(best_parts), second=aggregate(second_parts),
                               lazy=aggregate(lazy_parts),
                               second_distance_only_max_delta=float((distance_only - d2).abs().max()),
                               best_ids_sha256=digest(l1), second_ids_sha256=digest(l2),
                               lazy_ids_sha256=digest(lazy_labels),
                               representation=str(rows.dtype),
                               represented_shape=list(represented.shape),
                               represented_stride=list(represented.stride()),
                               norm_sha256=digest(view.ranking_norms))
    return result
