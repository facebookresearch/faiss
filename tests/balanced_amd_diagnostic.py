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
