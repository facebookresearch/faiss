# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Explicit centered casts: represented rows, original state, unchanged defaults.

CPU tests qualify codec/metadata only; CPU E-means still rejects quantizers.
GPU tests are small synthetic contracts, not accuracy or performance claims.
"""
import datetime
import importlib.util
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

import torch
import torch.distributed as dist

from faiss.contrib.e_means import QuantizedEmeans, DistributedEmeans
from faiss.contrib.e_means.base import _resolve_recipe
from faiss.contrib.e_means.quantizer import CastQuantizer
from torch_test_e_means_cute import _ready as _cute_ready

_DISTRIBUTED_EVIDENCE = []


def _cuda_ready():
    return (torch.cuda.is_available() and not torch.version.hip
            and torch.cuda.get_device_capability() >= (8, 0))


def _fit(shift, dtype, device="cpu"):
    shift = torch.as_tensor(shift, dtype=torch.float32)
    q = CastQuantizer(shift.numel(), dtype, center=True)
    q.train(torch.stack((shift - 1, shift + 1)))
    return q.to(device)


class TestCenteredCastCPU(unittest.TestCase):
    def test_fit_and_frozen_metadata(self):
        for dtype in (torch.float16, torch.bfloat16):
            q = CastQuantizer(2, dtype, center=True)
            self.assertFalse(q.is_trained)
            with self.assertRaisesRegex(RuntimeError, "trained explicitly"):
                q.compute_codes(torch.zeros(1, 2))
            with self.assertRaisesRegex(RuntimeError, "trained explicitly"):
                q.to("cpu")
            sample = torch.tensor([[99., -51.], [101., -49.]], requires_grad=True)
            saved = sample.detach().clone()
            with torch.inference_mode():
                self.assertIsNone(q.train(sample))
            self.assertTrue(q.is_trained)
            self.assertFalse(q.shift.is_inference())
            self.assertFalse(q.shift.requires_grad)
            torch.testing.assert_close(q.shift, torch.tensor([100., -50.]), rtol=0, atol=0)
            self.assertIs(q.to("cpu"), q)
            with torch.no_grad():
                sample.add_(10)
            torch.testing.assert_close(q.shift, saved.mean(0), rtol=0, atol=0)
            with self.assertRaises(AttributeError):
                q.center = False
            with self.assertRaises(AttributeError):
                q.shift = torch.zeros(2)
            self.assertIsNone(q.train(saved + 2))
            q.shift.add_(1)
            with self.assertRaisesRegex(RuntimeError, "frozen"):
                q.decode(torch.zeros(1, 2, dtype=dtype))

    def test_fit_validation(self):
        with self.assertRaises(TypeError):
            CastQuantizer(1, torch.float16, center=torch.tensor(True))
        for sample, error in ((None, TypeError), (torch.zeros(0, 2), ValueError),
                              (torch.zeros(2), ValueError), (torch.zeros(2, 1), ValueError),
                              (torch.zeros(1, 2, dtype=torch.int32), TypeError),
                              (torch.zeros(1, 2, dtype=torch.float64), TypeError)):
            q = CastQuantizer(2, torch.float16, center=True)
            with self.assertRaises(error):
                q.train(sample)
            self.assertFalse(q.is_trained)
        for value in (float("nan"), float("inf")):
            q = CastQuantizer(2, torch.float16, center=True)
            q.train(torch.full((1, 2), value))
            self.assertTrue(q.is_trained)  # Unchecked fit follows Torch.
            with self.assertRaises(ValueError):
                q.validate(torch.zeros(1, 2, dtype=torch.float16))
        q = _fit([100000.], torch.float16)
        q.validate(torch.tensor([[100001.]]))
        q.validate(torch.tensor([[1.]], dtype=torch.float16))  # Matching codes.
        with self.assertRaises(ValueError):
            q.validate(torch.tensor([[200000.]]))
        with self.assertRaises(ValueError):
            q.validate(torch.tensor([[float("inf")]], dtype=torch.float16))
        with self.assertRaises(ValueError):
            q.to("meta")
        # Finite BF16 residuals can round up, then overflow FP32 add-back.
        maximum = torch.finfo(torch.float32).max
        q = CastQuantizer(1, torch.bfloat16, center=True)
        q.train(torch.tensor([[maximum * .25]], dtype=torch.float32))
        original = torch.tensor([[maximum]], dtype=torch.float32)
        codes = q.compute_codes(original)
        self.assertTrue(bool(torch.isfinite(codes).all()))
        self.assertTrue(bool(torch.isinf(q.decode(codes)).all()))
        for value in (original, codes):
            with self.assertRaisesRegex(ValueError, "decode to finite"):
                q.validate(value)
        safe = original * .5
        q.validate(safe)
        q.validate(q.compute_codes(safe))

    def test_original_encoding_and_preencoded_model_convention(self):
        for dtype in (torch.float16, torch.bfloat16):
            q = _fit([100., -50.], dtype)
            x = torch.tensor([[100.25, 0., -49.5, 0.],
                              [99.75, 0., -50.5, 0.]], requires_grad=True)[:, ::2]
            saved = x.detach().clone()
            codes = q.compute_codes(x)
            self.assertTrue(codes.is_contiguous())
            self.assertFalse(codes.requires_grad)
            torch.testing.assert_close(codes.float(), x.detach() - q.shift, rtol=0, atol=0)
            torch.testing.assert_close(q.decode(codes), saved, rtol=0, atol=0)
            torch.testing.assert_close(x, saved, rtol=0, atol=0)
            original_rounded = torch.tensor([[100., -50.]], dtype=dtype)
            torch.testing.assert_close(q.compute_codes(original_rounded),
                                       torch.zeros(1, 2, dtype=dtype), rtol=0, atol=0)
            with self.assertRaises(TypeError):
                q.decode(saved)
            with self.assertRaisesRegex(ValueError, "quantizer=None"):
                QuantizedEmeans(2, 1, quantizer=q).begin(2, saved[:1])


class _GPUContracts:
    def arms(self):
        backends = ["native"]
        if importlib.util.find_spec("triton") is not None:
            backends.append("triton")
        return [(backend, dtype) for backend in backends
                for dtype in (torch.float16, torch.bfloat16)]

    def test_chunk_statistics_state_and_jit_codes(self):
        for backend, dtype in self.arms():
            with self.subTest(backend=backend, dtype=dtype):
                q = _fit([100., -50.], dtype, "cuda")
                initial = torch.tensor([[100., -50.], [104., -50.]], device="cuda")
                x = initial[[0, 1, 0, 1, 0]] + torch.tensor(
                    [[.25, .5], [-.25, -.5], [-.25, -.5], [.25, .5], [0., 0.]], device="cuda")
                codes, expected_labels = q.compute_codes(x), torch.tensor([0, 1, 0, 1, 0], device="cuda")
                decoded = q.decode(codes)
                model = QuantizedEmeans(2, 2, nepochs=1, batch_size=3, alpha0=1, quantizer=q,
                                        assignment_backend=backend, assignment_chunk_size=2,
                                        capture_assignments=True)
                model.begin(5, initial)
                handle = model.current_centroids()
                model.accumulate(x[:0])
                partial = model.accumulate(x[:1])
                self.assertIsNone(partial["sums"])
                torch.testing.assert_close(handle, initial, rtol=0, atol=0)
                all_sums = torch.zeros_like(initial)
                all_counts = initial.new_zeros(2)
                for start, end, stats in ((0, 3, model.accumulate(codes[1:3])),
                                          (3, 5, None)):
                    if stats is None:
                        stats = model.accumulate(x[start:end])
                    sums, counts = torch.zeros_like(initial), initial.new_zeros(2)
                    sums.index_add_(0, expected_labels[start:end], decoded[start:end])
                    counts.index_add_(0, expected_labels[start:end], counts.new_ones(end-start))
                    torch.testing.assert_close(stats["sums"], sums, rtol=0, atol=0)
                    torch.testing.assert_close(stats["counts"], counts, rtol=0, atol=0)
                    model.update(stats)
                    all_sums += sums
                    all_counts += counts
                model.end_epoch()
                final = model.finalize()
                torch.testing.assert_close(final, all_sums / all_counts[:, None], rtol=0, atol=0)
                self.assertEqual(final.dtype, torch.float32)
                distance, labels = model.assign(x)
                code_distance, code_labels = model.assign(codes)
                torch.testing.assert_close(labels, expected_labels, rtol=0, atol=0)
                torch.testing.assert_close(labels, code_labels, rtol=0, atol=0)
                torch.testing.assert_close(distance, code_distance, rtol=0, atol=0)
                oracle = (codes.double()[:, None] - q.compute_codes(final).double()[None]).square().sum(2)
                torch.testing.assert_close(labels, oracle.argmin(1), rtol=0, atol=0)
                torch.testing.assert_close(distance.double(), oracle.min(1).values, atol=2e-4, rtol=2e-5)

    def test_decode_before_statistics_and_fit_guards(self):
        for backend, dtype in self.arms():
            with self.subTest(backend=backend, dtype=dtype):
                q = CastQuantizer(1, dtype, center=True)
                initial = torch.ones(1, 1, device="cuda")
                model = QuantizedEmeans(1, 1, nepochs=1, batch_size=3, alpha0=1,
                                        quantizer=q, assignment_backend=backend)
                with self.assertRaisesRegex(RuntimeError, "trained explicitly"):
                    model.begin(3, initial)
                q.train(torch.tensor([[2**-24]]))
                with self.assertRaisesRegex(ValueError, "same device"):
                    model.begin(3, initial)
                q.to("cuda")
                model.begin(3, initial)
                codes = torch.ones(3, 1, device="cuda", dtype=dtype)
                model.accumulate(codes[:1])
                stats = model.accumulate(codes[1:])
                self.assertEqual(stats["sums"].item(), 3.)
                self.assertEqual(stats["counts"].item(), 3.)
                model.update(stats)
                model.end_epoch()
                self.assertEqual(model.finalize().item(), 1.)
                q.train(torch.tensor([[2**-23]], device="cuda"))
                with self.assertRaisesRegex(RuntimeError, "fit changed"):
                    model.assign(codes)
                with self.assertRaisesRegex(RuntimeError, "fit changed"):
                    model.finalize()
                # Tuple results and implicit seed decoding survive refit.
                model = QuantizedEmeans(1, 1, nepochs=1, batch_size=3, alpha0=1, quantizer=q, assignment_backend=backend)
                centroids, labels = model.train(codes)
                self.assertIs(centroids, model.centroids)
                self.assertIs(labels, model.assignments)
                self.assertEqual(model.obj[-1].ndim, 0)
                self.assertEqual(model.centroids.item(), q.decode(codes)[0].item())
                model = QuantizedEmeans(1, 1, nepochs=1, batch_size=3, alpha0=1, quantizer=q, assignment_backend=backend)
                model.begin(3, initial)
                q.shift.add_(1)
                with self.assertRaisesRegex(RuntimeError, "frozen"):
                    model.accumulate(codes)

    def test_resident_replay_and_seeded_encoding_parity(self):
        for backend, dtype in self.arms():
            with self.subTest(backend=backend, dtype=dtype):
                q = _fit([100., -40., 30.], dtype, "cuda")
                ids = torch.arange(129, device="cuda")
                x = q.shift + torch.stack(((ids % 4).float(), (ids % 3).float() / 4,
                                           (ids % 5).float() / 8), dim=1)
                args = dict(nepochs=2, seed=10, quantizer=q, assignment_backend=backend,
                            capture_assignments=True)
                batch, _ = _resolve_recipe(129, 4, 2, batch_law="throughput",
                                           batch_size=None, alpha0=None)
                eager = QuantizedEmeans(3, 4, assignment_chunk_size=batch, **args)
                eager.train(q.compute_codes(x))
                replay = QuantizedEmeans(3, 4, **args)
                calls = [0]
                original = torch.cuda.CUDAGraph.replay
                def counted(graph, calls=calls, original=original):
                    calls[0] += 1
                    return original(graph)

                with mock.patch.object(torch.cuda.CUDAGraph, "replay", counted):
                    centroids, labels = replay.train(x)
                self.assertGreater(calls[0], 0)
                self.assertIs(centroids, replay.centroids)
                self.assertIs(labels, replay.assignments)
                torch.testing.assert_close(replay.centroids, eager.centroids, atol=2e-5, rtol=2e-6)
                torch.testing.assert_close(replay.assignments, eager.assignments, rtol=0, atol=0)
                torch.testing.assert_close(replay.obj, eager.obj, atol=2e-4, rtol=2e-5)
                torch.testing.assert_close(x, q.shift + torch.stack(
                    ((ids % 4).float(), (ids % 3).float() / 4,
                     (ids % 5).float() / 8), dim=1), rtol=0, atol=0)


@unittest.skipUnless(_cuda_ready(), "NVIDIA SM80 or later required")
class TestCenteredCastCUDA(_GPUContracts, unittest.TestCase):
    pass


@unittest.skipUnless(_cute_ready(), "pinned CuTe BF16 stack on SM90 required")
class TestCenteredCastCute(_GPUContracts, unittest.TestCase):
    def arms(self):
        return [("cute", torch.bfloat16)]


def _distributed_worker(rank, rendezvous):
    import torch.distributed as dist
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    torch.cuda.reset_peak_memory_stats(device)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=90))
    try:
        for dtype in (torch.float16, torch.bfloat16):
            for transport in ("dense", "sparse"):
                # Cover independent external mass statistics and default cost
                # statistics without weakening removal provenance.
                for threshold in (.1, None):
                    q = _fit([100.], dtype, device)
                    initial = torch.tensor([[100.], [104.]], device=device)
                    model = DistributedEmeans(1, 2, nepochs=1, batch_size=8, alpha0=1,
                                              quantizer=q, group=dist.group.WORLD, transport=transport,
                                              unused_threshold=threshold)
                    model.begin(10, initial)
                    expected_sums = torch.zeros_like(initial)
                    expected_counts = initial.new_zeros(2)
                    for n in (4, 1):
                        # Both ranks contribute distinct dyadic rows, stable labels.
                        x = initial[rank:rank+1].expand(n, -1) + (-.25 if rank else .25)
                        codes = q.compute_codes(x)
                        model.accumulate(codes[:0])
                        if n > 1:
                            model.accumulate(codes[:1])
                        stats = model.accumulate(x[1:] if n > 1 else x)
                        sums, counts = torch.zeros_like(initial), initial.new_zeros(2)
                        sums[rank] = q.decode(codes).sum(0)
                        counts[rank] = n
                        torch.testing.assert_close(stats["sums"], sums, rtol=0, atol=0)
                        torch.testing.assert_close(stats["counts"], counts, rtol=0, atol=0)
                        external = {key: value.clone() if isinstance(value, torch.Tensor) else value
                                    for key, value in stats.items()}
                        if threshold is None:
                            # Cost statistics belong to accumulate; cloned sums and
                            # counts remain caller-owned, but removal keeps identity.
                            before = model.current_centroids().clone()
                            with unittest.TestCase().assertRaisesRegex(ValueError, "statistics from this model"):
                                model.update(external)
                            torch.testing.assert_close(model.current_centroids(), before, rtol=0, atol=0)
                            external["removal"] = stats["removal"]
                        model.update(external)
                        torch.testing.assert_close(external["sums"], sums, rtol=0, atol=0)
                        torch.testing.assert_close(external["counts"], counts, rtol=0, atol=0)
                        dist.all_reduce(sums)
                        dist.all_reduce(counts)
                        expected_sums += sums
                        expected_counts += counts
                    model.end_epoch()
                    torch.testing.assert_close(model.current_centroids(), expected_sums / expected_counts[:, None], rtol=0, atol=0)
                    torch.testing.assert_close(model.finalize(), expected_sums / expected_counts[:, None], rtol=0, atol=0)
                    dist.barrier()
        peak = torch.cuda.max_memory_allocated(device)
        assert peak <= 2**30, "child Torch allocated peak exceeds 1 GiB"
        record = dict(rank=rank, pid=os.getpid(), device=str(device),
                      torch_peak_allocated_bytes=peak, source=__file__,
                      gpu_name=torch.cuda.get_device_name(device),
                      gpu_sm=list(torch.cuda.get_device_capability(device)))
        path = Path(rendezvous.removeprefix("file://")).parent / ("rank_%d.json" % rank)
        path.write_text(json.dumps(record, sort_keys=True) + "\n")
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(_cuda_ready() and torch.cuda.device_count() >= 2
                     and dist.is_available() and dist.is_nccl_available(),
                     "two NVIDIA SM80 or later devices and NCCL required")
class TestCenteredCastDistributed(unittest.TestCase):
    def test_two_rank_original_statistics_dense_sparse(self):
        with tempfile.TemporaryDirectory() as folder:
            torch.multiprocessing.spawn(_distributed_worker,
                                        args=("file://" + folder + "/rendezvous",), nprocs=2, join=True)
            records = [json.loads((Path(folder) / ("rank_%d.json" % rank)).read_text()) for rank in range(2)]
            _DISTRIBUTED_EVIDENCE.extend(records)
            print("CENTERED_CAST_DISTRIBUTED_PEAK " + json.dumps(records, sort_keys=True), flush=True)


if __name__ == "__main__":
    unittest.main()
