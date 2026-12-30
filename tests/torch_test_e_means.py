# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest
import importlib.util
import re
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import torch
import numpy as np

from faiss.contrib.e_means import NumpyEmeans
from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
from faiss.contrib.e_means.e_means_torch import Emeans
from faiss.contrib.e_means import torch_backend
from faiss.contrib.e_means.e_means import _epoch_seed
from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.quantizer_fp8 import Fp8Quantizer
from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer
from faiss.contrib.e_means import e_means_torch as e_means
from e_means_test_utils import (
    EmeansReferenceContracts, backend_class, native_options, highest_fp32, known_torch_centroids,
)

TRITON_GPU = (torch.cuda.is_available()
              and importlib.util.find_spec("triton") is not None)
TRITON_CUDA = (TRITON_GPU and not torch.version.hip
               and torch.cuda.get_device_capability() >= (8, 0))
TRITON_BF16 = (TRITON_GPU and (torch.version.hip is not None
                               or torch.cuda.get_device_capability() >= (8, 0)))
FP8_CUDA = (TRITON_CUDA and torch.cuda.get_device_capability()
            in ((9, 0), (10, 0), (10, 3)))
INT8_CUDA = (TRITON_CUDA and torch.cuda.get_device_capability()
             in ((8, 0), (9, 0), (10, 0)))


class TestTorchEmeans(EmeansReferenceContracts, unittest.TestCase):

    def test_removal_cost_keeps_far_blob_and_revives_dead(self):
        rs = np.random.RandomState(0)
        x = torch.from_numpy(np.vstack([rs.randn(4000, 4), rs.randn(40, 4) + 20]).astype("float32"))
        init = torch.cat([x[:2], x[-1:], torch.full((1, 4), -50.0)])
        for threshold, far_kept in ((None, True), (0.1, False)):
            centroids, _ = Emeans(4, 4, nepochs=3, unused_threshold=threshold).train(x, init)
            self.assertEqual(bool((centroids - 20).abs().amax(dim=1).min() < 1), far_kept)
            self.assertLess(centroids.abs().max().item(), 30)  # the dead centroid moved


    @unittest.skipUnless(
        TRITON_CUDA
        and torch.cuda.get_device_capability() in ((8, 0), (9, 0), (10, 0)),
        "qualified INT8 CUDA required",
    )
    def test_native_byte_exact_distance_output(self):
        from faiss.contrib.e_means.triton_assignment import (
            prepare_int8_centroids,
            assign_int8_rows,
        )

        for dtype, offset, representation in ((torch.int8, 0, "int8"), (torch.uint8, 128, "uint8")):
            rows = torch.full((1, 8192), offset, dtype=dtype, device="cuda")
            c = torch.full((1, 8192), float(offset), device="cuda")
            c[:, :1024] -= 128
            c[:, 1024] += 1
            prepared = prepare_int8_centroids(c, representation, validate=False)
            normal, labels = assign_int8_rows(rows, *prepared, representation)
            output = torch.full((3,), -123, dtype=torch.int64, device="cuda")
            exact, exact_labels = assign_int8_rows(rows, *prepared, representation, output[1:-1])
            self.assertEqual(normal.dtype, torch.float32)
            self.assertEqual((normal.item(), exact.item()), (2**24, 2**24 + 1))
            self.assertEqual(output[[0, -1]].tolist(), [-123, -123])
            torch.testing.assert_close(labels, exact_labels)
            saved = exact.clone()
            assign_int8_rows(rows, *prepared, representation)
            torch.testing.assert_close(exact, saved, rtol=0, atol=0)
            invalid = torch.full((1,), -123, dtype=torch.float16, device="cuda")
            with self.assertRaises(ValueError):
                assign_int8_rows(rows, *prepared, representation, invalid)
            self.assertEqual(invalid.item(), -123)

    @staticmethod
    def _fp8_backends():
        from torch_test_e_means_cute import _ready
        return ('triton', 'cute') if _ready() else ('triton',)

    _byte_backends = _fp8_backends

    def test_explicit_int8_quantizer_and_scope(self):
        x = torch.tensor([[10., 100.], [12., 104.], [14., 108.], [16., 112.]])
        q = Int8Quantizer(2)
        with self.assertRaises(RuntimeError):
            q.compute_codes(x)
        q.train(x)
        self.assertEqual((q.code_size, q.scale), (2, 16.))
        self.assertIs(q.to("cpu"), q)
        expected = torch.tensor([[-48, -96], [-16, -32], [16, 32], [48, 96]], dtype=torch.int8)
        torch.testing.assert_close(q.compute_codes(x), expected)
        torch.testing.assert_close(q.decode(expected), x)
        torch.testing.assert_close(q.compute_codes(torch.tensor([[1e6, -1e6]])),
                                   torch.tensor([[127, -128]], dtype=torch.int8))
        q.validate(x)
        with self.assertRaises(ValueError):
            q.validate(torch.full((1, 2), float("nan")))
        self.assertEqual(q.compute_codes(x[:0]).shape, (0, 2))
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                q.train(x.to(dtype))
                torch.testing.assert_close(q.shift, torch.tensor([13., 106.]), rtol=0, atol=0)
                torch.testing.assert_close(q.compute_codes(x.to(dtype)), expected, rtol=0, atol=0)
                torch.testing.assert_close(q.decode(expected), x, rtol=0, atol=0)
                q.validate(torch.tensor([[1.e6, -1.e6]]))  # Finite outliers clip.
                self.assertEqual(q.decode(expected[:0]).shape, (0, 2))
                for method in (q.compute_codes, q.decode):
                    with self.assertRaises(ValueError):
                        method(torch.zeros(1, 3))
        q.train(torch.zeros(2, 2))
        self.assertEqual((q.scale, q.exponent), (1., 0))
        for bad in (torch.full((1, 2), float('nan')), torch.full((1, 2), float('inf'))):
            with self.assertRaises(ValueError):
                q.train(bad)
            self.assertFalse(q.is_trained)
            with self.assertRaises(RuntimeError):
                q.decode(expected)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() in ((8, 0), (9, 0), (10, 0))
        and importlib.util.find_spec("triton") is not None,
        "qualified INT8 CUDA required",
    )
    def test_native_int8_uint8_and_decoded_training(self):
        for backend in self._byte_backends():
            base = torch.tensor([[-4.], [-2.], [4.], [6.]], device="cuda")
            q = Int8Quantizer(1)
            q.train(base)
            for dtype, offset, quantizer in ((torch.int8, 0, None),
                                             (torch.uint8, 128, None), (torch.int8, 0, q)):
                with self.subTest(dtype=dtype, calibrated=quantizer is not None):
                    codes = (base + offset).to(dtype) if quantizer is None else q.compute_codes(base)
                    initial = base[[0, 2]] + offset
                    km = QuantizedEmeans(
                        1,
                        2,
                        nepochs=1,
                        batch_size=4,
                        alpha0=0.5,
                        quantizer=quantizer,
                        assignment_backend=backend,
                        assignment_chunk_size=1,
                    )
                    centroids, captured_labels = km.train(codes, initial)
                    self.assertEqual(km.obj[-1], 8.)
                    self.assertIs(centroids, km.centroids)
                    self.assertIs(captured_labels, km.assignments)
                    torch.testing.assert_close(
                        km.centroids,
                        torch.tensor([[-3. + offset], [5. + offset]], device="cuda"),
                    )
                    distance, labels = km.assign(codes)
                    torch.testing.assert_close(distance, torch.ones(4, device="cuda"))
                    torch.testing.assert_close(labels, torch.tensor([0, 0, 1, 1], device="cuda"))
                    self.assertEqual((km.centroids.dtype, distance.dtype, labels.dtype),
                                     (torch.float32, torch.float32, torch.int64))
                    self.assertEqual(km.recipe["representation"], str(dtype).removeprefix("torch."))

    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() in ((8, 0), (9, 0), (10, 0))
        and importlib.util.find_spec("triton") is not None,
        "qualified INT8 CUDA required",
    )
    def test_raw_integer_statistics_dtype_and_totals(self):
        for dtype, value, cap in ((torch.int8, 127, 131072), (torch.uint8, 255, 65793)):
            for n in (0, 7, cap, cap + 1, 262145):
                with self.subTest(dtype=dtype, n=n):
                    model = QuantizedEmeans(
                        1,
                        1,
                        nepochs=1,
                        batch_size=max(n, 1),
                        alpha0=0.5,
                        assignment_backend='triton',
                        assignment_chunk_size=70001,
                    )
                    model.begin(max(n, 1), torch.tensor([[float(value)]], device='cuda'))
                    rows = torch.full((n, 1), value, dtype=dtype, device='cuda')
                    stats = model.accumulate(rows)
                    self.assertEqual((stats['sums'].dtype, stats['counts'].dtype),
                                     (torch.int64, torch.int64))
                    self.assertEqual(stats['objective'].dtype, torch.float64)
                    self.assertEqual((stats['sums'].item(), stats['counts'].item(), stats['n']),
                                     (value * n, n, n))
                    del model
            # Same run: full batch followed by one-row kept tail stays INT64.
            model = QuantizedEmeans(
                1,
                1,
                nepochs=1,
                batch_size=cap + 1,
                alpha0=0.5,
                assignment_backend='triton',
                assignment_chunk_size=70001,
            )
            model.begin(cap + 2, torch.tensor([[float(value)]], device='cuda'))
            for n in (cap + 1, 1):
                stats = model.accumulate(torch.full((n, 1), value, dtype=dtype, device='cuda'))
                self.assertEqual((stats['sums'].dtype, stats['counts'].dtype), (torch.int64, torch.int64))
                self.assertEqual((stats['sums'].item(), stats['counts'].item()), (value * n, n))
                model.update(stats)
            model.end_epoch()
            self.assertEqual(model.finalize().item(), float(value))

        previous, warn = torch.are_deterministic_algorithms_enabled(), torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            for deterministic in (False, True):
                torch.use_deterministic_algorithms(deterministic)
                rows = torch.empty(33, 6, dtype=torch.int8, device='cuda')[:, ::2]
                rows[::2] = -128
                rows[1::2] = 127
                model = QuantizedEmeans(
                    3,
                    1,
                    nepochs=1,
                    batch_size=33,
                    alpha0=0.5,
                    assignment_backend='triton',
                    assignment_chunk_size=7,
                )
                model.begin(33, torch.zeros(1, 3, device='cuda'))
                stats = model.accumulate(rows)
                truth = rows.cpu().long()
                torch.testing.assert_close(stats['sums'].cpu(), truth.sum(0, keepdim=True), rtol=0, atol=0)
                self.assertEqual(stats['counts'].item(), 33)
                self.assertEqual(stats['objective'].item(), truth.square().sum().item())
                model.update(stats)
                model.end_epoch()
                model.finalize()
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=warn)

    @unittest.skipUnless(TRITON_GPU and not torch.version.hip, "Triton NVIDIA GPU required")
    def test_raw_integer_full_population_accumulation_boundaries(self):
        # FP16 is supported on floating targets even when byte assignment is not.
        cases = [(torch.float16, 1, 2**24 + 2)]
        if INT8_CUDA:
            cases += [(torch.int8, -128, 2**24), (torch.uint8, 0, 2**24),
                      (torch.int8, -128, 2**24 + 1),
                      (torch.uint8, 255, 2**31 // 255),
                      (torch.uint8, 255, 2**31 // 255 + 1)]
        for dtype, value, n in cases:
            for backend in (("triton",) if dtype == torch.float16 else self._byte_backends()):
                with self.subTest(dtype=dtype, n=n, backend=backend):
                    torch.cuda.reset_peak_memory_stats()
                    start = time.monotonic()
                    rows = torch.full((n, 1), value, dtype=dtype, device='cuda')
                    model = QuantizedEmeans(
                        1,
                        1,
                        nepochs=1,
                        batch_size=n,
                        alpha0=0.5,
                        assignment_backend=backend,
                        assignment_chunk_size=65536,
                    )
                    model.begin(n, torch.tensor([[float(value)]], device='cuda'))
                    # Both halves fit the small-call bound. Scratch/shift selection
                    # must still protect the whole prescribed population.
                    partial = model.accumulate(rows[:n // 2])
                    self.assertEqual(partial['n'], n // 2)
                    self.assertIsNone(partial['sums'])
                    self.assertIsNone(partial['counts'])
                    stats = model.accumulate(rows[n // 2:])
                    expected_dtype = torch.float32 if dtype == torch.float16 else torch.int64
                    self.assertEqual((stats['sums'].dtype, stats['counts'].dtype), (expected_dtype, expected_dtype))
                    self.assertEqual((stats['sums'].item(), stats['counts'].item()), (value*n, n))
                    self.assertEqual(stats['objective'].item(), 0.)
                    empty = model.accumulate(rows[:0])
                    self.assertEqual((empty['sums'].item(), empty['counts'].item(), empty['n']), (value*n, n, n))
                    print('raw boundary correctness cost', backend, str(dtype), n,
                          time.monotonic()-start, 'seconds, peak', torch.cuda.max_memory_allocated(), 'bytes')
                    del rows, stats, model


    @unittest.skipUnless(INT8_CUDA, "qualified INT8 CUDA required")
    def test_encoded_integer_second_exact_keys(self):
        from faiss.contrib.e_means.triton_assignment import assign_int8_rows, prepare_int8_centroids

        signed = torch.stack([torch.full((273,), x, dtype=torch.int8) for x in (-128, 0, 127)]).repeat(23, 1)
        centers = torch.full((259, 273), 50.)
        centers[128] = centers[258] = signed[0].float()
        unsigned = torch.full((1, 260), 255, dtype=torch.uint8)
        unsigned[0, 0] = 0
        near = torch.zeros((2, 260))
        near[1, 0] = 1
        for rows, centroids in ((signed, centers), (unsigned, near)):
            with self.subTest(dtype=rows.dtype):
                truth = (rows.long()[:, None] - centroids.long()[None]).square().sum(2)
                order = truth.argsort(dim=1, stable=True)[:, :2]
                rows, centroids = rows.cuda(), centroids.cuda()
                representation = "uint8" if rows.dtype == torch.uint8 else "int8"
                prepared, norms = prepare_int8_centroids(centroids, representation)
                first = torch.empty(len(rows), dtype=torch.int64, device="cuda")
                second, other = torch.empty_like(first), torch.empty_like(first)
                _, ids = assign_int8_rows(rows, prepared, norms, representation, first,
                                          second_out=second, second_labels_out=other)
                torch.testing.assert_close(torch.stack((first, second), 1).cpu(),
                                           truth.gather(1, order), rtol=0, atol=0)
                torch.testing.assert_close(torch.stack((ids, other), 1).cpu(), order, rtol=0, atol=0)
                if rows.dtype == torch.uint8:
                    self.assertGreater(first.item(), 2**24)
                    self.assertEqual((second - first).item(), 1)
                    self.assertEqual((second.float() - first.float()).item(), 0)

        model = QuantizedEmeans(260, 2, quantizer=None, assignment_backend="triton",
                                nepochs=1, batch_size=1)
        model.begin(1, near.cuda())
        stats = model.accumulate(unsigned.cuda())
        self.assertEqual(stats["removal"][0, -1].item(), 1.)

    @unittest.skipUnless(FP8_CUDA, "qualified FP8 CUDA required")
    def test_fp8_second_completes_selected_ids(self):
        from faiss.contrib.e_means.triton_assignment import assign_rows

        rows = torch.full((1, 128), 448., device="cuda")
        rows[:, -1] = 0
        centers = torch.full((2, 128), 448., device="cuda")
        centers[0, -1], centers[1, -1] = .25, .125
        rows, centers = rows.to(torch.float8_e4m3fn), centers.to(torch.float8_e4m3fn)
        second = torch.empty(1, device="cuda")
        other = torch.empty(1, dtype=torch.int64, device="cuda")
        first, ids = assign_rows(rows, centers, centers.float().square().sum(1),
                                 second_out=second, second_labels_out=other)
        self.assertEqual((ids.item(), other.item()), (0, 1))
        self.assertEqual((first.item(), second.item()), (.0625, .015625))
        self.assertEqual((second - first).item(), -.046875)

    @unittest.skipUnless(INT8_CUDA, "qualified INT8 CUDA required")
    def test_native_bytes_integer_ranking_clipping_and_large_distance(self):
        for dtype, offset in ((torch.int8, 0), (torch.uint8, 128)):
            for n, k, d in ((2, 3, 17), (3, 257, 32), (65, 513, 129), (2, 3, 257), (1, 2, 43919)):
                with self.subTest(dtype=dtype, n=n, k=k, d=d):
                    g = torch.Generator(device='cuda').manual_seed(n+k+d)
                    signed = torch.randint(-128, 128, (n, d), device='cuda', dtype=torch.int8, generator=g)
                    c = torch.randint(-128, 128, (k, d), device='cuda', generator=g).float()
                    if d == 43919:
                        signed.fill_(127)
                        c.fill_(-128)
                    rows = (signed.int()+offset).to(dtype)
                    model = self._known_centroids(
                        c + offset,
                        model_class=QuantizedEmeans,
                        assignment_backend='triton',
                    )
                    distance, labels = model.assign(rows)
                    truth = (rows.cpu().long()[:, None] - (c+offset).cpu().long()[None]).square().sum(2)
                    torch.testing.assert_close(labels.cpu(), truth.argmin(1), rtol=0, atol=0)
                    torch.testing.assert_close(distance.cpu(), truth.min(1).values.float(), rtol=0, atol=0)
                    if d == 43919:
                        self.assertGreater(truth[0, 0].item(), 2**31)
                    model.centroids.fill_(offset)
                    tied_distance, tied_labels = model.assign(rows)
                    self.assertTrue(bool((tied_labels == 0).all()))
                    torch.testing.assert_close(tied_distance.cpu(),
                                               (rows.cpu().long()-offset).square().sum(1).float(), rtol=0, atol=0)
            # Begin with actual raw rows, then mutate the exposed closing table
            # for a finite rounding/clipping query, not impossible raw totals.
            model = QuantizedEmeans(
                257,
                1,
                nepochs=1,
                batch_size=2,
                alpha0=0.5,
                assignment_backend='triton',
            )
            model.train(torch.full((2, 257), offset, device='cuda', dtype=dtype))
            model.centroids[0, :6] = torch.tensor([-1.5, -.5, .5, 1.5, 200., -200.], device='cuda')+offset
            wanted = torch.zeros(1, 257, device='cuda', dtype=torch.int32)
            wanted[0, :6] = torch.tensor([-2, 0, 0, 2, 127, -128], device='cuda')
            distance, labels = model.assign((wanted+offset).to(dtype))
            self.assertEqual((distance.item(), labels.item()), (0., 0))

    @unittest.skipUnless(INT8_CUDA, "qualified INT8 CUDA required")
    def test_native_bytes_typed_tail_lifecycle_and_seed_ownership(self):
        for backend in self._byte_backends():
            x = torch.tensor([[.1, -.2], [2.2, .3], [10.3, .4], [12.4, .5], [11.8, .25]], device='cuda')
            q = Int8Quantizer(2)
            q.train(x)
            for dtype, offset, selected_q in (
                (torch.int8, 0, None),
                (torch.uint8, 128, None),
                (torch.int8, 0, q),
            ):
                codes = q.compute_codes(x) if selected_q else (x.round()+offset).to(dtype)
                initial = x[[0, 2]] if selected_q else codes[[0, 2]].float()
                args = dict(nepochs=2, batch_size=2, alpha0=.5, seed=7, quantizer=selected_q,
                            assignment_backend=backend, assignment_chunk_size=1, capture_assignments=True)
                matrix, caller = QuantizedEmeans(
                    2, 2, **args
                ), QuantizedEmeans(2, 2, **args)
                saved = codes.clone()
                matrix.train(codes, initial)
                caller.begin(len(codes), initial)
                for epoch in range(2):
                    order = torch.randperm(
                        len(codes),
                        generator=e_means._torch_generator(
                            x.device, _epoch_seed(7, epoch)
                        ),
                        device=x.device,
                    )
                    for start in range(0, len(codes), 2):
                        batch = codes[order[start:start+2]]
                        before = caller.current_centroids().clone()
                        c = (q.compute_codes(before) if selected_q else
                             before.round().clamp(offset-128, offset+127).to(dtype))
                        oracle = (batch.cpu().long()[:, None]-c.cpu().long()[None]).square().sum(2)
                        labels = oracle.argmin(1).to(x.device)
                        distances = oracle.min(1).values.float().to(x.device)
                        if selected_q:
                            distances = torch.ldexp(distances, q._distance_exponent)
                        for position in range(len(batch)):
                            stats = caller.accumulate(batch[position:position + 1])
                            torch.testing.assert_close(caller.current_centroids(), before, rtol=0, atol=0)
                            if position + 1 < len(batch):
                                self.assertIsNone(stats['sums'])
                                self.assertIsNone(stats['counts'])
                            if epoch == caller.nepochs - 1:
                                torch.testing.assert_close(stats['labels'], labels[position:position + 1], rtol=0, atol=0)
                            else:
                                self.assertNotIn('labels', stats)
                        expected_dtype = torch.float32 if selected_q else torch.int64
                        self.assertEqual((stats['sums'].dtype, stats['counts'].dtype), (expected_dtype, expected_dtype))
                        sums = torch.zeros_like(stats['sums'])
                        sums.index_add_(0, labels, q.decode(batch) if selected_q else batch.long())
                        torch.testing.assert_close(stats['sums'], sums, rtol=0, atol=0)
                        torch.testing.assert_close(stats['counts'], torch.bincount(labels, minlength=2).to(expected_dtype), rtol=0, atol=0)
                        torch.testing.assert_close(stats['objective'], distances.double().sum(), rtol=0, atol=0)
                        caller.update(stats)
                    caller.end_epoch()
                caller.finalize()
                torch.testing.assert_close(caller.centroids, matrix.centroids, rtol=1e-6, atol=1e-6)
                torch.testing.assert_close(caller.obj, matrix.obj, rtol=0, atol=0)
                indices = torch.randperm(len(codes), device=x.device, generator=torch.Generator(device=x.device).manual_seed(7))[:2]
                initial = q.decode(codes[indices]) if selected_q else codes[indices].float()
                default, explicit = QuantizedEmeans(
                    2, 2, **args
                ), QuantizedEmeans(2, 2, **args)
                default.train(codes)
                explicit.train(codes, initial)
                torch.testing.assert_close(
                    default.centroids, explicit.centroids, rtol=0, atol=0
                )
                torch.testing.assert_close(
                    default.obj, explicit.obj, rtol=0, atol=0
                )
                torch.testing.assert_close(codes, saved, rtol=0, atol=0)
                output, before = default.centroids, default.centroids.clone()
                del default
                torch.testing.assert_close(output, before, rtol=0, atol=0)


    @unittest.skipUnless(INT8_CUDA, "qualified INT8 CUDA required")
    def test_native_bytes_current_stream_decode_and_schema(self):
        for backend in self._byte_backends():
            current = torch.cuda.current_device()
            # One-GPU execution still checks caller streams, but only >=2 GPUs
            # exercise a genuinely noncurrent tensor device.
            device = torch.device('cuda', 1 if torch.cuda.device_count() >= 2 and current == 0 else 0)
            q = Int8Quantizer(2)
            q.train(torch.tensor([[-1.0, -1.0], [1.0, 1.0]]))
            q.to(device)
            QuantizedEmeans(
                2, 1, quantizer=Int8Quantizer(2), assignment_backend=backend
            )
            on_cpu = Int8Quantizer(2)
            on_cpu.train(torch.zeros(2, 2))
            for selected_q in (None, q):
                dtype = torch.int8 if selected_q else torch.uint8
                known = torch.tensor([[0, 0], [64, 64]], dtype=dtype, device=device) if selected_q else torch.tensor([[128, 128], [129, 129]], dtype=dtype, device=device)
                initial = q.decode(known) if selected_q else known.float()
                model = QuantizedEmeans(
                    2,
                    2,
                    nepochs=1,
                    batch_size=2,
                    alpha0=0.5,
                    quantizer=selected_q,
                    assignment_backend=backend,
                )
                model.train(known, initial)
                model.assign(known)
                torch.cuda.synchronize(device)
                rows = torch.empty(2, 4, dtype=dtype, device=device)[:, ::2]
                producer, consumer = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
                with torch.cuda.stream(producer):
                    torch.cuda._sleep(50_000_000)
                    rows.copy_(known)
                consumer.wait_stream(producer)
                with torch.cuda.stream(consumer):
                    distance, labels = model.assign(rows)
                    decoded = q.decode(rows) if selected_q else rows.float()
                torch.cuda.current_stream(device).wait_stream(consumer)
                torch.testing.assert_close(distance, torch.zeros(2, device=device), rtol=0, atol=0)
                torch.testing.assert_close(labels, torch.tensor([0, 1], device=device), rtol=0, atol=0)
                torch.testing.assert_close(decoded, initial, rtol=0, atol=0)
                torch.testing.assert_close(rows, known, rtol=0, atol=0)
                model = QuantizedEmeans(
                    2,
                    2,
                    nepochs=1,
                    batch_size=2,
                    alpha0=0.5,
                    quantizer=selected_q,
                    assignment_backend=backend,
                )
                model.begin(2, initial)
                previous = torch.cuda.get_sync_debug_mode()
                try:
                    torch.cuda.set_sync_debug_mode('error')
                    model.update(model.accumulate(known))
                    if selected_q:
                        q.decode(known)
                finally:
                    torch.cuda.set_sync_debug_mode(previous)
                model.end_epoch()
                model.finalize()
                self.assertEqual(torch.cuda.current_device(), current)
                if selected_q:
                    model.centroids[0, 0] = float('nan')
                    with self.assertRaisesRegex(ValueError, 'finite'):
                        model.assign(known)
            constant = Int8Quantizer(1)
            constant.train(torch.full((2, 1), 255.0, device=device))
            model = QuantizedEmeans(1, 1, nepochs=1, batch_size=2, alpha0=.5,
                                    quantizer=constant, assignment_backend=backend)
            model.begin(2, torch.full((1, 1), 255., device=device))
            stats = model.accumulate(constant.compute_codes(torch.full((2, 1), 255., device=device)))
            self.assertEqual((stats['sums'].dtype, stats['counts'].dtype), (torch.float32, torch.float32))
            self.assertEqual((stats['sums'].item(), stats['counts'].item()), (510., 2.))
            model.update(stats)
            model.end_epoch()
            self.assertEqual(model.finalize().item(), 255.0)
            extreme = Int8Quantizer(1)
            extreme.train(torch.tensor([[-(2.0**-69)], [2.0**-69]]))
            extreme.to(device)
            model = self._known_centroids(
                torch.zeros(1, 1, device=device),
                model_class=QuantizedEmeans,
                quantizer=extreme,
                assignment_backend=backend,
            )
            distance, _ = model.assign(torch.tensor([[2]], dtype=torch.int8, device=device))
            self.assertEqual((distance.item(), distance.device, torch.cuda.current_device()), (2.**-148, device, current))

    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() in ((8, 0), (9, 0), (10, 0))
        and importlib.util.find_spec("triton") is not None,
        "qualified INT8 CUDA required",
    )
    def test_raw_integer_closing_partition_and_assign(self):
        for dtype, value in ((torch.int8, 127), (torch.uint8, 255)):
            for batch in (65795, 131073):
                with self.subTest(dtype=dtype, batch=batch):
                    rows = torch.full((131603, 1), value, dtype=dtype, device='cuda')
                    model = QuantizedEmeans(
                        1,
                        1,
                        nepochs=2,
                        batch_size=batch,
                        alpha0=0.5,
                        assignment_backend='triton',
                        assignment_chunk_size=70001,
                    )
                    model.train(rows, torch.tensor([[float(value)]], device='cuda'))
                    self.assertEqual(model.centroids.dtype, torch.float32)
                    self.assertEqual(model.centroids.item(), float(value))
                    self.assertIs(model.finalize(), model.centroids)
        # Default matrix training and caller batches share exact raw closing.
        for backend in self._byte_backends():
            for dtype in (torch.int8, torch.uint8):
                rows = (torch.arange(2049, device='cuda') % 256).reshape(-1, 1)
                rows = (rows - 128 if dtype == torch.int8 else rows).to(dtype)
                saved = rows.clone()
                expected = float(np.float32(np.float64(rows.cpu().long().sum().item()) / len(rows)))
                for nepochs in (1, 2, 3):
                    with self.subTest(raw_closing=dtype, nepochs=nepochs, backend=backend):
                        initial = torch.zeros(1, 1, device='cuda')
                        model = QuantizedEmeans(
                            1,
                            1,
                            nepochs=nepochs,
                            seed=7,
                            assignment_backend=backend,
                            capture_assignments=True,
                        )
                        model.train(rows, initial)
                        torch.testing.assert_close(model.assignments, torch.zeros(len(rows), dtype=torch.int64, device='cuda'), rtol=0, atol=0)
                        self.assertEqual(model.centroids.item(), expected)
                        output = model.centroids
                        self.assertIs(model.finalize(), output)
                        del model
                        self.assertEqual(output.item(), expected)
                        caller = QuantizedEmeans(
                            1,
                            1,
                            nepochs=nepochs,
                            seed=7,
                            assignment_backend=backend,
                            capture_assignments=True,
                        )
                        caller.begin(len(rows), initial)
                        for epoch in range(nepochs):
                            for start in range(0, len(rows), caller.recipe['batch_size']):
                                piece = rows[start:start + caller.recipe['batch_size']]
                                stats = caller.accumulate(piece[:1])
                                if len(piece) > 1:
                                    self.assertIsNone(stats['sums'])
                                    self.assertIsNone(stats['counts'])
                                    stats = caller.accumulate(piece[1:])
                                self.assertEqual((stats['sums'].dtype, stats['counts'].dtype),
                                                 (torch.int64, torch.int64))
                                if epoch == nepochs - 1:
                                    torch.testing.assert_close(stats['labels'], torch.zeros_like(stats['labels']), rtol=0, atol=0)
                                caller.update(stats)
                            caller.end_epoch()
                        self.assertEqual(caller.finalize().item(), expected)
                        torch.testing.assert_close(rows, saved, rtol=0, atol=0)
                        torch.testing.assert_close(initial, torch.zeros_like(initial), rtol=0, atol=0)
        # An even-population balanced mean must be254.5 despite odd partitions.
        rows = torch.full((300002, 1), 255, dtype=torch.uint8, device='cuda')
        rows[::2] = 254
        model = QuantizedEmeans(
            1,
            1,
            nepochs=1,
            batch_size=131073,
            alpha0=0.5,
            assignment_backend='triton',
            assignment_chunk_size=70001,
        )
        model.train(rows, torch.tensor([[255.]], device='cuda'))
        self.assertEqual(model.centroids.item(), 254.5)
        query = torch.tensor([[255]], dtype=torch.uint8, device='cuda')
        # After finalize, raw assignment must neither need running epoch fields
        # nor change finalization.254.5 rounds RN-even to represented254.
        distance, labels = model.assign(query)
        self.assertEqual((distance.item(), labels.item()), (1., 0))
        self.assertIs(model.finalize(), model.centroids)
        # Untrained assignment remains unsupported; do not override centroids.
        pair = QuantizedEmeans(
            1,
            2,
            nepochs=1,
            batch_size=4,
            alpha0=0.5,
            assignment_backend='triton',
        )
        pair.begin(4, torch.cat((model.centroids, torch.tensor([[255.]], device='cuda'))))
        # Caller-supplied integer totals produce the intended closing table.
        pair.update(dict(sums=torch.tensor([[int(2 * model.centroids.item())], [510]],
                                           dtype=torch.int64, device='cuda'),
                         counts=torch.tensor([2, 2], dtype=torch.int64, device='cuda'),
                         objective=torch.zeros((), dtype=torch.float64, device='cuda'), n=4))
        pair.end_epoch()
        torch.testing.assert_close(pair.finalize(), torch.tensor([[254.5], [255.]], device='cuda'),
                                   rtol=0, atol=0)
        distance, labels = pair.assign(query)
        self.assertEqual((distance.item(), labels.item()), (0., 1))

    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() in ((8, 0), (9, 0), (10, 0))
        and importlib.util.find_spec("triton") is not None,
        "qualified INT8 CUDA required",
    )
    def test_raw_integer_external_schema_empty_and_fresh_objects(self):
        for backend in self._byte_backends():

            def supplied(dtype, n=2):
                return dict(sums=torch.tensor([[255 * n]], dtype=dtype, device='cuda'),
                            counts=torch.tensor([n], dtype=dtype, device='cuda'),
                            objective=torch.zeros((), dtype=torch.float64, device='cuda'), n=n)

            args = dict(nepochs=1, batch_size=2, alpha0=.5, assignment_backend=backend)
            model = QuantizedEmeans(1, 1, **args)
            initial = torch.tensor([[255.]], device='cuda')
            model.begin(4, initial)
            current = model.current_centroids()
            self.assertEqual((current.dtype, current.device), (torch.float32, initial.device))
            torch.testing.assert_close(current, initial, rtol=0, atol=0)
            # External-first selects integer schema. Ordinary copies remain valid.
            copied = {k: v.clone() if isinstance(v, torch.Tensor) else v
                      for k, v in supplied(torch.int64).items()}
            model.update(copied)
            stats = model.accumulate(torch.full((2, 1), 255, dtype=torch.uint8, device='cuda'))
            self.assertEqual((stats['sums'].dtype, stats['counts'].dtype), (torch.int64, torch.int64))
            model.update(stats)
            model.end_epoch()
            self.assertEqual(model.finalize().item(), 255.0)
            self.assertEqual(copied['sums'].item(), 510)
            model = QuantizedEmeans(1, 1, **args)

            # A supplied quantizer keeps decoded FP32 statistics even when
            # the caller first supplies totals, before any encoded rows.
            q = Int8Quantizer(1)
            q.train(torch.full((2, 1), 255., device='cuda'))
            calibrated = QuantizedEmeans(1, 1, quantizer=q, **args)
            calibrated.begin(4, initial)
            calibrated.update(supplied(torch.float32))
            contribution = calibrated.accumulate(q.compute_codes(initial.expand(2, 1)))
            self.assertEqual((contribution['sums'].dtype, contribution['counts'].dtype),
                             (torch.float32, torch.float32))
            calibrated.update(contribution)
            calibrated.end_epoch()
            self.assertEqual(calibrated.finalize().item(), 255.)

            model.begin(2, initial)
            empty = model.accumulate(torch.empty((0, 1), dtype=torch.uint8, device='cuda'))
            self.assertEqual((empty['sums'].dtype, empty['counts'].dtype), (torch.int64, torch.int64))
            self.assertEqual((empty['sums'].item(), empty['counts'].item(), empty['n']), (0, 0, 0))
            # Empty selection consumed no prescribed rows; a full external update fits.
            model.update(supplied(torch.int64))
            model.end_epoch()
            self.assertEqual(model.finalize().item(), 255.0)
            model = QuantizedEmeans(1, 1, **args)

            model.begin(4, initial)
            model.update(supplied(torch.float32))
            model = QuantizedEmeans(1, 1, **args)
            model.begin(2, initial)
            model.update(supplied(torch.float32))
            model.end_epoch()
            self.assertEqual(model.finalize().item(), 255.0)

            # Declared-N/schema boundary only: no population or permutation.
            limit = 2**53 // 255
            for n in (limit, limit + 1):
                model = QuantizedEmeans(1, 1, quantizer=None, **args)
                model.begin(n, initial)
                empty = torch.empty((0, 1), dtype=torch.uint8, device='cuda')
                if n == limit:
                    stats = model.accumulate(empty)
                    self.assertEqual(stats['sums'].dtype, torch.int64)
                    self.assertEqual((stats['sums'].item(), stats['counts'].item(), stats['n']), (0, 0, 0))
                else:
                    for _ in range(2):
                        with self.assertRaisesRegex(ValueError, '255\\*n'):
                            model.accumulate(empty)
                        self.assertIsNone(model.quantizer)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() in ((9, 0), (10, 0), (10, 3))
        and importlib.util.find_spec("triton") is not None,
        "qualified FP8 CUDA required",
    )
    def test_fp8_native_jit_decoded_lifecycle(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                x = torch.tensor([[0.1], [2.2], [10.3], [12.4]], device="cuda")
                q = Fp8Quantizer(1)
                q.train(x)
                codes = q.compute_codes(x)
                represented = q.decode(codes)
                self.assertFalse(torch.equal(x, represented))
                init = torch.tensor([[0.], [10.]], device="cuda")
                args = dict(nepochs=1, batch_size=4, alpha0=0.5, quantizer=q, capture_assignments=True,
                            assignment_backend=backend, assignment_chunk_size=2)
                jit, native, steps = (
                    QuantizedEmeans(1, 2, **args) for _ in range(3)
                )
                jit.train(x, init)
                native.train(codes, init)
                steps.begin(len(x), init)
                current = steps.current_centroids()
                self.assertEqual((current.dtype, current.device), (torch.float32, init.device))
                torch.testing.assert_close(current, init, rtol=0, atol=0)
                partial = steps.accumulate(codes[:1])
                self.assertIsNone(partial['sums'])
                self.assertIsNone(partial['counts'])
                torch.testing.assert_close(steps.current_centroids(), init, rtol=0, atol=0)
                stats = steps.accumulate(codes[1:])
                torch.testing.assert_close(stats['labels'], torch.tensor([0, 1, 1], device="cuda"), rtol=0, atol=0)
                steps.update(stats)
                steps.end_epoch()
                steps.finalize()
                expected = represented.reshape(2, 2, 1).mean(dim=1)
                for model in (jit, native, steps):
                    torch.testing.assert_close(model.centroids, expected)
                    torch.testing.assert_close(model.obj, jit.obj, atol=0, rtol=0)
                    distance, labels = model.assign(codes)
                    operands = q.decode(q.compute_codes(expected))
                    oracle = (represented[:, None] - operands[None, :]).square().sum(2)
                    torch.testing.assert_close(distance, oracle.min(1).values, atol=2e-5, rtol=2e-5)
                    torch.testing.assert_close(labels, oracle.argmin(1))
                self.assertEqual((jit.centroids.dtype, distance.dtype, labels.dtype),
                                 (torch.float32, torch.float32, torch.int64))
                raw = QuantizedEmeans(
                    1,
                    2,
                    nepochs=1,
                    batch_size=4,
                    alpha0=0.5,
                    capture_assignments=True,
                    assignment_backend=backend,
                )
                raw.train(codes, codes[[0, 2]].float())
                torch.testing.assert_close(raw.centroids, codes.float().reshape(2, 2, 1).mean(1))
                torch.testing.assert_close(raw.assignments, native.assignments, rtol=0, atol=0)


    @unittest.skipUnless(FP8_CUDA, "qualified FP8 CUDA required")
    def test_fp8_decoded_tail_statistics_and_exact_code_lattice(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                x = torch.tensor(
                    [
                        [0.1, -0.2],
                        [2.2, 0.3],
                        [10.3, 0.4],
                        [12.4, 0.5],
                        [11.8, 0.25],
                    ],
                    device="cuda",
                )
                q = Fp8Quantizer(2)
                q.train(x)
                initial = torch.tensor([[0., 0.], [10., 0.]], device="cuda")
                for dtype in (
                    torch.float32,
                    torch.float16,
                    torch.bfloat16,
                    torch.float8_e4m3fn,
                ):
                    with self.subTest(dtype=dtype):
                        incoming = q.compute_codes(x) if dtype is torch.float8_e4m3fn else x.to(dtype)
                        codes = incoming if dtype is torch.float8_e4m3fn else q.compute_codes(incoming)
                        decoded = q.decode(codes)
                        m = QuantizedEmeans(
                            2,
                            2,
                            nepochs=2,
                            batch_size=2,
                            alpha0=0.5,
                            seed=7,
                            quantizer=q,
                            assignment_backend=backend,
                            assignment_chunk_size=1,
                            capture_assignments=True,
                        )
                        m.begin(len(x), initial)
                        for epoch in range(2):
                            order = torch.randperm(
                                len(x),
                                generator=e_means._torch_generator(
                                    x.device, _epoch_seed(7, epoch)
                                ),
                                device=x.device,
                            )
                            for start in range(0, len(x), 2):
                                indices = order[start:start + 2]
                                batch = codes[indices]
                                before = m.current_centroids().clone()
                                cq = q.compute_codes(before).float()
                                squared = (batch.float()[:, None] - cq[None]).square().sum(2)
                                labels = squared.argmin(1)
                                sums = torch.zeros_like(before)
                                sums.index_add_(0, labels, decoded[indices])
                                counts = torch.bincount(labels, minlength=2).float()
                                for offset in range(len(indices)):
                                    stats = m.accumulate(incoming[indices[offset:offset + 1]])
                                    torch.testing.assert_close(m.current_centroids(), before, rtol=0, atol=0)
                                    if offset + 1 < len(indices):
                                        self.assertIsNone(stats['sums'])
                                        self.assertIsNone(stats['counts'])
                                    if epoch == m.nepochs - 1:
                                        torch.testing.assert_close(stats['labels'], labels[offset:offset + 1], rtol=0, atol=0)
                                self.assertEqual((stats['sums'].dtype, stats['counts'].dtype,
                                                  stats['objective'].dtype), (torch.float32, torch.float32, torch.float64))
                                torch.testing.assert_close(stats['sums'], sums, rtol=0, atol=0)
                                torch.testing.assert_close(stats['counts'], counts, rtol=0, atol=0)
                                expected = torch.ldexp(squared.min(1).values, torch.tensor(-2 * q.exponent, device="cuda")).double().sum()
                                torch.testing.assert_close(stats['objective'], expected, rtol=1e-6, atol=3e-3)
                                m.update(stats)
                            m.end_epoch()
                        m.finalize()
                        reference = QuantizedEmeans(
                            2,
                            2,
                            nepochs=2,
                            batch_size=2,
                            alpha0=0.5,
                            seed=7,
                            quantizer=q,
                            assignment_backend=backend,
                            assignment_chunk_size=1,
                        )
                        reference.train(codes, initial)
                        torch.testing.assert_close(m.centroids, reference.centroids, rtol=1e-6, atol=1e-6)
                        torch.testing.assert_close(m.obj, reference.obj, rtol=1e-6, atol=3e-5)
                # Abs 2**-9 lattice units per coordinate <2**24; bounded norm/dot
                # intermediates and normal power-of-two decode make these totals exact.
                q = Fp8Quantizer(2)
                q.train(
                    torch.tensor(
                        [[-8.0, -8.0], [8.0, 8.0]], device="cuda"
                    ).repeat(1024, 1)
                )
                self.assertFalse(q.centered)
                codes = torch.tensor([[1., 2.], [-1., 0.], [2. ** -9, -2. ** -9]], device="cuda").to(torch.float8_e4m3fn)
                self.assertTrue(bool((codes.float().abs().sum(0) * 512 < 2 ** 24).all()))
                previous = torch.are_deterministic_algorithms_enabled()
                try:
                    for deterministic, incoming in ((False, codes), (True, codes),
                                                    (False, q.decode(codes)), (True, q.decode(codes))):
                        with self.subTest(code_lattice_deterministic=deterministic,
                                          native=incoming is codes):
                            torch.use_deterministic_algorithms(deterministic)
                            m = QuantizedEmeans(
                                2,
                                1,
                                nepochs=1,
                                batch_size=3,
                                alpha0=1.0,
                                quantizer=q,
                                assignment_backend=backend,
                                assignment_chunk_size=1,
                                capture_assignments=True,
                            )
                            m.begin(3, torch.zeros(1, 2, device="cuda"))
                            partial = m.accumulate(incoming[:1])
                            self.assertEqual(partial['n'], 1)
                            self.assertIsNone(partial['sums'])
                            self.assertIsNone(partial['counts'])
                            empty = m.accumulate(incoming[:0])
                            self.assertEqual(empty['n'], 1)
                            self.assertEqual(empty['labels'].numel(), 0)
                            # Changing helper eligibility must not mix decoded and
                            # code-unit contributions within one frozen batch.
                            torch.use_deterministic_algorithms(not deterministic)
                            stats = m.accumulate(incoming[1:])
                            expected = q.decode(codes).sum(0, keepdim=True)
                            torch.testing.assert_close(stats['sums'], expected, rtol=0, atol=0)
                            torch.testing.assert_close(stats['counts'], torch.tensor([3.], device="cuda"), rtol=0, atol=0)
                            saved = stats['sums'].clone()
                            torch.testing.assert_close(m.accumulate(incoming[:0])['sums'], saved, rtol=0, atol=0)
                            m.update(stats)
                            m.end_epoch()
                            torch.testing.assert_close(m.finalize(), expected / 3, rtol=0, atol=0)
                finally:
                    torch.use_deterministic_algorithms(previous)


    @unittest.skipUnless(FP8_CUDA, "qualified FP8 CUDA required")
    def test_fp8_metadata_default_codes_and_output_ownership(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                initial = torch.zeros(1, 1, device="cuda")
                q = Fp8Quantizer(1)
                m = QuantizedEmeans(1, 1, nepochs=1, batch_size=1, alpha0=.5,
                                    quantizer=q, assignment_backend=backend)
                q.train(torch.zeros(2, 1))
                q.to(initial.device)
                m.begin(1, initial)
                m.update(dict(sums=initial.clone(), counts=torch.ones(1, device="cuda"),
                              objective=torch.zeros((), device="cuda", dtype=torch.float64), n=1))
                m.end_epoch()
                torch.testing.assert_close(m.finalize(), initial, rtol=0, atol=0)
                x = torch.randn(7, 3, device="cuda", generator=torch.Generator(device="cuda").manual_seed(123))
                q = Fp8Quantizer(3)
                q.train(x)
                codes = q.compute_codes(x)
                before = codes.view(torch.uint8).clone()
                indices = torch.randperm(7, device="cuda", generator=torch.Generator(device="cuda").manual_seed(7))[:2]
                for calibrated in (False, True):
                    with self.subTest(calibrated=calibrated):
                        selected = q if calibrated else None
                        args = dict(nepochs=1, batch_size=3, alpha0=.5, seed=7,
                                    assignment_chunk_size=1, quantizer=selected, assignment_backend=backend)
                        default, explicit = QuantizedEmeans(
                            3, 2, **args
                        ), QuantizedEmeans(3, 2, **args)
                        chosen = codes.float()[indices]
                        initial = q.decode(chosen) if calibrated else chosen
                        explicit.train(codes, initial)
                        default.train(codes)
                        torch.testing.assert_close(default.centroids, explicit.centroids, rtol=1e-6, atol=1e-6)
                        torch.testing.assert_close(default.obj, explicit.obj, rtol=1e-6, atol=3e-5)
                        torch.testing.assert_close(codes.view(torch.uint8), before, rtol=0, atol=0)
                        output, saved = default.centroids, default.centroids.clone()
                        del default
                        torch.testing.assert_close(output, saved, rtol=0, atol=0)
                        # Foreign statistics are a mass-rule API. Default cost
                        # revival requires this model's removal contribution.
                        cost = QuantizedEmeans(3, 2, **args)
                        cost.begin(7, initial)
                        cost.accumulate(codes[:0])
                        saved_centroids = cost.current_centroids().clone()
                        supplied = torch.zeros(2, 3, device="cuda")
                        supplied[0] = initial[0] * 3
                        manual = dict(sums=supplied,
                                      counts=torch.tensor([3., 0.], device="cuda"),
                                      objective=torch.zeros((), device="cuda", dtype=torch.float64), n=3)
                        with self.assertRaisesRegex(ValueError, "this model's accumulate"):
                            cost.update(manual)
                        torch.testing.assert_close(cost.current_centroids(), saved_centroids, rtol=0, atol=0)
                        raw = QuantizedEmeans(3, 2, unused_threshold=0, **args)
                        raw.begin(7, initial)
                        empty = raw.accumulate(codes[:0])
                        self.assertEqual(empty["n"], 0)
                        # Consume the empty pending contribution using a prescribed
                        # three-copy contribution at its represented first centroid.
                        raw.update(manual)
                        if calibrated:
                            contribution = raw.accumulate(x[:1])
                            self.assertEqual(contribution['n'], 1)
                            self.assertIsNone(contribution['sums'])
                            self.assertIsNone(contribution['counts'])
                            contribution = raw.accumulate(x[1:3])
                            self.assertEqual(
                                (
                                    contribution["sums"].dtype,
                                    contribution["counts"].dtype,
                                ),
                                (torch.float32, torch.float32),
                            )
                            self.assertEqual(contribution['counts'].sum().item(), 3.)

    @unittest.skipUnless(FP8_CUDA, "qualified FP8 CUDA required")
    def test_fp8_warm_training_and_public_centroid_range(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                stable = torch.full((2, 1), 1000., device="cuda")
                q = Fp8Quantizer(1)
                q.train(stable)
                m = QuantizedEmeans(
                    1,
                    2,
                    nepochs=3,
                    batch_size=2,
                    alpha0=0.5,
                    quantizer=q,
                    assignment_backend=backend,
                    unused_threshold=0.1,
                )
                m.train(stable, stable)
                self.assertTrue(bool(torch.isfinite(m.centroids).all()))
                for calibrated in (False, True):
                    codec = Fp8Quantizer(1) if calibrated else None
                    if codec is not None:
                        codec.train(torch.tensor([[-1.], [1.]], device="cuda"))
                    model = self._known_centroids(
                        torch.ones(1, 1, device="cuda"),
                        model_class=QuantizedEmeans,
                        quantizer=codec,
                        assignment_backend=backend,
                    )
                    model.centroids.fill_(17. if calibrated else 512.)
                    query = torch.zeros(1, 1, device="cuda").to(torch.float8_e4m3fn)
                    for _ in range(2):
                        with self.assertRaisesRegex(ValueError, "centroids.*representable range"):
                            model.assign(query)
                    model.centroids.fill_(1.)
                    for _ in range(2):
                        distance, labels = model.assign(query)
                        torch.testing.assert_close(distance, torch.ones_like(distance), rtol=0, atol=0)
                        self.assertEqual(labels.item(), 0)

    @unittest.skipUnless(
        FP8_CUDA and torch.cuda.device_count() >= 2,
        "FP8 and two CUDA devices required",
    )
    def test_fp8_noncurrent_device_decode_assign_and_split(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                from faiss.contrib.e_means.quantizer_fp8 import separate_splits

                current = torch.cuda.current_device()
                other = torch.device("cuda", 1 if current == 0 else 0)
                for exponent in (6, 75):
                    peak = 2. ** (5 - exponent)
                    q = Fp8Quantizer(1)
                    q.train(torch.tensor([[-peak], [peak]]))
                    q.to(other)
                    codes = torch.tensor([[2.]], device=other).to(torch.float8_e4m3fn)
                    m = self._known_centroids(
                        torch.zeros(1, 1, device=other),
                        model_class=QuantizedEmeans,
                        quantizer=q,
                        assignment_backend=backend,
                    )
                    distance, labels = m.assign(codes)
                    expected = torch.ldexp(torch.tensor([4.]), torch.tensor(-2 * exponent))
                    torch.testing.assert_close(distance.cpu(), expected, rtol=0, atol=0)
                    self.assertEqual((distance.device, labels.device), (other, other))
                    if exponent == 6:
                        torch.testing.assert_close(q.decode(codes).cpu(), torch.tensor([[2. ** -5]]), rtol=0, atol=0)
                        donor = torch.zeros(1, 1, device=other)
                        child = donor.clone()
                        separate_splits(donor, child, q)
                        torch.testing.assert_close(child.cpu(), torch.tensor([[2. ** -15]]), rtol=0, atol=0)
                    self.assertEqual(torch.cuda.current_device(), current)

    @unittest.skipUnless(FP8_CUDA, "qualified FP8 CUDA required")
    def test_fp8_conditioned_positive_distances_and_ranking_margin(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                for d, offset in ((384, 128), (4096, 0)):
                    with self.subTest(d=d, offset=offset):
                        g = torch.Generator(device="cuda").manual_seed(1818)
                        c = (torch.randint(0, 32, (384, d), device="cuda", generator=g).float() + offset).to(torch.float8_e4m3fn).float()
                        x = (torch.randint(0, 32, (8, d), device="cuda", generator=g).float() + offset).to(torch.float8_e4m3fn)
                        x[0].copy_(c[7])
                        m = self._known_centroids(
                            c,
                            model_class=QuantizedEmeans,
                            assignment_backend=backend,
                        )
                        distance, labels = m.assign(x)
                        selected = (x.double() - c[labels].double()).square().sum(1)
                        torch.testing.assert_close(distance.double(), selected, rtol=2e-6, atol=1e-6)
                        self.assertEqual((labels[0].item(), distance[0].item()), (7, 0.))
                        saved = distance.clone(), labels.clone()
                        m.assign(x[1:])
                        torch.testing.assert_close(distance, saved[0], rtol=0, atol=0)
                        torch.testing.assert_close(labels, saved[1], rtol=0, atol=0)
                for d in (384, 4096):
                    g = torch.Generator(device="cuda").manual_seed(20261016)
                    population = torch.randint(0, 256, (4096 + 128, d), device="cuda", dtype=torch.uint8, generator=g)
                    population = population.float().mul_(.125).to(torch.float8_e4m3fn)
                    c, x = population[:4096].float(), population[4096:].clone()
                    x[33].copy_(population[1052])
                    m = self._known_centroids(
                        c,
                        model_class=QuantizedEmeans,
                        assignment_backend=backend,
                    )
                    _, labels = m.assign(x)
                    minimum = torch.full((len(x),), float("inf"), device="cuda", dtype=torch.float64)
                    for start in range(0, len(c), 32):
                        direct = (x.double()[:, None] - c[start:start + 32].double()).square().sum(2)
                        minimum = torch.minimum(minimum, direct.min(1).values)
                    selected = (x.double() - c[labels].double()).square().sum(1)
                    # This retained separated-positive fixture permits near ties; it is
                    # not a universal FP64 argmin or low-precision error bound.
                    self.assertTrue(bool((selected - minimum <= minimum * 2e-4 + 1e-6).all()))


    def test_default_backend_matches_native_cpu(self):
        self.assertEqual(Emeans(1, 1).assignment_backend, "auto")
        args = dict(nepochs=2, batch_size=7, alpha0=0.2, seed=9)
        rows = torch.arange(68, dtype=torch.float32).reshape(17, 4)
        default = Emeans(4, 3, **args)
        explicit = Emeans(4, 3, assignment_backend="native", **args)
        default.train(rows)
        explicit.train(rows)
        torch.testing.assert_close(default.centroids, explicit.centroids, rtol=0, atol=0)
        torch.testing.assert_close(default.obj, explicit.obj, rtol=0, atol=0)

    def test_assign_resolves_independently_without_changing_training_recipe(self):
        model = Emeans(1, 2, nepochs=1, batch_size=4, alpha0=.5)
        rows = torch.tensor([[0.], [2.], [10.], [12.]])
        centroids, captured = model.train(rows, rows[[0, 2]])
        recipe = dict(model.recipe)
        distance, labels = model.assign(rows)
        torch.testing.assert_close(distance, torch.ones(4), rtol=0, atol=0)
        torch.testing.assert_close(labels, torch.tensor([0, 0, 1, 1]), rtol=0, atol=0)
        self.assertIs(model.centroids, centroids)
        self.assertIs(model.assignments, captured)
        self.assertEqual(model.recipe, recipe)
        self.assertEqual(model.assignment_recipe['representation'], 'float32')
        self.assertEqual(model.assignment_recipe['assignment_backend'], 'native')

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip
                         and torch.cuda.get_device_capability() >= (8, 0), "NVIDIA SM80 BF16 required")
    def test_bf16_default_and_native_opt_out_query_law(self):
        rows = torch.ones((17, 3), dtype=torch.bfloat16, device='cuda')
        initial = torch.tensor([[1., 1., 1.], [0., 0., 0.]], device='cuda')
        model = QuantizedEmeans(3, 2, quantizer=None, nepochs=1, batch_size=17,
                                alpha0=.5, assignment_backend='native')
        centroids, captured = model.train(rows, initial)
        train_recipe = dict(model.recipe)
        distance, labels = model.assign(rows.float())
        self.assertEqual(model.assignment_recipe['representation'], 'float32')
        self.assertEqual(model.assignment_recipe['assignment_backend'], 'native')
        self.assertEqual(model.recipe, train_recipe)
        self.assertIs(model.centroids, centroids)
        self.assertIs(model.assignments, captured)
        torch.testing.assert_close(distance, torch.zeros(17, device='cuda'), rtol=0, atol=0)
        torch.testing.assert_close(labels, torch.zeros(17, dtype=torch.int64, device='cuda'), rtol=0, atol=0)

        source = torch.tensor([[1+2**-10], [1+2**-9], [3+2**-10], [3+2**-9]], device='cuda')
        rounded = source.bfloat16().float()
        expected_sums = rounded.reshape(2, 2, 1).sum(1)
        expected_means = expected_sums / 2
        self.assertFalse(torch.equal(expected_means, source.reshape(2, 2, 1).mean(1)))
        initial = torch.tensor([[1.], [3.]], device='cuda')
        options = dict(nepochs=1, batch_size=4, alpha0=1, assignment_backend='native')
        default = Emeans(1, 2, **options)
        centroids, captured = default.train(source, initial)
        self.assertEqual(default.recipe['representation'], 'bfloat16')
        self.assertEqual(centroids.dtype, torch.float32)
        torch.testing.assert_close(centroids, expected_means, rtol=0, atol=0)
        torch.testing.assert_close(captured, torch.tensor([0, 0, 1, 1], device='cuda'), rtol=0, atol=0)
        train_recipe = dict(default.recipe)
        original_query = default.assign(source)
        self.assertEqual(default.assignment_recipe['representation'], 'bfloat16')
        code_query = default.assign(source.bfloat16())
        self.assertEqual(default.assignment_recipe['representation'], 'bfloat16')
        torch.testing.assert_close(original_query[0].view(torch.int32), code_query[0].view(torch.int32), rtol=0, atol=0)
        torch.testing.assert_close(original_query[1], code_query[1], rtol=0, atol=0)
        self.assertEqual(default.recipe, train_recipe)
        self.assertIs(default.centroids, centroids)
        self.assertIs(default.assignments, captured)

        caller = Emeans(1, 2, **options)
        caller.begin(len(source), initial)
        stats = caller.accumulate(source)
        self.assertEqual(caller.recipe['representation'], 'bfloat16')
        torch.testing.assert_close(stats['sums'], expected_sums, rtol=0, atol=0)
        torch.testing.assert_close(stats['counts'], torch.tensor([2., 2.], device='cuda'), rtol=0, atol=0)
        caller.update(stats)
        caller.end_epoch()
        torch.testing.assert_close(caller.finalize(), expected_means, rtol=0, atol=0)

    def test_optional_triton_dependency_isolation(self):
        # A fresh interpreter avoids accidentally reusing an already imported
        # optional backend. Native execution must not require Triton.
        script = '''
import importlib.abc, importlib.util, sys, pathlib, torch
import faiss.contrib
faiss.contrib.__path__.insert(0, str(pathlib.Path(sys.argv[1]).resolve().parents[1]))
from faiss.contrib.e_means import Emeans
from faiss.contrib.e_means import e_means_torch as e_means
assert pathlib.Path(e_means.__file__).resolve() == pathlib.Path(sys.argv[1]).resolve()
class NoTriton(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "triton" or fullname.startswith("triton."):
            raise ImportError("test blocks optional Triton")
available = importlib.util.find_spec("triton") is not None
cuda_supported = (torch.cuda.is_available() and not torch.version.hip
                  and torch.cuda.get_device_capability() >= (8, 0))
sys.meta_path.insert(0, NoTriton())
assert "triton" not in sys.modules
model = Emeans(1, 1, nepochs=1, batch_size=2, alpha0=0.5)
model.train(torch.zeros((2, 1)))
from faiss.contrib.e_means import EmeansBalanced, NumpyEmeansBalanced
import numpy as np
for cls, rows in ((EmeansBalanced, torch.zeros((2, 1))),
                  (NumpyEmeansBalanced, np.zeros((2, 1), dtype="float32"))):
    balanced = cls(1, 1, nepochs=1, polish_epochs=0, batch_size=2)
    balanced.train(rows)
    assert float(balanced.centroids[0, 0]) == 0
assert "triton" not in sys.modules
assert "faiss.contrib.e_means.balanced_triton" not in sys.modules
if cuda_supported:
    balanced = EmeansBalanced(1, 1, nepochs=1, polish_epochs=0, batch_size=2,
                              assignment_backend="native")
    try:
        balanced.train(torch.zeros((2, 1), dtype=torch.bfloat16, device="cuda"))
    except ImportError as error:
        assert "Balanced CUDA training requires Triton" in str(error)
        assert "test blocks optional Triton" in str(error.__cause__)
        assert balanced.recipe is None
    else:
        raise AssertionError("selected balanced helper silently fell back without Triton")
    tiled = Emeans(1, 1, assignment_backend="triton", nepochs=1, batch_size=2, alpha0=0.5)
    try:
        tiled.train(torch.zeros((2, 1), device="cuda"))
    except ImportError as error:
        assert "triton package" in str(error)
    else:
        raise AssertionError("missing Triton did not reject the requested backend")
    sys.meta_path.pop(0)
    if available:
        tiled = Emeans(1, 1, assignment_backend="triton", nepochs=1, batch_size=2, alpha0=0.5)
        tiled.train(torch.zeros((2, 1), device="cuda"))
        assert float(tiled.centroids[0, 0]) == 0
    class BrokenBalanced(importlib.abc.MetaPathFinder):
        def find_spec(self, fullname, path=None, target=None):
            if fullname == "faiss.contrib.e_means.balanced_triton":
                raise ImportError("broken selected balanced helper sentinel")
    sys.meta_path.insert(0, BrokenBalanced())
    rows = torch.zeros((2, 1), dtype=torch.bfloat16, device="cuda")
    for caller in (False, True):
        balanced = EmeansBalanced(1, 1, nepochs=1, polish_epochs=0, batch_size=2,
                                  assignment_backend="native")
        try:
            if caller:
                balanced.begin(2, rows[:1])
                balanced.step_batch(rows)
            else:
                balanced.train(rows)
        except ImportError as error:
            assert "Balanced CUDA training requires Triton" in str(error)
            assert "broken selected balanced helper sentinel" in str(error.__cause__)
        else:
            raise AssertionError("broken selected helper silently fell back")
'''
        subprocess.run([sys.executable, "-c", script, str(Path(e_means.__file__).resolve())],
                       check=True, timeout=60)


    def _floating_backends(self):
        return ("native", "triton") if TRITON_CUDA else ("native",)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_planted_ragged_and_long_assignments(self):
        # Large searches use separated planted winners, not another expanded
        # matmul as a supposedly independent ranking oracle.
        cases = ((torch.float32, 1, 1, 1), (torch.float32, 17, 19, 17),
                 (torch.float16, 17, 19, 17), (torch.bfloat16, 17, 19, 17),
                 (torch.float32, 2, 1025, 129), (torch.float32, 1, 17, 3000),
                 (torch.bfloat16, 2, 8193, 511), (torch.float16, 2, 4097, 512),
                 (torch.bfloat16, 2, 8193, 513), (torch.float16, 1025, 257, 65),
                 (torch.bfloat16, 3, 257, 128))
        cases = [case for case in cases if case[0] is not torch.bfloat16 or TRITON_BF16]
        with highest_fp32("cuda"):
            for dtype, b, k, d in cases:
                with self.subTest(dtype=dtype, shape=(b, k, d)):
                    generator = torch.Generator(device="cuda").manual_seed(1000+b+k+d)
                    centroids = torch.randn(k, d, generator=generator, device="cuda")/4
                    expected = (torch.arange(b, device="cuda")*17+3) % k
                    rows = centroids[expected].clone()
                    rows[:, 0] += 1/32
                    saved = rows.clone()
                    model = self._known_centroids(centroids, assignment_backend="triton")
                    distance, labels = model.assign(rows.to(dtype))
                    direct = (rows.to(dtype).float()-centroids[expected].to(dtype).float()).square().sum(1)
                    torch.testing.assert_close(labels, expected, rtol=0, atol=0)
                    # Retained bounded factorized fixtures' tolerance, not a
                    # dimension-wide accuracy guarantee for arbitrary inputs.
                    torch.testing.assert_close(distance, direct, atol=max(2e-4, d*1e-5), rtol=2e-5)
                    torch.testing.assert_close(rows, saved, rtol=0, atol=0)
                    self.assertEqual((distance.dtype, labels.dtype), (torch.float32, torch.int64))

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_global_ties_ieee_and_large_half_norms(self):
        cases = (
            (torch.bfloat16, 1025, 257, 65, 3, 130),
            (torch.float16, 2, 3969, 128, 255, 256),
            (torch.float32, 1, 257, 17, 124, 125),
        )
        cases = [case for case in cases if case[0] is not torch.bfloat16 or TRITON_BF16]
        for dtype, b, k, d, first, second in cases:
            with self.subTest(dtype=dtype, shape=(b, k, d)):
                rows = torch.ones((b, d), device="cuda", dtype=dtype)
                centroids = torch.full((k, d), 10., device="cuda")
                centroids[[first, second]] = 1
                distance, labels = self._known_centroids(centroids, assignment_backend="triton").assign(rows)
                torch.testing.assert_close(labels, torch.full((b,), first, device="cuda", dtype=torch.int64), rtol=0, atol=0)
                torch.testing.assert_close(distance, torch.zeros(b, device="cuda"), rtol=0, atol=0)
        for d, k, value in ((1024, 2, 10.), (512, 3969, 12.)):
            rows = torch.full((2, d), value, device="cuda", dtype=torch.float16)
            centroids = torch.full((k, d), value+1, device="cuda")
            centroids[0] = value
            self.assertGreater(float(centroids[0].square().sum()), torch.finfo(torch.float16).max)
            distance, labels = self._known_centroids(centroids, assignment_backend="triton").assign(rows)
            torch.testing.assert_close(distance, torch.zeros(2, device="cuda"), rtol=0, atol=0)
            torch.testing.assert_close(labels, torch.zeros(2, device="cuda", dtype=torch.int64), rtol=0, atol=0)
        with highest_fp32("cuda"):
            rows = torch.tensor([[473.1382141113281]], device="cuda")
            centroids = torch.tensor([[477.6440734863281], [469.184814453125]], device="cuda")
            norm = centroids.square().sum(1)
            ieee = norm-2*(rows*centroids).sum(1)
            # Deliberately truncate the low 13 mantissa bits to exhibit why
            # this named fixture needs IEEE FP32 rather than TF32 ranking.
            rounded_rows = (rows.view(torch.int32) & -8192).view(torch.float32)
            rounded_centroids = (centroids.view(torch.int32) & -8192).view(torch.float32)
            tf32 = norm-2*(rounded_rows*rounded_centroids).sum(1)
            self.assertEqual(int(ieee.argmin()), 1)
            self.assertEqual(int(tf32.argmin()), 0)
            _, labels = self._known_centroids(centroids, assignment_backend="triton").assign(rows)
            self.assertEqual(int(labels[0]), 1)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_strided_current_stream_and_tensor_device(self):
        current = torch.cuda.current_device()
        device = torch.device("cuda", (current+1) % torch.cuda.device_count())
        dtypes = (torch.float32, torch.float16) + ((torch.bfloat16,) if TRITON_BF16 else ())
        for dtype in dtypes:
            with self.subTest(dtype=dtype), highest_fp32("cuda"):
                # Pitched rows and transposed/offset centroid views exercise
                # real public layouts, not synthetic enormous address strides.
                storage = torch.zeros((7, 9), dtype=dtype, device=device)
                rows = storage[1:6, 1:7:2]
                centroids = torch.arange(15, device=device, dtype=torch.float32).reshape(3, 5).t()[1:4]
                model = self._known_centroids(centroids, assignment_backend="triton")
                warm = model.assign(rows)
                torch.cuda.synchronize(device)
                del warm
                producer = torch.cuda.Stream(device=device)
                consumer = torch.cuda.Stream(device=device)
                with torch.cuda.stream(producer):
                    # Test-only delay keeps writes pending after the already
                    # warmed assignment is queued on its consumer stream.
                    torch.cuda._sleep(50_000_000)
                    rows.copy_(centroids[[0, 1, 2, 0, 1]].to(dtype))
                consumer.wait_stream(producer)
                with torch.cuda.stream(consumer):
                    saved = rows.clone()
                    distance, labels = model.assign(rows)
                torch.cuda.current_stream(device).wait_stream(consumer)
                direct = (rows.float()[:, None]-centroids.to(dtype).float()[None]).square().sum(2)
                torch.testing.assert_close(labels, direct.argmin(1), rtol=0, atol=0)
                torch.testing.assert_close(distance, direct.min(1).values, rtol=2e-5, atol=2e-4)
                torch.testing.assert_close(rows, saved, rtol=0, atol=0)
                self.assertEqual(distance.device, device)
                self.assertEqual(labels.device, device)
                self.assertEqual(torch.cuda.current_device(), current)
                if dtype == torch.float32 and TRITON_BF16:
                    # The exported wrapper also accepts FP32 rows with reduced
                    # centroid operands; model.assign's preparation is distinct.
                    from faiss.contrib.e_means.triton_assignment import (
                        assign_rows,
                    )

                    backing = torch.zeros((5, 4), dtype=torch.bfloat16, device=device)
                    reduced = backing[1:4, :3].t()
                    reduced.copy_(centroids.bfloat16())
                    saved_centroids = reduced.clone()
                    norm = reduced.float().square().sum(1).contiguous()
                    distance, labels = assign_rows(rows, reduced, norm)
                    direct = (rows[:, None]-reduced.float()[None]).square().sum(2)
                    torch.testing.assert_close(labels, direct.argmin(1), rtol=0, atol=0)
                    torch.testing.assert_close(distance, direct.min(1).values, rtol=2e-5, atol=2e-4)
                    torch.testing.assert_close(reduced, saved_centroids, rtol=0, atol=0)
                    self.assertEqual((distance.device, labels.device), (device, device))
                    self.assertEqual(torch.cuda.current_device(), current)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_second_output_rejects_invalid_metadata(self):
        from faiss.contrib.e_means import triton_assignment as backend

        rows = torch.zeros((3, 3), dtype=torch.bfloat16, device='cuda')
        centers = torch.zeros((2, 3), dtype=torch.bfloat16, device='cuda')
        norms = torch.zeros(2, device='cuda')
        backing = torch.full((6,), -123., device='cuda')
        saved_backing = backing.clone()
        cases = [backing[::2], torch.full((2,), -123., device='cuda'),
                 torch.full((4,), -123., device='cuda'), torch.full((3, 1), -123., device='cuda'),
                 torch.full((), -123., device='cuda'), torch.full((3,), -123., dtype=torch.float16, device='cuda'),
                 torch.full((3,), -123., dtype=torch.float64, device='cuda'), torch.full((3,), -123., device='cpu'),
                 [1., 2., 3.]]
        if torch.cuda.device_count() >= 2:
            other = torch.device('cuda', (rows.device.index + 1) % torch.cuda.device_count())
            cases.append(torch.full((3,), -123., device=other))
        saved_inputs = rows.clone(), centers.clone(), norms.clone()
        for index, second in enumerate(cases):
            with self.subTest(index=index):
                saved = second.clone() if isinstance(second, torch.Tensor) else list(second)
                error = ValueError if isinstance(second, torch.Tensor) else TypeError
                with self.assertRaisesRegex(error, 'second output'):
                    backend.assign_rows(rows, centers, norms, second_out=second)
                if isinstance(second, torch.Tensor):
                    torch.testing.assert_close(second, saved, rtol=0, atol=0)
                else:
                    self.assertEqual(second, saved)
                torch.testing.assert_close(backing, saved_backing, rtol=0, atol=0)
                for actual, expected in zip((rows, centers, norms), saved_inputs):
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_second_output_owned_views_and_score_modes(self):
        from faiss.contrib.e_means.triton_assignment import assign_rows

        dtypes = (torch.float32, torch.float16) + ((torch.bfloat16,) if TRITON_BF16 else ())
        for dtype in dtypes:
            for mode in ('l2', 'score', 'spherical'):
                with self.subTest(dtype=dtype, mode=mode):
                    rows = torch.zeros((3, 3), device='cuda')
                    centers = torch.zeros((2, 3), dtype=dtype, device='cuda')
                    rows[:, 0] = torch.tensor([1., .5, -1.] if mode == 'spherical' else [0., .5, 2.], device='cuda')
                    centers[:, 0] = torch.tensor([1., -1.] if mode == 'spherical' else [0., 2.], device='cuda')
                    norms = torch.zeros(2, device='cuda') if mode == 'spherical' else centers.float().square().sum(1)
                    represented = rows.to(dtype).double()
                    scores = norms.double()[None] - 2 * (represented[:, None] * centers.double()[None]).sum(2)
                    truth = (represented[:, None] - centers.double()[None]).square().sum(2) if mode == 'l2' else scores
                    backing = torch.full((5,), -123., device='cuda')
                    second = backing[1:-1]
                    distance, labels = assign_rows(rows, centers, norms, spherical=mode == 'spherical',
                                                   return_score=mode == 'score', second_out=second)
                    torch.testing.assert_close(distance.double(), truth.min(1).values, rtol=0, atol=0)
                    torch.testing.assert_close(labels, truth.argmin(1), rtol=0, atol=0)
                    torch.testing.assert_close(second.double(), truth.max(1).values, rtol=0, atol=0)
                    self.assertEqual(backing[[0, -1]].tolist(), [-123., -123.])
        empty = torch.empty(0, device='cuda')
        distance, labels = assign_rows(rows[:0], centers, norms, second_out=empty)
        self.assertEqual((distance.shape, labels.shape, empty.shape), ((0,), (0,), (0,)))

    @unittest.skipUnless(TRITON_GPU and not torch.version.hip, "NVIDIA Triton required for removal arithmetic")
    def test_triton_exact_half_lattice_statistics(self):
        # Every partial sum is representable: per-slot absolute 2**-24
        # lattice units are 2**23 and 8, both <=2**24, in any atomic order.
        rows = torch.tensor([[1/16 if i % 2 else -1/16, 2**-24] for i in range(8)],
                            dtype=torch.float16, device="cuda")
        saved = rows.clone()
        deterministic = torch.are_deterministic_algorithms_enabled()
        warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            for mode in (False, True):
                torch.use_deterministic_algorithms(mode)
                model = Emeans(2, 1, nepochs=1, batch_size=8, alpha0=1,
                               assignment_backend="triton", capture_assignments=True)
                model.begin(8, torch.zeros((1, 2), device="cuda"))
                partial = model.accumulate(rows[:3])
                self.assertEqual(partial["n"], 3)
                self.assertIsNone(partial["sums"])
                self.assertIsNone(partial["counts"])
                stats = model.accumulate(rows[3:])
                torch.testing.assert_close(stats["labels"], torch.zeros(5, dtype=torch.int64, device="cuda"), rtol=0, atol=0)
                torch.testing.assert_close(stats["sums"], torch.tensor([[0., 2**-21]], device="cuda"), rtol=0, atol=0)
                torch.testing.assert_close(stats["counts"], torch.tensor([8.], device="cuda"), rtol=0, atol=0)
                self.assertEqual((stats["sums"].dtype, stats["counts"].dtype, stats["objective"].dtype),
                                 (torch.float32, torch.float32, torch.float64))
                model.update(stats)
                model.end_epoch()
                torch.testing.assert_close(model.finalize(), torch.tensor([[0., 2**-24]], device="cuda"), rtol=0, atol=0)
                torch.testing.assert_close(rows, saved, rtol=0, atol=0)
        finally:
            torch.use_deterministic_algorithms(deterministic, warn_only=warn_only)

    def _check_removal_update(self, k, d, tensor_scalars):
        from faiss.contrib.e_means.triton_assignment import removal_update

        g = torch.Generator(device="cuda").manual_seed(0)
        stats = torch.randn(k, d + 1, device="cuda", generator=g)
        batch = torch.randn(k, d + 1, device="cuda", generator=g)
        stats[0, :d], batch[0, :d] = 0, 0  # |U| = 0 keeps the previous axis
        axes = torch.randn(k, d, device="cuda", generator=g)
        norms = torch.empty(k, device="cuda")
        expected_stats = stats * 0.75 + 0.5 * batch
        u = expected_stats[:, :d].double()
        expected_axes = axes.clone()
        expected_axes[1:] = (u[1:] / u[1:].norm(dim=1, keepdim=True)).float()
        alpha, decay = 0.5, 0.75
        if tensor_scalars:  # SCALARS: loaded from 0-d tensors
            alpha = torch.tensor(alpha, device="cuda")
            decay = torch.tensor(decay, device="cuda")
        self.assertTrue(removal_update(stats, batch, axes, alpha, decay, norms))
        torch.testing.assert_close(stats, expected_stats, rtol=0, atol=0)
        torch.testing.assert_close(batch, torch.zeros_like(batch),
                                   rtol=0, atol=0)
        # FP64 norms summed in another order: at most one FP32 rounding apart.
        torch.testing.assert_close(axes, expected_axes, rtol=2**-23, atol=0)
        torch.testing.assert_close(norms, u.norm(dim=1).float(),
                                   rtol=2**-23, atol=0)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_removal_update_power_of_two_d(self):
        self._check_removal_update(1000, 1024, tensor_scalars=False)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_removal_update_power_of_two_d_tensor_scalars(self):
        self._check_removal_update(1000, 1024, tensor_scalars=True)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_removal_update_small_d(self):
        self._check_removal_update(33, 7, tensor_scalars=False)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_removal_update_small_d_tensor_scalars(self):
        self._check_removal_update(33, 7, tensor_scalars=True)

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_dense_ema_rounding_and_subnormals(self):
        from faiss.contrib.e_means.triton_assignment import ema_update

        backend = torch_backend.TorchBackend(4096)
        expected_c = torch.tensor([[0.], [8.25]], device="cuda")
        expected_u = torch.full((2,), 2**-16, device="cuda")
        actual_c, actual_u = expected_c.clone(), expected_u.clone()
        mass, position = 2**-16, 0.
        saw_subnormal = False
        # Identical FP32 inputs and ordered operations justify exact equality;
        # this directly exercises dense EMA without model revival/removal kernels.
        for step in range(400):
            value = (step % 7-3)/8
            alpha = e_means._scheduled_alpha(0.9, step, 400)
            mass = (1-alpha)*mass+alpha
            position += alpha/mass*(value-position)
            sums = torch.tensor([[value], [0.]], device="cuda")
            counts = torch.tensor([1., 0.], device="cuda")
            backend.update(expected_c, expected_u, None, sums, counts, alpha, 1-alpha, False)
            self.assertTrue(ema_update(sums, counts, actual_c, actual_u, alpha, 1-alpha, False))
            torch.testing.assert_close(actual_c, expected_c, rtol=0, atol=0)
            torch.testing.assert_close(actual_u, expected_u, rtol=0, atol=0)
            np.testing.assert_allclose(float(actual_c[0, 0]), position, rtol=3e-6, atol=3e-7)
            saw_subnormal |= 0 < float(actual_u[1]) < torch.finfo(torch.float32).tiny
        self.assertTrue(saw_subnormal)
        self.assertLessEqual(float(actual_u[1]), torch.finfo(torch.float32).tiny)
        n, k, d = 256, 256, 32
        row = torch.arange(n, device="cuda")
        labels = torch.cat((row[:128], 128 + row[:128] // 2))
        values = ((row[:, None] + 3 * torch.arange(d, device="cuda")) % 17 - 8) / 8
        stats = torch.zeros((k, d + 1), device="cuda")
        stats.index_add_(0, labels, torch.cat((values, torch.ones((n, 1), device="cuda")), 1))
        initial = ((torch.arange(k * d, device="cuda").reshape(k, d) % 11 - 5) / 4).float()
        usage = torch.where(stats[:, -1] > 0, stats[:, -1], 2**-16)
        usage[-1] = torch.finfo(torch.float32).tiny  # Decay must retain a subnormal.
        saved = stats.clone()
        for replace, zero_mass in ((False, False), (True, False), (False, True)):
            for device_rates in (False, True):
                with self.subTest(replace=replace, zero_mass=zero_mass, device_rates=device_rates):
                    alpha = 1. if replace else 0.5
                    decay = 1-alpha
                    if device_rates:
                        alpha, decay = initial.new_tensor(alpha), initial.new_tensor(decay)
                    case_c, case_u = initial.clone(), usage.clone()
                    if zero_mass:
                        case_c[0], case_u[0] = 1e8, 0  # Exact weight-one reentry.
                    expected_c, expected_u = case_c.clone(), case_u.clone()
                    backend.update(expected_c, expected_u, None, stats[:, :-1], stats[:, -1],
                                   alpha, decay, replace)
                    actual_c, actual_u = case_c.clone(), case_u.clone()
                    self.assertTrue(ema_update(stats[:, :-1], stats[:, -1], actual_c, actual_u,
                                               alpha, decay, replace))
                    torch.testing.assert_close(actual_c, expected_c, rtol=0, atol=0)
                    torch.testing.assert_close(actual_u, expected_u, rtol=0, atol=0)
                    torch.testing.assert_close(stats, saved, rtol=0, atol=0)
                    if replace or zero_mass:
                        torch.testing.assert_close(actual_c[0], stats[0, :-1] / stats[0, -1], rtol=0, atol=0)
                    self.assertEqual(int((actual_u < actual_u.mean() * 0.1).sum()), 64)
                    self.assertEqual(float(actual_u[-1]), torch.finfo(torch.float32).tiny / (1 if replace else 2))


    @unittest.skipUnless(TRITON_GPU and not torch.version.hip, "NVIDIA Triton required for removal arithmetic")
    def test_triton_matches_represented_training(self):
        initial = torch.tensor([[0.], [3.]], device="cuda")
        dtypes = (torch.float32, torch.float16) + ((torch.bfloat16,) if TRITON_BF16 else ())
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                x = torch.tensor([[0.125], [0.25], [3.125], [3.25], [3.5]],
                                 dtype=dtype, device="cuda")
                args = dict(nepochs=2, batch_size=2, alpha0=0.5, seed=7)
                native = QuantizedEmeans(1, 2, quantizer=None, assignment_backend="native", **args)
                tiled = QuantizedEmeans(1, 2, quantizer=None, assignment_backend="triton", **args)
                native.train(x, initial)
                tiled.train(x, initial)
                torch.testing.assert_close(tiled.centroids, native.centroids, atol=2e-6, rtol=2e-6)
                torch.testing.assert_close(tiled.obj, native.obj, atol=1e-5, rtol=2e-6)
                torch.testing.assert_close(tiled.assign(x)[1], native.assign(x)[1])
                self.assertEqual(tiled.recipe["assignment_backend"], "triton")

    def test_stateless_cast_and_cpu_scope(self):
        for bad_dimension, bad_dtype in ((0, torch.float16), (1, torch.float32)):
            with self.assertRaises(ValueError):
                CastQuantizer(bad_dimension, bad_dtype)
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                q = CastQuantizer(2, dtype)
                q.train()
                self.assertTrue(q.is_trained)
                self.assertEqual(q.code_size, 4)
                self.assertIs(q.to("cpu"), q)
                x = torch.tensor([[1.001, 9., 3.001, 9.],
                                  [2.001, 9., 4.001, 9.]], requires_grad=True)[:, ::2]
                saved = x.detach().clone()
                codes = q.compute_codes(x)
                self.assertTrue(codes.is_contiguous())
                self.assertFalse(codes.requires_grad)
                torch.testing.assert_close(q.decode(codes), x.to(dtype).float(), rtol=0, atol=0)
                torch.testing.assert_close(x, saved, rtol=0, atol=0)
                q.validate(x)
                for bad in (x[0], x[:, :1], x.detach().to_sparse()):
                    with self.assertRaises(ValueError):
                        q.compute_codes(bad)
                with self.assertRaises(TypeError):
                    q.compute_codes(x.to(torch.int32))
                with self.assertRaises(TypeError):
                    q.decode(x)
                with self.assertRaises(ValueError):
                    q.to("meta")
                for value in (float("nan"), float("inf")):
                    with self.assertRaises(ValueError):
                        q.validate(torch.full((1, 2), value))
                model = Emeans(2, 1, nepochs=1, batch_size=2, alpha0=0.5)
                model.train(codes)
                torch.testing.assert_close(model.centroids, codes.float().mean(0, keepdim=True))
                self.assertEqual(model.centroids.dtype, torch.float32)
                model = Emeans(2, 1, nepochs=1, batch_size=2, alpha0=0.5)
                model.begin(2, codes[:1].float())
                partial = model.accumulate(codes[:1])
                self.assertIsNone(partial["sums"])
                self.assertIsNone(partial["counts"])
                stats = model.accumulate(codes[1:])
                model.update(stats)
                model.end_epoch()
                torch.testing.assert_close(model.finalize(), codes.float().mean(0, keepdim=True))
        half = CastQuantizer(1, torch.float16)
        half.validate(torch.tensor([[65504.]]))
        with self.assertRaises(ValueError):
            half.validate(torch.tensor([[65505.]]))
        # Unchecked conversion follows Torch; it is not a validating API.
        torch.testing.assert_close(half.compute_codes(torch.tensor([[65520.]])),
                                   torch.tensor([[65520.]]).half(), rtol=0, atol=0)

    def _known_centroids(self, centroids, **kwargs):
        return known_torch_centroids(centroids, **kwargs)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() >= (8, 0),
        "NVIDIA SM80 required",
    )
    def test_represented_assignment_norms_ties_and_high_finite(self):
        for backend in self._floating_backends():
            for dtype in (torch.float16, torch.bfloat16):
                for n, k, d in ((17, 7, 3), (31, 13, 65)):
                    with self.subTest(backend=backend, dtype=dtype, shape=(n, k, d)):
                        rng = torch.Generator(device="cuda").manual_seed(123+d)
                        rows = torch.randn(n, d, generator=rng, device="cuda")/4
                        centroids = torch.randn(k, d, generator=rng, device="cuda")/4
                        reference = (rows.to(dtype).float()[:, None] -
                                     centroids.to(dtype).float()[None]).square().sum(2)
                        expected_distance, expected_labels = reference.min(1)
                        for quantizer in (None, CastQuantizer(d, dtype)):
                            model = self._known_centroids(
                                centroids,
                                model_class=QuantizedEmeans,
                                assignment_backend=backend,
                                quantizer=quantizer,
                                assignment_chunk_size=5,
                                centroid_chunk_size=2,
                            )
                            distance, labels = model.assign(
                                rows.to(dtype) if quantizer is None else rows
                            )
                            torch.testing.assert_close(labels, expected_labels, rtol=0, atol=0)
                            torch.testing.assert_close(distance, expected_distance, atol=2e-4, rtol=2e-5)
                            self.assertEqual((distance.dtype, labels.dtype), (torch.float32, torch.int64))
                small = (1.0001, 1.0004) if dtype == torch.float16 else (1.001, 1.002)
                centroids = torch.tensor([[small[0], 0.], [small[1], 0.], [3., 0.]], device="cuda")
                rows = centroids[1:2].clone()
                self.assertEqual(int(torch.cdist(rows, centroids).argmin(1)), 1)
                torch.testing.assert_close(centroids[0].to(dtype), centroids[1].to(dtype), rtol=0, atol=0)
                model = self._known_centroids(centroids, assignment_backend=backend, centroid_chunk_size=1)
                distance, labels = model.assign(rows.to(dtype))
                self.assertEqual(int(labels[0]), 0)
                self.assertEqual(float(distance[0]), 0)
            rows = torch.tensor([[-0.4678138, 0.03789843, -0.6960376]], device="cuda")
            centroids = torch.tensor([[-0.8843690, 1.0697185, -0.7981653],
                                      [0.4984003, 0.5734861, -0.5365824]], device="cuda")
            represented = (rows.bfloat16().float()[:, None] -
                           centroids.bfloat16().float()[None]).square().sum(2)
            wrong_norm = centroids.square().sum(1) - 2*(rows.bfloat16().float()[:, None]*
                                                        centroids.bfloat16().float()[None]).sum(2)
            self.assertEqual(int(represented.argmin(1)), 0)
            self.assertEqual(int(wrong_norm.argmin(1)), 1)
            model = self._known_centroids(centroids, assignment_backend=backend, centroid_chunk_size=1)
            distance, labels = model.assign(rows.bfloat16())
            self.assertEqual(int(labels[0]), 0)
            torch.testing.assert_close(distance, represented[:, 0], atol=1e-6, rtol=0)
            centroids = torch.tensor([[300.], [302.]], device="cuda")
            rows = torch.tensor([[300.], [301.]], device="cuda", dtype=torch.float16)
            self.assertGreater(float(centroids[0].square().sum()), torch.finfo(torch.float16).max)
            distance, labels = self._known_centroids(centroids, assignment_backend=backend, centroid_chunk_size=1).assign(rows)
            torch.testing.assert_close(labels, torch.zeros(2, dtype=torch.int64, device="cuda"), rtol=0, atol=0)
            torch.testing.assert_close(distance, torch.tensor([0., 1.], device="cuda"), rtol=0, atol=0)

    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() >= (8, 0),
        "NVIDIA SM80 required",
    )
    def test_represented_empty_metadata_split_and_range(self):
        for backend in self._floating_backends():
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(backend=backend, dtype=dtype):
                    model = Emeans(
                        1,
                        2,
                        assignment_backend=backend,
                        nepochs=1,
                        batch_size=2,
                        alpha0=0.5,
                        capture_assignments=True,
                        unused_threshold=0.1,
                    )
                    model.begin(4, torch.tensor([[0.0], [10.0]], device="cuda"))
                    empty = model.accumulate(torch.empty((0, 1), dtype=dtype, device="cuda"))
                    self.assertEqual(empty["n"], 0)
                    model.update(dict(sums=torch.tensor([[2.], [0.]], device="cuda"),
                                      counts=torch.tensor([2., 0.], device="cuda"),
                                      objective=torch.zeros((), dtype=torch.float64, device="cuda"), n=2))
                    rows = torch.ones((2, 1), dtype=dtype, device="cuda")
                    before = model.current_centroids().clone()
                    partial = model.accumulate(rows[:1])
                    self.assertEqual(partial["n"], 1)
                    self.assertIsNone(partial["sums"])
                    self.assertIsNone(partial["counts"])
                    torch.testing.assert_close(model.current_centroids(), before, rtol=0, atol=0)
                    stats = model.accumulate(rows[1:])
                    torch.testing.assert_close(stats["labels"], torch.zeros(1, dtype=torch.int64, device="cuda"), rtol=0, atol=0)
                    self.assertEqual(stats["sums"].dtype, torch.float32)
                    self.assertEqual(stats["counts"].dtype, torch.float32)
                    model.update(stats)
                    model.end_epoch()
                    torch.testing.assert_close(model.finalize(), torch.tensor([[1.], [10.]], device="cuda"), rtol=0, atol=0)
            for dtype, value in ((torch.float16, 65504.), (torch.bfloat16, 70000.)):
                rows = torch.full((2, 1), value, device="cuda", dtype=dtype)
                model = Emeans(
                    1,
                    1,
                    assignment_backend=backend,
                    nepochs=1,
                    batch_size=2,
                    alpha0=0.5,
                )
                model.train(rows, rows[:1].float())
                torch.testing.assert_close(model.centroids, rows[:1].float(), rtol=0, atol=0)
                torch.testing.assert_close(model.assign(rows)[0], torch.zeros(2, device="cuda"), rtol=0, atol=0)
            model = Emeans(
                1,
                2,
                assignment_backend=backend,
                nepochs=1,
                batch_size=2,
                alpha0=0.5,
                unused_threshold=0.1,
            )
            model.begin(10, torch.full((2, 1), 65504., device="cuda"))
            model.accumulate(torch.empty((0, 1), dtype=torch.float16, device="cuda"))
            # A long axis on a light donor puts one copy beyond FP16; nothing is written.
    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() >= (8, 0),
        "NVIDIA SM80 required",
    )
    def test_native_and_cast_represented_means(self):
        x = torch.tensor([[1.001], [1.002], [3.001], [3.002]], device="cuda")
        mean_initial = torch.tensor([[1.0], [3.0]], device="cuda")
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                q = CastQuantizer(1, dtype)
                codes = q.compute_codes(x)
                # Compare represented arithmetic with the same no-revival mode.
                native = Emeans(1, 2, nepochs=1, batch_size=4, alpha0=0.5,
                                unused_threshold=0)
                cast = QuantizedEmeans(
                    1, 2, nepochs=1, batch_size=4, alpha0=0.5, quantizer=q,
                    unused_threshold=0,
                )
                native.train(codes, mean_initial)
                cast.train(x, mean_initial)
                expected = codes.float().reshape(2, 2, 1).mean(dim=1)
                torch.testing.assert_close(native.centroids, expected, atol=0, rtol=0)
                torch.testing.assert_close(cast.centroids, expected, atol=0, rtol=0)
                torch.testing.assert_close(native.obj, cast.obj, atol=0, rtol=0)
                dn, ln = native.assign(codes)
                dc, lc = cast.assign(x)
                torch.testing.assert_close(dn, dc, atol=0, rtol=0)
                torch.testing.assert_close(ln, lc)
                self.assertEqual((native.centroids.dtype, dn.dtype),
                                 (torch.float32, torch.float32))
                # Retained decimal T2/N17/B4 fixture includes the final row.
                rows = torch.arange(34, device="cuda", dtype=torch.float32).reshape(17, 2)/10
                represented = CastQuantizer(2, dtype).compute_codes(rows)
                initial = represented[[0, 5, 10, 16]].float()
                saved_rows, saved_initial = rows.clone(), initial.clone()
                args = dict(nepochs=2, batch_size=4, alpha0=0.5, seed=7,
                            unused_threshold=0)
                reference = Emeans(
                    2,
                    4,
                    assignment_chunk_size=2,
                    centroid_chunk_size=2,
                    **args,
                )
                reference.train(represented, initial)
                q = CastQuantizer(2, dtype)
                cast = QuantizedEmeans(
                    2,
                    4,
                    quantizer=q,
                    assignment_chunk_size=2,
                    centroid_chunk_size=2,
                    **args,
                )
                cast.train(rows, initial)
                unblocked = Emeans(
                    2,
                    4,
                    assignment_chunk_size=64,
                    centroid_chunk_size=16,
                    **args,
                )
                unblocked.train(represented, initial)
                caller = QuantizedEmeans(
                    2,
                    4,
                    quantizer=q,
                    assignment_chunk_size=2,
                    centroid_chunk_size=2,
                    **args,
                )
                caller_initial = initial.clone()
                caller.begin(len(rows), caller_initial)
                caller_initial.fill_(-7)
                current = caller.current_centroids()
                self.assertEqual((current.dtype, current.device), (torch.float32, initial.device))
                torch.testing.assert_close(current, initial, rtol=0, atol=0)
                for epoch in range(2):
                    generator = torch.Generator(device="cuda").manual_seed(_epoch_seed(7, epoch))
                    order = torch.randperm(len(rows), generator=generator, device="cuda")
                    for begin in range(0, len(rows), 4):
                        batch = rows[order[begin:begin+4]]
                        before = caller.current_centroids().clone()
                        for start in range(0, len(batch), 2):
                            stats = caller.accumulate(batch[start:start+2])
                            if start + 2 < len(batch):
                                self.assertIsNone(stats["sums"])
                                self.assertIsNone(stats["counts"])
                                torch.testing.assert_close(caller.current_centroids(), before, rtol=0, atol=0)
                        self.assertEqual(stats["sums"].dtype, torch.float32)
                        self.assertEqual(stats["counts"].dtype, torch.float32)
                        self.assertEqual(stats["objective"].dtype, torch.float64)
                        caller.update(stats)
                    caller.end_epoch()
                result = caller.finalize()
                for other in (cast, unblocked, caller):
                    torch.testing.assert_close(other.centroids, reference.centroids, atol=1e-6, rtol=1e-6)
                    torch.testing.assert_close(other.obj, reference.obj, atol=3e-5, rtol=1e-6)
                    for field in ("nsplit", "imbalance_factor"):
                        self.assertEqual([s[field] for s in other.iteration_stats],
                                         [s[field] for s in reference.iteration_stats])
                torch.testing.assert_close(cast.assign(rows)[0], reference.assign(represented)[0], atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(rows, saved_rows, rtol=0, atol=0)
                torch.testing.assert_close(initial, saved_initial, rtol=0, atol=0)
                saved_result = result.clone()
                caller = QuantizedEmeans(
                    2,
                    4,
                    quantizer=q,
                    assignment_chunk_size=2,
                    centroid_chunk_size=2,
                    **args,
                )
                caller.train(rows, initial)
                torch.testing.assert_close(caller.centroids, saved_result, atol=1e-6, rtol=1e-6)
                torch.testing.assert_close(result, saved_result, rtol=0, atol=0)

    def test_local_update_has_no_group_argument(self):
        model = Emeans(1, 1, nepochs=1, batch_size=2, alpha0=0.5)
        model.begin(4, torch.zeros((1, 1)))
        stats = model.accumulate(torch.zeros((2, 1)))
        with self.assertRaises(TypeError):
            model.update(stats, group=object())
        model.update(stats)
        stats = model.accumulate(torch.ones((2, 1)))
        with self.assertRaises(TypeError):
            model.update(stats, group=object())
        model.update(stats)
        model.end_epoch()
        torch.testing.assert_close(model.finalize(), torch.tensor([[0.5]]))

    def reference_arrays(self):
        devices = ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        return [(device, lambda values, dtype="float32", device=device:
                 torch.tensor(values, dtype=getattr(torch, dtype), device=device))
                for device in devices]

    def test_fractional_native_and_numpy_training(self):
        rng = np.random.RandomState(123)
        centers = (10*rng.randn(4, 6)).astype("float32")
        rows = centers[np.arange(80) % 4] + (0.1*rng.randn(80, 6)).astype("float32")
        args = dict(nepochs=3, batch_size=len(rows), alpha0=0.2, seed=7)
        reference = NumpyEmeans(6, 4, **args)
        reference.train(rows, centers)
        for backend, array in self.reference_arrays():
            with self.subTest(backend=backend):
                model = QuantizedEmeans(6, 4, quantizer=None, assignment_backend="native", **args)
                model.train(array(rows), array(centers))
                np.testing.assert_allclose(model.centroids.cpu().numpy(), reference.centroids,
                                           atol=2e-5, rtol=1e-6)
                np.testing.assert_allclose(model.obj.cpu().numpy(), reference.obj,
                                           atol=3e-3, rtol=1e-3)
                self.assertEqual(model.n_splits, reference.n_splits)

    @unittest.skipUnless(
        torch.cuda.device_count() >= 2, "two CUDA devices required"
    )
    def test_noncurrent_device_and_mismatch_recovery(self):
        current = torch.cuda.current_device()
        device = torch.device("cuda", (current+1) % torch.cuda.device_count())
        rows = torch.tensor([[0.0], [2.0], [10.0], [12.0]], device=device)
        initial = rows[[0, 2]].clone()
        model = backend_class('cuda')(1, 2, nepochs=1, batch_size=4, alpha0=0.5, **native_options('cuda'))
        model.begin(4, initial)
        self.assertEqual(model.current_centroids().device, device)
        self.assertFalse(model.current_centroids().requires_grad)
        model.update(model.accumulate(rows))
        model.end_epoch()
        result = model.finalize()
        self.assertEqual(result.device, device)
        self.assertEqual(torch.cuda.current_device(), current)
        torch.testing.assert_close(result, torch.tensor([[1.0], [11.0]], device=device), rtol=0, atol=0)

    def test_large_cpu_batch_preserves_sum_and_count(self):
        n = 2**24 + 2
        x = torch.full((n, 1), 0.25)
        km = Emeans(1, 1, nepochs=1, batch_size=n, alpha0=1.0)
        km.begin(n, torch.zeros((1, 1)))
        partial = km.accumulate(x[:2**24])
        self.assertEqual(partial["n"], 2**24)
        self.assertIsNone(partial["sums"])
        self.assertIsNone(partial["counts"])
        stats = km.accumulate(x[2**24:])
        self.assertEqual(stats["sums"].dtype, torch.float32)
        self.assertEqual(stats["counts"].dtype, torch.float32)
        self.assertEqual(stats["sums"][0, 0].item(), n * 0.25)
        self.assertEqual(stats["counts"][0].item(), n)
        km.update(stats)
        km.end_epoch()
        self.assertEqual(km.finalize()[0, 0].item(), 0.25)


    def test_closing_mean_and_assign(self):
        x = torch.tensor(
            [[0.0], [2.0], [10.0], [12.0]], requires_grad=True
        )
        init = torch.tensor([[0.0], [10.0]], requires_grad=True)
        km = Emeans(1, 2, nepochs=1, batch_size=4, alpha0=0.5)

        centroids, captured_labels = km.train(x, init_centroids=init)

        torch.testing.assert_close(km.centroids, torch.tensor([[1.0], [11.0]]))
        self.assertEqual(km.obj[-1], 8.0)
        self.assertIs(centroids, km.centroids)
        self.assertIs(captured_labels, km.assignments)
        self.assertFalse(km.centroids.requires_grad)
        km.centroids.requires_grad_()
        distance, labels = km.assign(x)
        torch.testing.assert_close(distance, torch.ones(4))
        torch.testing.assert_close(labels, torch.tensor([0, 0, 1, 1]))
        self.assertFalse(distance.requires_grad)

    def test_alpha_one_preserves_an_empty_cluster(self):
        x = torch.tensor([[99.0], [0.0], [1.0], [100.0]])
        init = torch.tensor([[0.0], [100.0]])
        km = Emeans(1, 2, nepochs=1, batch_size=2, alpha0=1.0)

        km.train(x, init_centroids=init)

        torch.testing.assert_close(
            km.centroids, torch.tensor([[0.5], [99.5]])
        )


    def test_blocked_assignment_matches_cdist(self):
        generator = torch.Generator().manual_seed(123)
        x = torch.randn(23, 7, generator=generator)
        centroids = torch.randn(11, 7, generator=generator)
        km = Emeans(7, 11, nepochs=1, batch_size=11, alpha0=0.5,
                    centroid_chunk_size=3)
        km.train(centroids, init_centroids=centroids)
        self.assertEqual(km.recipe["centroid_chunk_size"], 3)

        distance, labels = km.assign(x)
        reference = torch.cdist(x, centroids).square()
        expected_distance, expected_labels = reference.min(dim=1)

        torch.testing.assert_close(
            distance, expected_distance, atol=2e-5, rtol=1e-5
        )
        torch.testing.assert_close(labels, expected_labels)

    def test_blocked_assignment_breaks_ties_by_index(self):
        x = torch.zeros((1, 2))
        centroids = torch.ones((5, 2))
        km = Emeans(2, 5, nepochs=1, batch_size=5, alpha0=0.5,
                    centroid_chunk_size=2)
        km.train(centroids, init_centroids=centroids)

        _, labels = km.assign(x)

        self.assertEqual(labels.item(), 0)

    def test_revival_occurs_during_training(self):
        x = torch.zeros((10, 1))
        init = torch.tensor([[0.0], [10.0]])
        km = Emeans(1, 2, nepochs=5, batch_size=10, alpha0=0.5,
                    unused_threshold=0.1)

        km.train(x, init_centroids=init)

        self.assertEqual(km.n_splits, 1)


    def test_training_does_not_advance_global_rng(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            with self.subTest(device=device):
                x = torch.arange(80, dtype=torch.float32, device=device).reshape(20, 4)
                cpu_state = torch.random.get_rng_state()
                state = torch.cuda.get_rng_state() if device == "cuda" else cpu_state
                km = backend_class(device)(4, 3, nepochs=1, batch_size=7,
                                           alpha0=0.2, **native_options(device))
                km.train(x)
                after = torch.cuda.get_rng_state() if device == "cuda" else torch.random.get_rng_state()
                self.assertTrue(torch.equal(state, after))
                self.assertTrue(torch.equal(cpu_state, torch.random.get_rng_state()))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_replay_failure_drains_and_fresh_model_recovers(self):
        # A real device failure is unsafe to induce: inject only after real work queues.
        x = (torch.arange(93, device="cuda", dtype=torch.float32) / 8).reshape(31, 3)
        initial = x[[0, 5, 10, 16]].clone()
        options = dict(nepochs=3, seed=7, quantizer=None,
                       assignment_backend="native", capture_assignments=True)
        model = QuantizedEmeans(3, 4, **options)
        events, retired = [], []
        replay, reset = torch.cuda.CUDAGraph.replay, torch.cuda.CUDAGraph.reset
        failure = RuntimeError("injected replay failure")

        def fail_after_replay(graph):
            torch.cuda._sleep(50_000_000)
            replay(graph)
            done = torch.cuda.Event()
            done.record()
            events.append(done)
            self.assertFalse(done.query())
            raise failure

        def checked_reset(graph):
            if events:
                retired.append(events[-1].query())
            reset(graph)

        with mock.patch.object(torch.cuda.CUDAGraph, "replay", fail_after_replay), \
             mock.patch.object(torch.cuda.CUDAGraph, "reset", checked_reset):
            with self.assertRaisesRegex(RuntimeError, "injected replay failure") as caught:
                model.train(x, initial)
        self.assertIs(caught.exception, failure)
        self.assertEqual(len(events), 1)  # No eager continuation/retry after failure.
        self.assertTrue(retired and all(retired))
        self.assertIsNone(model.assignments)
        with self.assertRaisesRegex(RuntimeError, "new object"):
            model.finalize()
        with self.assertRaisesRegex(RuntimeError, "new object"):
            model.begin(len(x), initial)
        recovered = QuantizedEmeans(3, 4, **options)
        reference = QuantizedEmeans(3, 4, assignment_chunk_size=2, **options)
        recovered.train(x, initial)
        reference.train(x, initial)
        for name in ("centroids", "obj", "assignments"):
            torch.testing.assert_close(getattr(recovered, name), getattr(reference, name), rtol=0, atol=0)


class EmeansBackendContractsTest(unittest.TestCase):


    def test_floating_class_keeps_fp32_state_on_cpu(self):
        from faiss.contrib.e_means import Emeans

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                model = Emeans(1, 2, nepochs=1, batch_size=4, alpha0=0.5)
                rows = torch.tensor([[0], [2], [10], [12]], dtype=dtype)
                initial = torch.tensor([[0], [10]], dtype=torch.float32)
                centroids, assignments = model.train(rows, initial)
                self.assertIs(centroids, model.centroids)
                torch.testing.assert_close(assignments, torch.tensor([0, 0, 1, 1]))
                self.assertEqual(model.obj.item(), 8)
                self.assertEqual(model.centroids.dtype, torch.float32)
                torch.testing.assert_close(
                    model.centroids, initial + 1, rtol=0, atol=0
                )

    def test_floating_execution_does_not_load_encoded_modules(self):
        import faiss.contrib

        code = """
import builtins
import sys
import torch
import faiss.contrib
faiss.contrib.__path__.insert(0, sys.argv[1])
original_import = builtins.__import__
def floating_only(name, *args, **kwargs):
    if name.endswith((
        'quantizer_fp8', 'quantizer_int8', 'triton_assignment', 'cute'
    )):
        raise AssertionError('native execution loaded an optional module')
    return original_import(name, *args, **kwargs)
builtins.__import__ = floating_only
from faiss.contrib.e_means import Emeans
model = Emeans(1, 1, nepochs=1, batch_size=2, alpha0=.5)
model.train(torch.tensor([[0.], [2.]]))
assert model.centroids.item() == 1
"""
        child = subprocess.run(
            [sys.executable, "-c", code, str(Path(faiss.contrib.__file__).resolve().parent)],
            text=True,
            capture_output=True,
            timeout=60,
        )
        self.assertEqual(child.returncode, 0, child.stderr)


def _handover_alpha0(n, k, nepochs, batch_size=500):
    # The mixture below was drawn to revive centroids during the closing pass at
    # this step; pinning it keeps the test independent of the default step law.
    alpha0 = 0.8244 * k**-0.4617 * batch_size**0.9003 * n**-0.4498 * nepochs**-0.1057
    return min(max(alpha0, 1e-4), 1.0)


def _check_closing_handover(case, x, init, backends, spherical=False, nepochs=1):
    x = x.T.contiguous().T  # Same represented values, non-unit inner stride.
    for backend in backends:
        model = Emeans(x.shape[1], len(init), nepochs=nepochs, batch_size=500,
                       alpha0=_handover_alpha0(len(x), len(init), nepochs),
                       assignment_backend=backend, spherical=spherical)
        centroids, labels = model.train(x, init)
        case.assertGreater(model.n_splits, 0)
        activity = model.closing_handover_stats
        case.assertGreater(activity.get("second", 0) + activity.get("searched", 0), 0)
        visited = labels >= 0
        case.assertEqual(int(visited.sum()), model.recipe["epoch_rows"][-1])
        rows = x[visited].double()
        counts = torch.bincount(labels[visited], minlength=len(centroids))
        sums = torch.zeros_like(centroids, dtype=torch.float64)
        sums.index_add_(0, labels[visited], rows)
        populated = counts > 0
        means = sums[populated] / counts[populated, None]
        if spherical:
            means = torch.nn.functional.normalize(means, dim=1)
        torch.testing.assert_close(centroids[populated], means.float(), rtol=1e-5, atol=1e-5)


def _handover_mixture():
    # Draw 12: a pair moves only if its split pays (the profit check), so draws 1-11 leave at most one
    # closing-pass revival at nepochs=1.6; draw 12 leaves at least 10 in every configuration tested here.
    rs = np.random.RandomState(12)
    x = ((rs.randn(64, 8) * 4)[rs.randint(0, 64, 20000)] + rs.randn(20000, 8)).astype("float32")
    return torch.from_numpy(x), torch.from_numpy(x[rs.choice(len(x), 64, replace=False)])


@unittest.skipUnless(TRITON_GPU, "Triton GPU required")
class TestClosingSums(unittest.TestCase):
    def test_sums_of_grouped_rows_including_one_large_group(self):
        from faiss.contrib.e_means.triton_assignment import closing_sums

        torch.manual_seed(0)
        n, k, d, step = 20000, 7, 33, 3000
        x = torch.randn(n, d, device="cuda").bfloat16()
        labels = torch.cat((torch.zeros(12000, dtype=torch.int64), torch.randint(1, k, (n - 12000,)))).cuda()
        labels[torch.randperm(n, device="cuda")[:50]] = 3
        index = torch.argsort(labels, stable=True)
        starts = torch.searchsorted(labels[index], torch.arange(k + 1, device="cuda"))
        sums = torch.ones(k, d, device="cuda")
        counts = torch.ones(k, dtype=torch.float64, device="cuda")
        closing_sums(x, index, starts, sums, counts, step)
        want = torch.ones(k, d, dtype=torch.float64, device="cuda").index_add_(0, labels, x.double())
        torch.testing.assert_close(sums.double(), want, rtol=1e-6, atol=1e-4)
        torch.testing.assert_close(counts, 1 + torch.bincount(labels, minlength=k).double())

    def test_encoded_closing_sums_keep_numeric_units(self):
        from faiss.contrib.e_means.triton_assignment import closing_sums

        cases = [(torch.int8, 127, 2**18 + 13), (torch.uint8, 255, 2**18 + 13)]
        if FP8_CUDA:
            cases.append((torch.float8_e4m3fn, None, 13))
        for dtype, value, n in cases:
            with self.subTest(dtype=dtype):
                rows = (torch.full((n, 1), value, device="cuda").to(dtype) if value is not None else
                        torch.tensor([0., -0., 448., -448., 2**-9, -2**-9, 1.125,
                                      -3.5, 2., 16., -16., .5, .25], device="cuda").to(dtype)[:, None])
                index = torch.arange(n - 1, -1, -1, device="cuda")
                sums = torch.zeros(1, 1, device="cuda", dtype=torch.int64 if value else torch.float64)
                counts = torch.zeros(1, dtype=torch.float64, device="cuda")
                closing_sums(rows, index, torch.tensor([0, n], device="cuda"), sums, counts, 65536)
                expected = rows.long().sum(0) if value else rows.float().double().sum(0)
                torch.testing.assert_close(sums[0], expected, rtol=0, atol=0)
                self.assertEqual(counts.item(), n)

    def test_cast_rounding_matches_precast_rows(self):
        from faiss.contrib.e_means.triton_assignment import closing_sums

        # Half-ulp ties of both parities in BF16 and FP16; signs and row order vary.
        for dtype, bits in ((torch.bfloat16, 7), (torch.float16, 10)):
            x = torch.tensor([1 + i * 2.**(-bits-1) for i in (1, 3, 5, 7)],
                             device="cuda")[:, None]
            x = torch.cat((x, -x))
            index = torch.tensor([6, 1, 4, 3, 0, 7, 2, 5], device="cuda")
            starts = torch.tensor([0, 3, 8], device="cuda")
            sources = (x, x.half()) if dtype == torch.bfloat16 else (x, (x * 2.**-25).bfloat16())
            for source in sources:
                actual = torch.zeros(2, 1, device="cuda")
                expected = torch.zeros_like(actual)
                ac = torch.zeros(2, dtype=torch.float64, device="cuda")
                ec = torch.zeros_like(ac)
                closing_sums(source, index, starts, actual, ac, 2, cast=dtype)
                closing_sums(source.to(dtype), index, starts, expected, ec, 2)
                torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                torch.testing.assert_close(ac, ec, rtol=0, atol=0)


@unittest.skipUnless(importlib.util.find_spec("triton"), "Triton required")
class TestClosingSumsOffsets(unittest.TestCase):
    # Each program addresses rows of left/right or sums; scaling an int32
    # program id overflows once bound * d or k * stride_s reaches 2**31
    # (#6213). Needs tens of GB to trigger, so check the compiled TTIR.
    def _assert_program_id_scaled_in_int64(self, kernel, signature, constants):
        from triton.backends.compiler import GPUTarget
        from triton.compiler import ASTSource, compile

        signature = {**signature, **dict.fromkeys(constants, "constexpr")}
        ir = compile(ASTSource(kernel, signature, constants),
                     target=GPUTarget("cuda", 80, 32)).asm["ttir"]
        pid = re.search(r"(%\w+) = tt.get_program_id x", ir).group(1)
        for line in ir.splitlines():
            self.assertIsNone(
                re.search(rf"arith.muli .*{pid}\b.* : i32", line), line)

    def test_partials_kernel(self):
        from faiss.contrib.e_means import triton_assignment as ta

        self._assert_program_id_scaled_in_int64(
            ta._closing_partials_kernel,
            dict(x="*fp16", stride_x="i32", stride_inner="i32",
                 index="*i64", starts="*i64", offsets="*i64", owner="*i64",
                 left="*fp64", right="*fp64", k="i32", step="i32", d="i32"),
            dict(PIECE=2048, BLOCK_D=128, UNROLL=8, CAST=0, UNIT_INNER=True))

    def test_flush_kernel(self):
        from faiss.contrib.e_means import triton_assignment as ta

        self._assert_program_id_scaled_in_int64(
            ta._closing_flush_kernel,
            dict(starts="*i64", offsets="*i64", left="*fp64", right="*fp64",
                 sums="*fp16", stride_s="i32", counts="*fp64", step="i32",
                 d="i32"),
            dict(PIECE=2048, BLOCK_D=128))


class TestClosingHandoverCpu(unittest.TestCase):
    def test_rows_of_centroid_revived_while_closing_are_assigned_again(self):
        x, init = _handover_mixture()
        _check_closing_handover(self, x, init, ("auto",))


@unittest.skipUnless(TRITON_CUDA, "CUDA with Triton required")
class TestClosingHandover(unittest.TestCase):
    def test_triton_second_labels_match_reference(self):
        from faiss.contrib.e_means.triton_assignment import assign_rows
        torch.manual_seed(0)
        # Represented second choices and their distances, including ragged widths.
        # The numerical result matters; the dispatch selector is not pinned here.
        for b, k, d in ((32768, 4096, 96), (32768, 4096, 256),
                        (4096, 2048, 96), (128, 8192, 256),
                        (300, 5000, 100), (2048, 8192, 1024)):
            x = torch.randn(b, d, device="cuda").bfloat16()
            c = torch.randn(k, d, device="cuda").bfloat16()
            norm = c.float().square().sum(1)
            second = torch.empty(b, device="cuda")
            second_labels = torch.empty(b, dtype=torch.int32, device="cuda")
            _, labels = assign_rows(x, c, norm, second_out=second, second_labels_out=second_labels)
            score = norm.double()[None] - 2 * x.double() @ c.double().t()
            want = score.topk(2, dim=1, largest=False).values[:, 1]
            got = score.gather(1, second_labels.long()[:, None])[:, 0]
            scale = want.abs() + x.double().square().sum(1)
            self.assertTrue(bool(((got - want).abs() <= 2e-3 * scale).all()), (b, k, d))
            self.assertTrue(bool((second_labels.long() != labels).all()), (b, k, d))
            # The label's distance is the reported second distance.
            torch.testing.assert_close(
                (score.gather(1, second_labels.long()[:, None])[:, 0] + x.double().square().sum(1)).float(),
                second, rtol=2e-3, atol=2e-3)

    def test_rows_of_centroid_revived_while_closing_are_assigned_again(self):
        x, init = _handover_mixture()
        for nepochs in (1, 1.2, 1.6):
            _check_closing_handover(self, x.cuda().bfloat16(), init.cuda(), ("triton", "native"),
                                    nepochs=nepochs)

    def test_spherical(self):
        x, init = _handover_mixture()
        x, init = (torch.nn.functional.normalize(t, dim=1) for t in (x, init))
        _check_closing_handover(self, x.cuda().bfloat16(), init.cuda(), ("triton", "native"), spherical=True)


if __name__ == "__main__":
    unittest.main()
