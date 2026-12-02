# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib.metadata
import unittest
import subprocess
import sys
import time

import torch

from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
from faiss.contrib.e_means.e_means_torch import Emeans
from faiss.contrib.e_means import torch_backend
from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.quantizer_fp8 import Fp8Quantizer
from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer
from faiss.contrib.e_means import e_means_torch as e_means
from e_means_test_utils import known_torch_centroids


def _ready():
    if not torch.cuda.is_available() or getattr(torch.version, 'hip', None) is not None:
        return False
    if torch.cuda.get_device_capability() != (9, 0):
        return False
    try:
        return (importlib.metadata.version('quack-kernels') == '0.6.5'
                and importlib.metadata.version('nvidia-cutlass-dsl') == '4.7.1'
                and importlib.metadata.version('cuda-python').startswith('13.'))
    except importlib.metadata.PackageNotFoundError:
        return False


class TestEmeansCute(unittest.TestCase):


    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_second_distance_is_exact(self):
        # Centroid j holds the bits of j, so its nearest others differ by one
        # bit, often in its own tile; in the last two cases only the winner's
        # tile holds the second. Rows sit 0.5 off their centroid; the tolerance
        # is the kernel's norm-plus-dot rounding. As in training, the
        # label-sorted accumulate completes the tiled kernel's seconds below
        # 13 k-tiles.
        backend = torch_backend.CuteBackend(4096)
        cases = []
        for k, d in ((2, 96), (130, 96), (192 * 86, 96), (16384, 768), (16384, 1024)):
            c = torch.zeros(k, d, device='cuda')
            c[:, :15] = (torch.arange(k, device='cuda')[:, None] >> torch.arange(15, device='cuda')) & 1
            labels = torch.arange(65536, device='cuda') % k
            x = c[labels]
            x[:, -1] = 0.5
            cases.append((c, x, labels, 0.25, 1.25))
        for d in (96, 768):
            c = torch.zeros(2048, d, device='cuda')
            c[1, 0] = 1
            c[2:, 0] = 100
            cases.append((c, torch.zeros(1024, d, device='cuda'), torch.zeros(1024, dtype=torch.long, device='cuda'), 0.0, 1.0))
        for c, x, labels, d1, d2 in cases:
            k, d = c.shape
            second = torch.empty(len(x), device='cuda')
            distance, assigned = backend.assign(
                x.bfloat16(), backend.prepare_centroids(c, torch.bfloat16)[0], second_out=second)
            backend.accumulate_removal(x.bfloat16(), assigned, torch.zeros(k, d + 1, device='cuda'), distance, second,
                                       torch.zeros(k, d, device='cuda'), c, torch.zeros(k, d + 1, device='cuda'))
            self.assertTrue(torch.equal(assigned.long(), labels))
            torch.testing.assert_close(distance, torch.full_like(distance, d1), rtol=0, atol=1e-5)
            torch.testing.assert_close(second, torch.full_like(second, d2), rtol=0, atol=1e-5)

        # Same bounded row/tile fixture: a NaN candidate must not discard finite ones;
        # equal finite candidates must still be distinct, stable IDs.
        for tied, spherical in ((False, False), (True, False), (False, True)):
            c = torch.full((385, 96), torch.nan, device="cuda")
            c[0].zero_()
            c[192].zero_()
            c[192, 0] = 0 if tied else 1
            x = torch.zeros(17, 96, dtype=torch.bfloat16, device="cuda")
            x[:, 0] = .25
            p = backend.prepare_centroids(c, torch.bfloat16, spherical=spherical)[0]
            second = torch.empty(len(x), device="cuda")
            distance, labels = backend.assign(x, p, spherical=spherical, second_out=second)
            represented = c.bfloat16().double()
            if spherical:
                represented = torch.nn.functional.normalize(represented, dim=1)
                truth = -2 * x.double() @ represented.T
            else:
                truth = (x.double()[:, None] - represented[None]).square().sum(2)
            truth = torch.where(torch.isnan(truth), torch.inf, truth)
            order = torch.argsort(truth, dim=1, stable=True)
            torch.testing.assert_close(labels, order[:, 0], rtol=0, atol=0)
            torch.testing.assert_close(distance, truth.gather(1, order[:, :1]).flatten().float(), rtol=0, atol=1e-5)
            torch.testing.assert_close(second, truth.gather(1, order[:, 1:2]).flatten().float(), rtol=0, atol=1e-5)

    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_second_output_rejects_invalid_metadata(self):
        from faiss.contrib.e_means import cute as backend

        rows = torch.zeros((3, 16), dtype=torch.bfloat16, device='cuda')
        centers = torch.zeros((2, 16), device='cuda')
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
        for spherical in (False, True):
            prepared = backend._prepare_centroids(centers, spherical=spherical)
            distance = torch.full((3,), -456., device='cuda')
            labels = torch.full((3,), -789, dtype=torch.int64, device='cuda')
            for index, second in enumerate(cases):
                with self.subTest(spherical=spherical, index=index):
                    saved = second.clone() if isinstance(second, torch.Tensor) else list(second)
                    error = ValueError if isinstance(second, torch.Tensor) else TypeError
                    with self.assertRaisesRegex(error, 'second distances'):
                        backend._assign_rows(rows, prepared, distance, labels, second)
                    if isinstance(second, torch.Tensor):
                        torch.testing.assert_close(second, saved, rtol=0, atol=0)
                    else:
                        self.assertEqual(second, saved)
                    torch.testing.assert_close(backing, saved_backing, rtol=0, atol=0)
                    torch.testing.assert_close(distance, torch.full_like(distance, -456.), rtol=0, atol=0)
                    torch.testing.assert_close(labels, torch.full_like(labels, -789), rtol=0, atol=0)
            # Stock primary-output guards remain ahead of binding and output writes.
            for bad_distance, bad_labels in ((distance[:2], labels), (distance, labels[:, None])):
                with self.assertRaises(ValueError):
                    backend._assign_rows(rows, prepared, bad_distance, bad_labels, torch.zeros(3, device='cuda'))
                torch.testing.assert_close(distance, torch.full_like(distance, -456.), rtol=0, atol=0)
                torch.testing.assert_close(labels, torch.full_like(labels, -789), rtol=0, atol=0)
    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_second_output_owned_views_euclidean_and_spherical(self):
        from faiss.contrib.e_means.cute import _prepare_centroids, _assign_rows

        for spherical in (False, True):
            with self.subTest(spherical=spherical):
                # D1024 uses exact tiled seconds, without low-D refinement.
                rows = torch.zeros((3, 1024), dtype=torch.bfloat16, device='cuda')
                centers = torch.zeros((2, 1024), device='cuda')
                rows[:, 0] = torch.tensor([1., .5, -1.] if spherical else [0., .5, 2.], device='cuda')
                centers[:, 0] = torch.tensor([1., -1.] if spherical else [0., 2.], device='cuda')
                truth = -2 * (rows.double()[:, None] * centers.double()[None]).sum(2) if spherical else (
                    rows.double()[:, None] - centers.double()[None]).square().sum(2)
                prepared = _prepare_centroids(centers, spherical=spherical)
                # Disjoint contiguous views may share an allocation, with offset pointers.
                backing = torch.full((9,), -123., device='cuda')
                distance, second = backing[1:4], backing[5:8]
                label_backing = torch.full((5,), -789, dtype=torch.int64, device='cuda')
                labels = label_backing[1:-1]
                actual = _assign_rows(rows, prepared, distance, labels, second)
                self.assertIs(actual[0], distance)
                self.assertIs(actual[1], labels)
                torch.testing.assert_close(distance.double(), truth.min(1).values, rtol=0, atol=0)
                torch.testing.assert_close(labels, truth.argmin(1), rtol=0, atol=0)
                torch.testing.assert_close(second.double(), truth.max(1).values, rtol=0, atol=0)
                self.assertEqual(backing[[0, 4, 8]].tolist(), [-123., -123., -123.])
                self.assertEqual(label_backing[[0, -1]].tolist(), [-789, -789])


    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_precast_and_jit_training(self):
        x = torch.tensor([[0.], [2.], [10.], [12.]], device='cuda')
        initial = x[[0, 2]]
        native = Emeans(
            1,
            2,
            nepochs=1,
            batch_size=4,
            alpha0=0.5,
            assignment_backend='cute',
            capture_assignments=True,
        )
        jit = QuantizedEmeans(
            1,
            2,
            nepochs=1,
            batch_size=4,
            alpha0=0.5,
            assignment_backend='cute',
            quantizer=CastQuantizer(1, torch.bfloat16),
            capture_assignments=True,
        )
        native.train(x.bfloat16(), initial)
        jit.train(x, initial)
        for model in (native, jit):
            torch.testing.assert_close(model.centroids, torch.tensor([[1.], [11.]], device='cuda'))
            self.assertEqual(model.obj.item(), 8.)
            torch.testing.assert_close(model.assignments, torch.tensor([0, 0, 1, 1], device='cuda'), rtol=0, atol=0)
        distance, labels = native.assign(x.bfloat16())
        torch.testing.assert_close(distance, torch.ones(4, device='cuda'))
        torch.testing.assert_close(labels, torch.tensor([0, 0, 1, 1], device='cuda'))
        for query in (x, x.bfloat16()):
            cast_distance, cast_labels = jit.assign(query)
            self.assertEqual(jit.assignment_recipe['representation'], 'bfloat16')
            torch.testing.assert_close(cast_distance, distance, rtol=0, atol=0)
            torch.testing.assert_close(cast_labels, labels, rtol=0, atol=0)
        with self.assertRaises(ValueError):
            QuantizedEmeans(1, 2, quantizer=None, assignment_backend='cute').train(x, initial)

    def test_optional_stack_and_device_scope(self):
        # CUDA initialization may probe optional packages: do it before the
        # missing-package blocker. Native use must still avoid CuTe imports.
        code = """
import importlib.abc, pathlib, sys, torch
import faiss.contrib
faiss.contrib.__path__.insert(0, str(pathlib.Path(sys.argv[1]).resolve().parents[1]))
from faiss.contrib.e_means.e_means_torch import Emeans
assert pathlib.Path(sys.modules[Emeans.__module__].__file__).resolve() == pathlib.Path(sys.argv[1]).resolve()
cuda = torch.cuda.is_available() and not torch.version.hip
if cuda: torch.cuda.get_device_capability()
class NoCute(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path=None, target=None):
        if name.split('.')[0] in ('quack', 'cutlass'): raise ImportError('blocked optional CuTe')
sys.meta_path.insert(0, NoCute())
Emeans(1, 1, nepochs=1, batch_size=2, alpha0=.5).train(torch.zeros(2, 1))
assert not any(n.split('.')[0] in ('quack', 'cutlass') for n in sys.modules)
if cuda:
    try:
        Emeans(1, 1, assignment_backend='cute').train(
            torch.zeros(2, 1, dtype=torch.bfloat16, device='cuda'))
    except RuntimeError as error: assert 'CuTe assignment requires' in str(error)
    else: raise AssertionError('missing optional stack silently accepted')
"""
        child = subprocess.run([sys.executable, '-c', code, str(e_means.__file__)],
                               text=True, capture_output=True, timeout=60)
        self.assertEqual(child.returncode, 0, child.stderr)
        if (torch.cuda.is_available() and not torch.version.hip
                and torch.cuda.get_device_capability() != (9, 0)):
            # Real non-SM90 device, unblocked stack: do not emulate its capability.
            with self.subTest("real non-SM90 refusal"):
                if (importlib.util.find_spec("cutlass") is None
                        or importlib.util.find_spec("quack") is None):
                    self.skipTest("CuTe stack not installed")
                importlib.import_module("cutlass")
                importlib.import_module("quack")
                with self.assertRaisesRegex(RuntimeError, "exactly SM90"):
                    Emeans(1, 1, assignment_backend="cute").train(
                        torch.zeros(2, 1, dtype=torch.bfloat16, device="cuda"))


    @unittest.skipUnless(_ready(), 'pinned CuTe stack on SM90 required')
    def test_bf16_destinations_ragged_ties_and_owned_outputs(self):
        from faiss.contrib.e_means.cute import _prepare_centroids, _assign_rows

        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            for n, k, d in ((1, 128, 1), (3, 256, 17), (33, 512, 96), (129, 384, 65), (7, 193, 257)) + (((17, 384, 385), (3, 384, 513)) if dtype is torch.float8_e4m3fn else ()):
                with self.subTest(dtype=dtype, n=n, k=k, d=d):
                    g = torch.Generator(device='cuda').manual_seed(n+k+d)
                    rows = torch.randint(-2, 3, (n, d), generator=g, device='cuda').to(dtype)
                    c = torch.randint(-2, 3, (k, d), generator=g, device='cuda').float()
                    c[1].copy_(c[0])
                    if (k, d) == (384, 65):
                        c[-1].fill_(3)
                        rows[-1].fill_(3)
                    before_rows, before_centroids = rows.clone(), c.clone()
                    prepared = _prepare_centroids(c, dtype=dtype)
                    distances = torch.full((n+2,), -123., device='cuda')
                    labels = torch.full((n+2,), -123, dtype=torch.int64, device='cuda')
                    result = _assign_rows(rows, prepared, distances[1:-1], labels[1:-1])
                    truth = (rows.double()[:, None]-c.to(dtype).double()[None]).square().sum(2)
                    torch.testing.assert_close(distances[1:-1].double(), truth.min(1).values, rtol=0, atol=2e-4 if dtype is torch.bfloat16 else 0)
                    torch.testing.assert_close(labels[1:-1], truth.argmin(1), rtol=0, atol=0)
                    if (k, d) == (384, 65):
                        self.assertEqual(labels[-2].item(), k-1)
                    self.assertEqual((distances[[0, -1]].tolist(), labels[[0, -1]].tolist()), ([-123., -123.], [-123, -123]))
                    caller_saved = distances.clone(), labels.clone()
                    owned = _assign_rows(rows, prepared)
                    saved = tuple(t.clone() for t in owned)
                    _assign_rows((-rows.float()).to(dtype), prepared)
                    _assign_rows(rows[:1], prepared)
                    for actual, expected in zip(owned, saved):
                        torch.testing.assert_close(
                            actual, expected, rtol=0, atol=0
                        )
                    model = known_torch_centroids(
                        c,
                        model_class=(
                            Emeans
                            if dtype == torch.bfloat16
                            else QuantizedEmeans
                        ),
                        assignment_backend='cute',
                        assignment_chunk_size=max(1, n - 1),
                    )
                    public = model.assign(rows)
                    torch.testing.assert_close(public[0].double(), truth.min(1).values, rtol=0, atol=2e-4 if dtype is torch.bfloat16 else 0)
                    torch.testing.assert_close(public[1], truth.argmin(1), rtol=0, atol=0)
                    for actual, expected in zip((distances, labels), caller_saved):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    torch.testing.assert_close(rows.view(torch.uint8), before_rows.view(torch.uint8), rtol=0, atol=0)
                    torch.testing.assert_close(c, before_centroids, rtol=0, atol=0)
        c = torch.full((193, 17), 10., device='cuda')
        c[0].zero_()
        c[127].zero_()
        c[5].fill_(3)
        c[192].fill_(-3)
        c[10].zero_()
        c[11].zero_()
        c[10, 0] = .99609375
        c[11, 0] = 1.00390625
        rows = torch.stack((c[5], c[192], torch.nn.functional.pad(torch.ones(1, device='cuda'), (0, 16)), torch.zeros(17, device='cuda')))
        before_rows, before_centroids = rows.clone(), c.clone()
        model = known_torch_centroids(
            c,
            model_class=QuantizedEmeans,
            assignment_backend='cute',
            quantizer=CastQuantizer(17, torch.bfloat16),
        )
        distance, labels = model.assign(rows)
        self.assertEqual(labels[:2].tolist(), [5, 192])
        self.assertIn(labels[2].item(), (10, 11))
        self.assertEqual(labels[3].item(), 0)
        truth = (rows.bfloat16().double()[:, None]-c.bfloat16().double()[None]).square().sum(2)
        torch.testing.assert_close(distance.double(), truth.gather(1, labels[:, None]).flatten(), rtol=0, atol=1e-5)
        torch.testing.assert_close(rows, before_rows, rtol=0, atol=0)
        torch.testing.assert_close(c, before_centroids, rtol=0, atol=0)

    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_bf16_norm_refresh_and_subnormal_square(self):
        c = torch.tensor([[0.], [2.]], device="cuda")
        rows = torch.tensor([[.25], [1.75]], device="cuda", dtype=torch.bfloat16)
        model = known_torch_centroids(c, assignment_backend="cute")
        for shift in (0., .5, 0.):
            model.centroids.copy_(c + shift)
            distance, labels = model.assign(rows)
            truth = (rows.double()[:, None] - model.centroids.bfloat16().double()[None]).square().sum(2)
            torch.testing.assert_close(labels, truth.argmin(1), rtol=0, atol=0)
            torch.testing.assert_close(distance, truth.min(1).values.float(), rtol=0, atol=0)
        tiny = torch.tensor([[2.**-68]], device="cuda")
        model = known_torch_centroids(tiny, assignment_backend="cute")
        distance, labels = model.assign(torch.zeros(1, 1, dtype=torch.bfloat16, device="cuda"))
        torch.testing.assert_close(distance, tiny.double().square().sum(1).float(), rtol=0, atol=0)
        torch.testing.assert_close(labels, torch.zeros_like(labels), rtol=0, atol=0)


    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_bf16_high_ids_and_planted_large_batch(self):
        for dtype in (torch.bfloat16, torch.float8_e4m3fn):
            with self.subTest(dtype=dtype):
                from faiss.contrib.e_means.cute import (
                    _prepare_centroids,
                    _assign_rows,
                )

                start = time.monotonic()
                torch.cuda.reset_peak_memory_stats()
                c = torch.full((16384, 96), 4., device='cuda')
                c[0].zero_()
                c[128].zero_()
                c[777].fill_(1)
                c[1024].fill_(1)
                c[-1].fill_(-1)
                rows = torch.zeros(8192, 96, dtype=dtype, device='cuda')
                rows[1].fill_(1)
                rows[2].fill_(-1)
                rows[3].fill_(0.25)
                distance, labels = known_torch_centroids(
                    c,
                    model_class=(
                        Emeans
                        if dtype == torch.bfloat16
                        else QuantizedEmeans
                    ),
                    assignment_backend='cute',
                    assignment_chunk_size=8192,
                ).assign(rows)
                self.assertEqual(labels[:4].tolist(), [0, 777, 16383, 0])
                torch.testing.assert_close(distance[:4], torch.tensor([0., 0., 0., 6.], device='cuda'), rtol=0, atol=1e-5)
                self.assertTrue(bool((labels[4:] == 0).all()))
                torch.testing.assert_close(distance[4:], torch.zeros_like(distance[4:]), rtol=0, atol=1e-5)
                c = torch.zeros(65537, 1, device='cuda')
                c[-1].fill_(2)
                labels = torch.full((4,), -123, dtype=torch.int64, device='cuda')
                distance, _ = _assign_rows(torch.full((2, 1), 2., dtype=dtype, device='cuda'),
                                           _prepare_centroids(c, dtype=dtype), labels_out=labels[1:-1])
                self.assertEqual(labels.tolist(), [-123, 65536, 65536, -123])
                torch.testing.assert_close(distance, torch.zeros_like(distance), rtol=0, atol=0)
                print('CuTe correctness stress cost', dtype, time.monotonic()-start,
                      'seconds, peak', torch.cuda.max_memory_allocated(), 'bytes')

    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_bf16_decoded_tail_statistics_closing_and_sync(self):
        x = torch.tensor([[0., 0.], [.25, .5], [2., 2.], [2.25, 2.5], [4., 4.], [4.25, 4.5], [4.5, 4.75]], device='cuda')
        initial = x[[0, 2, 4]].clone()
        for q in (None, CastQuantizer(2, torch.bfloat16)):
            rows = x if q else x.bfloat16()
            before = rows.clone()
            args = dict(nepochs=2, batch_size=3, alpha0=.5, seed=7,
                        assignment_backend='cute', assignment_chunk_size=1, capture_assignments=True)
            model_class = Emeans if q is None else QuantizedEmeans
            if q is not None:
                args['quantizer'] = q
            matrix, caller = model_class(2, 3, **args), model_class(2, 3, **args)
            matrix.train(rows, initial)
            caller.begin(len(rows), initial)
            for epoch in range(2):
                order = torch.randperm(
                    len(rows),
                    generator=e_means._torch_generator(
                        rows.device, e_means._epoch_seed(7, epoch)
                    ),
                    device=rows.device,
                )
                for begin in range(0, len(rows), 3):
                    batch = rows[order[begin:begin+3]]
                    represented = batch.bfloat16().float()
                    snapshot = caller.current_centroids().clone()
                    operands = snapshot.bfloat16().float()
                    truth = (represented[:, None]-operands[None]).square().sum(2)
                    labels = truth.argmin(1)
                    partial = caller.accumulate(batch[:1])
                    if len(batch) > 1:
                        self.assertIsNone(partial['sums'])
                        self.assertIsNone(partial['counts'])
                        torch.testing.assert_close(caller.current_centroids(), snapshot, rtol=0, atol=0)
                        stats = caller.accumulate(batch[1:])
                    else:
                        stats = partial
                    if epoch == caller.nepochs - 1:
                        torch.testing.assert_close(stats['labels'], labels[-len(stats['labels']):], rtol=0, atol=0)
                    else:
                        self.assertNotIn('labels', stats)
                    empty = caller.accumulate(batch[:0])
                    torch.testing.assert_close(empty['sums'], stats['sums'], rtol=0, atol=0)
                    torch.testing.assert_close(empty['counts'], stats['counts'], rtol=0, atol=0)
                    sums = torch.zeros_like(stats['sums'])
                    sums.index_add_(0, labels, represented)
                    # At most three small quarter-valued addends: bounded exact
                    # FP32 sums are independent of the atomic addition order.
                    torch.testing.assert_close(stats['sums'], sums, rtol=0, atol=0)
                    torch.testing.assert_close(stats['counts'], torch.bincount(labels, minlength=3).float(), rtol=0, atol=0)
                    torch.testing.assert_close(stats['objective'], truth.min(1).values.double().sum(), rtol=1e-6, atol=3e-5)
                    caller.update(stats)
                caller.end_epoch()
            caller.finalize()
            torch.testing.assert_close(caller.centroids, matrix.centroids, rtol=1e-6, atol=1e-6)
            torch.testing.assert_close(caller.obj, matrix.obj, rtol=1e-6, atol=3e-5)
            torch.testing.assert_close(rows, before, rtol=0, atol=0)
            saved = caller.centroids.clone()
            output = caller.centroids
            del caller
            torch.testing.assert_close(output, saved, rtol=0, atol=0)
            warm = QuantizedEmeans(
                2,
                3,
                nepochs=1,
                batch_size=3,
                alpha0=0.5,
                quantizer=q,
                assignment_backend='cute',
                assignment_chunk_size=1,
            )
            warm.begin(3, initial)
            warm.update(warm.accumulate(rows[:3]))
            warm = QuantizedEmeans(
                2,
                3,
                nepochs=1,
                batch_size=3,
                alpha0=0.5,
                quantizer=q,
                assignment_backend='cute',
                assignment_chunk_size=1,
            )
            warm.begin(3, initial)
            torch.cuda.synchronize()
            previous = torch.cuda.get_sync_debug_mode()
            try:
                torch.cuda.set_sync_debug_mode('error')
                warm.update(warm.accumulate(rows[:3]))
            finally:
                torch.cuda.set_sync_debug_mode(previous)
            warm.end_epoch()
            warm.finalize()
        x = torch.zeros(10, 17, device='cuda')
        x[:, 0] = torch.tensor(
            [0.0, 1.0, 2.0, 3.0, 4.0, 10.0, 11.0, 12.0, 13.0, 14.0],
            device="cuda",
        )
        c = torch.zeros(3, 17, device='cuda')
        c[:, 0] = torch.tensor([0.0, 10.0, 100.0], device="cuda")
        model = QuantizedEmeans(
            17,
            3,
            nepochs=2,
            batch_size=2,
            alpha0=0.5,
            quantizer=CastQuantizer(17, torch.bfloat16),
            assignment_backend='cute',
        )
        model.train(x, c)
        self.assertGreater(model.n_splits, 0)
        labels = model.assignments
        sums = torch.zeros_like(model.centroids, dtype=torch.float64).index_add_(0, labels, x.double())
        counts = torch.bincount(labels, minlength=len(model.centroids))
        populated = counts > 0
        torch.testing.assert_close(model.centroids[populated],
                                   (sums[populated] / counts[populated, None]).float(), rtol=0, atol=0)
        self.assertGreater(abs(model.obj[-1].item()-model.assign(x)[0].double().sum().item()), .001)
        model.centroids[0].fill_(100)
        model.centroids[1].zero_()
        self.assertEqual(model.assign(x[:1])[1].item(), 1)

    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_bf16_ordered_refresh_and_noncurrent_device(self):
        for dtype, offset in ((torch.bfloat16, 0), (torch.float8_e4m3fn, 0),
                              (torch.int8, 0), (torch.uint8, 128)):
            for k in ((2, 128) if dtype in (torch.int8, torch.uint8) else (2,)):
                with self.subTest(dtype=dtype, k=k):
                    from faiss.contrib.e_means.cute import (
                        _prepare_centroids,
                        _assign_rows,
                    )

                    current = torch.cuda.current_device()
                    device = torch.device('cuda', (current+1) % torch.cuda.device_count())
                    c = torch.full((k, 17), 100.+offset, device=device)
                    c[0].fill_(offset)
                    c[1].fill_(1+offset)
                    rows = torch.full((257, 17), offset, dtype=dtype, device=device)
                    model_class = (
                        Emeans
                        if dtype == torch.bfloat16
                        else QuantizedEmeans
                    )
                    model = known_torch_centroids(
                        c, model_class=model_class, assignment_backend='cute'
                    )
                    first = model.assign(rows)
                    saved = tuple(t.clone() for t in first)
                    torch.cuda.synchronize(device)
                    producer, side = torch.cuda.Stream(device=device), torch.cuda.Stream(device=device)
                    with torch.cuda.stream(producer):
                        torch.cuda._sleep(50_000_000)
                        rows.fill_(1+offset)
                    side.wait_stream(producer)
                    with torch.cuda.stream(side):
                        one = model.assign(rows)
                        model.centroids[0].fill_(1+offset)
                        model.centroids[1].fill_(offset)
                        changed = model.assign(rows)
                        model.assign(rows[:3])
                        model.assign(rows[:2])
                    torch.cuda.current_stream(device).wait_stream(side)
                    for actual, expected in zip(first, saved):
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                    for pair, label in ((one, 1), (changed, 0)):
                        self.assertEqual((pair[0].device, pair[1].device), (device, device))
                        torch.testing.assert_close(pair[0], torch.zeros_like(pair[0]), rtol=0, atol=0)
                        self.assertTrue(bool((pair[1] == label).all()))
                    self.assertEqual(torch.cuda.current_device(), current)
                    if torch.cuda.device_count() >= 2:
                        with self.assertRaisesRegex(ValueError, 'same device'):
                            model.assign(rows.to(torch.device('cuda', current)))
                    prepared = _prepare_centroids(model.centroids, dtype=dtype)
                    with self.assertRaisesRegex(ValueError, 'contiguous CUDA BF16'):
                        _assign_rows(rows.float(), prepared)

    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_fp8_recalibration_after_training_matches_fresh_assignment(self):
        x = torch.linspace(-1, 1, 32, device='cuda')[:, None].expand(32, 128).contiguous()
        initial = x[[4, 12, 20, 28]].clone()
        q = Fp8Quantizer(128)
        q.train(x)
        model = QuantizedEmeans(
            128, 4, nepochs=2, quantizer=q, assignment_backend='cute'
        )
        model.train(q.compute_codes(x), initial)
        retained = model.assign(q.compute_codes(x[:9]))
        saved = tuple(value.clone() for value in retained)
        for offset in (0.0625, 0.125, 0.25):
            q.train(x + offset)
            rows = q.compute_codes(x[:9])
            actual = model.assign(rows)
            fresh = known_torch_centroids(
                model.centroids.clone(),
                model_class=QuantizedEmeans,
                quantizer=q,
                assignment_backend='cute',
            )
            expected = fresh.assign(rows)
            for observed, reference in zip(actual, expected):
                torch.testing.assert_close(observed, reference, rtol=0, atol=0)
            for observed, reference in zip(retained, saved):
                torch.testing.assert_close(observed, reference, rtol=0, atol=0)


    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_fp8_decoded_caller_tail_revival_and_closing(self):
        x = torch.tensor(
            [
                [0.0, 0.0],
                [0.25, 0.5],
                [2.0, 2.0],
                [2.25, 2.5],
                [4.0, 4.0],
                [4.25, 4.5],
                [4.5, 4.75],
            ],
            device="cuda",
        )
        initial = torch.tensor([[0., 0.], [2., 2.], [100., 100.]], device='cuda')
        q = Fp8Quantizer(2)
        q.train(
            torch.tensor(
                [[-128.0, -128.0], [128.0, 128.0]], device="cuda"
            ).repeat(1024, 1)
        )
        self.assertFalse(q.centered)
        codes = q.compute_codes(x)
        before = codes.view(torch.uint8).clone()
        self.assertTrue(bool((codes.float().abs().sum(0)*512 < 2**24).all()))
        for incoming in (codes, x):
            with self.subTest(native=incoming is codes):
                args = dict(nepochs=2, batch_size=3, alpha0=.5, seed=7, quantizer=q,
                            assignment_backend='cute', assignment_chunk_size=2, capture_assignments=True,
                            unused_threshold=0.1)
                matrix, caller = QuantizedEmeans(
                    2, 3, **args
                ), QuantizedEmeans(2, 3, **args)
                matrix.train(incoming, initial)
                caller.begin(len(x), initial)
                for epoch in range(2):
                    order = torch.randperm(
                        len(x),
                        generator=e_means._torch_generator(
                            x.device, e_means._epoch_seed(7, epoch)
                        ),
                        device=x.device,
                    )
                    for start in range(0, len(x), 3):
                        ids = order[start:start+3]
                        represented = q.decode(codes.float()[ids])
                        snapshot = caller.current_centroids().clone()
                        operands = q.decode(q.compute_codes(snapshot))
                        truth = (represented[:, None]-operands[None]).square().sum(2)
                        labels = truth.argmin(1)
                        partial = caller.accumulate(incoming[ids[:1]])
                        if len(ids) > 1:
                            self.assertIsNone(partial['sums'])
                            self.assertIsNone(partial['counts'])
                            torch.testing.assert_close(caller.current_centroids(), snapshot, rtol=0, atol=0)
                            stats = caller.accumulate(incoming[ids[1:]])
                        else:
                            stats = partial
                        if epoch == caller.nepochs - 1:
                            torch.testing.assert_close(stats['labels'], labels[-len(stats['labels']):], rtol=0, atol=0)
                        else:
                            self.assertNotIn('labels', stats)
                        empty = caller.accumulate(incoming[ids[:0]])
                        torch.testing.assert_close(empty['sums'], stats['sums'], rtol=0, atol=0)
                        torch.testing.assert_close(empty['counts'], stats['counts'], rtol=0, atol=0)
                        sums = torch.zeros_like(stats['sums'])
                        sums.index_add_(0, labels, represented)
                        # At most three bounded dyadic addends, uncentered
                        # normal decode: exact totals do not depend on order.
                        torch.testing.assert_close(stats['sums'], sums, rtol=0, atol=0)
                        torch.testing.assert_close(stats['counts'], torch.bincount(labels, minlength=3).float(), rtol=0, atol=0)
                        torch.testing.assert_close(stats['objective'], truth.min(1).values.double().sum(), rtol=1e-6, atol=3e-5)
                        caller.update(stats)
                    caller.end_epoch()
                caller.finalize()
                torch.testing.assert_close(
                    caller.centroids, matrix.centroids, rtol=1e-6, atol=1e-6
                )
                torch.testing.assert_close(
                    caller.obj, matrix.obj, rtol=1e-6, atol=3e-5
                )
                self.assertGreater(caller.n_splits, 0)
        torch.testing.assert_close(codes.view(torch.uint8), before, rtol=0, atol=0)


    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_native_bytes_integer_oracles_destinations_and_refresh(self):
        from faiss.contrib.e_means.cute import _prepare_centroids, _assign_rows

        for dtype, offset in ((torch.int8, 0), (torch.uint8, 128)):
            for n, k, d in ((2, 3, 1), (5, 385, 79), (3, 257, 257),
                            (2, 384, 343), (2, 384, 344), (1, 2, 43919)):
                with self.subTest(dtype=dtype, n=n, k=k, d=d):
                    g = torch.Generator(device='cuda').manual_seed(n+k+d)
                    signed = torch.randint(-128, 128, (n, d), generator=g, device='cuda')
                    c = torch.randint(-128, 128, (k, d), generator=g, device='cuda').float()
                    if d == 79:
                        signed[0].zero_()
                        signed[1].fill_(127)
                        c[0].zero_()
                        c[192].zero_()
                        c[-1].fill_(127)
                    elif d in (343, 344):
                        signed.fill_(127)
                        c.zero_()
                        c[0].fill_(-128)
                        c[1].fill_(127)
                    elif d == 43919:
                        signed.fill_(127)
                        c.fill_(-128)
                    rows = (signed+offset).to(dtype)
                    c.add_(offset)
                    before_rows, before_c = rows.clone(), c.clone()
                    model = known_torch_centroids(
                        c,
                        model_class=QuantizedEmeans,
                        assignment_backend='cute',
                    )
                    owned = model.assign(rows)
                    saved = tuple(t.clone() for t in owned)
                    truth = (rows.cpu().long()[:, None]-c.cpu().long()[None]).square().sum(2)
                    expected = (truth.min(1).values.float(), truth.argmin(1))
                    for actual, wanted in zip(owned, expected):
                        torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0)
                    if d == 79:
                        self.assertEqual(owned[1][:2].tolist(), [0, k-1])
                    elif d in (343, 344):
                        self.assertEqual(owned[1].tolist(), [1, 1])
                    elif d == 43919:
                        self.assertEqual((truth[0, 0].item(), owned[1].item()), (2855832975, 0))
                    distance = torch.full((n+2,), -123., device='cuda')
                    labels = torch.full((n+2,), -123, dtype=torch.int64, device='cuda')
                    prepared = _prepare_centroids(model.centroids, dtype=dtype)
                    out = _assign_rows(rows, prepared,
                                       distance_out=distance[1:-1], labels_out=labels[1:-1])
                    for actual, wanted in zip(out, expected):
                        torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0)
                    self.assertEqual((distance[[0, -1]].tolist(), labels[[0, -1]].tolist()),
                                     ([-123., -123.], [-123, -123]))
                    caller_before = (distance.clone(), labels.clone())
                    changed_rows = rows.clone()
                    changed_rows[0].fill_(offset+1)
                    changed_truth = (changed_rows.cpu().long()[:, None]-c.cpu().long()[None]).square().sum(2)
                    for actual, wanted in zip(
                        _assign_rows(changed_rows, prepared),
                        (
                            changed_truth.min(1).values.float(),
                            changed_truth.argmin(1),
                        ),
                    ):
                        torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0)
                    for actual, wanted in zip(
                        _assign_rows(rows[:1], prepared),
                        (expected[0][:1], expected[1][:1]),
                    ):
                        torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0)
                    backing = torch.empty(n, d*2, dtype=dtype, device='cuda')
                    backing[:, ::2].copy_(rows)
                    for actual, wanted in zip(model.assign(backing[:, ::2]), expected):
                        torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0)
                    for actual, wanted in zip(owned, saved):
                        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
                    torch.testing.assert_close(rows, before_rows, rtol=0, atol=0)
                    torch.testing.assert_close(c, before_c, rtol=0, atol=0)
                    if d == 79:
                        for _ in range(2):
                            model.centroids[0, 0] = float('nan')
                            with self.assertRaisesRegex(ValueError, 'finite'):
                                model.assign(rows)
                        model.centroids.copy_(before_c)
                        for actual, wanted in zip(model.assign(rows), expected):
                            torch.testing.assert_close(actual.cpu(), wanted, rtol=0, atol=0)
                    for actual, wanted in zip((distance, labels), caller_before):
                        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
            # One-unit score gaps above FP32's exact-integer range, with both
            # zero and high-dot queries. No implementation/dispatch assertion.
            c = torch.full((2, 1537), 127., device='cuda')
            c[:, 0] = torch.tensor([1., 0.], device='cuda')
            model = known_torch_centroids(
                c + offset,
                model_class=QuantizedEmeans,
                assignment_backend='cute',
            )
            distance, labels = model.assign(torch.full((1, 1537), offset, dtype=dtype, device='cuda'))
            self.assertEqual((distance.item(), labels.item()), (float(1536*127**2), 1))
            model.centroids.fill_(127+offset)
            model.centroids[0, 0] = 126+offset
            distance, labels = model.assign(torch.full((1, 1537), 127+offset, dtype=dtype, device='cuda'))
            self.assertEqual((distance.item(), labels.item()), (0., 1))
            model.centroids[1, 0] = 125+offset
            distance, labels = model.assign(torch.full((1, 1537), 127+offset, dtype=dtype, device='cuda'))
            self.assertEqual((distance.item(), labels.item()), (1., 0))
            # Direct prepared norms are the minimal arithmetic observation;
            # their object/cache identity is not a public contract.
            c = torch.zeros(1, 257, device='cuda')+offset
            c[0, :6] = torch.tensor([-1.5, -.5, .5, 1.5, 200., -200.], device='cuda')+offset
            wanted = torch.zeros(1, 257, dtype=torch.int64, device='cuda')
            wanted[0, :6] = torch.tensor([-2, 0, 0, 2, 127, -128], device='cuda')
            model = known_torch_centroids(
                c, model_class=QuantizedEmeans, assignment_backend='cute'
            )
            for changed in (False, True):
                if changed:
                    model.centroids.fill_(offset)
                    wanted.zero_()
                prepared = _prepare_centroids(model.centroids, dtype=dtype)
                torch.testing.assert_close(prepared.centroids[:, :257].long(), wanted, rtol=0, atol=0)
                torch.testing.assert_close(prepared.norms[:1].long(), wanted.square().sum(1), rtol=0, atol=0)
                query = torch.full((1, 257), offset, dtype=dtype, device='cuda')
                distance, labels = model.assign(query)
                self.assertEqual((distance.item(), labels.item()), (float(wanted.square().sum()), 0))


    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_native_bytes_revival_and_raw_code_workflow(self):
        for dtype, value in ((torch.int8, 0), (torch.uint8, 128)):
            rows = torch.full((10, 17), value, dtype=dtype, device='cuda')
            model = QuantizedEmeans(
                17,
                2,
                nepochs=5,
                batch_size=10,
                alpha0=0.5,
                assignment_chunk_size=4,
                assignment_backend='cute',
                unused_threshold=0.1,  # Preserve this synthetic mass-revival witness.
            )
            centroids, labels = model.train(rows, rows[:2].float())
            self.assertIs(centroids, model.centroids)
            self.assertIs(labels, model.assignments)
            self.assertEqual(model.obj[-1], 0.)
            self.assertEqual(model.n_splits, 1)
            children = model.centroids.round().clamp(value-128, value+127).to(dtype)
            self.assertEqual(model.assign(children)[1].tolist(), [0, 1])
        g = torch.Generator(device='cuda').manual_seed(7117)
        source = torch.randn(32, 80, generator=g, device='cuda')
        q = Int8Quantizer(80)
        q.train(source[:16])
        codes = q.compute_codes(source)
        model = QuantizedEmeans(
            80, 4, nepochs=1, batch_size=8, alpha0=0.5, assignment_backend='cute'
        )
        model.train(codes, codes[:4].float())  # q deliberately NOT supplied.
        distance, labels = model.assign(codes)
        represented = model.centroids.round().clamp(-128, 127).cpu().long()
        truth = (codes.cpu().long()[:, None]-represented[None]).square().sum(2)
        torch.testing.assert_close(labels.cpu(), truth.argmin(1), rtol=0, atol=0)
        torch.testing.assert_close(distance.cpu(), truth.min(1).values.float(), rtol=0, atol=0)
        self.assertTrue(bool(torch.isfinite(q.decode(model.centroids)).all()))
        source = torch.tensor([[-.25, .25], [1., 2.], [3., 4.]], device='cuda')
        q = Int8Quantizer(2)
        q.train(source)
        codes = q.compute_codes(source)
        decoded = q.decode(codes)
        for k in (2, 128):
            initial = decoded[0].expand(k, 2).clone()
            initial[1] = decoded[2]
            results = [
                known_torch_centroids(
                    initial,
                    model_class=QuantizedEmeans,
                    quantizer=q,
                    assignment_backend=backend,
                ).assign(codes)
                for backend in ('triton', 'cute')
            ]
            for actual, wanted in zip(results[1], results[0]):
                torch.testing.assert_close(actual, wanted, rtol=0, atol=0)

    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_native_bytes_and_caller_quantizer_use_decoded_units(self):
        x = torch.tensor([[0.],[2.],[10.],[12.]],device='cuda')
        q = Int8Quantizer(1)
        q.train(x)
        for rows,quantizer,offset in (
            (x.to(torch.int8),None,0),
            ((x+128).to(torch.uint8),None,128),
            (q.compute_codes(x),q,0),
        ):
            with self.subTest(dtype=rows.dtype,calibrated=quantizer is not None):
                model = QuantizedEmeans(1,2,nepochs=1,batch_size=4,alpha0=.5,
                                        quantizer=quantizer,assignment_backend='cute')
                model.train(rows,(x+offset)[[0,2]])
                torch.testing.assert_close(model.centroids,x.new_tensor([[1.],[11.]])+offset)
                self.assertEqual(model.obj.item(),8.)
                distance,labels = model.assign(rows)
                torch.testing.assert_close(distance,torch.ones(4,device=x.device))
                torch.testing.assert_close(labels,torch.tensor([0,0,1,1],device=x.device))
        with self.assertRaises((TypeError, ValueError)):
            QuantizedEmeans(
                1, 2, quantizer=q, assignment_backend='cute'
            ).train(x)


class TestCuteClosingHandover(unittest.TestCase):
    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_revived_centroid_rows_take_second_nearest(self):
        from torch_test_e_means import _check_closing_handover, _handover_mixture

        x, init = _handover_mixture()
        for nepochs in (1, 1.2, 1.6):
            _check_closing_handover(self, x.cuda().bfloat16(), init.cuda(), ("cute",), nepochs=nepochs)

    @unittest.skipUnless(_ready(), "pinned CuTe stack on SM90 required")
    def test_spherical(self):
        from torch_test_e_means import _check_closing_handover, _handover_mixture

        x, init = _handover_mixture()
        x, init = (torch.nn.functional.normalize(t, dim=1) for t in (x, init))
        _check_closing_handover(self, x.cuda().bfloat16(), init.cuda(), ("cute",), spherical=True)


if __name__ == "__main__":
    unittest.main()
