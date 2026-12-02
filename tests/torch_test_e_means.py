# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import math
import unittest
import tempfile
import importlib.util
import datetime
import subprocess
import sys
import time
from pathlib import Path
from unittest import mock

import torch
import numpy as np

from faiss.contrib.e_means import DistributedEmeans, DistributedNumpyEmeans, NumpyEmeans
from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
from faiss.contrib.e_means.e_means_torch import Emeans
from faiss.contrib.e_means.e_means_balanced import EmeansBalanced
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


def _balanced_failure_model(d, k, **options):
    # The shared helper uses an explicit chunk override for its eager reference.
    return EmeansBalanced(d, k, batch_size=4, polish_epochs=1, unused_threshold=0,
                          cuda_graphs="assignment_chunk_size" not in options, **options)


def _cpu_gloo_replica(rank, rendezvous, numpy_state=False):
    import torch.distributed as dist
    from faiss.contrib.e_means.e_means_distributed import _combine

    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=2,
        timeout=datetime.timedelta(seconds=60),
    )
    try:
        check = unittest.TestCase()
        model_class = DistributedNumpyEmeans if numpy_state else DistributedEmeans
        reference_class = NumpyEmeans if numpy_state else Emeans

        def array(values):
            return (np.asarray(values, dtype="float32") if numpy_state
                    else torch.tensor(values, dtype=torch.float32))

        def host(value):
            return np.asarray(value) if numpy_state else value.detach().numpy()

        for transport in ("dense", "sparse", "auto"):
            initial = array([[0.0], [2.0], [100.0], [200.0]])
            caller_initial = initial + rank * 1000
            saved_initial = host(caller_initial).copy()
            rows = array(
                np.array([0.0, 0.25, 2.0, 2.25])[np.arange(10) % 4, None]
            )
            args = {
                "nepochs": 2,
                "batch_size": 4,
                "alpha0": 0.5,
                "seed": 7,
                "capture_assignments": True,
                "unused_threshold": 0.1,
            }
            model = model_class(
                1, 4, group=dist.group.WORLD, transport=transport, **args
            )
            reference = reference_class(1, 4, **args)
            with check.assertRaisesRegex(ValueError, "divisible"):
                model.begin(9, caller_initial)
            with check.assertRaises(NotImplementedError):
                model.train(rows)
            model = model_class(
                1, 4, group=dist.group.WORLD, transport=transport, **args
            )
            model.begin(len(rows), caller_initial)
            reference.begin(len(rows), initial)
            np.testing.assert_array_equal(
                host(model.current_centroids()), host(initial)
            )
            np.testing.assert_array_equal(host(caller_initial), saved_initial)
            if rank:
                if numpy_state:
                    model._split_rng.seed(123456)
                else:
                    model._split_rng.manual_seed(123456)
            for epoch in range(2):
                for begin in range(0, len(rows), 4):
                    n = min(4, len(rows) - begin)
                    start = begin + rank * (n // 2)
                    local = rows[start : start + n // 2]
                    if epoch == begin == 0:
                        labels = (host(local)[:, 0] >= 2).astype("int64")
                        sums = array(
                            np.bincount(
                                labels, weights=host(local)[:, 0], minlength=4
                            )[:, None]
                        )
                        counts = array(np.bincount(labels, minlength=4))
                        objective = np.float64(
                            ((host(local)[:, 0] - 2 * labels) ** 2).sum()
                        )
                        if numpy_state:
                            sums = sums[::-1].copy()[::-1]
                            sums.flags.writeable = counts.flags.writeable = False
                        else:
                            objective = torch.tensor(objective, dtype=torch.float64)
                        stats = {
                            "sums": sums,
                            "counts": counts,
                            "objective": objective,
                            "n": len(local),
                        }
                    else:
                        before = host(model.current_centroids()).copy()
                        if rank == 0 and len(local) > 1:
                            partial = model.accumulate(local[:1])
                            assert partial["n"] == 1 and partial["sums"] is None
                            assert partial["counts"] is None
                            with check.assertRaisesRegex(
                                ValueError, "complete the pending"
                            ):
                                model.update({})
                            np.testing.assert_array_equal(
                                host(model.current_centroids()), before
                            )
                            stats = model.accumulate(local[1:])
                        else:
                            stats = model.accumulate(local)
                        if epoch == 1:
                            supplied = (
                                local[1:]
                                if rank == 0 and len(local) > 1
                                else local
                            )
                            labels = (
                                (
                                    (
                                        host(supplied)[:, None, :]
                                        - before[None, :, :]
                                    )
                                    ** 2
                                )
                                .sum(2)
                                .argmin(1)
                            )
                            np.testing.assert_array_equal(
                                host(stats["labels"]), labels
                            )
                        stats = {
                            name: (
                                value.copy() if isinstance(value, np.ndarray)
                                else value.clone()
                                if isinstance(value, torch.Tensor)
                                else value
                            )
                            for name, value in stats.items()
                        }
                    saved = {
                        name: host(stats[name]).copy()
                        for name in ("sums", "counts")
                    }
                    with check.assertRaisesRegex(
                        ValueError, "prescribed batch size"
                    ):
                        model.update(dict(stats, n=n))
                    model.update(stats)
                    assert model._epoch_rows == begin + n
                    for name, value in saved.items():
                        np.testing.assert_array_equal(host(stats[name]), value)
                    reference_stats = reference.accumulate(rows[begin : begin + n])
                    if epoch == begin == 0 and reference._batch_removal is not None:
                        reference._batch_removal[...] = 0  # Caller-owned statistics carry no U.
                    reference.update(reference_stats)
                    np.testing.assert_allclose(
                        host(model.current_centroids()),
                        host(reference.current_centroids()),
                        rtol=1e-06,
                        atol=1e-06,
                    )
                    np.testing.assert_array_equal(
                        host(model._pass_counts), host(reference._pass_counts)
                    )
                    if model._pass_sums is not None:
                        np.testing.assert_allclose(
                            host(model._pass_sums),
                            host(reference._pass_sums),
                            rtol=1e-06,
                            atol=1e-06,
                        )
                model.end_epoch()
                reference.end_epoch()
                np.testing.assert_allclose(
                    float(model._objective),
                    float(reference._objective),
                    rtol=1e-06,
                    atol=1e-06,
                )
            np.testing.assert_allclose(
                host(model.finalize()),
                host(reference.finalize()),
                rtol=1e-06,
                atol=1e-06,
            )
            np.testing.assert_allclose(
                host(model.obj), host(reference.obj), rtol=1e-06, atol=1e-06
            )
            assert model.assignments is None
            assert model.n_splits == reference.n_splits and model.n_splits >= 2
            final = model.centroids
            saved_final = host(final).copy()
            del model
            np.testing.assert_array_equal(host(final), saved_final)

        class CollectiveFailure(BaseException):
            pass

        model = model_class(
            1,
            1,
            group=dist.group.WORLD,
            transport="dense",
            nepochs=1,
            batch_size=2,
            alpha0=0.5,
        )
        initial = array([[0.0]])
        broadcast = dist.broadcast

        def failed_broadcast(*args, **kwargs):
            broadcast(*args, **kwargs)
            raise CollectiveFailure()

        with mock.patch.object(dist, "broadcast", new=failed_broadcast):
            with check.assertRaises(CollectiveFailure):
                model.begin(2, initial)
        with check.assertRaises(RuntimeError):
            model.current_centroids()
        model = model_class(
            1,
            1,
            group=dist.group.WORLD,
            transport="dense",
            nepochs=1,
            batch_size=2,
            alpha0=0.5,
        )
        model.begin(2, initial)
        stats = model.accumulate(array([[0.25]]))
        with check.assertRaisesRegex(ValueError, "prescribed batch size"):
            model.update(dict(stats, n=2))
        np.testing.assert_array_equal(
            host(model.current_centroids()), host(initial)
        )

        def failed_combine(*args, **kwargs):
            _combine(*args, **kwargs)
            raise CollectiveFailure()

        with mock.patch(
            "faiss.contrib.e_means.e_means_distributed._combine",
            new=failed_combine,
        ):
            with check.assertRaises(CollectiveFailure):
                model.update(stats)
        for call in (
            lambda: model.accumulate(array([[0.25]])),
            lambda: model.update(stats),
            model.end_epoch,
            model.finalize,
            model.current_centroids,
        ):
            with check.assertRaises(RuntimeError):
                call()
        model = model_class(
            1,
            1,
            group=dist.group.WORLD,
            transport="dense",
            nepochs=1,
            batch_size=2,
            alpha0=0.5,
        )
        model.begin(2, initial)
        model.update(model.accumulate(array([[0.25]])))
        model.end_epoch()
        np.testing.assert_array_equal(host(model.finalize()), [[0.25]])
        for all_empty in (False, True):
            counts = array([0.0, 0.0] if rank or all_empty else [2.0, 0.0])
            sums = array([[0.0], [0.0]])
            workspace = (np.empty((2, 2), dtype="float32") if numpy_state
                         else torch.empty((2, 2)))
            ids, combined_sums, combined_counts = _combine(
                sums, counts, workspace, dist.group.WORLD, "sparse", 4
            )
            assert isinstance(ids, np.ndarray if numpy_state else torch.Tensor)
            assert isinstance(combined_sums, np.ndarray if numpy_state else torch.Tensor)
            np.testing.assert_array_equal(host(ids), [] if all_empty else [0])
            np.testing.assert_array_equal(
                host(combined_counts), [] if all_empty else [2.0]
            )
            assert combined_sums.shape == (0 if all_empty else 1, 1)
        dist.barrier()
    finally:
        dist.destroy_process_group()


class TestTorchEmeans(EmeansReferenceContracts, unittest.TestCase):
    @unittest.skipUnless(torch.distributed.is_available() and
                         torch.distributed.is_gloo_available(), "Gloo unavailable")
    def test_cpu_gloo_caller_owned_statistics(self):
        for numpy_state in (False, True):
            with self.subTest(numpy_state=numpy_state), tempfile.TemporaryDirectory() as directory:
                torch.multiprocessing.start_processes(
                    _cpu_gloo_replica,
                    args=("file://" + directory + "/group", numpy_state),
                    nprocs=2, join=True, start_method="spawn",
                )

    def test_removal_cost_keeps_far_blob_and_revives_dead(self):
        rs = np.random.RandomState(0)
        x = torch.from_numpy(np.vstack([rs.randn(4000, 4), rs.randn(40, 4) + 20]).astype("float32"))
        init = torch.cat([x[:2], x[-1:], torch.full((1, 4), -50.0)])
        for threshold, far_kept in ((None, True), (0.1, False)):
            centroids, _ = Emeans(4, 4, nepochs=3, unused_threshold=threshold).train(x, init)
            self.assertEqual(bool((centroids - 20).abs().amax(dim=1).min() < 1), far_kept)
            self.assertLess(centroids.abs().max().item(), 30)  # the dead centroid moved

    def test_removal_moves_every_candidate(self):
        # Candidates (R <= 0 or R < 0.3 median) go cheapest first (here every split pays); donors are the other used
        # centroids by gain, ties by index.
        centers = np.array([[0.], [1.], [-2.], [10.]], dtype='float32')
        for cls in (NumpyEmeans, Emeans):
            with self.subTest(cls=cls.__name__):
                model = cls(1, 4, nepochs=1, batch_size=4)
                model.begin(4, centers if cls is NumpyEmeans else torch.from_numpy(centers))
                sources, victims = model._choose_removal_splits(
                    np.array([1., 100., 0., 100.]), np.ones(4), np.array([1., 3., 2., 4.]))
                np.testing.assert_array_equal(victims, [2, 0])
                np.testing.assert_array_equal(sources, [3, 1])
                sources, victims = model._choose_removal_splits(
                    np.array([0., 0., 0., 100.]), np.array([1., 1., 1., 0.]), np.ones(4))
                self.assertIsNone(sources)  # every used centroid is a candidate: no donor
                self.assertIsNone(victims)

    def test_removal_moves_only_pairs_that_pay(self):
        # A pair moves only if (2/pi)|U_donor| > R_candidate, or R_candidate <= 0.
        centers = np.array([[0.], [.1], [5.], [10.], [20.], [30.]], dtype='float32')
        removal = np.array([1., 2., 100., 100., 100., 100.])
        for cls in (NumpyEmeans, Emeans):
            with self.subTest(cls=cls.__name__):
                model = cls(1, 6, nepochs=1, batch_size=6)
                model.begin(6, centers if cls is NumpyEmeans else torch.from_numpy(centers))
                sources, victims = model._choose_removal_splits(
                    removal, np.ones(6), np.array([1., 1., 10., 2., 1., 1.]))
                np.testing.assert_array_equal(victims, [0])
                np.testing.assert_array_equal(sources, [2])
                sources, victims = model._choose_removal_splits(
                    np.array([0., 2., 100., 100., 100., 100.]), np.ones(6),
                    np.array([1., 1., .1, .1, 1., 1.]))
                np.testing.assert_array_equal(victims, [0])
                np.testing.assert_array_equal(sources, [4])
                sources, victims = model._choose_removal_splits(removal, np.ones(6), np.ones(6))
                self.assertIsNone(sources)
                self.assertIsNone(victims)

    def test_profit_prefix_shared_selectors(self):
        from types import SimpleNamespace
        from faiss.contrib.e_means.sharded_centroids import (
            EmeansShardedCentroids, _partial_removal_donors,
        )

        # FP32 donor keys tie, but FP64 gains straddle the cost. Preserve the
        # prefix using the represented norm; reversing the tie distinguishes
        # this boundary from the author's unrounded comparison.
        a = np.float32(0.9999999403953552)
        norms = np.array([0.9999999586579397, 0.9999999606579396])
        b = np.sqrt(norms**2 - float(a)**2).astype('float32')
        tie = [[0., 0.], [0., 0.], [a, b[0]], [a, b[1]]]
        cost = float(np.float32(2 / np.pi))
        cases = [
            ([1., 2., 3., 4.], [10., 50., 100., 100.], [], []),
            ([1., 1., 30., 4.], [5., 6., 100., 100.], [2], [0]),
            ([0.] * 4, [-1., 0., 100., 100.], [2, 3], [0, 1]),
            (tie, [cost, cost, 100., 100.], [], []),
            (tie[:2] + tie[2:][::-1], [cost, cost, 100., 100.], [], []),
        ]
        model = Emeans(2, 4, nepochs=1, batch_size=4)
        for axes, removal, sources, victims in cases:
            with self.subTest(removal=removal):
                axes = torch.tensor(axes, dtype=torch.float32)
                if axes.ndim == 1:
                    axes = torch.stack((axes, torch.zeros_like(axes)), dim=1)
                model._removal_stats = torch.cat((axes, torch.tensor(removal)[:, None]), dim=1)
                model._usage = torch.ones(4)
                norm = torch.linalg.vector_norm(axes.double(), dim=1)
                if removal[0] == cost:
                    self.assertEqual(norm[2:].float().tolist(), [float(a)] * 2)
                    unrounded = [False, True] if norm[2] < norm[3] else [True, False]
                    self.assertEqual(((2 / np.pi) * norm[2:] > cost).tolist(), unrounded)
                    self.assertEqual(((2 / np.pi) * norm[2:].float().double() > cost).tolist(), [False, False])
                host_s, host_v = model._choose_removal_splits(np.array(removal), np.ones(4), norm.numpy())
                self.assertEqual([] if host_s is None else host_s.tolist(), sources)
                self.assertEqual([] if host_v is None else host_v.tolist(), victims)
                counter = torch.tensor(7)
                v, s, moves = model._removal_pairs(counter)  # Actual shared GPU-selector arithmetic on CPU.
                self.assertEqual(int(moves), len(sources))
                self.assertEqual(int(counter), 7 + len(sources))
                self.assertEqual(s[:moves].tolist(), sources)
                self.assertEqual(v[:moves].tolist(), victims)
                scalars = torch.stack((model._removal_stats[:, -1], model._usage, norm.float()), dim=1)
                owner = SimpleNamespace(_rank=0, _gather_removal_scalars=lambda: scalars,
                                        _choose_removal_donors=_partial_removal_donors)
                s, v = EmeansShardedCentroids._choose_sharded_removal_splits(owner)
                self.assertEqual([] if s is None else s.tolist(), sources)
                self.assertEqual([] if v is None else v.tolist(), victims)

    @unittest.skipUnless(TRITON_GPU and not torch.version.hip, "NVIDIA Triton required for removal arithmetic")
    def test_device_removal_pairs_match_host_choice(self):
        rng = np.random.RandomState(20261119)
        for k in (5, 64, 2049):
            with self.subTest(k=k):
                model = Emeans(4, k, nepochs=1, batch_size=k, assignment_backend='triton')
                model.begin(k, torch.from_numpy(rng.randn(k, 4).astype('float32')).cuda())
                model._input_dtype = torch.float32
                stats = rng.randn(k, 5).astype('float32')
                stats[rng.rand(k) < .3, -1] = 0
                usage = (rng.rand(k) > .2).astype('float32')
                model._removal_stats = torch.from_numpy(stats).cuda()
                model._axes = torch.nn.functional.normalize(torch.from_numpy(rng.randn(k, 4).astype('float32')), dim=1).cuda()
                model._usage = torch.from_numpy(usage).cuda()
                norm = np.linalg.norm(stats[:, :-1].astype('float64'), axis=1)
                sources, victims = model._choose_removal_splits(stats[:, -1].astype('float64'), usage, norm)
                model._check_splits = torch.zeros((), dtype=torch.int64, device='cuda')
                model._removal_check()
                v, s, moves = model._check_pairs
                n = 0 if sources is None else len(sources)
                self.assertEqual(int(moves), n)
                self.assertEqual(int(model._check_splits), n)
                self.assertEqual(v[:n].tolist(), [] if victims is None else victims.tolist())
                self.assertEqual(s[:n].tolist(), [] if sources is None else sources.tolist())

    @unittest.skipUnless(TRITON_GPU and not torch.version.hip, "NVIDIA Triton required for removal arithmetic")
    def test_device_removal_membership_and_replay(self):
        centers = torch.tensor([[0., 0.], [1., 0.], [10., 0.], [20., 0.]])
        # Name, U, R, usage, independent expected sources/victims.
        cases = [
            ('none', [1., 2., 3., 4.], [100.] * 4, [1.] * 4, [], []),
            ('finite', [1., 2., 3., 4.], [0., 100., 100., 100.], [1., 1., 0., 0.], [1], [0]),
            ('finite_replay', [1., 2., 3., 4.], [0., 100., 100., 100.], [1., 0., 1., 0.], [2], [0]),
            ('nan', [1., float('nan'), 3., 4.], [0., 100., 100., 100.], [1., 1., 0., 0.], [1], [0]),
            ('two', [1., 1., float('nan'), 4.], [0., 0., 100., 100.], [1.] * 4, [3, 2], [0, 1]),
            ('all_candidates', [1., 2., 3., 4.], [0.] * 4, [1.] * 4, [], []),
            ('shortage', [1., 2., 3., 4.], [0., 0., 0., 100.], [1.] * 4, [3], [0]),
            ('zero', [1., 0., 3., 4.], [0., 100., 100., 100.], [1., 1., 0., 0.], [1], [0]),
            ('inf', [1., float('inf'), 3., 4.], [0., 100., 100., 100.], [1., 1., 0., 0.], [1], [0]),
            ('negative_inf', [1., -float('inf'), 3., 4.], [0., 100., 100., 100.], [1., 1., 0., 0.], [1], [0]),
            ('nan_unused', [1., 2., float('nan'), 4.], [0., 100., 100., 100.], [1., 1., 0., 0.], [1], [0]),
            ('ties', [1., 2., 2., 1.], [0., 100., 100., 100.], [1.] * 4, [1], [0]),
            ('unprofitable', [1., 2., 3., 4.], [10., 50., 100., 100.], [1.] * 4, [], []),
            ('profitable_prefix', [1., 1., 30., 4.], [5., 6., 100., 100.], [1.] * 4, [2], [0]),
        ]
        for replay in (False, True):
            model = Emeans(2, 4, nepochs=1, batch_size=4, assignment_backend='triton')
            model.begin(4, centers.cuda())
            model._input_dtype = torch.float32
            model._check_splits = torch.zeros((), dtype=torch.int64, device='cuda')
            model._handover_start(torch.zeros(4, dtype=torch.int64, device='cuda'), centers.cuda(), second=True)
            total = 0
            for step, (name, axis, removal, usage, sources, victims) in enumerate(cases, 1):
                with self.subTest(replay=replay, case=name):
                    stats = torch.stack((torch.tensor(axis), torch.zeros(4), torch.tensor(removal)), dim=1)
                    model._centroids.copy_(centers)
                    model._removal_stats.copy_(stats)
                    model._usage.copy_(torch.tensor(usage))
                    model._axes.copy_(torch.tensor([[1., 0.]] * 4))
                    model._handover['moved_at'].fill_(-1)
                    model._handover['done'].fill_(step)
                    norm = torch.linalg.vector_norm(stats[:, :-1].double(), dim=1).numpy()
                    host_s, host_v = model._choose_removal_splits(np.array(removal), np.array(usage), norm)
                    self.assertEqual([] if host_s is None else host_s.tolist(), sources)
                    self.assertEqual([] if host_v is None else host_v.tolist(), victims)
                    if replay:
                        model._removal_check_graph()
                        self.assertTrue(model._check_graph)
                    else:
                        model._removal_check()
                    v, s, moves = model._check_pairs
                    total += len(sources)
                    self.assertEqual(int(moves), len(sources))
                    self.assertEqual(int(model._check_splits), total)
                    self.assertEqual(s[:len(sources)].tolist(), sources)
                    self.assertEqual(v[:len(victims)].tolist(), victims)
                    self.assertEqual(len(set(sources)), len(sources))
                    self.assertEqual(len(set(victims)), len(victims))
                    self.assertFalse(set(sources) & set(victims))
                    self.assertTrue(all(usage[i] > 0 for i in sources))
                    expected = torch.full((4,), -1, dtype=torch.int64)
                    expected[victims] = step
                    torch.testing.assert_close(model._handover['moved_at'].cpu(), expected, rtol=0, atol=0)
                    # Replay must refresh the split effects as well as the pair buffers.
                    expected_stats = stats.clone()
                    if sources:
                        expected_stats[sources] /= 2
                        expected_stats[victims] = expected_stats[sources]
                    torch.testing.assert_close(model._removal_stats.cpu(), expected_stats,
                                               rtol=0, atol=0, equal_nan=True)
            model._check_graph = None
            model._check_pairs = model._graph_pairs = None
            model._check_pool = None

        reset = torch.cuda.CUDAGraph.reset
        for reset_fails in (False, True):
            with self.subTest(capture_reset_failure=reset_fails):
                model = Emeans(2, 4, nepochs=1, batch_size=4, assignment_backend="triton")
                model.begin(4, centers.cuda())
                model._input_dtype = torch.float32
                rng = model._split_rng.get_state().clone()
                primary, cleanup = RuntimeError("revival capture sentinel"), RuntimeError("reset sentinel")
                prior = ValueError("original capture cause")
                primary.__cause__ = prior
                check = model._removal_check
                eager, resets = [], []
                def fail_capture_body():
                    if torch.cuda.is_current_stream_capturing():
                        raise primary
                    eager.append(True)
                    return check()
                def checked_reset(graph):
                    resets.append(graph)
                    reset(graph)
                    if reset_fails:
                        raise cleanup
                with mock.patch.object(model, "_removal_check", new=fail_capture_body), \
                     mock.patch.object(torch.cuda.CUDAGraph, "reset", new=checked_reset):
                    if reset_fails:
                        with self.assertRaises(RuntimeError) as caught:
                            model._removal_check_graph()
                        self.assertIs(caught.exception, primary)
                        self.assertIs(primary.__cause__, cleanup)
                        self.assertIs(cleanup.__cause__, prior)
                        self.assertTrue(model._failed)
                        self.assertTrue(model._retirement_failed)
                        self.assertEqual(len(model._capture_entries), 1)
                        self.assertIs(model._capture_entries[id(resets[0])]["graph"], resets[0])
                        self.assertIsNotNone(model._capture_entries[id(resets[0])]["pool"])
                        self.assertIsNone(model.assignments)
                        with self.assertRaisesRegex(RuntimeError, "create a new object"):
                            model.finalize()
                    else:
                        model._removal_check_graph()
                        self.assertIs(model._check_graph, False)
                        self.assertFalse(model._capture_entries)
                        self.assertFalse(model._failed)
                        model._removal_check_graph()
                    self.assertEqual(len(eager), 1 if reset_fails else 2)
                self.assertEqual(len(resets), 1)
                self.assertTrue(torch.equal(rng, model._split_rng.get_state()))

    def test_sharder_hooks_training_and_frozen_closing(self):
        import torch.distributed as dist
        from faiss.contrib.e_means.sharded_centroids import (
            EmeansShardedCentroids,
        )

        class ObservedSharder(EmeansShardedCentroids):
            # CPU seam test: bypass only the production CUDA begin guard.
            def begin(self, n, centroids):
                QuantizedEmeans.begin(self, n, centroids)

            def _reduce_winners(self, distance, labels, return_score=False):
                calls.append("reduce")
                return super()._reduce_winners(distance, labels, return_score)

            def _local_assignment(self, rows, prepared, **kwargs):
                calls.append("local")
                return super()._local_assignment(rows, prepared, **kwargs)

            def _add_owned(self, rows, winner, sums, counts, objective, **kwargs):
                calls.append("owned")
                return super()._add_owned(rows, winner, sums, counts, objective, **kwargs)

        self.assertFalse(dist.is_initialized())
        with tempfile.TemporaryDirectory() as directory:
            dist.init_process_group("gloo", init_method="file://" + directory + "/group",
                                    rank=0, world_size=1)
            try:
                for frozen in (False, True):
                    with self.subTest(frozen=frozen), highest_fp32("cpu"):
                        calls = []
                        rows = torch.tensor([[0.], [2.], [10.], [12.]])
                        initial = torch.tensor([[0.], [10.]])
                        args = dict(nepochs=1, batch_size=2, alpha0=.5,
                                    assignment_chunk_size=1, capture_assignments=True)
                        model = ObservedSharder(1, 2, group=dist.group.WORLD,
                                                quantizer=None, **args)
                        reference = Emeans(1, 2, **args)
                        model.begin(4, initial)
                        reference.begin(4, initial)
                        for batch in rows.split(2):
                            expected = reference.accumulate(batch)
                            actual = expected if frozen else model.accumulate(batch)
                            if not frozen:
                                for key in ("sums", "counts", "objective", "labels"):
                                    torch.testing.assert_close(actual[key], expected[key], rtol=0, atol=0)
                            model.update(actual)
                            reference.update(expected)
                        model.end_epoch()
                        reference.end_epoch()
                        if frozen:
                            distance = (rows[:, None, :] - model._centroids[None, :, :]).square().sum(2)
                            labels = distance.argmin(1)
                            sums = torch.zeros_like(initial).index_add_(0, labels, rows)
                            counts = torch.bincount(labels, minlength=2)
                            expected = sums / counts[:, None]
                            actual = model.final_closing_mean(rows.split(2))
                            self.assertEqual(model.closing_stats["assignment_mse"],
                                             float(distance.min(1).values.double().mean()))
                        else:
                            actual, expected = model.finalize(), reference.finalize()
                            torch.testing.assert_close(model.obj, reference.obj, rtol=0, atol=0)
                        torch.testing.assert_close(actual, expected, rtol=0, atol=0)
                        self.assertEqual(calls.count("local"), 4)
                        self.assertEqual(calls.count("reduce"), 2)
                        self.assertEqual(calls.count("owned"), 4)
            finally:
                dist.destroy_process_group()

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
            self.assertEqual(exact.data_ptr(), output[1:-1].data_ptr())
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

    def test_raw_integer_nonpower_two_closing_division(self):
        # INT64 caller statistics use native state/closing arithmetic, not byte assignment.
        for device, _ in self.reference_arrays():
            n = 1048577
            for total in (266199830, 132023843, -134153956):
                with self.subTest(device=device, total=total):
                    model = QuantizedEmeans(
                        1,
                        1,
                        nepochs=1,
                        batch_size=n,
                        alpha0=0.5,
                        assignment_backend="native",
                    )
                    model.begin(n, torch.zeros(1, 1, device=device))
                    stats = dict(sums=torch.tensor([[total]], dtype=torch.int64, device=device),
                                 counts=torch.tensor([n], dtype=torch.int64, device=device),
                                 objective=torch.zeros((), dtype=torch.float64, device=device), n=n)
                    model.update(stats)
                    self.assertEqual((model._pass_counts.dtype, model._pass_sums.dtype),
                                     (torch.int64, torch.int64))
                    self.assertEqual((model._pass_counts.item(), model._pass_sums.item()), (n, total))
                    model.end_epoch()
                    expected = np.float32(np.float64(total) / np.float64(n))
                    self.assertNotEqual(expected, np.float32(np.float32(total) / np.float32(n)))
                    self.assertNotEqual(expected, np.float32(np.float64(np.float32(total)) / np.float64(n)))
                    self.assertEqual(model.finalize().item(), float(expected))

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
    def test_native_bytes_scaling_revival_and_finite_failure(self):
        from faiss.contrib.e_means.quantizer_int8 import separate_splits

        q = Int8Quantizer(2)
        q.train(torch.tensor([[8., 8.], [12., 12.]], device='cuda'))
        base = torch.tensor([[0., 0.], [3., 2.], [-128., 1.], [127., 1.]], device='cuda')
        for offset, selected_q in ((0, None), (128, None), (0, q)):
            representation = 'uint8' if offset else 'int8'
            donor = q.decode(base) if selected_q else base+offset
            child = donor.clone()
            untouched = child[:, 1:].clone()
            separate_splits(donor, child, representation, selected_q)
            encoded = q.compute_codes(child) if selected_q else (child-offset).round().to(torch.int8)
            torch.testing.assert_close(encoded[:, 0], torch.tensor([1, 4, -127, 126], dtype=torch.int8, device='cuda'), rtol=0, atol=0)
            torch.testing.assert_close(child[:, 1:], untouched, rtol=0, atol=0)
            ordinary = donor + (8/q.scale if selected_q else 8)
            saved = ordinary.clone()
            separate_splits(donor, ordinary, representation, selected_q)
            torch.testing.assert_close(ordinary, saved, rtol=0, atol=0)
            initial = torch.tensor([[8., 8.], [20., 20.]], device='cuda')+offset
            model = QuantizedEmeans(
                2,
                2,
                nepochs=1,
                batch_size=10,
                alpha0=0.5,
                seed=7,
                assignment_backend='triton',
                quantizer=selected_q,
                unused_threshold=0,  # Synthetic geometry/external-statistics fixture.
            )
            model.begin(10, initial)
            dtype = torch.int8 if selected_q or not offset else torch.uint8
            # Isolate split geometry without pinning update-check cadence. The
            # empty public contribution binds the representation and stays pending
            # until a legitimate full external contribution consumes it below.
            empty_stats = model.accumulate(torch.empty(0, 2, dtype=dtype, device='cuda'))
            self.assertEqual(empty_stats['n'], 0)
            model._usage.copy_(torch.tensor([10., 0.], device='cuda'))
            origin, mass = model._centroids[0].clone(), model._usage[0].clone()
            model._apply_splits(torch.tensor([0], device='cuda'), torch.tensor([1], device='cuda'))
            self.assertEqual(model.n_splits, 1)
            # U = 0: both copies start at the donor; separation moves the child's coordinate zero.
            torch.testing.assert_close(model._centroids[0], origin, rtol=0, atol=0)
            torch.testing.assert_close(model._centroids[1, 1:], origin[1:], rtol=0, atol=0)
            torch.testing.assert_close(model._usage, (mass/2).expand(2), rtol=0, atol=0)
            represented = (q.compute_codes(model._centroids) if selected_q else model._centroids.round())
            self.assertNotEqual(represented[0, 0].item(), represented[1, 0].item())
            stats_dtype = torch.float32 if selected_q else torch.int64
            sums = torch.zeros(2, 2, dtype=stats_dtype, device='cuda')
            sums[0] = initial[0].to(stats_dtype)*10  # Ten represented copies at label0.
            model.update(dict(sums=sums, counts=torch.tensor([10, 0], dtype=stats_dtype, device='cuda'),
                              objective=torch.zeros((), dtype=torch.float64, device='cuda'), n=10))
            model.end_epoch()
            empty = model._centroids[1].clone()
            final = model.finalize()
            torch.testing.assert_close(final[1], empty, rtol=0, atol=0)
        for backend in self._byte_backends():
            for exponent, encoded in ((75, 2), (-100, 0)):
                q = Int8Quantizer(1)
                peak = 2. ** (6-exponent)
                q.train(torch.tensor([[-peak], [peak]], device='cuda'))
                self.assertEqual(q.exponent, exponent)
                model = QuantizedEmeans(
                    1,
                    1,
                    nepochs=1,
                    batch_size=1,
                    alpha0=0.5,
                    quantizer=q,
                    assignment_backend=backend,
                )
                model.begin(1, torch.zeros(1, 1, device='cuda'))
                codes = torch.tensor([[encoded]], dtype=torch.int8, device='cuda')
                stats = model.accumulate(codes)
                self.assertEqual(stats['objective'].item(), 2.**-148 if exponent == 75 else 0.)
                model.update(stats)
                model.end_epoch()
                model.finalize()
                self.assertEqual(model.assign(codes)[0].item(), 0.)
        maximum = torch.finfo(torch.float32).max
        q = Int8Quantizer(1)
        q.train(torch.tensor([[-maximum], [maximum]], device='cuda'))
        self.assertEqual(q.exponent, -122)
        donor = torch.tensor([[.99*maximum]], device='cuda')*(1-1.e-4)
        child = torch.tensor([[.99*maximum]], device='cuda')*(1+1.e-4)
        saved = child.clone()
        torch.testing.assert_close(q.compute_codes(donor), q.compute_codes(child), rtol=0, atol=0)
        separate_splits(donor, child, 'int8', q)
        torch.testing.assert_close(child, saved, rtol=0, atol=0)
        # A generated split beyond FP32 must fail before either centroid or
        # mass is written. Public training cannot isolate this finite limit;
        # this minimal existing split primitive probe makes no cache/API claim.
        model = QuantizedEmeans(
            1,
            2,
            nepochs=1,
            batch_size=2,
            alpha0=0.5,
            assignment_backend='triton',
            unused_threshold=0.1,
        )
        model.begin(2, torch.full((2, 1), maximum, device='cuda'))
        model.accumulate(torch.empty(0, 1, dtype=torch.int8, device='cuda'))
        # A long axis on a light donor puts one copy beyond FP32.
        model._removal_stats[0, 0], model._usage[0] = maximum, 1e-30
        saved_centroids, saved_usage = model._centroids.clone(), model._usage.clone()
        with self.assertRaisesRegex(ValueError, 'finite'):
            model._apply_splits(torch.tensor([0], device='cuda'), torch.tensor([1], device='cuda'))
        torch.testing.assert_close(model._centroids, saved_centroids, rtol=0, atol=0)
        torch.testing.assert_close(model._usage, saved_usage, rtol=0, atol=0)
        del model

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
            self.assertEqual((model._pass_counts.dtype, model._pass_sums.dtype),
                             (torch.int64, torch.int64))
            self.assertEqual((model._pass_counts.item(), model._pass_sums.item()), (4, 1020))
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
                before = model._batch_stats
                empty = torch.empty((0, 1), dtype=torch.uint8, device='cuda')
                if n == limit:
                    stats = model.accumulate(empty)
                    self.assertEqual(model._input_dtype, torch.uint8)
                    self.assertEqual(stats['sums'].dtype, torch.int64)
                    self.assertEqual((stats['sums'].item(), stats['counts'].item(), stats['n']), (0, 0, 0))
                else:
                    for _ in range(2):
                        with self.assertRaisesRegex(ValueError, '255\\*n'):
                            model.accumulate(empty)
                        self.assertIsNone(model._input_dtype)
                        self.assertIsNone(model._cast_dtype)
                        self.assertIsNone(model.quantizer)
                        self.assertIs(model._batch_stats, before)
                        self.assertFalse(model._failed)
            model = QuantizedEmeans(1, 1, **args)

        # Actual schema-allocation failure poisons; host schema checks above do not.
        model.begin(2, initial)
        allocate = torch.Tensor.new_empty

        def failed_allocation(tensor, *args, **kwargs):
            allocate(tensor, *args, **kwargs)
            raise RuntimeError('injected statistics allocation failure')

        with mock.patch.object(torch.Tensor, 'new_empty', failed_allocation):
            with self.assertRaisesRegex(RuntimeError, 'injected statistics allocation'):
                model.accumulate(torch.empty((0, 1), dtype=torch.uint8, device='cuda'))
        self.assertTrue(model._failed)
        with self.assertRaises(RuntimeError):
            model.accumulate(torch.empty((0, 1), dtype=torch.uint8, device='cuda'))
        model = QuantizedEmeans(1, 1, **args)
        model.begin(2, initial)
        model.update(model.accumulate(torch.full((2, 1), 255, dtype=torch.uint8, device='cuda')))
        model.end_epoch()
        self.assertEqual(model.finalize().item(), 255.)

    def test_explicit_fp8_calibration_and_scope(self):
        q = Fp8Quantizer(1)
        with self.assertRaises(RuntimeError):
            q.compute_codes(torch.zeros((1, 1)))
        sample = torch.tensor([[0.], [2.], [10.], [12.]])
        q.train(sample)
        self.assertTrue(q.is_trained)
        self.assertEqual(q.code_size, 1)
        self.assertEqual((q.scale, q.decision), (8., "small_sample_centered"))
        self.assertIs(q.to("cpu"), q)
        torch.testing.assert_close(q.decode(q.compute_codes(sample)), sample)
        self.assertEqual(q.compute_codes(sample[:0]).shape, (0, 1))
        with self.assertRaises(ValueError):
            q.validate(torch.tensor([[float("nan")]]))

        for n in (17, 2047, 2048, 3072):
            with self.subTest(rows=n):
                zero = torch.zeros(n, 3)
                fitted = Fp8Quantizer(3)
                fitted.train(zero)
                self.assertEqual(fitted.scale, 1.)
                self.assertEqual(fitted.code_size, 3)
                self.assertIsInstance(fitted.fit_rows, int)
                self.assertTrue(0 < fitted.fit_rows <= n)
                self.assertEqual(fitted.scale, 2. ** fitted.exponent)
                if n < 2048:
                    self.assertEqual(fitted.decision, "small_sample_centered")
                    self.assertIsNone(fitted.plain_excess)
                    self.assertIsNone(fitted.centered_excess)
                else:
                    self.assertEqual(fitted.decision, "uncentered_near_parity")
                    self.assertEqual((fitted.plain_excess, fitted.centered_excess), (0., 0.))
                self.assertEqual(fitted.decode(fitted.compute_codes(zero[:0])).shape, (0, 3))
                with self.assertRaises(ValueError):
                    fitted.validate(torch.zeros(1, 2))
                with self.assertRaises(TypeError):
                    fitted.train(torch.zeros(1, 3, dtype=torch.int32))
                self.assertFalse(fitted.is_trained)
                with self.assertRaises(RuntimeError):
                    fitted.decode(torch.zeros(1, 3))
        for bad in (torch.tensor([[float("nan")]]), torch.tensor([[float("inf")]]),
                    torch.tensor([[1.e-40], [-1.e-40]]), torch.empty(0, 1)):
            q.train(sample)
            with self.assertRaises(ValueError):
                q.train(bad)
            self.assertFalse(q.is_trained)

    def test_fp8_zero_reference_sse_selection(self):
        # The first2048 rows are queries and the last1024 are probe centroids.
        # Plain E4M3 collapses both values to32 and incurs SSE1/64; centering
        # preserves them as -32/+32 with zero SSE.  A zero denominator must
        # therefore distinguish the positive-error candidate from parity.
        values = torch.tensor([1., 257. / 256.])
        collapse = values.repeat(1536).reshape(-1, 1)
        selected = Fp8Quantizer(1)
        selected.train(collapse)
        self.assertEqual((selected.centered, selected.decision),
                         (True, "centered_nonpositive_excess"))
        self.assertEqual((selected.plain_excess, selected.centered_excess),
                         (1., 0.))

        parity = Fp8Quantizer(3)
        parity.train(torch.zeros(3072, 3))
        self.assertEqual((parity.centered, parity.decision),
                         (False, "uncentered_near_parity"))
        self.assertEqual((parity.plain_excess, parity.centered_excess),
                         (0., 0.))

        positive = Fp8Quantizer(4)
        positive.train(torch.randn(
            2048, 4, generator=torch.Generator().manual_seed(7)))
        self.assertEqual((positive.centered, positive.decision),
                         (False, "uncentered_insufficient_gain;both_above_quality_gate"))
        self.assertGreater(positive.plain_excess, 0.)
        self.assertGreater(positive.centered_excess, 0.)

    def test_fp8_positive_reference_selector_and_explicit_validation(self):
        x = torch.randn(2048, 4, generator=torch.Generator().manual_seed(7))
        quantizers = []
        for scale in (1., 2. ** -60):
            q = Fp8Quantizer(4)
            q.train(x * scale)
            quantizers.append(q)
            self.assertTrue(0 < q.fit_rows <= len(x))
            self.assertTrue(np.isfinite(q.sample_peak))
            self.assertGreater(q.scale, 0.)
            q.validate(x * scale)
            with self.assertRaises(ValueError):
                q.validate(torch.full((1, 4), float("inf")))
        a, b = quantizers
        self.assertEqual(a.decision, b.decision)
        self.assertEqual(a.centered, b.centered)
        self.assertEqual(a.plain_excess, b.plain_excess)
        self.assertEqual(a.centered_excess, b.centered_excess)
        self.assertEqual(b.exponent - a.exponent, 60)
        shifted = Fp8Quantizer(4)
        shifted.train(x + torch.tensor([1.e4, -2.e4, 3.e4, -4.e4]))
        self.assertTrue(shifted.centered)
        plain = Fp8Quantizer(4)
        plain.train(torch.randn(2048, 4, generator=torch.Generator().manual_seed(4)))
        self.assertFalse(plain.centered)
        with self.assertRaises(ValueError):
            plain.validate(torch.full((1, 4), 1.e20))
        with mock.patch.object(torch, "float8_e4m3fn", None):
            with self.assertRaisesRegex(RuntimeError, "float8_e4m3fn"):
                Fp8Quantizer(1).train(torch.zeros(2, 1))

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

    @unittest.skipUnless(
        torch.cuda.is_available()
        and getattr(torch.version, "hip", None) is None
        and torch.cuda.get_device_capability() in ((9, 0), (10, 0), (10, 3))
        and importlib.util.find_spec("triton") is not None,
        "qualified FP8 CUDA required",
    )
    def test_fp8_long_positive_selected_distances(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                d = 4096
                base = (torch.arange(d, device='cuda') % 251).float()
                x = torch.stack((base, base + 32, base + 40))
                q = Fp8Quantizer(d)
                q.train(torch.stack((torch.full_like(base, -128), torch.full_like(base, 128))))
                codes = q.compute_codes(x)
                for k in (2, 1024):
                    initial = (base + 96).repeat(k, 1)
                    initial[:2] = x[:2]
                    operands = q.decode(q.compute_codes(initial)).double()
                    oracle = (q.decode(codes).double()[:, None] - operands[None]).square().sum(2)
                    for rows in (codes, x):
                        with self.subTest(k=k, native=rows is codes):
                            model = self._known_centroids(
                                initial,
                                model_class=QuantizedEmeans,
                                quantizer=q,
                                assignment_backend=backend,
                            )
                            distance, labels = model.assign(rows)
                            torch.testing.assert_close(labels, oracle.argmin(1))
                            chosen = oracle.gather(1, labels[:, None]).flatten()
                            torch.testing.assert_close(distance.double(), chosen, rtol=2e-6, atol=1e-3)
                            self.assertEqual(distance[:2].tolist(), [0., 0.])

    @unittest.skipUnless(FP8_CUDA, "qualified FP8 CUDA required")
    def test_fp8_matched_norm_ragged_integer_and_allowed_ties(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                rows = torch.tensor([[-8.5485334, .5754005, 5.9468751]], device="cuda")
                centroids = torch.tensor([[1.3439447, -6.8812032, 5.9468989],
                                         [1.6238794, -.7164297, -.9630429]], device="cuda")
                xq, cq = rows.to(torch.float8_e4m3fn).float(), centroids.to(torch.float8_e4m3fn).float()
                self.assertEqual(((xq[:, None] - cq).square().sum(2)).argmin(1).item(), 1)
                wrong = centroids.square().sum(1)[None] - 2 * xq @ cq.T
                self.assertEqual(wrong.argmin(1).item(), 0)
                model = self._known_centroids(
                    centroids,
                    model_class=QuantizedEmeans,
                    assignment_backend=backend,
                )
                self.assertEqual(model.assign(xq.to(torch.float8_e4m3fn))[1].item(), 1)
                for n, k, d in ((3, 7, 17), (17, 8065, 65), (65, 513, 129), (3, 4232, 512)):
                    with self.subTest(n=n, k=k, d=d):
                        g = torch.Generator(device="cuda").manual_seed(n + k + d)
                        c = torch.randint(-4, 5, (k, d), generator=g, device="cuda").float()
                        x = torch.randint(-4, 5, (n, d), generator=g, device="cuda").float()
                        # Integer products/sums here are far below the FP32 exact bound.
                        oracle = (x.double()[:, None] - c.double()).square().sum(2)
                        m = self._known_centroids(
                            c,
                            model_class=QuantizedEmeans,
                            assignment_backend=backend,
                        )
                        distance, labels = m.assign(x.to(torch.float8_e4m3fn))
                        torch.testing.assert_close(labels, oracle.argmin(1), rtol=0, atol=0)
                        torch.testing.assert_close(distance.double(), oracle.min(1).values, rtol=0, atol=0)
                        tied = self._known_centroids(
                            torch.zeros_like(c),
                            model_class=QuantizedEmeans,
                            assignment_backend=backend,
                        )
                        self.assertTrue(torch.equal(tied.assign(torch.zeros_like(x).to(torch.float8_e4m3fn))[1],
                                                    torch.zeros(n, dtype=torch.int64, device="cuda")))
                d = 4096
                x = (torch.arange(d, device="cuda") % 31 + 128).to(torch.float8_e4m3fn)
                c = x.float().repeat(3, 1)
                c[0, 0] += 16
                c[1, 1] += 16
                c[2] += 64
                m = self._known_centroids(
                    c,
                    model_class=QuantizedEmeans,
                    assignment_backend=backend,
                )
                distance, labels = m.assign(x[None])
                self.assertIn(labels.item(), (0, 1))
                selected = (x.double() - c.to(torch.float8_e4m3fn).double()[labels.item()]).square().sum()
                torch.testing.assert_close(distance.double()[0], selected, rtol=2e-6, atol=1e-6)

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
    def test_fp8_ldexp_scaling_and_finite_decoded_neighbor(self):
        from faiss.contrib.e_means.quantizer_fp8 import separate_splits

        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                for exponent, expected in ((75, 2. ** -148), (-100, 0.)):
                    peak = 2. ** (5 - exponent)
                    q = Fp8Quantizer(1)
                    q.train(torch.tensor([[-peak], [peak]], device="cuda"))
                    self.assertEqual(q.exponent, exponent)
                    encoded = 0. if exponent == -100 else 2.
                    codes = torch.tensor([[encoded]], device="cuda").to(torch.float8_e4m3fn)
                    m = QuantizedEmeans(
                        1,
                        1,
                        nepochs=1,
                        batch_size=1,
                        alpha0=1.0,
                        quantizer=q,
                        assignment_backend=backend,
                    )
                    m.begin(1, torch.zeros(1, 1, device="cuda"))
                    stats = m.accumulate(codes)
                    self.assertEqual(stats['objective'].item(), expected)
                    m.update(stats)
                    m.end_epoch()
                    m.finalize()
                    self.assertEqual(m.assign(codes)[0].item(), 0.)
        donor = torch.tensor([[0., 0.], [1., 2.], [-1., 3.], [448., 1.]], device="cuda")
        child = donor.clone()
        saved = donor.clone()
        separate_splits(donor, child, None)
        torch.testing.assert_close(child[:, 0], torch.tensor([2. ** -9, 1.125, -.9375, 416.], device="cuda"), rtol=0, atol=0)
        torch.testing.assert_close(child[:, 1:], saved[:, 1:], rtol=0, atol=0)
        ordinary = saved + 10
        separate_splits(donor, ordinary, None)
        torch.testing.assert_close(ordinary, saved + 10, rtol=0, atol=0)
        q = Fp8Quantizer(2)
        q.train(torch.tensor([[0., -2.], [2., 2.]], device="cuda"))
        donor = saved / q.scale + q.shift
        child = donor.clone()
        untouched = child[:, 1:].clone()
        separate_splits(donor, child, q)
        torch.testing.assert_close(q.compute_codes(child).float()[:, 0],
                                   torch.tensor([2. ** -9, 1.125, -.9375, 416.], device="cuda"), rtol=0, atol=0)
        torch.testing.assert_close(child[:, 1:], untouched, rtol=0, atol=0)
        maximum = torch.finfo(torch.float32).max
        q = Fp8Quantizer(1)
        q.train(torch.tensor([[-.97 * maximum], [.97 * maximum]], device="cuda"))
        self.assertEqual(q.exponent, -123)
        donor = torch.tensor([[.97 * maximum * (1 - 1.e-4)]], device="cuda")
        child = torch.tensor([[.97 * maximum * (1 + 1.e-4)]], device="cuda")
        saved = child.clone()
        torch.testing.assert_close(q.compute_codes(donor).float(), q.compute_codes(child).float(), rtol=0, atol=0)
        separate_splits(donor, child, q)
        torch.testing.assert_close(child, saved, rtol=0, atol=0)

        # Compare mass-rule model writes with the stock represented-row
        # primitive. Cost revival also applies Gaussian axis arithmetic.
        code_rows = torch.tensor([[0., -0.], [0., 1.0625], [-1., 3.], [448., 1.]], device='cuda')
        for kind in ('raw', 'plain', 'centered', 'tiny'):
            q = None
            if kind != 'raw':
                sample = torch.tensor([[-.5, -.5], [.5, .5]])
                if kind == 'centered':
                    sample = sample + 10
                elif kind == 'tiny':
                    sample = sample * 2. ** -121
                q = Fp8Quantizer(2)
                q.train(sample if kind == 'centered' else sample.repeat(1024, 1))
                q.to('cuda')
                self.assertEqual(q.centered, kind == 'centered')
            donors = code_rows if q is None else q.decode(code_rows)
            for backend in self._fp8_backends():
                with self.subTest(model_writer=kind, backend=backend):
                    initial = torch.cat((donors, donors, donors[:1]))
                    model = QuantizedEmeans(
                        2,
                        9,
                        nepochs=1,
                        batch_size=9,
                        alpha0=0.5,
                        quantizer=q,
                        assignment_backend=backend,
                        unused_threshold=0,
                    )
                    model.begin(9, initial)
                    model.accumulate(code_rows[:0].to(torch.float8_e4m3fn))
                    model._usage.fill_(8)
                    low, high = donors.clone(), donors.clone()  # U = 0: copies start at the donor.
                    separate_splits(low, high, q)
                    expected = torch.cat((low, high, donors[:1]))
                    source = torch.arange(4, device='cuda', dtype=torch.int64)
                    self.assertEqual(model._apply_splits(source, source + 4), 4)
                    torch.testing.assert_close(model._centroids.view(torch.int32),
                                               expected.view(torch.int32), rtol=0, atol=0)
                    torch.testing.assert_close(model._usage,
                                               donors.new_tensor([4.] * 8 + [8.]), rtol=0, atol=0)
                    del model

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
                        self.assertIsNone(cost._unused_threshold)
                        saved_centroids = cost._centroids.clone()
                        saved_usage = cost._usage.clone()
                        supplied = torch.zeros(2, 3, device="cuda")
                        supplied[0] = initial[0] * 3
                        manual = dict(sums=supplied,
                                      counts=torch.tensor([3., 0.], device="cuda"),
                                      objective=torch.zeros((), device="cuda", dtype=torch.float64), n=3)
                        with self.assertRaisesRegex(ValueError, "this model's accumulate"):
                            cost.update(manual)
                        torch.testing.assert_close(cost._centroids, saved_centroids, rtol=0, atol=0)
                        torch.testing.assert_close(cost._usage, saved_usage, rtol=0, atol=0)
                        raw = QuantizedEmeans(3, 2, unused_threshold=0, **args)
                        raw.begin(7, initial)
                        empty = raw.accumulate(codes[:0])
                        self.assertEqual(empty["n"], 0)
                        # Consume the empty pending contribution using a prescribed
                        # three-copy contribution at its represented first centroid.
                        raw.update(manual)
                        if not calibrated:
                            pass
                        else:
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
    def test_fp8_finite_warm_updates_and_real_range_rejection(self):
        for backend in self._fp8_backends():
            with self.subTest(backend=backend):
                from faiss.contrib.e_means.quantizer_fp8 import separate_splits

                x = torch.tensor([[-1., -1.], [1., 1.]], device="cuda")
                q = Fp8Quantizer(2)
                q.train(x)
                for route in ("raw", "codes", "floating"):
                    with self.subTest(route=route):
                        selected = None if route == "raw" else q
                        batch = x if route == "floating" else q.compute_codes(x)
                        initial = q.compute_codes(x).float() if route == "raw" else x
                        m = QuantizedEmeans(
                            2,
                            2,
                            nepochs=1,
                            batch_size=2,
                            alpha0=0.5,
                            quantizer=selected,
                            assignment_backend=backend,
                            unused_threshold=0.1,
                        )
                        m.begin(2, initial)
                        m.update(m.accumulate(batch))
                        m = QuantizedEmeans(
                            2,
                            2,
                            nepochs=1,
                            batch_size=2,
                            alpha0=0.5,
                            quantizer=selected,
                            assignment_backend=backend,
                            unused_threshold=0.1,
                        )
                        m.begin(4, initial)
                        m.update(m.accumulate(batch))
                        donor = torch.zeros(1, 2, device="cuda")
                        child = donor.clone()
                        torch.cuda.synchronize()
                        previous = torch.cuda.get_sync_debug_mode()
                        try:
                            torch.cuda.set_sync_debug_mode("error")
                            m.update(m.accumulate(batch))
                            separate_splits(donor, child, selected)
                        finally:
                            torch.cuda.set_sync_debug_mode(previous)
                        self.assertTrue(bool((child != donor).any()))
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
                large = torch.full((10, 1), 1.e7, device="cuda")
                q.train(large)
                m = QuantizedEmeans(
                    1,
                    2,
                    nepochs=1,
                    batch_size=2,
                    alpha0=0.05,
                    quantizer=q,
                    assignment_backend=backend,
                    unused_threshold=0.1,
                )
                m.begin(10, torch.tensor([[1.e7], [1.e7 + 400]], device="cuda"))
                m.accumulate(q.compute_codes(large[:0]))
                # Identical rows give U = 0; a long axis moves one copy beyond the codec's range.
                m._removal_stats[0, 0] = 1.e14
                m._apply_splits(torch.tensor([0], device="cuda"), torch.tensor([1], device="cuda"))
                with self.assertRaisesRegex(ValueError, "representable range"):
                    m._epoch_totals()
                self.assertEqual(m.n_splits, 1)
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
        model._input_dtype = torch.bfloat16  # Represents a completed BF16 run.
        with mock.patch.object(torch_backend, '_get_triton_assign_rows', side_effect=AssertionError("CPU probed Triton")), \
                mock.patch.object(torch_backend, '_get_cute_functions', side_effect=AssertionError("CPU probed CuTe")):
            distance, labels = model.assign(rows)
        torch.testing.assert_close(distance, torch.ones(4), rtol=0, atol=0)
        torch.testing.assert_close(labels, torch.tensor([0, 0, 1, 1]), rtol=0, atol=0)
        self.assertIs(model.centroids, centroids)
        self.assertIs(model.assignments, captured)
        self.assertEqual(model.recipe, recipe)
        self.assertEqual(model._input_dtype, torch.bfloat16)
        self.assertEqual(model.assignment_recipe['representation'], 'float32')
        self.assertEqual(model.assignment_recipe['assignment_backend'], 'native')

    def test_auto_metadata_preference_and_no_encoded_fallback(self):
        from types import SimpleNamespace

        # Actual metadata selection and requirement boundaries; no GPU launch.
        check_cute = mock.Mock()
        with mock.patch.object(torch.version, 'hip', None), \
                mock.patch.object(torch.cuda, 'get_device_capability', return_value=(9, 0)), \
                mock.patch.object(torch_backend, '_get_cute_functions',
                                  return_value=(None, None, check_cute)), \
                mock.patch.object(torch_backend, '_get_triton_assign_rows', return_value=object()) as triton:
            for dtype, quantizer, expected in (
                    (torch.bfloat16, None, 'cute'), (torch.float32, None, 'triton'),
                    (torch.float16, None, 'triton'),
                    (torch.float32, CastQuantizer(1, torch.bfloat16), 'cute')):
                with self.subTest(dtype=dtype, explicit_codec=quantizer is not None):
                    model = QuantizedEmeans(1, 2, quantizer=quantizer)
                    rows = SimpleNamespace(device=torch.device('cuda:7'), dtype=dtype)
                    model._resolve_input_dtype(rows)
                    model._resolve_assignment_backend(rows)
                    self.assertEqual(model._assignment_backend, expected)
                    self.assertEqual(model.assignment_backend, 'auto')
                    calls = (triton.call_count, check_cute.call_count)
                    model._resolve_assignment_backend(rows)
                    self.assertEqual((triton.call_count, check_cute.call_count), calls)
            for error in (ImportError('required CuTe unavailable'), RuntimeError('broken CuTe API')):
                check_cute.side_effect = error
                rows = SimpleNamespace(device=torch.device('cuda:7'), dtype=torch.bfloat16)
                model = QuantizedEmeans(1, 2, quantizer=None)
                model._resolve_input_dtype(rows)
                calls = triton.call_count
                with self.assertRaises(type(error)) as observed:
                    model._resolve_assignment_backend(rows)
                self.assertIs(observed.exception, error)
                self.assertIsNone(model._resolved_assignment_backend)
                self.assertEqual(triton.call_count, calls)  # No backend downgrade.
            check_cute.side_effect = None
            triton.side_effect = ImportError('optional dependency unavailable')
            for dtype in (torch.float32, torch.int8, torch.uint8, torch.float8_e4m3fn):
                with self.subTest(required_triton=dtype):
                    rows = SimpleNamespace(device=torch.device('cuda:7'), dtype=dtype)
                    model = QuantizedEmeans(1, 2, quantizer=None)
                    model._resolve_input_dtype(rows)
                    with self.assertRaises(ImportError):
                        model._resolve_assignment_backend(rows)
                    self.assertIsNone(model._resolved_assignment_backend)

    def test_assign_runtime_failure_is_not_retried(self):
        model = Emeans(1, 1)
        model.centroids = torch.zeros((1, 1))
        with mock.patch.object(model, '_assign_rows', side_effect=RuntimeError('selected runtime fault')) as selected:
            with self.assertRaisesRegex(RuntimeError, 'selected runtime fault'):
                model.assign(torch.zeros((2, 1)))
        self.assertEqual(selected.call_count, 1)
        self.assertIsNone(model.assignment_recipe)

    def test_auto_new_begin_and_typed_empty_fix_run_metadata(self):
        model = Emeans(1, 2, nepochs=1, batch_size=4, alpha0=.5)
        model.begin(4, torch.tensor([[0.], [10.]]))
        self.assertIsNone(model._resolved_assignment_backend)
        model.accumulate(torch.empty((0, 1)))
        self.assertEqual(model._assignment_backend, 'native')
        self.assertEqual(model.recipe['assignment_backend'], 'native')
        self.assertEqual(model.recipe['assignment_backend_requested'], 'auto')
        self.assertEqual(model._input_dtype, torch.float32)
        self.assertEqual(model._step, 0)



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
        assert balanced.recipe is None and not balanced._failed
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
            assert balanced._batch_state is None and not balanced._failed
            assert balanced._input_dtype is None
        else:
            raise AssertionError("broken selected helper silently fell back")
'''
        subprocess.run([sys.executable, "-c", script, str(Path(e_means.__file__).resolve())],
                       check=True, timeout=60)

    @unittest.skipUnless(importlib.util.find_spec('triton') is not None, 'Triton package required')
    def test_selected_descriptor_interface_and_unselected_full_d(self):
        from types import SimpleNamespace
        from faiss.contrib.e_means import triton_assignment as backend

        initialized = torch.cuda.is_initialized()
        rows = torch.empty((8192, 256), dtype=torch.bfloat16)
        centroids = torch.empty((128, 256), dtype=torch.bfloat16)
        kernel = mock.MagicMock()
        with mock.patch.object(torch.cuda, 'get_device_capability', return_value=(9, 0)), \
             mock.patch.object(backend, '_assign_kernel', kernel):
            for api in (None, SimpleNamespace(from_tensor=None)):
                with mock.patch.object(backend, 'TensorDescriptor', api), self.assertRaises(ImportError):
                    backend._launch_assignment(rows, centroids, None, None, None, False)
                kernel.__getitem__.assert_not_called()
            made = []

            def descriptor(tensor, block):
                made.append((tensor, block))
                return object()

            with mock.patch.object(backend, 'TensorDescriptor', SimpleNamespace(from_tensor=descriptor)):
                backend._launch_assignment(rows, centroids, None, None, None, False)
            self.assertEqual(len(made), 2)
            self.assertEqual(kernel.__getitem__.return_value.call_count, 1)
            kernel.reset_mock()
            with mock.patch.object(backend, 'TensorDescriptor', None), \
                 mock.patch.object(backend, '_full_d_config',
                                   return_value=backend._FULL_D_CONFIG):
                backend._launch_assignment(rows[:, :96], centroids[:, :96], None, None, None, False)
            self.assertEqual(kernel.__getitem__.return_value.call_count, 1)
            self.assertNotIn('x_desc', kernel.__getitem__.return_value.call_args.kwargs)
        self.assertEqual(torch.cuda.is_initialized(), initialized)

    @unittest.skipUnless(importlib.util.find_spec('triton') is not None, 'Triton package required')
    def test_scaled_fp8_split_requires_selected_ldexp(self):
        from contextlib import nullcontext
        from faiss.contrib.e_means import triton_assignment as backend

        q = Fp8Quantizer(1)
        q.train(torch.tensor([[-.5], [.5]]).repeat(1024, 1))
        self.assertFalse(q.centered)
        centroids, usage = torch.zeros((2, 1)), torch.ones(2)
        kernel = mock.MagicMock()
        with mock.patch.object(backend, '_fp8_libdevice', None), \
             mock.patch.object(torch.Tensor, 'is_cuda', new_callable=mock.PropertyMock, return_value=True), \
             mock.patch.object(backend, '_write_float_splits_kernel', kernel):
            with self.assertRaises(ImportError):
                backend._write_float_splits(centroids, usage, [0], [1], torch.float8_e4m3fn, quantizer=q)
            kernel.__getitem__.assert_not_called()
            # Raw FP8 uses no scale conversion and must not require ldexp.
            with mock.patch.object(torch.cuda, 'device', return_value=nullcontext()):
                self.assertTrue(backend._write_float_splits(
                    centroids, usage, [0], [1], torch.float8_e4m3fn))
            self.assertEqual(kernel.__getitem__.return_value.call_count, 1)

    @unittest.skipUnless(INT8_CUDA and torch.cuda.get_device_capability() == (9, 0),
                         'INT8 descriptor execution requires SM90')
    def test_int8_descriptor_requires_api_before_staging(self):
        from faiss.contrib.e_means import triton_assignment as backend

        for d in (257, 272):
            with self.subTest(d=d):
                rows = torch.zeros((2, d), dtype=torch.int8, device='cuda')
                centroids, norms = backend.prepare_int8_centroids(
                    torch.zeros((128, d), device='cuda'), 'int8')
                stage = mock.MagicMock()
                with mock.patch.object(backend, 'TensorDescriptor', None), \
                     mock.patch.object(backend, '_stage_int8_rows_kernel', stage), \
                     self.assertRaises(ImportError):
                    backend.assign_int8_rows(rows, centroids, norms, 'int8')
                stage.__getitem__.assert_not_called()
                distance, labels = backend.assign_int8_rows(rows, centroids, norms, 'int8')
                torch.testing.assert_close(distance, torch.zeros_like(distance), rtol=0, atol=0)
                torch.testing.assert_close(labels, torch.zeros_like(labels), rtol=0, atol=0)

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
    def test_triton_second_output_metadata_rejects_before_launch(self):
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
                with mock.patch.object(backend, '_pad_columns', side_effect=AssertionError('invalid output reached padding')) as pad, \
                     mock.patch.object(backend, '_launch_assignment', side_effect=AssertionError('invalid output reached launch')) as launch, \
                     self.assertRaisesRegex(error, 'second output'):
                    backend.assign_rows(rows, centers, norms, second_out=second)
                pad.assert_not_called()
                launch.assert_not_called()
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
                    pointer = second.data_ptr()
                    distance, labels = assign_rows(rows, centers, norms, spherical=mode == 'spherical',
                                                   return_score=mode == 'score', second_out=second)
                    torch.testing.assert_close(distance.double(), truth.min(1).values, rtol=0, atol=0)
                    torch.testing.assert_close(labels, truth.argmin(1), rtol=0, atol=0)
                    torch.testing.assert_close(second.double(), truth.max(1).values, rtol=0, atol=0)
                    self.assertEqual(second.data_ptr(), pointer)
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

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_triton_long_segment_sums_poisoned_partials(self):
        from faiss.contrib.e_means import triton_assignment as backend

        pieces = backend._pieces

        def poisoned_pieces(*args):
            result = pieces(*args)
            result[1].fill_(poison)
            return result

        for d, dtype in ((1024, torch.float32), (2048, torch.bfloat16)):
            base, labels = self._long_segment_fixture(d, dtype)
            for trial in range(8):
                with self.subTest(d=d, dtype=dtype, trial=trial):
                    # Current rows and scratch differ from the preceding call.
                    rows = (base * (-1 if trial % 2 else 1) + (trial % 4) / 8).to(dtype)
                    poison = float('nan') if trial % 2 == 0 else 1e20
                    stats = torch.full((5, d + 1), .25, device='cuda')
                    expected = stats.double()
                    for j in range(5):
                        selected = rows[labels == j].double()
                        expected[j, :d] += selected.sum(0)
                        expected[j, d] += len(selected)
                    with mock.patch.object(backend, '_pieces', side_effect=poisoned_pieces) as scratch:
                        self.assertIs(backend.accumulate_segments(rows, labels, stats), True)
                    scratch.assert_called_once()
                    # Dyadic bounded data has exact FP32 sums in any reduction order.
                    torch.testing.assert_close(stats.double(), expected, rtol=0, atol=0)

    def _long_segment_fixture(self, d, dtype):
        # Three long segments start/end within pieces; also a short and an empty one.
        counts = torch.tensor([10003, 15017, 7711, 37, 0], device='cuda')
        labels = torch.repeat_interleave(torch.arange(5, device='cuda'), counts).roll(257)
        row = (torch.arange(len(labels), device='cuda') % 5 - 2).float()
        col = (torch.arange(d, device='cuda') % 5 - 2).float()
        return ((row[:, None] + col[None, :]) / 8).to(dtype), labels

    @unittest.skipUnless(TRITON_GPU and not torch.version.hip, "NVIDIA Triton required for removal arithmetic")
    def test_triton_long_segment_removal_poisoned_partials(self):
        from faiss.contrib.e_means import triton_assignment as backend

        pieces = backend._pieces

        def poisoned_pieces(*args):
            result = pieces(*args)
            result[1].fill_(poison)
            return result

        for d in (512, 1024):  # Production removal launches use two and four warps.
            base, labels = self._long_segment_fixture(d, torch.float32)
            centers = (torch.arange(5, device='cuda').float()[:, None] / 8).expand(5, d).contiguous()
            for ema in (False, True):
                for trial in range(8):
                    with self.subTest(d=d, ema=ema, trial=trial):
                        rows = base * (-1 if trial % 2 else 1) + (trial % 4) / 8
                        poison = float('nan') if trial % 2 == 0 else 1e20
                        distance = (torch.arange(len(rows), device='cuda') % 3).float() / 8
                        second = distance + (trial + 1) / 8
                        axes = torch.zeros((5, d), device='cuda')
                        axes[:, 0] = 1
                        before_axes = axes.clone()
                        stats = torch.full((5, d + 1), .25, device='cuda')
                        removal = torch.full_like(stats, 0 if ema else .5)
                        state = torch.full_like(stats, .5)
                        expected_stats = stats.double()
                        batch = torch.zeros((5, d + 1), dtype=torch.float64, device='cuda')
                        for j in range(5):
                            mask = labels == j
                            selected = rows[mask].double()
                            expected_stats[j, :d] += selected.sum(0)
                            expected_stats[j, d] += len(selected)
                            y = selected - centers[j].double()
                            # With axis e0, the independent FP64 Oja oracle is y0*y.
                            batch[j, :d] = (y[:, :1] * y).sum(0)
                            batch[j, d] = (second[mask].double() - distance[mask].double()).sum()
                        expected_removal = state.double() * .75 + batch * .25 if ema else removal.double() + batch
                        with mock.patch.object(backend, '_pieces', side_effect=poisoned_pieces) as scratch:
                            result = backend.accumulate_removal(
                                rows, labels, stats, distance, second, axes, centers, removal,
                                ema=(state, .25, .75) if ema else None,
                            )
                        scratch.assert_called_once()
                        self.assertEqual(result, 'folded' if ema else True)
                        torch.testing.assert_close(stats.double(), expected_stats, rtol=0, atol=0)
                        torch.testing.assert_close((state if ema else removal).double(), expected_removal, rtol=0, atol=0)
                        if ema:
                            torch.testing.assert_close(removal, torch.zeros_like(removal), rtol=0, atol=0)
                            direction = expected_removal[:, :d]
                            expected_axes = (direction / direction.norm(dim=1, keepdim=True)).float()
                            torch.testing.assert_close(axes, expected_axes, rtol=1e-6, atol=1e-7)
                        else:
                            torch.testing.assert_close(axes, before_axes, rtol=0, atol=0)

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

    @unittest.skipUnless(TRITON_GPU and not torch.version.hip, "Triton NVIDIA GPU required")
    def test_triton_external_statistics_split_writer(self):
        from faiss.contrib.e_means import triton_assignment

        objective = torch.zeros((), device="cuda", dtype=torch.float64)
        # Same bounded donor/seed/represented arithmetic on one device; this
        # compares the real split writer, not an arbitrary floating trajectory.
        dtypes = (None,) + ((torch.bfloat16,) if torch.cuda.get_device_capability() >= (8, 0) else ())
        for dtype in dtypes:
            with self.subTest(writer_dtype=dtype):
                models = [
                    QuantizedEmeans(
                        1,
                        3,
                        nepochs=1,
                        batch_size=10,
                        alpha0=0.5,
                        seed=7,
                        assignment_backend=backend,
                        quantizer=None,
                        unused_threshold=0.1,
                    )
                    for backend in ("native", "triton")
                ]
                written = []
                write = triton_assignment._write_float_splits

                def observed_write(*args, **kwargs):
                    result = write(*args, **kwargs)
                    self.assertTrue(result)
                    written.append(True)
                    return result

                for model in models:
                    model.begin(50, torch.tensor([[0.], [10.], [30.]], device="cuda"))
                    # Resolve the requested backend before caller-made updates.
                    model.accumulate(torch.empty((0, 1), device="cuda", dtype=dtype or torch.float32))
                    with mock.patch.object(triton_assignment, "_write_float_splits", observed_write):
                        for _ in range(5):
                            model.update(dict(sums=torch.tensor([[0.], [0.], [300.]], device="cuda"),
                                              counts=torch.tensor([0., 0., 10.], device="cuda"), objective=objective, n=10))
                    self.assertGreater(model.n_splits, 0)
                self.assertTrue(written, "Triton split writer must execute for this representation")
                torch.testing.assert_close(models[0]._centroids, models[1]._centroids, rtol=0, atol=0)
                torch.testing.assert_close(models[0]._usage, models[1]._usage, rtol=0, atol=0)
                for model in models:
                    model.end_epoch()
                    model.finalize()

    @unittest.skipUnless(TRITON_BF16, "BF16 Triton GPU required")
    def test_triton_warmed_streaming_workspace(self):
        for k, seed in ((4097, 321), (16384, 654)):
            with self.subTest(k=k):
                generator = torch.Generator(device="cuda").manual_seed(seed)
                rows = torch.randn(512, 17, generator=generator, device="cuda").bfloat16()
                centroids = torch.randn(k, 17, generator=generator, device="cuda")
                model = self._known_centroids(centroids, assignment_backend="triton")
                warm = model.assign(rows)  # Inputs, conversion and compile outside measurement.
                torch.cuda.synchronize()
                del warm
                before = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                distance, labels = model.assign(rows)
                torch.cuda.synchronize()
                extra = torch.cuda.max_memory_allocated()-before
                self.assertEqual(distance.shape, (512,))
                self.assertEqual(labels.shape, (512,))
                self.assertLess(extra, 512*k*4//4)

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
                    maximum = torch.finfo(dtype).max
                    donor = torch.tensor([[0., 0.], [1., 1.], [1., 2.], [maximum, 0.]], device="cuda")
                    child = torch.tensor([[0., 0.], [1.0001, 0.9999], [2., 1.], [maximum, 0.]], device="cuda")
                    ordinary = child[2].clone()
                    previous = torch.cuda.get_sync_debug_mode()
                    try:
                        torch.cuda.set_sync_debug_mode("error")
                        e_means._separate_splits(donor, child, dtype)
                    finally:
                        torch.cuda.set_sync_debug_mode(previous)
                    self.assertFalse(bool((donor.to(dtype) == child.to(dtype)).all(1).any()))
                    torch.testing.assert_close(child[2], ordinary, rtol=0, atol=0)
                    self.assertLess(float(child[3, 0]), maximum)
                    torch.testing.assert_close(child[:2, 1], torch.tensor([0., 0.9999], device="cuda"), rtol=0, atol=0)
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
            model._removal_stats[0, 0] = 1e6
            centroids, usage = model._centroids.clone(), model._usage.clone()
            with self.assertRaisesRegex(ValueError, "65504"):
                model._apply_splits(torch.tensor([0], device="cuda"), torch.tensor([1], device="cuda"))
            torch.testing.assert_close(model._centroids, centroids, rtol=0, atol=0)
            torch.testing.assert_close(model._usage, usage, rtol=0, atol=0)
            self.assertEqual(model.n_splits, 0)
            rows = torch.zeros((2, 2), device="cuda", dtype=torch.bfloat16)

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
        from faiss.contrib.e_means import NumpyEmeans

        reference = NumpyEmeans(6, 4, **args)
        reference.train(rows, centers)
        for backend, array in self.reference_arrays():
            with self.subTest(backend=backend):
                model = QuantizedEmeans(6, 4, quantizer=None, assignment_backend="native", **args)
                with mock.patch.object(torch_backend.TorchBackend, "assign", autospec=True,
                                       side_effect=torch_backend.TorchBackend.assign) as assigned:
                    model.train(array(rows), array(centers))
                self.assertGreater(assigned.call_count, 0)
                np.testing.assert_allclose(model.centroids.cpu().numpy(), reference.centroids,
                                           atol=2e-5, rtol=1e-6)
                np.testing.assert_allclose(model.obj.cpu().numpy(), reference.obj,
                                           atol=3e-3, rtol=1e-3)
                self.assertEqual(model.n_splits, reference.n_splits)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA not available")
    def test_cuda_local_updates_do_not_synchronize(self):
        model = backend_class('cuda')(1, 2, nepochs=1, batch_size=2, alpha0=0.5, **native_options('cuda'))
        model.begin(4, torch.tensor([[0.0], [10.0]], device="cuda"))
        rows = torch.tensor([[0.0], [1.0]], device="cuda")
        donor = torch.zeros((2, 1), device="cuda")
        child = donor.clone()
        model.update(model.accumulate(rows))  # Preparation outside sync-debug.
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            model.update(model.accumulate(rows))
            self.assertEqual(model.current_centroids().device, rows.device)
            # Split-separation has no standalone public operation; this
            # bounded private probe checks its no-host-sync repair path.
            e_means._separate_splits(donor, child)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        model.end_epoch()
        torch.testing.assert_close(child, torch.nextafter(donor, torch.full_like(donor, float("inf"))),
                                   rtol=0, atol=0)
        torch.testing.assert_close(model.finalize(), torch.tensor([[0.5], [10.0]], device="cuda"),
                                   rtol=0, atol=0)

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

    def test_caller_batches_match_matrix_training(self):
        for device in ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",):
            for overrides in (
                dict(batch_size=4, alpha0=0.2,
                     assignment_chunk_size=2, centroid_chunk_size=2),
                {},
            ):
                with self.subTest(device=device, overrides=overrides):
                    # Binary values keep this exact fixture's FP32 sums independent
                    # of CUDA atomic addition order.
                    x = torch.arange(51, device=device, dtype=torch.float32)
                    x = x.reshape(17, 3) / 8
                    init = x[[0, 5, 10, 16]].clone()
                    args = dict(nepochs=3, seed=7, **overrides)
                    cls = backend_class(device)
                    matrix, caller = cls(3, 4, **args, **native_options(device)), cls(
                        3, 4, **args, **native_options(device)
                    )
                    matrix.train(x, init_centroids=init)
                    caller.begin(len(x), init)
                    row_caller = cls(3, 4, **args, **native_options(device))
                    row_caller.begin(len(x), init)
                    batch_size = caller.recipe["batch_size"]
                    for epoch in range(caller.nepochs):
                        generator = torch.Generator(device=device).manual_seed(
                            _epoch_seed(caller.seed, epoch)
                        )
                        order = torch.randperm(
                            len(x), generator=generator, device=device
                        )
                        for begin in range(0, len(x), batch_size):
                            rows = x[order[begin:begin + batch_size]]
                            stats = caller.accumulate(rows)
                            caller.update(stats)
                            labels = row_caller.step_batch(rows)
                            self.assertEqual(labels.shape, (len(rows),))
                        caller.end_epoch()
                        row_caller.end_epoch()
                    torch.testing.assert_close(
                        caller.finalize(), matrix.centroids, rtol=0, atol=0
                    )
                    torch.testing.assert_close(caller.obj, matrix.obj, rtol=0, atol=0)
                    self.assertEqual(caller.n_splits, matrix.n_splits)
                    torch.testing.assert_close(row_caller.finalize(), caller.centroids, rtol=0, atol=0)
                    torch.testing.assert_close(row_caller.obj, caller.obj, rtol=0, atol=0)
                    pending = cls(3, 4, **args, **native_options(device))
                    pending.begin(len(x), init)
                    pending.accumulate(x[:1])
                    with self.assertRaisesRegex(ValueError, "pending"):
                        pending.step_batch(x[:pending.recipe["batch_size"]])
                    self.assertEqual(pending._pending_stats["n"], 1)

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

    def test_closing_mean_uses_only_the_final_pass(self):
        x = torch.tensor([[3.0], [4.0], [4.0], [6.0], [12.0]])
        init = torch.tensor([[0.0], [10.0]])
        km = Emeans(1, 2, nepochs=2, batch_size=5, alpha0=1.0, unused_threshold=0)

        km.train(x, init_centroids=init)

        torch.testing.assert_close(
            km.centroids, torch.tensor([[4.25], [12.0]])
        )

        # A private FP64 closing-scan table must be divided before narrowing.
        # Use the same non-power-of-two integer ratio for both FP64 and INT64
        # inputs: early FP32 conversion changes the correctly rounded result.
        n, total = 1048577, 266199830
        expected = np.float32(np.float64(total) / np.float64(n))
        early = np.float32(np.float32(total) / np.float32(n))
        self.assertNotEqual(expected, early)
        for device in (
            ("cpu", "cuda") if torch.cuda.is_available() else ("cpu",)
        ):
            for dtype in (torch.float64, torch.int64):
                with self.subTest(closing_dtype=dtype, device=device):
                    model = Emeans(1, 2, nepochs=1, batch_size=n, alpha0=0.5, unused_threshold=0)
                    initial = torch.tensor([[254.], [9.]], device=device)
                    model.begin(n, initial)
                    model.update({
                        "sums": torch.tensor([[total], [0.]], dtype=torch.float32,
                                             device=device),
                        "counts": torch.tensor([n, 0.], dtype=torch.float32,
                                               device=device),
                        "objective": torch.zeros((), dtype=torch.float64, device=device),
                        "n": n,
                    })
                    model.end_epoch()
                    retained = model.current_centroids()[1].clone()
                    # The optional sharded scan supplies this private table;
                    # no new public FP64 statistics schema is being exercised.
                    model._pass_sums = torch.tensor([[total], [0]], dtype=dtype,
                                                    device=device)
                    closed = model.finalize()
                    self.assertEqual(closed.dtype, torch.float32)
                    self.assertEqual(closed.device, initial.device)
                    self.assertEqual(closed[0, 0].item(), float(expected))
                    torch.testing.assert_close(closed[1], retained, rtol=0, atol=0)
                    self.assertIs(model.finalize(), closed)
                    self.assertIsNone(model._pass_sums)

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

    def test_chunking_does_not_change_updates(self):
        generator = torch.Generator().manual_seed(123)
        x = torch.randn(41, 5, generator=generator)
        init = x[:4].clone()
        args = {"nepochs": 3, "batch_size": 13, "alpha0": 0.2, "seed": 7}
        a = Emeans(
            5,
            4,
            assignment_chunk_size=4,
            centroid_chunk_size=2,
            **args,
        )
        b = Emeans(
            5,
            4,
            assignment_chunk_size=64,
            centroid_chunk_size=8,
            **args,
        )

        a.train(x, init_centroids=init)
        b.train(x, init_centroids=init)

        torch.testing.assert_close(
            a.centroids, b.centroids, atol=2e-6, rtol=1e-6
        )
        torch.testing.assert_close(a.obj, b.obj, atol=2e-5, rtol=1e-6)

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
        cases = [(torch.float32, None)]
        if not torch.version.hip and torch.cuda.get_device_capability() >= (8, 0):
            cases.extend(((torch.bfloat16, None),
                          (torch.float32, CastQuantizer(3, torch.bfloat16))))
        for dtype, quantizer in cases:
            with self.subTest(dtype=dtype, quantizer=quantizer is not None):
                self._check_cuda_replay_failure(dtype, quantizer)
        if "triton" in self._floating_backends():
            self._check_cuda_replay_failure(torch.float32, None, "triton")
            self._check_cuda_replay_failure(torch.bfloat16, None, "triton")
        if FP8_CUDA:
            self._check_cuda_replay_failure(torch.float32, Fp8Quantizer(3), "triton")
        if INT8_CUDA:
            self._check_cuda_replay_failure(torch.uint8, None, "triton")
            self._check_cuda_replay_failure(torch.float32, Int8Quantizer(3), "triton")
        from torch_test_e_means_cute import _ready
        if _ready():
            self._check_cuda_replay_failure(torch.bfloat16, None, "cute")
            self._check_cuda_replay_failure(torch.float32, CastQuantizer(3, torch.bfloat16), "cute")
            self._check_cuda_replay_failure(torch.float32, Fp8Quantizer(3), "cute")
            self._check_cuda_replay_failure(torch.uint8, None, "cute")
            self._check_cuda_replay_failure(torch.float32, Int8Quantizer(3), "cute")


    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_replay_accepts_either_fitted_law(self):
        # An explicit throughput recipe at d <= 16, where batch_law="auto"
        # resolves to the quality law, keeps CUDA-graph replay; other manual
        # recipes still train eagerly.
        from faiss.contrib.e_means.base import _resolve_recipe
        n, d, k, nepochs = 100_000, 8, 64, 5
        x = torch.rand(n, d, device='cuda')
        throughput = _resolve_recipe(n, k, nepochs, "throughput", None, None)
        quality = _resolve_recipe(n, k, nepochs, "quality", None, None)
        self.assertNotEqual(throughput, quality)
        cases = [
            ({}, True),
            ({"batch_size": throughput[0], "alpha0": throughput[1]}, True),
            ({"batch_size": quality[0], "alpha0": quality[1]}, True),
            ({"batch_size": throughput[0], "alpha0": throughput[1] / 2}, False),
        ]
        for options, expected in cases:
            with self.subTest(options=options):
                model = Emeans(d, k, nepochs=nepochs, assignment_backend='native', **options)
                model._resolve_assignment_backend(x)
                model.begin(n, x[:k].clone())
                self.assertEqual(model._replay_eligible(x), expected)

    @unittest.skipUnless(torch.cuda.is_available(), 'CUDA required')
    def test_equivalent_replay_preserves_real_assignment_and_step_hooks(self):
        class Inherited(QuantizedEmeans):
            pass

        class AssignObserved(QuantizedEmeans):
            def _assign_rows(self, *args, **kwargs):
                self.assign_calls += 1
                return super()._assign_rows(*args, **kwargs)

        class StepObserved(QuantizedEmeans):
            def _finish_step(self, expected_n):
                self.step_calls += 1
                return super()._finish_step(expected_n)

        class InvalidateObserved(QuantizedEmeans):
            def _invalidate_readout(self):
                self.invalidate_calls += 1
                return super()._invalidate_readout()

        rows = torch.tensor([0., .25, .5, .75, 10., 10.25, 10.5, 10.75],
                            device='cuda').repeat(4)[:, None]
        initial = torch.tensor([[0.], [10.]], device='cuda')
        captures = {}
        capture = Emeans._capture_step

        def recorded(model, *args, **kwargs):
            captures[id(model)] = captures.get(id(model), 0) + 1
            return capture(model, *args, **kwargs)

        args = dict(nepochs=3, seed=7, quantizer=None, assignment_backend='native')
        models = []
        invalidation = None
        with highest_fp32('cuda'), mock.patch.object(Emeans, '_capture_step', new=recorded):
            automatic = QuantizedEmeans(1, 2, **args)
            automatic.train(rows, initial)
            models.append(automatic)
            self.assertGreater(captures.get(id(automatic), 0), 0)
            equal = dict(batch_size=automatic.recipe['batch_size'], alpha0=automatic.recipe['alpha0'],
                         assignment_chunk_size=automatic.recipe['assignment_chunk_size'])
            for cls in (QuantizedEmeans, Inherited, StepObserved, AssignObserved, InvalidateObserved):
                explicit = dict(equal)
                if cls is QuantizedEmeans:
                    explicit['alpha0'] = None  # Same law-derived B; no added fit.
                model = cls(1, 2, **args, **explicit)
                model.assign_calls = model.step_calls = 0
                model.invalidate_calls = 0
                model.train(rows, initial)
                models.append(model)
                if cls is QuantizedEmeans:
                    self.assertEqual(model.recipe['name'], 'manual_batch')
                    self.assertEqual(model.recipe['alpha0_source'], 'step_law')
                    self.assertEqual(model.recipe['alpha0'], automatic.recipe['alpha0'])
                if cls in (AssignObserved, InvalidateObserved):
                    self.assertEqual(captures.get(id(model), 0), 0)
                    if cls is AssignObserved:
                        self.assertEqual(model.assign_calls, model.recipe['total_steps'])
                    else:
                        invalidation = model
                else:
                    self.assertGreater(captures.get(id(model), 0), 0)
                    if cls is StepObserved:
                        self.assertEqual(model.step_calls, model.recipe['total_steps'])
            eager = InvalidateObserved(1, 2, **args)
            eager.invalidate_calls = 0
            with mock.patch.object(eager, '_replay_eligible', return_value=False):
                eager.train(rows, initial)
            models.append(eager)
            self.assertEqual(captures.get(id(eager), 0), 0)
            self.assertEqual(invalidation.invalidate_calls, eager.invalidate_calls)
        for model in models[1:]:
            for field in ('centroids', 'obj', 'assignments'):
                torch.testing.assert_close(getattr(model, field), getattr(automatic, field), rtol=0, atol=0)
            self.assertEqual(model.n_splits, automatic.n_splits)

    @unittest.skipUnless(TRITON_CUDA, 'Triton CUDA required')
    def test_fusible_quantized_split_preserves_supplied_separation(self):
        model = QuantizedEmeans(1, 2, nepochs=1, batch_size=2, quantizer=None,
                                assignment_backend='triton')
        model.begin(2, torch.tensor([[1.], [4.]], device='cuda'))
        model.accumulate(torch.ones((2, 1), dtype=torch.bfloat16, device='cuda'))
        mass = model._usage[0].clone()
        calls = []

        def supplied(donor, child):
            calls.append(True)
            child[:, 0] = 42

        with mock.patch.object(model, '_separate_split_values', new=supplied):
            model._apply_splits(torch.tensor([0], device='cuda'), torch.tensor([1], device='cuda'))
        self.assertEqual(calls, [True])
        self.assertEqual(model._centroids[1, 0].item(), 42.)
        torch.testing.assert_close(model._usage[:2], mass.expand(2)/2, rtol=0, atol=0)

    def test_subset_label_publication_failure_poisoned(self):
        rows = torch.arange(8, dtype=torch.float32).reshape(-1, 1)
        full = torch.full
        for cls in (Emeans, EmeansBalanced):
            with self.subTest(model=cls.__name__):
                model = cls(1, 2, nepochs=1, batch_size=4, max_points_per_centroid=2,
                            assignment_backend="native")
                error = RuntimeError("full label publication sentinel")

                def fail_publication(shape, *args, **kwargs):
                    if shape == (len(rows),):
                        raise error
                    return full(shape, *args, **kwargs)

                with mock.patch.object(torch, "full", new=fail_publication):
                    with self.assertRaises(RuntimeError) as caught:
                        model.train(rows, rows[[0, 6]])
                self.assertIs(caught.exception, error)
                self.assertTrue(model._failed)
                self.assertIsNone(model.assignments)
                for operation in (model.finalize, lambda: model.assign(rows)):
                    with self.assertRaisesRegex(RuntimeError, "create a new object"):
                        operation()

    @unittest.skipUnless(TRITON_BF16, "BF16 Triton GPU required")
    def test_balanced_cuda_replay_failure_drains(self):
        self._check_cuda_replay_failure(torch.bfloat16, None, "triton",
                                        model_factory=_balanced_failure_model)

    @unittest.skipUnless(TRITON_BF16, "BF16 Triton GPU required")
    def test_balanced_final_reset_failure_poisoned(self):
        rows = (torch.arange(93, device="cuda").float() / 8).reshape(31, 3).bfloat16()
        reset, replay = torch.cuda.CUDAGraph.reset, torch.cuda.CUDAGraph.replay
        for phase in ("final", "plan"):
            with self.subTest(phase=phase):
                model = _balanced_failure_model(3, 4, nepochs=3, seed=7, assignment_backend="triton")
                replays, resets = [], []
                error = RuntimeError("reset sentinel")
                update_plan = model._update_cap_plan

                def counted_replay(graph):
                    replay(graph)
                    replays.append(True)

                def change_plan(*args):
                    update_plan(*args)
                    if phase == "plan":
                        model._cap_plan = dict(model._cap_plan, first="sort")

                def fail_reset(graph):
                    reset(graph)
                    if model._step == (5 if phase == "plan" else model.recipe["total_steps"]):
                        resets.append(id(graph))
                        if len(resets) == 1:
                            raise error

                with mock.patch.object(torch.cuda.CUDAGraph, "replay", new=counted_replay), \
                     mock.patch.object(torch.cuda.CUDAGraph, "reset", new=fail_reset), \
                     mock.patch.object(model, "_update_cap_plan", new=change_plan):
                    # Library cleanup must not adopt a caller's handled exception.
                    try:
                        raise KeyError("unrelated caller exception")
                    except KeyError:
                        with self.assertRaises(RuntimeError) as caught:
                            if phase == "plan":
                                model.begin(len(rows), rows[[0, 5, 10, 16]])
                                for _ in range(6):
                                    model.step_batch(rows[:4])
                            else:
                                model.train(rows, rows[[0, 5, 10, 16]])
                self.assertIs(caught.exception, error)
                self.assertIsNone(error.__cause__)
                self.assertTrue(replays, "fixture must execute actual replay before reset")
                self.assertEqual(len(resets), len(set(resets)), "one reset per graph")
                if phase == "final":
                    self.assertGreater(len(resets), 1, "remaining graphs must be retired after reset failure")
                else:
                    self.assertEqual(model._step, 5)
                self.assertTrue(model._retirement_failed)
                self.assertTrue(model._batch_state["graphs"])
                self.assertTrue(model._failed)
                self.assertIsNone(model.assignments)
                for operation in (model.finalize, lambda: model.assign(rows)):
                    with self.assertRaisesRegex(RuntimeError, "create a new object"):
                        operation()

    def _check_cuda_replay_failure(self, dtype, quantizer, backend="native", model_factory=None):
        import weakref
        x = (torch.arange(93, device="cuda", dtype=torch.float32) / 8).reshape(31, 3)
        initial = x[[0, 5, 10, 16]].clone()
        x = x.to(dtype)
        if isinstance(quantizer, Fp8Quantizer):
            quantizer.train(x)
        if isinstance(quantizer, Int8Quantizer):
            quantizer.train(x)
            x = quantizer.compute_codes(x)
        saved_input, saved_initial = x.clone(), initial.clone()
        model_class = model_factory or QuantizedEmeans
        codec = {} if model_factory else {"quantizer": quantizer}
        closeness = {} if model_factory else dict(rtol=0, atol=0)
        replay, reset = torch.cuda.CUDAGraph.replay, torch.cuda.CUDAGraph.reset

        class InjectedFailure(BaseException):
            pass

        for error_type in (RuntimeError, InjectedFailure):
            with self.subTest(error_type=error_type.__name__):
                model = model_class(
                    3,
                    4,
                    nepochs=3,
                    seed=7,
                    **codec,
                    assignment_backend=backend,
                    capture_assignments=True,
                )
                events, retired, pools = [], [], []
                capture = model._capture_graph
                def observed_capture(*args, **kwargs):
                    result = capture(*args, **kwargs)
                    pools.append(weakref.ref(result["pool"]))
                    return result
                errors = []
                cleanup_error = (RuntimeError("reset cleanup sentinel")
                                 if model_factory and error_type is RuntimeError else None)

                def fail_after_replay(
                    graph,
                    _error_type=error_type,
                    _events=events,
                    _replay=replay,
                ):
                    # Torch's test-only delay is needed to prove work remains
                    # queued behind the delay at the host raise.
                    torch.cuda._sleep(50_000_000)
                    _replay(graph)
                    done = torch.cuda.Event()
                    done.record()
                    _events.append(done)
                    self.assertFalse(done.query())
                    error = _error_type("injected replay failure")
                    if cleanup_error is not None:
                        error.__cause__ = ValueError("original execution cause sentinel")
                    errors.append(error)
                    raise error

                def checked_reset(
                    graph,
                    _events=events,
                    _reset=reset,
                    _retired=retired,
                ):
                    if _events:
                        complete = _events[-1].query()
                        _retired.append(complete)
                        self.assertTrue(complete)  # BEFORE pool retirement.
                    _reset(graph)
                    if cleanup_error is not None:
                        raise cleanup_error

                with mock.patch.object(model, "_capture_graph", new=observed_capture), \
                     mock.patch.object(torch.cuda.CUDAGraph, "replay", fail_after_replay), \
                     mock.patch.object(torch.cuda.CUDAGraph, "reset", checked_reset):
                    with self.assertRaisesRegex(error_type, "injected replay failure") as caught:
                        model.train(x, initial)
                self.assertIs(caught.exception, errors[0])
                if cleanup_error is not None:
                    self.assertIs(caught.exception.__cause__, cleanup_error)
                    self.assertIsInstance(cleanup_error.__cause__, ValueError)
                    self.assertEqual(str(cleanup_error.__cause__), "original execution cause sentinel")
                self.assertEqual(len(events), 1)  # No retry.
                self.assertTrue(retired)
                if not model_factory:
                    self.assertTrue(pools)
                    self.assertTrue(all(pool() is None for pool in pools))
                self.assertIsNone(model.assignments)
                if model_factory:
                    self.assertTrue(model._failed)
                    with self.assertRaisesRegex(RuntimeError, "create a new object"):
                        model.assign(x)
                model = model_class(
                    3,
                    4,
                    nepochs=3,
                    seed=7,
                    **codec,
                    assignment_backend=backend,
                    capture_assignments=True,
                )
                recovered = []
                pools.clear()
                capture = model._capture_graph

                def counted_replay(graph):
                    recovered.append(True)  # noqa: B023 - rebound for closing replay
                    replay(graph)

                with mock.patch.object(model, "_capture_graph", new=observed_capture), \
                     mock.patch.object(torch.cuda.CUDAGraph, "replay", counted_replay):
                    model.train(x, initial)
                self.assertTrue(recovered)
                if not model_factory:
                    self.assertTrue(pools)
                    self.assertTrue(all(pool() is None for pool in pools))
                reference = model_class(
                    3,
                    4,
                    nepochs=3,
                    seed=7,
                    assignment_backend=backend,
                    assignment_chunk_size=2,
                    **codec,
                    capture_assignments=True,
                )
                # The explicit override keeps this reference eager.
                reference.train(x, initial)
                torch.testing.assert_close(model.centroids, reference.centroids, **closeness)
                torch.testing.assert_close(model.obj, reference.obj, **closeness)
                torch.testing.assert_close(model.assignments, reference.assignments, **closeness)
                self.assertEqual(model.n_splits, reference.n_splits)
                torch.testing.assert_close(x, saved_input, rtol=0, atol=0)
                torch.testing.assert_close(initial, saved_initial, rtol=0, atol=0)

        if model_factory:
            return  # Ordinary closing-sum ownership is a separate contract.

        # A one-epoch capture already owns closing sums at capture time.
        recovered = []
        single = model_class(
            3,
            4,
            nepochs=1,
            seed=7,
            **codec,
            assignment_backend=backend,
            capture_assignments=True,
        )
        with mock.patch.object(torch.cuda.CUDAGraph, "replay", counted_replay):
            single.train(x, initial)
        self.assertTrue(recovered)
        eager = model_class(
            3,
            4,
            nepochs=1,
            seed=7,
            assignment_chunk_size=2,
            **codec,
            assignment_backend=backend,
            capture_assignments=True,
        )
        eager.train(x, initial)
        torch.testing.assert_close(single.centroids, eager.centroids, rtol=0, atol=0)
        torch.testing.assert_close(single.obj, eager.obj, rtol=0, atol=0)
        torch.testing.assert_close(single.assignments, eager.assignments, rtol=0, atol=0)


class EmeansBackendContractsTest(unittest.TestCase):
    def test_public_emeans_has_distinct_canonical_hierarchy(self):
        import faiss.contrib.e_means as package
        from faiss.contrib.e_means.base import _EmeansBase
        from faiss.contrib.e_means.sharded_centroids import EmeansShardedCentroids
        from faiss.contrib.e_means.sharded_centroids_ivf import EmeansShardedCentroidsIVF

        self.assertIs(package.Emeans, Emeans)
        self.assertIs(package.QuantizedEmeans, QuantizedEmeans)
        self.assertIs(package.NumpyEmeans, NumpyEmeans)
        self.assertIsNot(Emeans, QuantizedEmeans)
        self.assertEqual(Emeans.__name__, "Emeans")
        self.assertEqual(QuantizedEmeans.__name__, "QuantizedEmeans")
        self.assertEqual(Emeans.__bases__, (_EmeansBase,))
        self.assertEqual(QuantizedEmeans.__bases__, (Emeans,))
        self.assertEqual(NumpyEmeans.__bases__, (_EmeansBase,))
        self.assertTrue(issubclass(DistributedEmeans, QuantizedEmeans))
        self.assertTrue(issubclass(DistributedNumpyEmeans, NumpyEmeans))
        self.assertEqual(EmeansShardedCentroids.__bases__, (QuantizedEmeans,))
        self.assertEqual(EmeansShardedCentroidsIVF.__bases__, (EmeansShardedCentroids,))
        for module in (package, e_means,
                       sys.modules[NumpyEmeans.__module__],
                       sys.modules[QuantizedEmeans.__module__]):
            for name in ("TorchEmeans", "QuantizedTorchEmeans", "NumPyEmeans", "DistributedNumPyEmeans"):
                self.assertFalse(hasattr(module, name), (module.__name__, name))
        with self.assertRaises(TypeError):
            Emeans(1, 1, quantizer=None)
        rows = torch.tensor([[0.], [2.], [10.], [12.]])
        for model_class in (Emeans, QuantizedEmeans):
            with self.subTest(model_class=model_class.__name__):
                model = model_class(1, 2, nepochs=1, batch_size=4, alpha0=.5)
                model.train(rows, rows[[0, 2]])
                torch.testing.assert_close(model.centroids, torch.tensor([[1.], [11.]]), rtol=0, atol=0)

    def test_triton_byte_spherical_is_rejected_before_l2_dispatch(self):
        model = QuantizedEmeans(2, 1, assignment_backend="triton", spherical=True)
        model._execution_backend = torch_backend.TritonBackend(model.centroid_chunk_size)
        model._input_dtype = torch.int8
        with mock.patch("faiss.contrib.e_means.e_means_quantized._get_triton_int8_functions") as factory:
            with self.assertRaisesRegex(ValueError, "L2 only"):
                model._assign_rows(torch.tensor([[1, 0]], dtype=torch.int8), object())
            factory.assert_not_called()

    def test_cute_fp8_fuses_only_existing_floating_sources(self):
        q = Fp8Quantizer(2)
        q.train(torch.tensor([[1., 2.], [2., 4.]]))
        model = QuantizedEmeans(2, 1, quantizer=q, assignment_backend="cute")
        model._execution_backend = torch_backend.CuteBackend(model.centroid_chunk_size)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            rows = torch.tensor([[1., 2.]], dtype=dtype)
            torch.testing.assert_close(model._prepare_rows(rows), rows.float(), rtol=0, atol=0)
        codes = q.compute_codes(torch.tensor([[1., 2.]]))
        prepared = model._prepare_rows(codes)
        self.assertEqual(prepared.dtype, codes.dtype)
        self.assertEqual(prepared.data_ptr(), codes.data_ptr())
        torch.testing.assert_close(prepared.view(torch.uint8), codes.view(torch.uint8), rtol=0, atol=0)
        with mock.patch.object(q, "compute_codes", side_effect=TypeError("floating source required")):
            with self.assertRaisesRegex(TypeError, "floating source"):
                model._prepare_rows(torch.ones((1, 2), dtype=torch.int8))

    def test_auto_query_transition_retains_cute_owner_and_public_outputs(self):
        from types import SimpleNamespace

        owners = []
        def prepare(centroids, cache, **kwargs):
            if cache is None:
                cache = SimpleNamespace(centroids=centroids)
                owners.append(cache)
            self.assertIs(cache.centroids, centroids)
            return cache
        def assign(rows, cache, distances, labels):
            values, ids = (rows[:, None] - cache.centroids).square().sum(-1).min(1)
            distances.copy_(values)
            labels.copy_(ids)
            return distances, labels

        model = known_torch_centroids(torch.tensor([[0.], [10.]]), assignment_chunk_size=2)
        training_backend, recipe = model._execution_backend, dict(model.recipe)
        captured = model.assignments
        rows = torch.tensor([[1.], [9.], [2.]])
        with mock.patch.object(e_means, "select_backend", return_value=torch_backend.CuteBackend), \
             mock.patch.object(torch_backend, "_get_cute_functions",
                               return_value=(assign, prepare, lambda device: None)):
            first = model.assign(rows)
            saved = tuple(value.clone() for value in first)
            model.assign(rows)
            model.centroids.copy_(model.centroids.flip(0))
            changed = model.assign(rows)
        self.assertEqual(len(owners), 1)
        self.assertIs(model._query_backend.cache, owners[0])
        self.assertIs(model._execution_backend, training_backend)
        self.assertEqual(model.recipe, recipe)
        self.assertIs(model.assignments, captured)
        torch.testing.assert_close(changed[1], torch.tensor([1, 0, 1]), rtol=0, atol=0)
        for value, expected in zip(first, saved):
            torch.testing.assert_close(value, expected, rtol=0, atol=0)

    def test_inherited_accumulation_handles_statistics_dtype_changes(self):
        from faiss.contrib.e_means.torch_backend import (
            TorchBackend,
            TritonBackend,
            CuteBackend,
        )

        rows = torch.tensor([[2.0, 4.0], [8.0, 12.0]])
        labels = torch.tensor([0, 2])
        for cls in (TorchBackend, TritonBackend, CuteBackend):
            backend = cls(4096)
            for dtype in (torch.float32, torch.float64):
                with self.subTest(backend=cls.__name__, dtype=dtype):
                    stats = torch.zeros((3, 3), dtype=dtype)
                    backend.begin_batch(stats, 2)
                    backend.accumulate(rows, labels, stats, 2)
                    torch.testing.assert_close(
                        stats,
                        torch.tensor(
                            [
                                [2.0, 4.0, 1.0],
                                [0.0, 0.0, 0.0],
                                [8.0, 12.0, 1.0],
                            ],
                            dtype=dtype,
                        ),
                    )

    def test_inherited_ema_handles_dense_and_sparse_statistics(self):
        from faiss.contrib.e_means.torch_backend import (
            TorchBackend,
            TritonBackend,
            CuteBackend,
        )

        sums = torch.tensor([[2.0, 4.0], [0.0, 0.0], [8.0, 12.0]])
        counts = torch.tensor([1.0, 0.0, 1.0])
        for cls in (TorchBackend, TritonBackend, CuteBackend):
            for ids in (None, torch.tensor([0, 2])):
                with self.subTest(
                    backend=cls.__name__, sparse=ids is not None
                ):
                    centroids = torch.tensor(
                        [[0.0, 0.0], [4.0, 4.0], [10.0, 10.0]]
                    )
                    usage = torch.ones(3)
                    cls(4096).update(
                        centroids,
                        usage,
                        ids,
                        sums if ids is None else sums[ids],
                        counts if ids is None else counts[ids],
                        alpha=0.5,
                        decay=0.5,
                        replace_usage=False,
                    )
                    torch.testing.assert_close(
                        centroids,
                        torch.tensor(
                            [
                                [1.0, 2.0],
                                [4.0, 4.0],
                                [9.0, 11.0],
                            ]
                        ),
                    )
                    torch.testing.assert_close(
                        usage, torch.tensor([1.0, 0.5, 1.0])
                    )

    def test_inherited_split_places_half_means_and_halves_usage(self):
        from faiss.contrib.e_means.torch_backend import (
            TorchBackend,
            TritonBackend,
            CuteBackend,
        )

        for cls in (TorchBackend, TritonBackend, CuteBackend):
            with self.subTest(backend=cls.__name__):
                centroids = torch.tensor([[4.0, 4.0], [0.0, 0.0]])
                usage = torch.tensor([2.0, 0.0])
                # s = sqrt(2 ||U|| / (pi N)) = 1 along the axis (0.6, 0.8).
                cls(4096).split(
                    centroids,
                    usage,
                    torch.tensor([0]),
                    torch.tensor([1]),
                    torch.float32,
                    axes=torch.tensor([[0.6, 0.8], [1.0, 0.0]]),
                    norm=torch.tensor([math.pi, 0.0], dtype=torch.float64),
                )
                torch.testing.assert_close(
                    centroids,
                    torch.tensor(
                        [
                            [3.4, 3.2],
                            [4.6, 4.8],
                        ]
                    ),
                )
                torch.testing.assert_close(usage, torch.ones(2))

    def test_cute_dispatch_retains_cache_and_writes_query_output_views(self):
        from types import SimpleNamespace
        from faiss.contrib.e_means import torch_backend

        pointers = []

        def prepare(centroids, cache, **kwargs):
            if cache is None:
                return SimpleNamespace(
                    centroids=centroids, source_version=0, bindings={}
                )
            self.assertIs(cache.centroids, centroids)
            return cache

        def assign(rows, prepared, distances, labels):
            reference = (rows[:, None] - prepared.centroids).square().sum(-1)
            values, ids = reference.min(1)
            distances.copy_(values)
            labels.copy_(ids)
            pointers.append((distances.data_ptr(), labels.data_ptr()))
            return distances, labels

        model = known_torch_centroids(
            torch.tensor([[0.0], [10.0]]),
            assignment_backend="cute",
            assignment_chunk_size=2,
        )
        rows = torch.tensor([[1.0], [9.0], [2.0]])
        with mock.patch.object(
            torch_backend,
            "_get_cute_functions",
            return_value=(assign, prepare, lambda device: None),
        ):
            distance, labels = model.assign(rows)
            query_backend = model._query_backend
            cache = query_backend.capture_state()
            model.assign(rows + 100)
        torch.testing.assert_close(distance, torch.tensor([1.0, 1.0, 4.0]))
        torch.testing.assert_close(labels, torch.tensor([0, 1, 0]))
        self.assertEqual(
            pointers[:2],
            [
                (distance.data_ptr(), labels.data_ptr()),
                (distance[2:].data_ptr(), labels[2:].data_ptr()),
            ],
        )
        self.assertIs(model._query_backend, query_backend)
        self.assertIs(query_backend.cache, cache)
        self.assertIsNone(cache.source_version)
        query_backend.finish_capture(cache, captured=False)
        self.assertIsNone(query_backend.cache)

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

    @unittest.skipUnless(INT8_CUDA, "qualified INT8 CUDA device required")
    def test_quantized_caller_batches_match_matrix_training(self):
        from faiss.contrib.e_means import QuantizedEmeans

        rows = torch.tensor(
            [[0], [2], [10], [12]], dtype=torch.uint8, device="cuda"
        )
        initial = rows[[0, 2]].float()
        args = {
            "nepochs": 1,
            "batch_size": 4,
            "alpha0": 0.5,
            "assignment_backend": "triton",
            "capture_assignments": True,
        }
        model = QuantizedEmeans(1, 2, **args)
        control = QuantizedEmeans(1, 2, **args)
        model.begin(4, initial)
        stats = model.accumulate(rows)
        self.assertEqual(stats["sums"].dtype, torch.int64)
        self.assertEqual(stats["counts"].dtype, torch.int64)
        model.update(stats)
        model.end_epoch()
        model.finalize()
        control.train(rows, initial)
        torch.testing.assert_close(
            model.centroids, control.centroids, rtol=0, atol=0
        )
        torch.testing.assert_close(model.obj, control.obj, rtol=0, atol=0)


def _check_closing_handover(case, x, init, backends, spherical=False, nepochs=1):
    """One run per backend: rows held by a centroid revived while closing take
    their second-nearest from the same assignment unless it moved after them
    too, and are otherwise assigned again; closing means match the returned
    labels, and the training error is lower than with the labels before."""
    for backend in backends:
        km = Emeans(x.shape[1], len(init), nepochs=nepochs, batch_size=500, assignment_backend=backend,
                    spherical=spherical)
        state = {}

        def handover_finish(order, rows, km=km, state=state, finish=km._handover_finish):
            h = km._handover
            state.update(before=h["labels"].clone(), second=h["second"].clone(),
                         moved_at=h["moved_at"].clone(), order=order[:rows].clone())
            return finish(order, rows)

        def finalize(km=km, state=state, finalize=km.finalize):
            state["ema"] = km._centroids.clone()
            return finalize()

        km._handover_finish, km.finalize = handover_finish, finalize
        centroids, labels = km.train(x, init)
        before = state["before"]
        case.assertEqual(km.recipe["closing_handover"], "second_nearest")
        case.assertGreater(km.closing_handover_stats["second"], 0)
        rows = x.float()
        # The rule, row by row, in visiting order.
        order, second, moved_at = state["order"], state["second"].long(), state["moved_at"]
        rank = torch.empty_like(order)
        rank[order] = torch.arange(len(order), device=order.device)
        visited = torch.zeros(len(x), dtype=torch.bool, device=order.device)
        visited[order] = True
        stale = visited & (rank < moved_at[before.clamp_min(0)])
        case.assertTrue(bool((second[stale] >= 0).all()), backend)  # Every stale row has one.
        handed = stale & (moved_at[second.clamp_min(0)] <= rank)
        searched = stale & ~handed
        case.assertEqual(int(handed.sum()), km.closing_handover_stats["second"], backend)
        case.assertEqual(int(searched.sum()), km.closing_handover_stats["searched"], backend)
        # Other rows change only to a centroid of a split made after them (the twin reassignment),
        # and only when it is nearer to the positions training ended on.
        changed = visited & ~stale & (labels != before)
        case.assertTrue(bool((moved_at[labels[changed]] > rank[changed]).all()), backend)
        ema = state["ema"].double()
        if not spherical:
            gap = ((rows[changed].double() - ema[labels[changed]]).square().sum(1)
                   - (rows[changed].double() - ema[before[changed]]).square().sum(1))
            case.assertTrue(bool((gap <= 1e-6).all()), backend)
        case.assertTrue(bool((labels[handed] == second[handed]).all()), backend)
        case.assertTrue(bool((second[visited] != before[visited]).all()), backend)
        if searched.any():
            # Searched rows: nearest to the EMA positions training ended on
            # (up to the backend's assignment rounding).
            ema = state["ema"].double()
            if spherical:
                ema = torch.nn.functional.normalize(ema, dim=1)
            distance = torch.cdist(rows[searched].double(), ema).square()
            chosen = distance.gather(1, labels[searched][:, None])[:, 0]
            case.assertTrue(bool((chosen <= distance.min(1).values * (1 + 1e-2) + 1e-3).all()), backend)

        def closing(lab, centroids=centroids, rows=rows):
            sums = torch.zeros_like(centroids, dtype=torch.float64).index_add_(0, lab, rows.double())
            counts = torch.bincount(lab, minlength=len(centroids))
            closed = counts > 0  # Every centroid with rows returns their mean.
            mean = sums[closed] / counts[closed, None]
            if spherical:
                mean = torch.nn.functional.normalize(mean, dim=1)
            out = centroids.clone()
            out[closed] = mean.float()
            return out

        torch.testing.assert_close(centroids, closing(labels), rtol=1e-5, atol=1e-5)
        error = float((rows - centroids[labels]).square().sum(1).mean())
        without = float((rows - closing(before)[before]).square().sum(1).mean())
        case.assertLess(error, without, backend)


def _handover_mixture():
    # Draw 12: a pair moves only if its split pays (the profit check), so draws 1-11 leave at most one
    # closing-pass revival at nepochs=1.6; draw 12 leaves at least 10 in every configuration tested here.
    rs = np.random.RandomState(12)
    x = ((rs.randn(64, 8) * 4)[rs.randint(0, 64, 20000)] + rs.randn(20000, 8)).astype("float32")
    return torch.from_numpy(x), torch.from_numpy(x[rs.choice(len(x), 64, replace=False)])


def _twin_problem():
    """Existing deterministic closing state, with repeated donor/child splits."""
    rs = np.random.RandomState(1)
    k, d, n = 6, 3, 80
    x = rs.randn(n, d).astype("float32")
    centroids = rs.randn(k, d).astype("float32")
    labels = rs.randint(0, k, n)
    second = np.where(labels == 5, 3, 5)  # Never revived, so every stale row takes it.
    order = rs.permutation(n)
    # Splits (target, donor, rows done): 0 -> 1 at 20, 1 -> 2 at 40, 0 -> 4 at 50, 4 moved again from 3 at 70.
    events = [(np.array([1]), np.array([0]), 20), (np.array([2]), np.array([1]), 40),
              (np.array([4]), np.array([0]), 50), (np.array([4]), np.array([3]), 70)]
    moved_at = np.array([-1, 20, 40, -1, 70, -1])
    return x, centroids, labels, second, order, events, moved_at


def _check_twin_rule(case, numpy_class):
    """Twin reassignment on hand-made closing-pass records: rows the stale
    rule relabels keep that label, any other row moves only to the child of a
    split made after it and only when that child is nearer, and both ends of
    every split close from their final rows."""
    x, centroids, labels, second, order, events, moved_at = _twin_problem()
    k, d = centroids.shape
    n = len(x)
    moved = np.isin(np.arange(k), [0, 1, 2, 3, 4])
    if numpy_class:
        km = NumpyEmeans(d, k, nepochs=1, batch_size=500)
        km.begin(n, centroids)
        out = labels.copy()
        km._handover_start(out, second.astype("int16"), x)
        km._handover.update(moved_at=moved_at.copy(), events=events)
        km._pass_sums, km._pass_counts = np.zeros((k, d), "float32"), np.zeros(k)
        km._handover_finish(order, n)
        final, counts = out, np.asarray(km._pass_counts)
    else:
        km = Emeans(d, k, nepochs=1, batch_size=500, assignment_backend="native")
        tx = torch.from_numpy(x)
        km.begin(n, torch.from_numpy(centroids))
        km._prepare_input(tx)
        out = torch.from_numpy(labels.copy())
        km._handover_start(out, tx, second=True)
        km._handover["second"].copy_(torch.from_numpy(second))
        km._handover["moved_at"].copy_(torch.from_numpy(moved_at))
        km._handover["events"] = [(torch.from_numpy(t), torch.from_numpy(s), None, b) for t, s, b in events]
        km._pass_sums, km._pass_counts = torch.zeros(k, d), torch.zeros(k)
        km._handover_finish(torch.from_numpy(order), n)
        final, counts = out.numpy(), km._pass_counts.numpy()
    rank = np.empty(n, dtype=int)
    rank[order] = np.arange(n)
    stale = rank < moved_at[labels]
    np.testing.assert_array_equal(final[stale], second[stale])  # Exempt from twin reassignment.
    changed = ~stale & (final != labels)
    case.assertTrue(changed.any())
    case.assertTrue((moved_at[final[changed]] > rank[changed]).all())
    def near(lab):
        return np.square((x[changed] - centroids[lab]).astype("float64")).sum(1)
    case.assertTrue((near(final[changed]) <= near(labels[changed])).all())
    np.testing.assert_array_equal(counts[moved], np.bincount(final, minlength=k)[moved])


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


class TestTwinReassignment(unittest.TestCase):
    def test_cpu_twin_closing_does_not_import_gpu_helper(self):
        script = '''
import faiss, importlib.abc, sys
sys.path.insert(0, sys.argv[1])
from torch_test_e_means import TestTwinReassignment
class NoGpuClosing(importlib.abc.MetaPathFinder):
    def find_spec(self, fullname, path=None, target=None):
        if fullname.endswith(".triton_assignment"):
            raise ImportError("CPU closing must not import a GPU helper")
for name in list(sys.modules):
    if name.endswith(".triton_assignment"):
        del sys.modules[name]
sys.meta_path.insert(0, NoGpuClosing())
TestTwinReassignment("test_tensor_class").test_tensor_class()
'''
        subprocess.run([sys.executable, "-c", script, str(Path(__file__).resolve().parent)],
                       check=True, timeout=60)

    def test_cpu_closing_row_scratch_obeys_assignment_chunk(self):
        # Retain the numerical handover oracle while observing actual row gathers.
        gathered = {}

        class Rows:
            def __init__(self, x, name):
                self.x, self.name = x, name

            def __getitem__(self, index):
                gathered[self.name].append(len(index))
                return self.x[index]

        def observe(original, name):
            def closing(km, order, rows, labels, x, moved_at, events, stale_rows):
                gathered[name] = []
                return original(km, order, rows, labels, Rows(x, name),
                                moved_at, events, stale_rows)
            return closing

        with mock.patch.object(NumpyEmeans, "_close_split_centroids",
                               observe(NumpyEmeans._close_split_centroids, "numpy")), \
             mock.patch.object(Emeans, "_close_split_centroids",
                               observe(Emeans._close_split_centroids, "torch")):
            _check_handover_parity(self, "cpu")
        self.assertEqual(set(gathered), {"numpy", "torch"})
        for name, sizes in gathered.items():
            self.assertGreater(max(sizes), 0, name)
            self.assertLessEqual(max(sizes), 500, name)

    def test_numpy_class(self):
        _check_twin_rule(self, True)

    def test_tensor_class(self):
        _check_twin_rule(self, False)

    def test_split_ends_close_from_their_rows_after_the_split_in_the_caller_loop(self):
        x, init = _handover_mixture()
        km, seen, last = Emeans(8, 64, nepochs=1, batch_size=500, assignment_backend="native"), [], {}
        apply = km._apply_splits

        def record(source, target):  # Both ends of a split, by the batches seen before it.
            last.update({int(j): len(seen) for j in np.concatenate((np.asarray(source), np.asarray(target)))})
            return apply(source, target)

        km._apply_splits = record
        km.begin(len(x), init)
        for batch in x.split(500):
            stats = km.accumulate(batch)
            seen.append((batch, stats["labels"].clone()))
            km.update(stats)
        km.end_epoch()
        centroids = km.finalize()
        self.assertTrue(last)
        for j, after in last.items():
            rows = torch.cat([batch[labels == j] for batch, labels in seen[after:]] + [x[:0]])
            if len(rows):
                torch.testing.assert_close(centroids[j], rows.double().mean(0).float(), rtol=1e-5, atol=1e-5)


def _check_handover_parity(case, device):
    """The NumPy class and the tensor class apply the rule identically: the same
    closing-pass state (captured labels, second labels, when each centroid was
    revived, visiting order) gives the same labels, counts and closing sums."""
    rs = np.random.RandomState(0)
    k, d, n = 64, 8, 6000
    centroids = (rs.randn(k, d) * 10).astype("float32")
    owner = rs.randint(0, k, n)
    x = (centroids[owner] + 0.05 * rs.randn(n, d)).astype("float32")
    second = (owner + 1 + rs.randint(0, k - 1, n)) % k
    order = rs.permutation(n)
    moved_at = np.full(k, -1, dtype="int64")
    revived = rs.choice(k, 20, replace=False)
    moved_at[revived] = rs.randint(0, n, len(revived))  # Each revived at a random point of the pass.
    results = []
    for numpy_class in (True, False):
        if numpy_class:
            km = NumpyEmeans(d, k, nepochs=1, batch_size=500, assignment_chunk_size=500)
            km.begin(n, centroids)
            labels_np = owner.copy()  # Rewritten in place by the handover.
            km._handover_start(labels_np, second.astype("int16"), x)
            km._handover["moved_at"] = moved_at.copy()
            km._handover_finish(order, n)
            results.append((km.closing_handover_stats, km._pass_sums.astype("float64"),
                            np.asarray(km._pass_counts, dtype="float64"), labels_np))
        else:
            # Compare the same raw FP32 representation on CPU and CUDA.
            km = QuantizedEmeans(d, k, nepochs=1, batch_size=500,
                                 assignment_backend="native", quantizer=None, assignment_chunk_size=500)
            tx = torch.from_numpy(x).to(device)
            km.begin(n, torch.from_numpy(centroids).to(device))
            km._prepare_input(tx)
            labels_t = torch.from_numpy(owner.copy()).to(device)  # Rewritten in place too.
            km._handover_start(labels_t, tx, second=True)
            km._handover["second"].copy_(torch.from_numpy(second).to(device))
            km._handover["moved_at"].copy_(torch.from_numpy(moved_at).to(device))
            km._handover_finish(torch.from_numpy(order).to(device), n)
            results.append((km.closing_handover_stats, km._pass_sums.double().cpu().numpy(),
                            km._pass_counts.double().cpu().numpy(), labels_t.cpu().numpy()))
    (stats_np, sums_np, counts_np, labels_np), (stats_t, sums_t, counts_t, labels_t) = results
    np.testing.assert_array_equal(labels_np, labels_t)
    case.assertGreater(int((labels_np != owner).sum()), 0)
    case.assertEqual(stats_np, stats_t)
    case.assertGreater(stats_np["second"], 0)
    case.assertGreater(stats_np["searched"], 0)
    np.testing.assert_array_equal(counts_np, counts_t)
    np.testing.assert_allclose(sums_np, sums_t, rtol=1e-5, atol=1e-3)


class TestHandoverParity(unittest.TestCase):
    def test_numpy_and_tensor_classes_agree_on_cpu(self):
        _check_handover_parity(self, "cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_numpy_and_tensor_classes_agree_on_cuda(self):
        _check_handover_parity(self, "cuda")


class TestClosingHandoverCpu(unittest.TestCase):
    def test_rows_of_centroid_revived_while_closing_are_assigned_again(self):
        x, init = _handover_mixture()
        _check_closing_handover(self, x, init, ("auto",))


@unittest.skipUnless(TRITON_GPU and not torch.version.hip, "Triton NVIDIA GPU required")
class TestClosingLayouts(unittest.TestCase):
    def test_strided_twin_closing_matches_contiguous_with_actual_moves(self):
        # Reuse the hand-made twin state: actual closing moves are guaranteed,
        # independently of floating training/atomic accumulation trajectories.
        x, initial, owner, second, order, events, moved_at = _twin_problem()
        k, d = initial.shape
        x, initial = torch.from_numpy(x).cuda(), torch.from_numpy(initial).cuda()
        order = torch.from_numpy(order).cuda()
        models = [(QuantizedEmeans, {"quantizer": None})]
        if torch.cuda.get_device_capability() >= (8, 0):
            models.append((Emeans, {}))  # Automatic FP32 input represents BF16.
        for cls, options in models:
            with self.subTest(model=cls.__name__):
                model = cls(d, k, nepochs=1, batch_size=500,
                            assignment_backend="triton", **options)
                model.begin(len(x), initial)
                model._prepare_input(x)
                labels = torch.from_numpy(owner.copy()).cuda()
                model._handover_start(labels, x, second=True)
                model._handover["second"].copy_(torch.from_numpy(second).cuda())
                model._handover["moved_at"].copy_(torch.from_numpy(moved_at).cuda())
                model._handover["events"] = [(torch.from_numpy(t).cuda(), torch.from_numpy(s).cuda(), None, b)
                                             for t, s, b in events]
                model._pass_sums, model._pass_counts = torch.zeros(k, d, device="cuda"), torch.zeros(k, device="cuda")
                close = model._close_split_centroids
                witnessed = []

                def compare(order, rows, labels, values, moved_at, events, stale_rows,
                            model=model, close=close, witnessed=witnessed):
                    before = labels.clone()
                    sums, counts = model._pass_sums.clone(), model._pass_counts.clone()
                    close(order, rows, labels, values, moved_at, events, stale_rows)
                    expected = labels.clone(), model._pass_sums.clone(), model._pass_counts.clone()
                    self.assertTrue(events)
                    self.assertGreater(int((expected[0] != before).sum()), 0)
                    from faiss.contrib.e_means.e_means_torch import _closing_centroid_values
                    means = _closing_centroid_values(expected[1], expected[2], model._centroids)
                    padded = values.new_empty((len(values), 2 * values.shape[1] + 1))
                    sliced = padded[:, 1::2]
                    sliced.copy_(values)
                    transposed = values.t().contiguous().t()
                    for source in (sliced, transposed):
                        labels.copy_(before)
                        model._pass_sums.copy_(sums)
                        model._pass_counts.copy_(counts)
                        contiguous = torch.Tensor.contiguous

                        def bounded(tensor, *args, **kwargs):
                            self.assertFalse(tensor is source, "whole closing input copied")
                            return contiguous(tensor, *args, **kwargs)

                        with mock.patch.object(torch.Tensor, "contiguous", bounded):
                            close(order, rows, labels, source, moved_at, events, stale_rows)
                        for actual, wanted in zip((labels, model._pass_sums, model._pass_counts), expected):
                            torch.testing.assert_close(actual, wanted, rtol=0, atol=0)
                        actual_means = _closing_centroid_values(model._pass_sums, model._pass_counts,
                                                                model._centroids)
                        torch.testing.assert_close(actual_means, means, rtol=0, atol=0)
                    witnessed.append(len(events))

                model._close_split_centroids = compare
                model._handover_finish(order, len(x))
                self.assertTrue(witnessed)


@unittest.skipUnless(TRITON_CUDA, "CUDA with Triton required")
class TestClosingHandover(unittest.TestCase):
    def test_triton_second_labels_match_reference(self):
        from faiss.contrib.e_means.triton_assignment import _use_split_k, assign_rows
        torch.manual_seed(0)
        # Second labels resolved after the scan (d <= 128) and searched in it (d > 128), on
        # both kernels: direct (the paper's 32768-row batches) and split-K, padded included.
        for b, k, d, split in ((32768, 4096, 96, False), (32768, 4096, 128, False),
                               (32768, 4096, 256, False), (4096, 2048, 96, True),
                               (128, 8192, 128, True), (300, 5000, 100, True),
                               (128, 8192, 256, True), (2048, 8192, 1024, True)):
            self.assertEqual(_use_split_k(b, k, d, True), split, (b, k, d))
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


@unittest.skipUnless(importlib.util.find_spec("triton"), "Triton required")
class TestTritonFullDSharedMemory(unittest.TestCase):
    def test_capacity_selection_and_device_property_cache(self):
        from faiss.contrib.e_means import triton_assignment as backend

        default = backend._FULL_D_CONFIG
        device = torch.device("cuda", 3)
        with mock.patch.object(torch.version, "hip", None):
            for capability, limit, expected_k in (
                ((7, 5), 65536, 64), ((7, 5), 98303, 64),
                ((7, 0), 98304, 128), ((7, 5), 101376, 128),
                ((8, 0), 49152, 128), ((8, 6), 101376, 128),
                ((9, 0), 232448, 128), ((10, 0), 232448, 128),
            ):
                with self.subTest(capability=capability, limit=limit), mock.patch.object(
                    backend, "_cuda_assignment_device_properties",
                    return_value=(capability, limit),
                ) as properties:
                    self.assertEqual(backend._full_d_config(device),
                                     (default[0], expected_k, default[2], default[3]))
                    if expected_k == 128:
                        self.assertIs(backend._full_d_config(device), default)
                    self.assertTrue(all(call == mock.call(3)
                                        for call in properties.call_args_list))
            with mock.patch.object(backend, "_cuda_assignment_device_properties",
                                   return_value=((7, 5), 49152)):
                with self.assertRaisesRegex(RuntimeError, "cuda:3; device limit is 49152"):
                    backend._full_d_config(device)
            with mock.patch.object(torch.cuda, "current_device", return_value=2), \
                 mock.patch.object(backend, "_cuda_assignment_device_properties",
                                   return_value=((7, 5), 65536)) as properties:
                self.assertEqual(backend._full_d_config(torch.device("cuda"))[1], 64)
                properties.assert_called_once_with(2)
        with mock.patch.object(torch.version, "hip", "test"), mock.patch.object(
            backend, "_cuda_assignment_device_properties",
            side_effect=AssertionError("HIP queried CUDA properties"),
        ):
            self.assertEqual(backend._full_d_config(device), default)

        backend._cuda_assignment_device_properties.cache_clear()
        try:
            utils = mock.Mock()
            utils.get_device_properties.return_value = {"max_shared_mem": 65536}
            with mock.patch.object(torch.cuda, "get_device_capability", return_value=(7, 5)) as cc, \
                 mock.patch.object(backend.triton.runtime, "driver", mock.Mock(active=mock.Mock(utils=utils))):
                for index in (3, 3, 1, 1):
                    self.assertEqual(backend._cuda_assignment_device_properties(index),
                                     ((7, 5), 65536))
                self.assertEqual(cc.call_args_list, [mock.call(3), mock.call(1)])
                self.assertEqual(utils.get_device_properties.call_args_list,
                                 [mock.call(3), mock.call(1)])
        finally:
            backend._cuda_assignment_device_properties.cache_clear()

    @unittest.skipUnless(TRITON_GPU, "Triton GPU required")
    def test_full_d_tiles_exact_outputs_ties_and_second_labels(self):
        from faiss.contrib.e_means import triton_assignment as backend

        device = torch.device("cuda", torch.cuda.current_device())
        hip = torch.version.hip is not None
        capability, limit = ((None, None) if hip
                             else backend._cuda_assignment_device_properties(device.index))
        dtypes = [torch.float16]
        if hip or capability >= (8, 0):
            dtypes.append(torch.bfloat16)
        # The real low-memory route runs K64. Compare both shapes only where
        # K128 is legal; never try to launch the known oversized T4 config.
        tiles = ([backend._full_d_config(device)[1]] if hip
                 else [64] if capability < (8, 0) and limit < 98304 else [128, 64])
        generator = torch.Generator(device=device).manual_seed(5918)
        for dtype in dtypes:
            for d in (65, 96, 100, 128):
                for k in (16, 65, 129, 512):
                    rows = (torch.randint(-4, 5, (97, d), device=device,
                                          generator=generator).float() / 4).to(dtype)
                    centers = (torch.randint(-4, 5, (k, d), device=device,
                                             generator=generator).float() / 4).to(dtype)
                    # Exact ties on either side of the new tile boundary.
                    if k > 64:
                        centers[64].copy_(centers[63])
                        rows[0].copy_(centers[63])
                    if k > 100:
                        centers[100].copy_(centers[10])
                        rows[1].copy_(centers[10])
                    saved = rows.clone(), centers.clone()
                    norms = centers.float().square().sum(1)
                    scores = norms.double()[None] - 2 * rows.double() @ centers.double().t()
                    order = torch.argsort(scores, dim=1, stable=True)
                    self.assertFalse(backend._use_split_k(len(rows), k,
                                                          (d + 15) // 16 * 16, True))
                    for mode in ("l2", "score", "spherical"):
                        truth = scores if mode != "l2" else (scores + rows.double().square().sum(1)[:, None])
                        reference = None
                        for outputs in (0, 1, 2):
                            for tile in tiles:
                                with self.subTest(dtype=dtype, d=d, k=k, mode=mode,
                                                  outputs=outputs, tile=tile):
                                    second = torch.full((97,), -123., device=device) if outputs else None
                                    second_ids = (torch.full((97,), -123, device=device, dtype=torch.int32)
                                                  if outputs == 2 else None)
                                    config = (64, tile, 4, backend._NUM_STAGES)
                                    with mock.patch.object(backend, "_full_d_config", return_value=config):
                                        distance, labels = backend.assign_rows(
                                            rows, centers, norms, spherical=mode == "spherical",
                                            return_score=mode == "score", second_out=second,
                                            second_labels_out=second_ids,
                                        )
                                    self.assertEqual(distance.dtype, torch.float32)
                                    self.assertEqual(labels.dtype, torch.int64)
                                    self.assertTrue(torch.equal(labels, order[:, 0]))
                                    self.assertTrue(torch.equal(distance.double(),
                                                                truth.gather(1, order[:, :1]).flatten()))
                                    if k > 64:
                                        self.assertEqual(labels[0].item(), 63)
                                    if k > 100:
                                        self.assertEqual(labels[1].item(), 10)
                                    if second is not None:
                                        self.assertTrue(torch.equal(second.double(),
                                                                    truth.gather(1, order[:, 1:2]).flatten()))
                                    if second_ids is not None:
                                        self.assertTrue(torch.equal(second_ids.long(), order[:, 1]))
                                    actual = tuple(t.clone() for t in (distance, labels))
                                    if reference is None:
                                        reference = actual
                                    else:
                                        for value, expected in zip(actual, reference):
                                            self.assertTrue(torch.equal(value, expected))
                                    for value, expected in zip((rows, centers), saved):
                                        self.assertTrue(torch.equal(value, expected))
                    # Finally exercise the unmodified hardware selection itself.
                    actual, labels = backend.assign_rows(rows, centers, norms)
                    self.assertTrue(torch.equal(labels, order[:, 0]))
                    self.assertTrue(torch.equal(actual.double(),
                                                (scores + rows.double().square().sum(1)[:, None])
                                                .gather(1, order[:, :1]).flatten()))


if __name__ == "__main__":
    unittest.main()
