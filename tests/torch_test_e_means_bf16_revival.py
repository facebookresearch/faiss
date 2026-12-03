# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""BF16 removal revival: CPU selection/collectives and optional CUDA kernels."""

import datetime
import tempfile
import unittest
from unittest import mock

import numpy as np
import torch
import torch.distributed as dist

from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
from faiss.contrib.e_means.ivf_flat import IndexIVFFlat
from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.sharded_centroids import (
    EmeansShardedCentroids, _partial_removal_donors,
    _removal_candidates, _removal_scalar_stats,
)
from faiss.contrib.e_means.sharded_centroids_ivf import EmeansShardedCentroidsIVF
from faiss.contrib.e_means.torch_backend import TorchBackend
from faiss.contrib.e_means.device_capability import nvidia_capability


class _CPUAssignment(TorchBackend):
    """Evaluate rounded BF16 operands with CPU FP32 dots."""

    def assign(self, rows, centroids, *args, **kwargs):
        return super().assign(rows.float(), centroids.float(), *args, **kwargs)


def _index(coarse, candidates, nprobe, **kwargs):
    index = IndexIVFFlat(coarse, nprobe=nprobe, **kwargs)
    index.dtype = "bf16"
    index.add(candidates)
    return index


def _ivf_revival_worker(rank, rendezvous, device_type):
    torch.set_num_threads(1)
    device = torch.device(device_type, rank) if device_type == "cuda" else torch.device("cpu")
    if device_type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group("nccl" if device_type == "cuda" else "gloo",
                            init_method=rendezvous, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=120))
    try:
        check = unittest.TestCase()
        initial = torch.tensor([[0., 0.], [.25, 0.], [10., 0.],
                                [10.25, 0.], [30., 0.], [50., 0.]], device=device)
        coarse = initial[[0, 2, 5]]
        shard = slice(rank * 3, (rank + 1) * 3)
        model = EmeansShardedCentroidsIVF(2, 6, group=dist.group.WORLD,
                                          nlist=3, nprobe=1, batch_size=2)
        QuantizedEmeans.begin(model, 20, initial[shard])
        model._ivf = _index(coarse, initial[shard], 1)
        model._prepare_assignment()  # Training prepares global routing occupancy.
        all_centroids = initial.clone()
        # Only rank 0 ranks the donors. The two equal-gain winners must be
        # IDs 1 and 3, and both owners receive the same split decisions.
        state = torch.tensor([[1., 0., 0.], [20., 0., 10.], [2., 0., 0.],
                              [20., 0., 10.], [20., 0., 10.], [20., 0., 10.]], device=device)
        model._usage.fill_(1)
        model._removal_stats.copy_(state[shard])
        model._axes[:] = torch.tensor([1., 0.], device=device)
        oracle = QuantizedEmeans(2, 6, quantizer=CastQuantizer(2, torch.bfloat16))
        oracle.begin(20, all_centroids)
        oracle._usage.fill_(1)
        oracle._removal_stats.copy_(state)
        oracle._axes[:] = torch.tensor([1., 0.], device=device)
        oracle._apply_splits(torch.tensor([1, 3], device=device),
                             torch.tensor([0, 2], device=device))
        check.assertEqual(model._revive_unused(torch.Generator()), 2)
        for name in ("_centroids", "_usage", "_removal_stats", "_axes"):
            torch.testing.assert_close(getattr(model, name), getattr(oracle, name)[shard], rtol=0, atol=0)
        # A split invalidates cached lengths. A check before another update
        # recomputes them; only rank 0 receives the global FP32 table.
        scalars = model._gather_removal_scalars()
        if rank == 0:
            torch.testing.assert_close(scalars,
                                       _removal_scalar_stats(oracle._removal_stats, oracle._usage).float())
        else:
            check.assertEqual(scalars.shape, (0, 3))
        model._removal_stats[:, -1].fill_(10.)
        check.assertEqual(model._revive_unused(torch.Generator()), 0)
        model._removal_stats[:, -1].zero_()
        model._usage.zero_()
        check.assertEqual(model._revive_unused(torch.Generator()), 0)  # Candidates, but no donors.
    finally:
        dist.destroy_process_group()


def _ivf_statistics_worker(rank, rendezvous):
    """Exercise the default IVF backend against its unfused statistics path."""
    from faiss.contrib.e_means import ivf_kernels, triton_assignment

    torch.set_num_threads(1)
    torch.cuda.set_device(rank)
    device = torch.device("cuda", rank)
    dist.init_process_group("nccl", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=60))
    try:
        check = unittest.TestCase()
        for d in (17, 1024):
            generator = torch.Generator(device=device).manual_seed(53)
            initial = torch.randn(32, d, device=device, generator=generator)
            rows = torch.randn(64, d, device=device, generator=generator)
            shard = slice(rank * 16, (rank + 1) * 16)
            local = rows[rank * 32:(rank + 1) * 32]
            models = []
            for _ in range(2):
                model = EmeansShardedCentroidsIVF(d, 32, group=dist.group.WORLD,
                                                  nlist=2, nprobe=2, batch_size=64, nepochs=3, alpha0=.5, seed=7)
                model.begin(256, initial[shard])
                model._ivf = _index(initial[:2], initial[shard], 2)
                # Include an axis whose squared norm overflows FP32.
                model._removal_stats[1, :-1] = 1e20
                models.append(model)
            actual, expected = models
            with mock.patch.object(expected, "_use_fused_owned_statistics", return_value=False), \
                 mock.patch.object(expected, "_update_removal_statistics", return_value=False), \
                 mock.patch.object(ivf_kernels, "accumulate_owned", wraps=ivf_kernels.accumulate_owned) as accumulate, \
                 mock.patch.object(triton_assignment, "removal_update", wraps=triton_assignment.removal_update) as update:
                for _ in range(2):
                    stats = []
                    for model in models:
                        check.assertIsNone(model.accumulate(local[:16])["sums"])
                        stats.append(model.accumulate(local[16:]))
                    check.assertEqual(actual._assignment_backend, "native")
                    for key in ("sums", "counts", "removal", "objective"):
                        torch.testing.assert_close(stats[0][key], stats[1][key], rtol=1e-4, atol=1e-4)
                    for model, batch in zip(models, stats):
                        model.update(batch)
                    for name in ("_centroids", "_usage", "_removal_stats", "_axes", "_batch_removal"):
                        torch.testing.assert_close(getattr(actual, name), getattr(expected, name),
                                                   rtol=1e-4, atol=1e-4)
                    check.assertFalse(bool(actual._batch_removal.any()))
                    expected_scalars = _removal_scalar_stats(expected._removal_stats, expected._usage).float()
                    actual_norms = torch.linalg.vector_norm(actual._removal_stats[:, :-1],
                                                            dim=1, dtype=torch.float64).float()
                    torch.testing.assert_close(actual._axis_norms, actual_norms, rtol=1e-6, atol=1e-6)
                    full_expected = expected._gather_local(expected_scalars)
                    # No vector-table scan or CPU cost transfer is needed
                    # after a normal update writes the cached axis lengths.
                    with mock.patch.object(torch.linalg, "vector_norm",
                                           side_effect=AssertionError("recomputed cached norms")):
                        scalars = actual._gather_removal_scalars()
                    check.assertEqual(scalars.dtype, torch.float32)
                    if rank == 0:
                        torch.testing.assert_close(scalars, full_expected, rtol=1e-4, atol=1e-4)
                    else:
                        check.assertEqual(scalars.shape, (0, 3))
                check.assertEqual(accumulate.call_count, 4)
                check.assertEqual(update.call_count, 2)
        _owner_keys(rank, device)
        model = EmeansShardedCentroidsIVF(2, 2, group=dist.group.WORLD, quantizer=None,
                                          nlist=1, nprobe=1, coarse_niter=1, nepochs=1,
                                          batch_size=2, alpha0=1, assignment_chunk_size=1)
        model.begin(2, torch.tensor([[.5 + .25 * rank, 0.]], device=device))
        model._axes[:] = torch.tensor([1., 0.], device=device)
        stats = model.accumulate(torch.zeros(1, 2, dtype=torch.int8, device=device))
        expected = torch.tensor([[.5, 0., .625] if rank == 0 else [0., 0., 0.]], device=device)
        torch.testing.assert_close(stats["removal"], expected, rtol=0, atol=0)
        assert stats["counts"].item() == (2 if rank == 0 else 0)
        model.update(stats)
        model.end_epoch()
        model.finalize()
    except BaseException:
        # Report an assertion before NCCL teardown waits for another rank.
        import traceback
        traceback.print_exc()
        raise
    finally:
        dist.destroy_process_group()


def _owner_keys(rank, device):
    cases = [(torch.tensor([[8192., 0.]], device=device),
              torch.tensor([[0., 1.], [0., 0.]], device=device), 1, 1.)]
    cap = nvidia_capability(device) if device.type == "cuda" else None
    if cap in ((8, 0), (9, 0), (10, 0)):
        rows = torch.full((1, 512), -128, device=device, dtype=torch.int8)
        rows[0, -1] = 0
        for last, margin in (([0., 1.], 1.), ([1., 1.], 0.)):
            centers = torch.full((2, 512), 127., device=device)
            centers[:, -1] = torch.tensor(last, device=device)
            cases.append((rows, centers, 0, margin))
    if cap in ((9, 0), (10, 0), (10, 3)):
        centers = torch.full((4, 128), 448., device=device)
        centers[:, -1] = torch.tensor([.25, .125, .5, .75], device=device)
        rows = torch.full((2, 128), 448., device=device)
        rows[:, -1] = 0
        cases.append((rows.to(torch.float8_e4m3fn), centers, 0, -.046875))
    for rows, centers, winner, margin in cases:
        k = len(centers) // 2
        model = EmeansShardedCentroids(rows.shape[1], len(centers), group=dist.group.WORLD,
                                       quantizer=None, assignment_backend="native" if cap is None else "triton",
                                       nepochs=1, batch_size=2 * len(rows), assignment_chunk_size=1)
        QuantizedEmeans.begin(model, 2 * len(rows), centers[rank * k:(rank + 1) * k])
        model.accumulate(rows[:0])  # Bind raw dtype and its cost state.
        model._axes.zero_()
        model._axes[:, 0] = 1
        stats = model.accumulate(rows)
        assert stats["labels"].tolist() == [winner] * len(rows)
        expected = torch.zeros_like(stats["removal"])
        if winner // k == rank:
            residual = rows[0].float() - centers[winner]
            expected[winner % k, :-1] = 2 * len(rows) * residual[0] * residual
            expected[winner % k, -1] = 2 * len(rows) * margin
        torch.testing.assert_close(stats["removal"], expected, rtol=1e-5, atol=0)
        model.update(stats)
        model.end_epoch()
        model.finalize()


def _collective_worker(rank, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=datetime.timedelta(seconds=60))
    try:
        check = unittest.TestCase()
        initial = torch.tensor([[0., 0.], [2., 0.], [2., 0.], [10., 0.]])
        rows = torch.tensor([[.25, 0.], [2., .5], [9., .25], [1., 0.]])
        shard = slice(rank * 2, (rank + 1) * 2)
        for ivf in (False, True):
            cls = EmeansShardedCentroidsIVF if ivf else EmeansShardedCentroids
            kwargs = dict(nlist=2, nprobe=2) if ivf else dict(quantizer=CastQuantizer(2, torch.bfloat16))
            model = cls(2, 4, group=dist.group.WORLD, nepochs=2.6,
                        batch_size=4, alpha0=.5, assignment_chunk_size=1, **kwargs)
            # Exercise production owner logic on CPU; public begin requires CUDA.
            QuantizedEmeans.begin(model, 40, initial[shard])
            model._execution_backend = _CPUAssignment(model.centroid_chunk_size)
            if ivf:
                model._ivf = _index(initial[[0, 3]], initial[shard], 2)
            model._axes[:] = torch.tensor([1., 0.])
            local = rows[shard] if ivf else rows[shard].bfloat16()
            partial = model.accumulate(local[:1])
            check.assertIsNone(partial["sums"])
            stats = model.accumulate(local[1:])
            distances = (rows[:, None] - initial[None]).square().sum(-1)
            order = torch.argsort(distances, dim=1, stable=True)
            winner = order[:, 0]
            costs = distances.gather(1, order[:, 1:2]).flatten() - distances.gather(1, order[:, :1]).flatten()
            owned = (winner >= rank * 2) & (winner < (rank + 1) * 2)
            sums, counts = torch.zeros(2, 2), torch.zeros(2)
            removal = torch.zeros(2, 3)
            for i in torch.nonzero(owned).flatten():
                j = winner[i] - rank * 2
                sums[j] += rows[i]
                counts[j] += 1
                y = rows[i] - initial[winner[i]]
                removal[j, :2] += y[0] * y
                removal[j, 2] += costs[i]
            torch.testing.assert_close(stats["sums"], sums)
            torch.testing.assert_close(stats["counts"], counts)
            torch.testing.assert_close(stats["removal"], removal)
            check.assertEqual(stats["n"], 4)
            model.update(stats)
            torch.testing.assert_close(model._removal_stats, removal * .5)
            torch.testing.assert_close(model._batch_removal, torch.zeros_like(removal))

            # Adjacent candidates both move; Oja gain picks donors 3 then 2.
            model._centroids[:] = initial[shard]
            model._usage[:] = 1
            state = torch.tensor([[1., 0., 0.], [10., 0., 0.],
                                  [2., 0., 10.], [20., 0., 10.]])
            model._removal_stats[:] = state[shard]
            model._axes[:] = torch.tensor([1., 0.])
            oracle = QuantizedEmeans(2, 4, quantizer=CastQuantizer(2, torch.bfloat16))
            oracle.begin(40, initial)
            oracle._execution_backend = _CPUAssignment(oracle.centroid_chunk_size)
            oracle._usage[:] = 1
            oracle._removal_stats[:] = state
            oracle._axes[:] = torch.tensor([1., 0.])
            oracle._apply_splits(torch.tensor([3, 2]), torch.tensor([0, 1]))
            model._pass_sums = torch.full_like(model._centroids, 7)
            model._pass_counts = torch.tensor([3., 5.])
            check.assertEqual(model._revive_unused(torch.Generator(), chunk_rows=1), 2)
            for name in ("_centroids", "_usage", "_removal_stats", "_axes"):
                torch.testing.assert_close(getattr(model, name), getattr(oracle, name)[shard], rtol=0, atol=0)
            check.assertEqual(model.n_splits, 2)
            torch.testing.assert_close(model._pass_sums, torch.zeros_like(model._centroids), rtol=0, atol=0)
            torch.testing.assert_close(model._pass_counts, torch.zeros(2), rtol=0, atol=0)
            torch.testing.assert_close(model._discarded_closing_counts, torch.tensor([3., 5.]), rtol=0, atol=0)
        # One centroid per owner still has a global second candidate.
        model = EmeansShardedCentroids(1, 2, group=dist.group.WORLD,
                                       quantizer=CastQuantizer(1, torch.bfloat16), batch_size=2)
        QuantizedEmeans.begin(model, 2, torch.tensor([[float(rank)]]))
        check.assertIsNotNone(model._removal_stats)
        first = torch.tensor([0., 1., 0.]) if rank == 0 else torch.tensor([0., 0., 2.])
        labels = torch.zeros(3, dtype=torch.int64)
        winner, best, second = model._reduce_top2(first, labels, torch.full((3,), torch.inf))
        torch.testing.assert_close(winner, torch.tensor([0, 1, 0]))
        torch.testing.assert_close(best, torch.tensor([0., 0., 0.]))
        torch.testing.assert_close(second, torch.tensor([0., 1., 2.]))
        _owner_keys(rank, torch.device("cpu"))
    finally:
        dist.destroy_process_group()


class TestBF16Removal(unittest.TestCase):
    def test_candidate_selection(self):
        self._check_candidate_selection("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_candidate_selection(self):
        self._check_candidate_selection("cuda")

    def _check_candidate_selection(self, device):
        rng = np.random.RandomState(37)
        for n in (0, 1, 2, 17, 128, 1025):
            values = rng.randint(-3, 20, size=n).astype("float32")
            for special in (None, float("nan"), float("inf"), -float("inf")):
                removal = values.copy()
                if n and special is not None:
                    removal[-1] = special
                with np.errstate(invalid="ignore"):
                    median = np.median(removal.astype("float64")) if n else np.nan
                    candidates = np.flatnonzero((removal <= 0) | (removal.astype("float64") < .3 * median))
                candidates = candidates[np.argsort(removal[candidates], kind="stable")]
                actual = _removal_candidates(torch.as_tensor(removal, device=device))
                np.testing.assert_array_equal(actual.cpu().numpy(), candidates)
        # FP32 thresholds must still be compared in the original FP64 units.
        removal = np.array([.3, np.nextafter(np.float32(.3), np.float32(0)), 1., 1., 1.])
        np.testing.assert_array_equal(_removal_candidates(torch.as_tensor(removal, device=device)).cpu(), [1])
    def test_partial_donor_selection(self):
        self._check_partial_donor_selection("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_partial_donor_selection(self):
        self._check_partial_donor_selection("cuda")

    def _check_partial_donor_selection(self, device):
        rng = np.random.RandomState(83)
        gains = rng.randint(0, 7, size=1003).astype("float64")
        # Stable ties include FP64 gains that collapse to the same FP32 value.
        gains[3:7] = [np.inf, np.nan, 1. + 1e-10, 1.]
        usage = (rng.rand(len(gains)) > .25).astype("float64")
        for count in (0, 1, 5, 111, 750, 1003):
            kept = rng.permutation(len(gains))[:count]
            eligible = usage > 0
            eligible[kept] = False
            donors = np.flatnonzero(eligible)
            expected = donors[np.argsort(-gains[donors].astype("float32"), kind="stable")][:count]
            with mock.patch.object(torch, "argsort", wraps=torch.argsort) as sort:
                actual = _partial_removal_donors(kept,
                                                 torch.as_tensor(usage, device=device),
                                                 torch.as_tensor(gains, device=device))
                np.testing.assert_array_equal(actual.cpu().numpy(), expected)
                if len(expected):
                    sort.assert_called_once()
                    self.assertEqual(len(sort.call_args.args[0]), len(expected))
                else:
                    sort.assert_not_called()
        # Every gain is tied: select the lowest eligible IDs, not arbitrary
        # IDs from the kth-value kernel. Cover eligible NaNs as well.
        for gain in (0., float("inf"), float("nan")):
            result = _partial_removal_donors(np.array([1, 4]),
                                             torch.ones(7, device=device), torch.full((7,), gain, device=device))
            np.testing.assert_array_equal(result.cpu().numpy(), [0, 2])

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_ivf_cost_revival(self):
        self._check_ivf_cost_revival("cpu")

    @unittest.skipUnless(torch.cuda.device_count() >= 2 and dist.is_nccl_available(),
                         "requires two CUDA GPUs and NCCL")
    def test_cuda_ivf_cost_revival(self):
        self._check_ivf_cost_revival("cuda")

    def _check_ivf_cost_revival(self, device_type):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.start_processes(_ivf_revival_worker,
                                                  args=("file://" + directory + "/rendezvous", device_type),
                                                  nprocs=2, start_method="spawn")

    def test_ivf_top2(self):
        self._check_ivf_top2("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_ivf_top2(self):
        if torch.version.hip is None and torch.cuda.get_device_capability() < (8, 0):
            self.skipTest("BF16 IVF GEMM requires NVIDIA SM80 or later")
        self._check_ivf_top2("cuda")

    def _check_ivf_top2(self, device):
        torch.set_num_threads(1)
        generator = torch.Generator(device=device).manual_seed(19)
        coarse = torch.tensor([[0., 0.], [10., 0.], [20., 0.]], device=device)
        candidates = torch.randn(31, 2, generator=generator, device=device) * .25
        candidates[10:20, 0] += 10
        candidates[20:, 0] += 20
        candidates[1] = candidates[0]
        queries = torch.cat((candidates[:2], torch.randn(13, 2, generator=generator, device=device) * 10))
        reference = candidates.bfloat16().float()
        represented = queries.bfloat16().float()
        scores = reference.square().sum(1) - 2 * represented @ reference.T
        ids = torch.argsort(scores, dim=1, stable=True)[:, :2]
        index = _index(coarse, candidates, 3)
        actual_scores, actual_ids = index.search_2nn(queries)
        torch.testing.assert_close(actual_ids.long(), ids)
        torch.testing.assert_close(actual_scores, scores.gather(1, ids))
        first_scores, first_ids = index.search_1nn(queries)
        torch.testing.assert_close(first_scores, actual_scores[:, 0])
        torch.testing.assert_close(first_ids, actual_ids[:, 0])

    def test_ivf_missing_candidates(self):
        coarse = torch.tensor([[0.], [10.], [20.]])
        for candidates in (torch.empty(0, 1), torch.tensor([[0.]]), torch.tensor([[0.], [0.]])):
            index = _index(coarse, candidates, 3)
            scores, ids = index.search_2nn(torch.zeros(2, 1))
            expected = [0, 1] if len(candidates) == 2 else [0, -1] if len(candidates) == 1 else [-1, -1]
            torch.testing.assert_close(ids, torch.tensor([expected, expected], dtype=torch.int32))
            self.assertTrue(torch.isinf(scores[ids < 0]).all())
            empty_scores, empty_ids = index.search_2nn(torch.empty(0, 1))
            self.assertEqual(empty_scores.shape, (0, 2))
            self.assertEqual(empty_ids.shape, (0, 2))

    def test_bf16_selection_and_lazy_binding(self):
        initial = torch.tensor([[0.], [2.]])
        model = QuantizedEmeans(1, 2, batch_size=2)
        model.begin(4, initial)
        self.assertIsNone(model._removal_stats)
        model._bind_input_dtype(torch.bfloat16, cast=True)
        self.assertIsNone(model._unused_threshold)
        self.assertIsNone(model.recipe["unused_threshold"])
        self.assertEqual(model._removal_stats.shape, (2, 2))
        for dtype in (torch.float16, torch.float32):
            other = QuantizedEmeans(1, 2, quantizer=None)
            other.begin(4, initial)
            other._bind_input_dtype(dtype)
            self.assertEqual(other._removal_stats.shape, (2, 2))
            self.assertIsNone(other._unused_threshold)
            self.assertIsNone(other.recipe["unused_threshold"])
        for dtype in (torch.float8_e4m3fn, torch.int8):
            other = QuantizedEmeans(1, 2, quantizer=None)
            other.begin(4, initial)
            other._bind_input_dtype(dtype)
            self.assertEqual(other._removal_stats.shape, (2, 2))
            self.assertIsNone(other._unused_threshold)
            self.assertIsNone(other.recipe["unused_threshold"])
        for threshold in (0, .1):
            other = QuantizedEmeans(1, 2, quantizer=CastQuantizer(1, torch.bfloat16), unused_threshold=threshold)
            other.begin(4, initial)
            if threshold == 0:
                self.assertIsNone(other._removal_stats)
            else:
                self.assertEqual(other._removal_stats.shape, (2, 2))
            self.assertEqual(other._unused_threshold, threshold)

    @unittest.skipUnless(dist.is_available() and dist.is_gloo_available(), "requires Gloo")
    def test_owner_statistics_and_cost_splits(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.start_processes(_collective_worker,
                                                  args=("file://" + directory + "/rendezvous",),
                                                  nprocs=2, start_method="spawn")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_fused_owner_statistics(self):
        from faiss.contrib.e_means.ivf_kernels import accumulate_owned

        generator = torch.Generator(device="cuda").manual_seed(31)
        for d in (17, 128, 1024):
            for dtype in (torch.float32, torch.bfloat16):
                for cost in (False, True):
                    k, n, begin = 32, 513, 32
                    rows = torch.randn(n, d, device="cuda", generator=generator).to(dtype)
                    centroids = torch.randn(k, d, device="cuda", generator=generator)
                    axes = torch.randn_like(centroids)
                    axes /= axes.norm(dim=1, keepdim=True)
                    winners = torch.randint(2 * k, (n,), device="cuda", generator=generator)
                    margins = torch.rand(n, device="cuda", generator=generator) if cost else None
                    if cost:
                        winners[:3] = begin
                        margins[:3] = torch.tensor([float("nan"), float("inf"), float("-inf")], device="cuda")
                    reference = QuantizedEmeans(d, k, quantizer=None)
                    reference._centroids, reference._axes = centroids, axes
                    reference.centroid_begin = begin
                    expected = torch.zeros(k, d + 1, device="cuda")
                    expected_removal = torch.zeros_like(expected)
                    expected_obj = torch.zeros((), device="cuda", dtype=torch.float64)
                    reference._batch_removal = expected_removal
                    # Activate the ordinary owner Oja/removal path used by the
                    # COST kernel; constructing an unbound model leaves it off.
                    reference._removal_stats = torch.zeros_like(expected_removal) if cost else None
                    EmeansShardedCentroids._add_owned(reference, rows, winners,
                                                      expected[:, :-1], expected[:, -1], expected_obj, removal=margins)
                    actual, actual_removal = torch.zeros_like(expected), torch.zeros_like(expected)
                    actual_obj = torch.zeros_like(expected_obj)
                    self.assertTrue(accumulate_owned(rows, winners, centroids, axes,
                                                     actual, actual_removal if cost else None, actual_obj, margins, begin))
                    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)
                    if cost:
                        torch.testing.assert_close(actual_removal, expected_removal, rtol=1e-4, atol=1e-4)
                    torch.testing.assert_close(actual_obj, expected_obj, rtol=1e-10, atol=1e-6)

    @unittest.skipUnless(torch.cuda.device_count() >= 2 and dist.is_nccl_available(),
                         "requires two CUDA GPUs and NCCL")
    def test_cuda_ivf_fused_statistics(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.start_processes(_ivf_statistics_worker,
                                                  args=("file://" + directory + "/rendezvous",), nprocs=2, start_method="spawn")

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_centered_bf16_statistics(self):
        import importlib.util

        initial = torch.tensor([[1000., 1000.], [1002., 1000.], [1010., 1000.], [1020., 1000.]], device="cuda")
        rows = initial + torch.tensor([[.25, .5], [.5, -.25], [-.5, .25], [-1., .5]], device="cuda")
        backends = ["native"]
        if importlib.util.find_spec("triton") is not None:
            backends.append("triton")
            if (torch.version.hip is None
                    and nvidia_capability() == (9, 0)
                    and importlib.util.find_spec("cutlass") is not None):
                backends.append("cute")
        for backend in backends:
            with self.subTest(backend=backend):
                quantizer = CastQuantizer(2, torch.bfloat16, center=True)
                quantizer.train(rows)
                model = QuantizedEmeans(2, 4, nepochs=1, batch_size=4, alpha0=.5,
                                        assignment_backend=backend, quantizer=quantizer)
                model.begin(4, initial)
                model._axes[:] = torch.tensor([1., 0.], device="cuda")
                stats = model.accumulate(rows)
                encoded = quantizer.compute_codes(rows).float()
                represented = quantizer.compute_codes(initial).float()
                distances = (encoded[:, None] - represented[None]).square().sum(-1)
                order = distances.argsort(dim=1, stable=True)
                winner = order[:, 0]
                values = quantizer.decode(encoded.bfloat16())
                y = values - initial[winner]
                removal = torch.zeros(4, 3, device="cuda")
                margin = distances.gather(1, order[:, 1:2]) - distances.gather(1, order[:, :1])
                removal.index_add_(0, winner, torch.cat((y[:, :1] * y, margin), dim=1))
                sums = torch.zeros_like(initial).index_add_(0, winner, values)
                torch.testing.assert_close(stats["sums"], sums)
                torch.testing.assert_close(stats["removal"], removal, rtol=1e-5, atol=1e-5)



if __name__ == "__main__":
    unittest.main()
