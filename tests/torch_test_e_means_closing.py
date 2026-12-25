# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Closing consistency on the base sharded/caller APIs; no cost integration."""
import datetime
import tempfile
import unittest

import torch
import torch.distributed as dist

from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer
from faiss.contrib.e_means.sharded_centroids import EmeansShardedCentroids


def _completed_closing_model(group, rows, labels, initial, budget, dtype, *, quantizer=None, spherical=False):
    """Complete normal CUDA caller batches using independently supplied totals."""
    size, rank = dist.get_world_size(group), dist.get_rank(group)
    local_k = len(initial) // size
    shard = slice(rank * local_k, (rank + 1) * local_k)
    model = EmeansShardedCentroids(initial.shape[1], len(initial), group=group,
                                   nepochs=budget, batch_size=len(rows), alpha0=.5, unused_threshold=0,
                                   assignment_chunk_size=1, quantizer=quantizer, spherical=spherical,
                                   assignment_backend="native")
    # Public partial EMA leaves a nontrivial distance before fresh closing;
    # no private centroid mutation is needed to check its accounting.
    model.begin(len(rows), initial[shard])
    model.accumulate(rows[:0])  # Public typed input; no assignment kernel for supplied totals.
    local_n = len(rows) // size
    represented = rows if quantizer is None else quantizer.decode(quantizer.compute_codes(rows))
    for epoch_rows in model.recipe["epoch_rows"]:
        indices = torch.cat([torch.arange(r * local_n, r * local_n + epoch_rows // size,
                                          device=rows.device) for r in range(size)])
        sums = torch.zeros(local_k, rows.shape[1], dtype=dtype, device=rows.device)
        counts = torch.zeros(local_k, dtype=dtype, device=rows.device)
        for j in range(local_k):
            selected = represented[indices[labels[indices] == j + rank * local_k]].to(dtype)
            sums[j] = selected.sum(0)
            counts[j] = len(selected)
        model.update(dict(
            sums=sums, counts=counts,
            objective=torch.zeros(
                (), dtype=torch.float64, device=rows.device),
            n=epoch_rows))
        model.end_epoch()
    return model, represented


class TestClosingConsistency(unittest.TestCase):


    @unittest.skipUnless(torch.cuda.is_available() and dist.is_nccl_available(), "requires CUDA and NCCL")
    def test_cuda_typed_saved_and_fresh_closing(self):
        with tempfile.TemporaryDirectory() as directory:
            dist.init_process_group("nccl", init_method="file://" + directory + "/closing",
                                    rank=0, world_size=1, timeout=datetime.timedelta(seconds=90))
            try:
                initial = torch.tensor([[10.], [20.]], device="cuda")
                rows = torch.zeros(10, 1, device="cuda")
                labels = torch.zeros(10, dtype=torch.int64, device="cuda")
                for dtype in (torch.float32, torch.float64, torch.int64):
                    for budget in (.6, 2.6):
                        with self.subTest(dtype=dtype, budget=budget):
                            saved, _ = _completed_closing_model(dist.group.WORLD, rows, labels, initial, budget, dtype)
                            coverage = saved.recipe["epoch_rows"][-1]
                            codes = torch.full((10,), -1, dtype=torch.int32)
                            codes[:coverage] = 0
                            before = codes.clone()
                            result = saved.final_closing_mean([rows[:3], rows[3:]], assignments=codes, chunk_rows=2)
                            torch.testing.assert_close(result, torch.tensor([[0.], [20.]], device="cuda"), rtol=0, atol=0)
                            self.assertEqual(saved.closing_stats["assignment_mse"], 0.)
                            self.assertEqual(saved.closing_stats["rows"], coverage)
                            torch.testing.assert_close(codes, before, rtol=0, atol=0)
                            self.assertIs(saved.finalize(), result)
                            with self.assertRaisesRegex(RuntimeError, "complete epochs"):
                                saved.final_closing_mean([rows])

                            fresh, _ = _completed_closing_model(dist.group.WORLD, rows, labels, initial, budget, dtype)
                            frozen = fresh.current_centroids().clone()
                            # Zero rows and D=1: each distance is fl32(c²), accumulated in FP64.
                            error = (rows.double()[:, None] - frozen.double()[None]).square().sum(2).min(1).values.float().double().mean()
                            result = fresh.final_closing_mean([rows[:3], rows[3:]])
                            torch.testing.assert_close(result, torch.tensor([[0.], [20.]], device="cuda"), rtol=0, atol=0)
                            self.assertEqual(fresh.closing_stats["assignment_mse"], error.item())
                            self.assertIs(fresh.finalize(), result)

                # Supplied typed labels do not execute an encoded assignment kernel.
                for dtype in (torch.int8, torch.uint8):
                    rows = torch.tensor([-2, -1, 0, 1, 2, 3] if dtype == torch.int8 else [0, 1, 2, 3, 4, 5],
                                        dtype=dtype, device="cuda")[:, None]
                    labels = torch.zeros(len(rows), dtype=torch.int64, device="cuda")
                    saved, _ = _completed_closing_model(dist.group.WORLD, rows, labels, initial, 1, torch.int64)
                    result = saved.final_closing_mean([rows], assignments=labels.cpu().int(), chunk_rows=2)
                    torch.testing.assert_close(result[0], rows.double().mean(0).float())
                    torch.testing.assert_close(result[1], initial[1], rtol=0, atol=0)
                    error = (rows.double() - result[0].double()).square().mean().item()
                    self.assertAlmostEqual(saved.closing_stats["assignment_mse"], error, places=6)

                floating = torch.tensor([0., .5, 1., 2., 2.5, 3.], device="cuda")[:, None]
                for quantizer in (CastQuantizer(1, torch.bfloat16, center=True), Int8Quantizer(1)):
                    quantizer.train(floating)
                    labels = torch.zeros(len(floating), dtype=torch.int64, device="cuda")
                    saved, represented = _completed_closing_model(dist.group.WORLD, floating, labels,
                                                                  initial, 1, torch.float32, quantizer=quantizer)
                    scan = quantizer.compute_codes(floating) if quantizer.dtype == torch.int8 else floating
                    result = saved.final_closing_mean([scan], assignments=labels.cpu().int(), chunk_rows=2)
                    torch.testing.assert_close(result[0], represented.double().mean(0).float())
                    torch.testing.assert_close(result[1], initial[1], rtol=0, atol=0)

                spherical_rows = torch.tensor([[1., 0.], [0., 1.], [1., 0.], [0., 1.]], device="cuda")
                spherical_initial = torch.tensor([[1., 0.], [-1., 0.]], device="cuda")
                labels = torch.zeros(4, dtype=torch.int64, device="cuda")
                spherical, _ = _completed_closing_model(dist.group.WORLD, spherical_rows, labels,
                                                        spherical_initial, 1, torch.float32, spherical=True)
                result = spherical.final_closing_mean([spherical_rows])
                expected = torch.nn.functional.normalize(torch.tensor([[1., 1.], [-1., 0.]], device="cuda"), dim=1)
                torch.testing.assert_close(result, expected)
                rejected, _ = _completed_closing_model(dist.group.WORLD, spherical_rows, labels,
                                                       spherical_initial, 1, torch.float32, spherical=True)
                with self.assertRaisesRegex(ValueError, "spherical=False"):
                    rejected.final_closing_mean([spherical_rows], assignments=labels.cpu().int())

                rows = torch.zeros(4, 1, device="cuda")
                labels = torch.zeros(4, dtype=torch.int64, device="cuda")
                rejected, _ = _completed_closing_model(dist.group.WORLD, rows, labels, initial, 1, torch.float32)
                with self.assertRaisesRegex(ValueError, "counts differ"):
                    rejected.final_closing_mean([rows], assignments=torch.ones(4, dtype=torch.int32))
                with self.assertRaises(RuntimeError):
                    rejected.finalize()
            finally:
                dist.destroy_process_group()


if __name__ == "__main__":
    unittest.main()
