# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import unittest
import torch
from faiss.contrib.e_means.ivf_flat import IndexIVFFlat


def represented_oracle(queries, candidates):
    operands = candidates.half()
    scores = operands.float().square().sum(1)[None] - 2 * (
        queries.half().float() @ operands.float().T
    )
    return scores.min(1)


def finite_output_regression(device):
    candidates = torch.stack((torch.full((1024,), 31.0), torch.full((1024,), 32.0))).to(
        device
    )
    query = candidates[1:]
    # Finite FP16 coordinates overflow a FP16 dot product at this dimension.
    for coarse in (torch.zeros((1, 1024), device=device), candidates.clone()):
        index = IndexIVFFlat(coarse, nprobe=len(coarse), query_chunk=1)
        index.add(candidates)
        scores, ids = index.search_1nn(query)
        assert torch.isfinite(scores).all()
        torch.testing.assert_close(ids.long(), torch.tensor([1], device=device))
        torch.testing.assert_close(
            scores, torch.tensor([-1048576.0], device=device), rtol=0, atol=0
        )
        direct = (query.double()[:, None] - candidates.double()).square().sum(2)
        torch.testing.assert_close(ids.long(), direct.argmin(1))
        if len(coarse) == 2:
            torch.testing.assert_close(
                index.list_sizes.long(), torch.ones(2, dtype=torch.int64, device=device)
            )
            assert index.route(query)[0, 0].item() == 1


class TestIVFFlat(unittest.TestCase):
    def test_public_search_matches_represented_reference(self):
        generator = torch.Generator().manual_seed(4)
        candidates = torch.randn(128, 8, generator=generator)
        candidates[1] = candidates[0]
        queries = torch.cat((candidates[:3], torch.randn(17, 8, generator=generator)))
        index = IndexIVFFlat(torch.zeros(4, 8), nprobe=4)
        index.add(candidates)
        scores, ids = index.search_1nn(queries)
        expected_scores, expected_ids = represented_oracle(queries, candidates)
        torch.testing.assert_close(scores, expected_scores, rtol=0, atol=0)
        torch.testing.assert_close(ids.long(), expected_ids, rtol=0, atol=0)
        self.assertEqual(ids[0].item(), 0)
        self.assertEqual(index.search_1nn(torch.empty(0, 8))[1].numel(), 0)

    def test_finite_1024d_inputs(self):
        finite_output_regression("cpu")

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("triton"),
        "CUDA and Triton required",
    )
    def test_cuda_finite_1024d_inputs(self):
        finite_output_regression("cuda:0")

    def _check_gather_lowp(self, dtype, d, stride):
        from faiss.contrib.e_means.ivf_kernels import gather_lowp

        generator = torch.Generator(device="cuda").manual_seed(0)
        rows = torch.randn(1000, stride, device="cuda", generator=generator)[:, :d]
        order = torch.randperm(1000, device="cuda", generator=generator)
        out = torch.empty((1000, d), device="cuda", dtype=dtype)
        norms = torch.empty(1000, device="cuda")
        self.assertTrue(gather_lowp(rows, order, out, norms))
        expected = rows[order].to(dtype)
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # Two FP32 summation orders of d nonnegative exact squares differ by at most 2(d-1)u of the sum.
        torch.testing.assert_close(
            norms, expected.float().square().sum(1), rtol=d * 2**-23, atol=0)

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("triton"),
        "CUDA and Triton required",
    )
    def test_gather_lowp_bf16(self):
        self._check_gather_lowp(torch.bfloat16, 1024, 1024)

    @unittest.skipUnless(
        torch.cuda.is_available() and importlib.util.find_spec("triton"),
        "CUDA and Triton required",
    )
    def test_gather_lowp_fp16_strided(self):
        self._check_gather_lowp(torch.float16, 200, 203)

    @unittest.skipUnless(
        torch.cuda.is_available() and torch.version.hip is None
        and importlib.util.find_spec("triton"),
        "NVIDIA CUDA and Triton required",
    )
    def test_auxiliary_backend_fused_ema_matches_native(self):
        from faiss.contrib.e_means.sharded_centroids_ivf import _AuxiliaryBackend
        from faiss.contrib.e_means.torch_backend import TorchBackend

        torch.manual_seed(0)
        for k, d, n, dtype in ((1000, 64, 4000, torch.float32),
                               (17, 1025, 128, torch.float64)):
            stats = torch.zeros((k, d + 1), device="cuda", dtype=dtype)
            labels = torch.randint(0, k // 2, (n,), device="cuda")  # half untouched
            stats[:, :-1].index_add_(
                0, labels, torch.randn(n, d, device="cuda", dtype=dtype))
            stats[:, -1].index_add_(
                0, labels, torch.ones(n, device="cuda", dtype=dtype))
            centroids = torch.randn(k, d, device="cuda")
            usage = torch.rand(k, device="cuda")
            wide = dtype == torch.float64
            for replace_usage in (False, True):
                with self.subTest(d=d, dtype=dtype, replace_usage=replace_usage):
                    expected = [centroids.clone(), usage.clone()]
                    actual = [centroids.clone(), usage.clone()]
                    TorchBackend(4096).update(
                        *expected, None, stats[:, :-1], stats[:, -1],
                        0.05, 0.95, replace_usage, wide=wide)
                    _AuxiliaryBackend(4096).update(
                        *actual, None, stats[:, :-1], stats[:, -1],
                        0.05, 0.95, replace_usage, wide=wide)
                    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
