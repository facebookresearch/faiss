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
