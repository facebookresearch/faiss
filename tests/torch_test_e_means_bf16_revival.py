# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Represented IVF first/second choices, including absent candidates."""

import unittest

import torch

from faiss.contrib.e_means.ivf_flat import IndexIVFFlat


def _index(coarse, candidates, nprobe, **kwargs):
    index = IndexIVFFlat(coarse, nprobe=nprobe, **kwargs)
    index.dtype = "bf16"
    index.add(candidates)
    return index


class TestBF16Removal(unittest.TestCase):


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


if __name__ == "__main__":
    unittest.main()
