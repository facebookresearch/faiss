# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Python SWIG tests for IndexIVFPQ and IVFPQSearchParameters decode_gemm_mode."""

import unittest

import faiss
import numpy as np


class TestIVFPQDecodeGemm(unittest.TestCase):

    def make_dataset(self, nb=2400, nq=48, d=64, seed=123):
        rs = np.random.RandomState(seed)
        xb = rs.randn(nb, d).astype("float32")
        xb /= np.linalg.norm(xb, axis=1, keepdims=True)
        xq = rs.randn(nq, d).astype("float32")
        xq /= np.linalg.norm(xq, axis=1, keepdims=True)
        return xb, xq

    def test_search_parameters_bf16_and_fp16(self):
        xb, xq = self.make_dataset(d=64)
        quantizer = faiss.IndexFlatIP(64)
        index = faiss.IndexIVFPQ(
            quantizer, 64, 16, 16, 8, faiss.METRIC_INNER_PRODUCT
        )
        index.nprobe = 6
        index.pq.cp.niter = 5
        index.train(xb)
        index.add(xb)

        self.assertEqual(index.decode_gemm_mode, faiss.IVFPQDecodeGemmMode_NONE)
        self.assertEqual(index.decode_gemm_min_queries, 4)

        d_ref, i_ref = index.search(xq, 20)

        # Default NONE via IVFPQSearchParameters matches bit-for-bit.
        p_none = faiss.IVFPQSearchParameters()
        p_none.nprobe = 6
        self.assertEqual(
            p_none.decode_gemm_mode, faiss.IVFPQDecodeGemmMode_NONE
        )
        d_none, i_none = index.search(xq, 20, params=p_none)
        np.testing.assert_array_equal(d_ref, d_none)
        np.testing.assert_array_equal(i_ref, i_none)

        for mode, tol in [
            (faiss.IVFPQDecodeGemmMode_BF16, 5e-2),
            (faiss.IVFPQDecodeGemmMode_FP16, 1.5e-2),
        ]:
            params = faiss.IVFPQSearchParameters()
            params.nprobe = 6
            params.decode_gemm_mode = mode
            params.decode_gemm_min_queries = 2
            d_got, i_got = index.search(xq, 20, params=params)

            # Descending IP order and close score agreement.
            self.assertTrue(np.all(d_got[:, :-1] >= d_got[:, 1:]))
            np.testing.assert_allclose(d_ref[:, 0], d_got[:, 0], atol=tol)

            overlaps = [
                len(set(i_ref[q].tolist()) & set(i_got[q].tolist())) / 20.0
                for q in range(len(xq))
            ]
            self.assertGreaterEqual(float(np.mean(overlaps)), 0.94)

    def test_index_level_mode_and_serialization(self):
        xb, xq = self.make_dataset(d=48)
        quantizer = faiss.IndexFlatIP(48)
        index = faiss.IndexIVFPQ(
            quantizer, 48, 8, 16, 8, faiss.METRIC_INNER_PRODUCT
        )
        index.nprobe = 4
        index.pq.cp.niter = 5
        index.train(xb)
        index.add(xb)

        d_ref, _ = index.search(xq, 10)

        index.decode_gemm_mode = faiss.IVFPQDecodeGemmMode_FP16
        index.decode_gemm_min_queries = 2
        d_fp16, _ = index.search(xq, 10)
        np.testing.assert_allclose(d_ref[:, 0], d_fp16[:, 0], atol=1.5e-2)

        # Serialization format is unchanged.
        buf = faiss.serialize_index(index)
        loaded = faiss.deserialize_index(buf)
        self.assertEqual(
            loaded.decode_gemm_mode, faiss.IVFPQDecodeGemmMode_NONE
        )
        loaded.nprobe = 4
        loaded.decode_gemm_mode = faiss.IVFPQDecodeGemmMode_FP16
        loaded.decode_gemm_min_queries = 2
        d_loaded, _ = loaded.search(xq, 10)
        np.testing.assert_array_equal(d_fp16, d_loaded)


if __name__ == "__main__":
    unittest.main()
