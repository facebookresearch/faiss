# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.


import unittest
import numpy as np
import faiss
from faiss.contrib.datasets import SyntheticDataset


@unittest.skipIf(
    "CUVS" not in faiss.get_compile_options(), "only if CUVS is compiled in"
)
class TestBfKnn(unittest.TestCase):

    def test_large_k_search(self):
        k = 10_000
        ds = SyntheticDataset(32, 100_000, 100_000, 1000)
        res = faiss.StandardGpuResources()
        config = faiss.GpuIndexFlatConfig()
        config.use_cuvs = True
        index_gpu = faiss.GpuIndexFlatL2(res, ds.d, config)

        index_gpu.add(ds.get_database())

        # Try larger than 2048
        _, I = index_gpu.search(ds.get_queries(), k)
        np.testing.assert_equal(I.shape, (ds.nq, k))

    def test_braycurtis(self):
        # not implemented by cuVS, computed by the Faiss kernels
        metric = faiss.METRIC_BrayCurtis
        rs = np.random.RandomState(123)
        xb = rs.uniform(0.05, 1, (1000, 32)).astype("float32")
        xq = rs.uniform(0.05, 1, (20, 32)).astype("float32")
        Dref, Iref = faiss.knn(xq, xb, 12, metric=metric)

        res = faiss.StandardGpuResources()
        Dnew, Inew = faiss.knn_gpu(
            res, xq, xb, 12, metric=metric, use_cuvs=True
        )
        np.testing.assert_allclose(Dref, Dnew, atol=1e-5)
        np.testing.assert_array_equal(Iref, Inew)

        # the Faiss kernels have a maximum k of 2048 and no filter
        with self.assertRaisesRegex(RuntimeError, "up to 2048"):
            faiss.knn_gpu(res, xq, xb, 2049, metric=metric, use_cuvs=True)

        for use_float16 in False, True:
            config = faiss.GpuIndexFlatConfig()
            config.use_cuvs = True
            config.useFloat16 = use_float16
            index = faiss.GpuIndexFlat(res, 32, metric, config)
            index.add(xb)
            Dnew, Inew = index.search(xq, 12)
            np.testing.assert_allclose(Dref, Dnew, atol=1e-3)
            if not use_float16:
                np.testing.assert_array_equal(Iref, Inew)

            params = faiss.SearchParameters(sel=faiss.IDSelectorRange(0, 10))
            with self.assertRaisesRegex(RuntimeError, "IDSelector"):
                index.search(xq, 12, params=params)
            with self.assertRaisesRegex(RuntimeError, "up to 2048"):
                index.search(xq, 2049)

    def test_bfKnn(self):

        ds = SyntheticDataset(32, 0, 4321, 1234)

        Dref, Iref = faiss.knn(ds.get_queries(), ds.get_database(), 12)

        res = faiss.StandardGpuResources()

        # Faiss internal implementation
        Dnew, Inew = faiss.knn_gpu(
            res, ds.get_queries(), ds.get_database(), 12, use_cuvs=False
        )
        np.testing.assert_allclose(Dref, Dnew, atol=1e-4)
        np.testing.assert_array_equal(Iref, Inew)

        # cuVS version
        Dnew, Inew = faiss.knn_gpu(
            res, ds.get_queries(), ds.get_database(), 12, use_cuvs=True
        )
        np.testing.assert_allclose(Dref, Dnew, atol=1e-4)
        np.testing.assert_array_equal(Iref, Inew)

    def test_IndexFlat(self):
        ds = SyntheticDataset(32, 0, 4000, 1234)

        # add only first half of database
        xb = ds.get_database()
        index = faiss.IndexFlatL2(ds.d)
        index.add(xb[:2000])
        Dref, Iref = index.search(ds.get_queries(), 13)

        res = faiss.StandardGpuResources()
        co = faiss.GpuClonerOptions()
        co.use_cuvs = True
        index_gpu = faiss.index_cpu_to_gpu(res, 0, index, co)
        Dnew, Inew = index_gpu.search(ds.get_queries(), 13)
        np.testing.assert_allclose(Dref, Dnew, atol=1e-5)
        np.testing.assert_array_equal(Iref, Inew)

        # add rest of database
        index.add(xb[2000:])
        Dref, Iref = index.search(ds.get_queries(), 13)

        index_gpu.add(xb[2000:])
        Dnew, Inew = index_gpu.search(ds.get_queries(), 13)
        np.testing.assert_allclose(Dref, Dnew, atol=1e-4)
        np.testing.assert_array_equal(Iref, Inew)

        # copy back to CPU
        index2 = faiss.index_gpu_to_cpu(index_gpu)
        Dnew, Inew = index2.search(ds.get_queries(), 13)
        np.testing.assert_allclose(Dref, Dnew, atol=1e-4)
        np.testing.assert_array_equal(Iref, Inew)
