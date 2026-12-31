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


@unittest.skipIf(
    "CUVS" not in faiss.get_compile_options(), "only if CUVS is compiled in"
)
class TestEmptySlots(unittest.TestCase):
    """Slots that a search cannot fill get label -1 and the worst score"""

    def run_test(self, factory_key, metric):
        ds = SyntheticDataset(32, 2_000, 10_000, 20)
        index = faiss.index_factory(ds.d, factory_key, metric)
        index.train(ds.get_train())
        index.add(ds.get_database())
        co = faiss.GpuClonerOptions()
        co.use_cuvs = True
        index = faiss.index_cpu_to_gpu(
            faiss.StandardGpuResources(), 0, index, co)
        worst = np.finfo("float32").max
        if metric == faiss.METRIC_INNER_PRODUCT:
            worst = -worst

        def search(k, nprobe, rows=None):
            sel = None if rows is None else faiss.IDSelectorBatch(rows)
            if factory_key.startswith("IVF"):
                params = faiss.SearchParametersIVF(sel=sel, nprobe=nprobe)
            else:
                params = faiss.SearchParameters(sel=sel)
            D, I = index.search(ds.get_queries(), k, params=params)
            np.testing.assert_array_equal(D[I == -1], worst)
            return I

        # all lists are visited, so every query finds both rows
        I = search(10, 8, [77, 8987])
        np.testing.assert_array_equal(np.sort(I[:, :2]), [[77, 8987]] * ds.nq)
        np.testing.assert_array_equal(I[:, 2:], -1)

        np.testing.assert_array_equal(search(10, 8, []), -1)

        if factory_key.startswith("IVF"):
            # only some queries visit the list of the selected row
            self.assertEqual(set(search(1, 2, [8987]).ravel()), {-1, 8987})

            # all lists are shorter than k
            for labels in search(3000, 1):
                nfound = np.count_nonzero(labels != -1)
                self.assertGreater(nfound, 0)
                np.testing.assert_array_equal(labels[nfound:], -1)
                self.assertEqual(len(np.unique(labels[:nfound])), nfound)
        else:
            # more results requested than there are vectors
            I = search(10_010, None)
            np.testing.assert_array_equal(
                np.sort(I), [[-1] * 10 + list(range(10_000))] * ds.nq)

    def run_test_no_rows(self, metric):
        ds = SyntheticDataset(32, 0, 100, 20)
        index = faiss.index_factory(ds.d, "Flat", metric)
        index.metric_arg = 3
        co = faiss.GpuClonerOptions()
        co.use_cuvs = True
        params = faiss.SearchParameters(sel=faiss.IDSelectorBatch([]))
        for co.useFloat16 in False, True:
            index_gpu = faiss.index_cpu_to_gpu(
                faiss.StandardGpuResources(), 0, index, co)
            _, I = index_gpu.search(ds.get_queries(), 5)
            np.testing.assert_array_equal(I, -1)
            index_gpu.add(ds.get_database())
            _, I = index_gpu.search(ds.get_queries(), 5, params=params)
            np.testing.assert_array_equal(I, -1)

    # these metrics have an extra step after the cuVS search
    def test_flat_no_rows_Lp(self):
        self.run_test_no_rows(faiss.METRIC_Lp)

    def test_flat_no_rows_JensenShannon(self):
        self.run_test_no_rows(faiss.METRIC_JensenShannon)


def add_empty_slots_tests():
    for name, key in [
        ("flat", "Flat"),
        ("ivfflat", "IVF8,Flat"),
        ("ivfpq", "IVF8,PQ8"),
        ("ivfsq", "IVF8,SQ8"),
    ]:
        for metric in "L2", "INNER_PRODUCT":
            setattr(
                TestEmptySlots,
                f"test_{name}_{metric}",
                lambda self, key=key, metric=metric: self.run_test(
                    key, getattr(faiss, f"METRIC_{metric}")),
            )


add_empty_slots_tests()
