# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import unittest
import faiss

from common_faiss_tests import for_all_simd_levels, get_dataset, get_dataset_2
from faiss.contrib.evaluation import check_ref_knn_with_draws


@for_all_simd_levels
class TestIndexFlat(unittest.TestCase):

    def do_test(self, nq, metric_type=faiss.METRIC_L2, k=10):
        d = 32
        nb = 1000
        nt = 0

        (xt, xb, xq) = get_dataset_2(d, nt, nb, nq)
        index = faiss.IndexFlat(d, metric_type)
        index.add(xb)
        D1, I1 = index.search(xq, k)

        if metric_type == faiss.METRIC_L2:
            all_dis = ((xq.reshape(nq, 1, d) - xb.reshape(1, nb, d)) ** 2).sum(
                2
            )
            Iref = all_dis.argsort(axis=1)[:, :k]
        else:
            all_dis = np.dot(xq, xb.T)
            Iref = all_dis.argsort(axis=1)[:, ::-1][:, :k]

        Dref = all_dis[np.arange(nq)[:, None], Iref]

        self.assertLessEqual((Iref != I1).sum(), Iref.size * 0.0002)
        np.testing.assert_almost_equal(Dref, D1, decimal=5)

        radius = float(np.median(Dref[:, -1]))

        lims, D2, I2 = index.range_search(xq, radius)

        for i in range(nq):
            l0, l1 = lims[i : i + 2]
            _, Il = D2[l0:l1], I2[l0:l1]
            if metric_type == faiss.METRIC_L2:
                (Ilref,) = np.where(all_dis[i] < radius)
            else:
                (Ilref,) = np.where(all_dis[i] > radius)
            Il.sort()
            Ilref.sort()
            np.testing.assert_equal(Il, Ilref)
            np.testing.assert_almost_equal(
                all_dis[i, Ilref], D2[l0:l1], decimal=5
            )

    def set_blas_blocks(self, small):
        if small:
            faiss.cvar.distance_compute_blas_query_bs = 16
            faiss.cvar.distance_compute_blas_database_bs = 12
            faiss.cvar.distance_compute_blas_threshold = 0
        else:
            faiss.cvar.distance_compute_blas_query_bs = 4096
            faiss.cvar.distance_compute_blas_database_bs = 1024
            faiss.cvar.distance_compute_blas_threshold = 128000

    def test_with_blas(self):
        self.set_blas_blocks(small=True)
        self.do_test(200)
        self.set_blas_blocks(small=False)

    def test_noblas(self):
        self.do_test(10)

    def test_with_blas_top2(self):
        self.set_blas_blocks(small=True)
        try:
            self.do_test(200, k=2)
        finally:
            self.set_blas_blocks(small=False)

    def test_top2_matches_brute_force_in_every_path(self):
        # Database-parallel (nx < threads; nx >= threads below and above the
        # BLAS threshold), the BLAS tiles and the sequential scan, on
        # near-duplicate database pairs, against an FP64 reference. An
        # infinite query gets no result, as in the heaps.
        rs = np.random.RandomState(123)
        base = rs.rand(6000, 8).astype("float32")
        y = np.stack([base, base + 1e-3 * rs.rand(6000, 8).astype("float32")], 1).reshape(-1, 8)
        threads, threshold = faiss.omp_get_max_threads(), faiss.cvar.distance_compute_blas_threshold
        try:
            for nt in (1, 2, 4):
                faiss.omp_set_num_threads(nt)
                for nx, ny, blas in ((2, 12000, 0), (64, 12000, 10**9), (64, 12000, 0),
                                     (128, 12000, 0), (300, 6000, 0), (300, 6000, 10**9)):
                    faiss.cvar.distance_compute_blas_threshold = blas
                    x = rs.rand(nx, 8).astype("float32")
                    x[0] = np.inf
                    D, I = faiss.knn(x, y[:ny], 2)
                    np.testing.assert_array_equal(I[0], [-1, -1])
                    np.testing.assert_array_equal(D[0], [np.finfo("float32").max] * 2)
                    x, D, I = x[1:].astype("float64"), D[1:], I[1:]
                    exact = (x ** 2).sum(1)[:, None] + (y[:ny].astype("float64") ** 2).sum(1) - 2 * x @ y[:ny].T
                    top2 = np.sort(exact, axis=1)[:, :2]
                    self.assertTrue((I >= 0).all() and (I[:, 0] != I[:, 1]).all())
                    np.testing.assert_allclose(np.take_along_axis(exact, I, 1), top2, rtol=1e-5, atol=1e-5)
                    np.testing.assert_allclose(D, top2, rtol=1e-4, atol=1e-5)
        finally:
            faiss.omp_set_num_threads(threads)
            faiss.cvar.distance_compute_blas_threshold = threshold

    def test_top2_inner_product_and_selector(self):
        rs = np.random.RandomState(7)
        x, y = rs.rand(300, 8).astype("float32"), rs.rand(2000, 8).astype("float32")
        subset = rs.choice(2000, 500, replace=False)
        ip = x.astype("float64") @ y.T.astype("float64")
        threshold = faiss.cvar.distance_compute_blas_threshold
        for blas in (0, 10**9):  # BLAS tiles and sequential scan
            faiss.cvar.distance_compute_blas_threshold = blas
            try:
                D, I = faiss.knn(x, y, 2, metric=faiss.METRIC_INNER_PRODUCT)
                params = faiss.SearchParameters(sel=faiss.IDSelectorBatch(subset))
                index, index_ip = faiss.IndexFlatL2(8), faiss.IndexFlatIP(8)
                index.add(y)
                index_ip.add(y)
                Ds, Is = index.search(x, 2, params=params)
                Dp, Ip = index_ip.search(x, 2, params=params)
            finally:
                faiss.cvar.distance_compute_blas_threshold = threshold
            l2 = ((x[:, None].astype("float64") - y[None]) ** 2).sum(-1)
            # each returned distance is its id's distance, ids are distinct,
            # in the subset, and the two best (best first)
            for Dr, Ir, ref, best, ids in ((D, I, ip, -1, None), (Ds, Is, l2, 1, subset), (Dp, Ip, ip, -1, subset)):
                pool = ref if ids is None else ref[:, ids]
                np.testing.assert_allclose(Dr, np.take_along_axis(ref, Ir, 1), rtol=1e-4, atol=1e-6)
                np.testing.assert_allclose(Dr, best * np.sort(best * pool, 1)[:, :2], rtol=1e-4, atol=1e-6)
                self.assertTrue((Ir[:, 0] != Ir[:, 1]).all() and (ids is None or np.isin(Ir, ids).all()))

    def test_top2_ties_nan_and_selectors(self):
        # 20 equal best L2 distances (ones), 20 equal best inner products
        # (twos), 2 NaN rows: ties across AVX2 lanes and BLAS tiles keep the
        # heap order, NaN is never a result, selectors leave 0 or 1 results.
        y = np.vstack([np.ones((20, 4)), 2 * np.ones((20, 4)), np.full((2, 4), np.nan)]).astype("float32")
        big = np.finfo("float32").max
        cases = {(faiss.METRIC_L2, -1): ([0, 1], [4, 4]), (faiss.METRIC_INNER_PRODUCT, -1): ([21, 20], [8, 8]),
                 (faiss.METRIC_L2, 0): ([-1, -1], [big, big]), (faiss.METRIC_INNER_PRODUCT, 0): ([-1, -1], [-big, -big]),
                 (faiss.METRIC_L2, 1): ([5, -1], [4, big]), (faiss.METRIC_INNER_PRODUCT, 1): ([5, -1], [4, -big])}
        try:
            for small in (False, True):
                self.set_blas_blocks(small=True)
                if not small:
                    faiss.cvar.distance_compute_blas_database_bs = 1024
                for (metric, n_sel), (ids, dis) in cases.items():
                    index = faiss.IndexFlat(4, metric)
                    index.add(y)
                    sel = None if n_sel < 0 else faiss.IDSelectorBatch(np.array([5][:n_sel], "int64"))
                    x = np.zeros((40, 4), "float32") + (metric == faiss.METRIC_INNER_PRODUCT)
                    D, I = index.search(x, 2, params=sel and faiss.SearchParameters(sel=sel))
                    np.testing.assert_array_equal(I, np.tile(ids, (40, 1)))
                    np.testing.assert_array_equal(D, np.tile(np.float32(dis), (40, 1)))
                for ny in (0, 1):
                    D, I = faiss.knn(np.zeros((40, 4), "float32"), y[:ny], 2)
                    np.testing.assert_array_equal(I, np.tile([0, -1][:ny] + [-1, -1][ny:], (40, 1)))
                    np.testing.assert_array_equal(D, np.tile(np.float32([4, big][:ny] + [big, big][ny:]), (40, 1)))
        finally:
            self.set_blas_blocks(small=False)

    def test_with_blas_ip(self):
        self.set_blas_blocks(small=True)
        self.do_test(200, faiss.METRIC_INNER_PRODUCT)
        self.set_blas_blocks(small=False)

    def test_noblas_ip(self):
        self.do_test(10, faiss.METRIC_INNER_PRODUCT)

    def test_noblas_reservoir(self):
        self.do_test(10, k=150)

    def test_with_blas_reservoir(self):
        self.set_blas_blocks(small=True)
        self.do_test(200, k=150)
        self.set_blas_blocks(small=False)

    def test_noblas_reservoir_ip(self):
        self.do_test(10, faiss.METRIC_INNER_PRODUCT, k=150)

    def test_with_blas_reservoir_ip(self):
        self.set_blas_blocks(small=True)
        self.do_test(200, faiss.METRIC_INNER_PRODUCT, k=150)
        self.set_blas_blocks(small=False)

    def test_empty_query_batch(self):
        """search()/range_search() with nq=0 must not enter an OpenMP
        parallel region with num_threads(0), which is unspecified
        behavior. An empty batch always has nq * d below
        distance_compute_blas_threshold, so this exercises the non-BLAS
        exhaustive_{inner_product,L2sqr}_seq path unconditionally."""
        d = 32
        nb = 1000
        _, xb, _ = get_dataset_2(d, 0, nb, 1)
        xq_empty = np.empty((0, d), dtype="float32")

        for metric_type in (faiss.METRIC_L2, faiss.METRIC_INNER_PRODUCT):
            with self.subTest(metric_type=metric_type):
                index = faiss.IndexFlat(d, metric_type)
                index.add(xb)

                index.search(xq_empty, 10)

                lims, _, _ = index.range_search(xq_empty, 1.0)
                np.testing.assert_array_equal(
                    lims, np.zeros(1, dtype=np.int64)
                )

    def test_empty_index_with_blas(self):
        # The threshold is what makes this a regression test: it puts the
        # search in a configuration that would otherwise select the BLAS path,
        # which returns early on an empty database without ever initializing
        # the result handler. k covers the Top1, Top2, heap, and reservoir
        # handlers.
        saved_threshold = faiss.cvar.distance_compute_blas_threshold
        faiss.cvar.distance_compute_blas_threshold = 1
        try:
            xq = np.arange(5, dtype="float32").reshape(-1, 1)
            for metric_type in (faiss.METRIC_L2, faiss.METRIC_INNER_PRODUCT):
                expected_distance = (
                    np.finfo("float32").max
                    if metric_type == faiss.METRIC_L2
                    else np.finfo("float32").min
                )
                index = faiss.IndexFlat(1, metric_type)
                for k in (1, 2, 10, 150):
                    with self.subTest(metric_type=metric_type, k=k):
                        D = np.full((len(xq), k), 42, dtype="float32")
                        I = np.full((len(xq), k), 99, dtype="int64")
                        index.search(xq, k, D=D, I=I)
                        np.testing.assert_array_equal(D, expected_distance)
                        np.testing.assert_array_equal(I, -1)
        finally:
            faiss.cvar.distance_compute_blas_threshold = saved_threshold


@for_all_simd_levels
class TestDbParallelSearch(unittest.TestCase):
    """Database-parallel search: a large database, and nq < thread count or
    nq below the BLAS threshold."""

    def _check(self, metric_type, nq, nb, k):
        d = 64
        np.random.seed(1234)
        xb = np.random.random((nb, d)).astype("float32")
        xq = np.random.random((nq, d)).astype("float32")

        index = faiss.IndexFlat(d, metric_type)
        index.add(xb)
        D, I = index.search(xq, k)

        if metric_type == faiss.METRIC_L2:
            xq64, xb64 = xq.astype("float64"), xb.astype("float64")
            all_dis = (
                (xq64**2).sum(1)[:, None] + (xb64**2).sum(1) - 2 * xq64 @ xb64.T
            )
            Iref = all_dis.argsort(axis=1)[:, :k]
        else:
            all_dis = np.dot(xq, xb.T)
            Iref = all_dis.argsort(axis=1)[:, ::-1][:, :k]

        Dref = all_dis[np.arange(nq)[:, None], Iref]
        np.testing.assert_allclose(D, Dref, rtol=1e-5)

    def test_l2_single_query(self):
        self._check(faiss.METRIC_L2, nq=1, nb=20000, k=10)

    def test_ip_k1(self):
        """k=1 uses Top1BlockResultHandler in original path"""
        self._check(faiss.METRIC_INNER_PRODUCT, nq=2, nb=20000, k=1)

    def test_l2_k1(self):
        self._check(faiss.METRIC_L2, nq=2, nb=20000, k=1)

    def test_nq_at_and_above_thread_count(self):
        """nq >= thread count, below and above the BLAS threshold."""
        saved_nt = faiss.omp_get_max_threads()
        try:
            faiss.omp_set_num_threads(4)
            for metric_type in faiss.METRIC_L2, faiss.METRIC_INNER_PRODUCT:
                for nq in 4, 5, 40, 2500:
                    self._check(metric_type, nq=nq, nb=20000, k=10)
        finally:
            faiss.omp_set_num_threads(saved_nt)

    def test_thread_scaling(self):
        """Verify results are identical across different thread counts."""
        d = 64
        nb = 30000
        nq = 2
        k = 10
        np.random.seed(42)
        xb = np.random.random((nb, d)).astype("float32")
        xq = np.random.random((nq, d)).astype("float32")

        index = faiss.IndexFlatIP(d)
        index.add(xb)

        saved_nt = faiss.omp_get_max_threads()
        try:
            faiss.omp_set_num_threads(1)
            D1, I1 = index.search(xq, k)

            for nt in [2, 4, 8]:
                faiss.omp_set_num_threads(nt)
                Dn, In = index.search(xq, k)
                np.testing.assert_array_equal(I1, In)
                np.testing.assert_almost_equal(D1, Dn, decimal=5)
        finally:
            faiss.omp_set_num_threads(saved_nt)

    def test_nested_search(self):
        # IndexIVF::search calls the quantizer inside a parallel region
        d, nlist = 8, 10000
        _, xb, xq = get_dataset(d, nlist, 0, 2)
        quantizer = faiss.IndexFlatL2(d)
        quantizer.add(xb)
        index = faiss.IndexIVFFlat(quantizer, d, nlist)
        index.add(xq)
        np.testing.assert_array_equal(index.search(xq, 1)[1], [[0], [1]])


@for_all_simd_levels
class TestIndexFlatL2(unittest.TestCase):
    def test_indexflat_l2_sync_norms_1(self):
        d = 32
        nb = 10000
        nt = 0
        nq = 16
        k = 10

        (xt, xb, xq) = get_dataset_2(d, nt, nb, nq)

        index = faiss.IndexHNSWFlat(d, 32)
        index.hnsw.efConstruction = 40

        index.add(xb)
        D1, I1 = index.search(xq, k)

        index_l2 = faiss.downcast_index(index.storage)
        index_l2.sync_l2norms()
        D2, I2 = index.search(xq, k)

        index_l2.clear_l2norms()
        D3, I3 = index.search(xq, k)

        self.assertLessEqual((I2 != I1).sum(), 1)
        np.testing.assert_almost_equal(D2, D1, decimal=5)

        self.assertLessEqual((I3 != I1).sum(), 0)
        np.testing.assert_equal(D3, D1)


@for_all_simd_levels
class EvalIVFPQAccuracy(unittest.TestCase):

    def test_IndexIVFPQ(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset_2(d, nt, nb, nq)

        gt_index = faiss.IndexFlatL2(d)
        gt_index.add(xb)
        D, gt_nns = gt_index.search(xq, 1)

        coarse_quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFPQ(coarse_quantizer, d, 32, 8, 8)
        index.cp.min_points_per_centroid = 5  # quiet warning
        index.train(xt)
        index.add(xb)
        index.nprobe = 4
        D, nns = index.search(xq, 10)
        n_ok = (nns == gt_nns).sum()

        self.assertGreater(n_ok, nq * 0.66)

        # check that and Index2Layer gives the same reconstruction
        # this is a bit fragile: it assumes 2 runs of training give
        # the exact same result.
        index2 = faiss.Index2Layer(coarse_quantizer, 32, 8)
        index2.train(xt)
        index2.add(xb)
        ref_recons = index.reconstruct_n(0, nb)
        new_recons = index2.reconstruct_n(0, nb)
        self.assertTrue(np.all(ref_recons == new_recons))

    def test_IMI(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset_2(d, nt, nb, nq)

        gt_index = faiss.IndexFlatL2(d)
        gt_index.add(xb)
        D, gt_nns = gt_index.search(xq, 1)

        nbits = 5
        coarse_quantizer = faiss.MultiIndexQuantizer(d, 2, nbits)
        index = faiss.IndexIVFPQ(coarse_quantizer, d, (1 << nbits) ** 2, 8, 8)
        index.quantizer_trains_alone = 1
        index.train(xt)
        index.add(xb)
        index.nprobe = 100
        D, nns = index.search(xq, 10)
        n_ok = (nns == gt_nns).sum()

        # Should return 166 on mac, and 170 on linux.
        self.assertGreater(n_ok, 165)

    def test_IMI_2(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset_2(d, nt, nb, nq)

        gt_index = faiss.IndexFlatL2(d)
        gt_index.add(xb)
        D, gt_nns = gt_index.search(xq, 1)

        nbits = 5
        ai0 = faiss.IndexFlatL2(int(d / 2))
        ai1 = faiss.IndexFlatL2(int(d / 2))

        coarse_quantizer = faiss.MultiIndexQuantizer2(d, nbits, ai0, ai1)
        index = faiss.IndexIVFPQ(coarse_quantizer, d, (1 << nbits) ** 2, 8, 8)
        index.quantizer_trains_alone = 1
        index.train(xt)
        index.add(xb)
        index.nprobe = 100
        D, nns = index.search(xq, 10)
        n_ok = (nns == gt_nns).sum()

        self.assertGreater(n_ok, 165)


class TestMultiIndexQuantizer(unittest.TestCase):

    def test_search_k1(self):

        # verify codepath for k = 1 and k > 1

        d = 64
        nb = 0
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        miq = faiss.MultiIndexQuantizer(d, 2, 6)

        miq.train(xt)

        D1, I1 = miq.search(xq, 1)

        D5, I5 = miq.search(xq, 5)

        self.assertEqual(np.abs(I1[:, :1] - I5[:, :1]).max(), 0)
        self.assertEqual(np.abs(D1[:, :1] - D5[:, :1]).max(), 0)


@for_all_simd_levels
class TestScalarQuantizer(unittest.TestCase):

    def test_4variants_ivf(self):
        d = 32
        nt = 2500
        nq = 400
        nb = 5000

        (xt, xb, xq) = get_dataset_2(d, nt, nb, nq)

        quantizer = faiss.IndexFlatL2(d)

        ncent = 64

        index_gt = faiss.IndexFlatL2(d)
        index_gt.add(xb)
        D, I_ref = index_gt.search(xq, 10)

        nok = {}

        nprobe = 64  # Probe all centroids, only exercise residual quantizer.
        index = faiss.IndexIVFFlat(quantizer, d, ncent, faiss.METRIC_L2)
        index.cp.min_points_per_centroid = 5  # quiet warning
        index.nprobe = nprobe
        index.train(xt)
        index.add(xb)
        D, I = index.search(xq, 10)
        nok["flat"] = (I[:, 0] == I_ref[:, 0]).sum()

        for qname in (
            "QT_4bit QT_4bit_uniform QT_8bit QT_8bit_uniform QT_fp16 QT_bf16"
        ).split():
            qtype = getattr(faiss.ScalarQuantizer, qname)
            index = faiss.IndexIVFScalarQuantizer(
                quantizer, d, ncent, qtype, faiss.METRIC_L2
            )

            index.nprobe = nprobe
            index.train(xt)
            index.add(xb)
            D, I = index.search(xq, 10)

            nok[qname] = (I[:, 0] == I_ref[:, 0]).sum()

        self.assertGreaterEqual(nok["flat"], nq * 0.6)
        # The tests below are a bit fragile, it happens that the
        # ordering between uniform and non-uniform are reverted,
        # probably because the dataset is small, which introduces
        # jitter
        self.assertGreaterEqual(nok["flat"], nok["QT_8bit"])
        self.assertGreaterEqual(nok["QT_8bit"], nok["QT_4bit"])
        self.assertGreaterEqual(nok["QT_4bit"], nok["QT_4bit_uniform"])
        self.assertGreaterEqual(nok["QT_fp16"], nok["QT_8bit"])
        self.assertGreaterEqual(nok["QT_bf16"], nok["QT_8bit"])

    def test_4variants(self):
        d = 32
        nt = 2500
        nq = 400
        nb = 5000

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        index_gt = faiss.IndexFlatL2(d)
        index_gt.add(xb)
        D_ref, I_ref = index_gt.search(xq, 10)

        nok = {}

        for qname in (
            "QT_4bit QT_4bit_uniform QT_8bit QT_8bit_uniform QT_fp16 QT_bf16"
        ).split():
            qtype = getattr(faiss.ScalarQuantizer, qname)
            index = faiss.IndexScalarQuantizer(d, qtype, faiss.METRIC_L2)
            index.train(xt)
            index.add(xb)
            D, I = index.search(xq, 10)
            nok[qname] = (I[:, 0] == I_ref[:, 0]).sum()

        self.assertGreaterEqual(nok["QT_8bit"], nq * 0.9)
        self.assertGreaterEqual(nok["QT_8bit"], nok["QT_4bit"])
        self.assertGreaterEqual(nok["QT_4bit"], nok["QT_4bit_uniform"])
        self.assertGreaterEqual(nok["QT_fp16"], nok["QT_8bit"])
        self.assertGreaterEqual(nok["QT_bf16"], nq * 0.9)


class TestRangeSearch(unittest.TestCase):

    def test_range_search(self):
        d = 4
        nt = 100
        nq = 10
        nb = 50

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        for metric, thresh in [
            (faiss.METRIC_L1, 0.5),
        ]:
            index = faiss.IndexFlat(d, metric)
            index.add(xb)

            Dref, Iref = index.search(xq, 5)

            lims, D, I = index.range_search(xq, thresh)

            for i in range(nq):
                Iline = I[lims[i] : lims[i + 1]]
                Dline = D[lims[i] : lims[i + 1]]
                for j, dis in zip(Iref[i], Dref[i]):
                    if dis < thresh:
                        (li,) = np.where(Iline == j)
                        self.assertTrue(li.size == 1)
                        idx = li[0]
                        self.assertGreaterEqual(1e-4, abs(Dline[idx] - dis))


class TestSearchAndReconstruct(unittest.TestCase):

    def run_search_and_reconstruct(self, index, xb, xq, k=10, eps=None):
        n, d = xb.shape

        D_ref, I_ref = index.search(xq, k)
        R_ref = index.reconstruct_n(0, n)
        D, I, R = index.search_and_reconstruct(xq, k)

        np.testing.assert_almost_equal(D, D_ref, decimal=5)
        check_ref_knn_with_draws(D_ref, I_ref, D, I)

        I_flat = I.reshape(-1)
        R_flat = R.reshape(-1, d)
        # Filter out -1s when not enough results
        R_flat = R_flat[I_flat >= 0]
        I_flat = I_flat[I_flat >= 0]

        recons_ref_err = np.mean(np.linalg.norm(R_flat - R_ref[I_flat]))
        self.assertLessEqual(recons_ref_err, 1e-6)

        def norm1(x):
            return np.sqrt((x**2).sum(axis=1))

        recons_err = np.mean(norm1(R_flat - xb[I_flat]))

        if eps is not None:
            self.assertLessEqual(recons_err, eps)

        return D, I, R

    def test_IndexFlat(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        index = faiss.IndexFlatL2(d)
        index.add(xb)

        self.run_search_and_reconstruct(index, xb, xq, eps=0.0)

    def test_IndexIVFFlat(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quantizer, d, 32, faiss.METRIC_L2)
        index.cp.min_points_per_centroid = 5  # quiet warning
        index.nprobe = 4
        index.train(xt)
        index.add(xb)

        self.run_search_and_reconstruct(index, xb, xq, eps=0.0)

    def test_IndexIVFFlatPanorama(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200
        nlevels = 4

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlatPanorama(quantizer, d, 32, nlevels)
        index.cp.min_points_per_centroid = 5  # quiet warning
        index.nprobe = 4
        index.train(xt)
        index.add(xb)

        self.run_search_and_reconstruct(index, xb, xq, eps=0.0)

    def test_IndexIVFPQ(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFPQ(quantizer, d, 32, 8, 8)
        index.cp.min_points_per_centroid = 5  # quiet warning
        index.nprobe = 4
        index.train(xt)
        index.add(xb)

        self.run_search_and_reconstruct(index, xb, xq, eps=1.0)

    def test_IndexIVFRQ(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFResidualQuantizer(quantizer, d, 32, 8, 8)
        index.cp.min_points_per_centroid = 5  # quiet warning
        index.nprobe = 4
        index.train(xt)
        index.add(xb)

        self.run_search_and_reconstruct(index, xb, xq, eps=1.0)

    def test_MultiIndex(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        index = faiss.index_factory(d, "IMI2x5,PQ8np")
        faiss.ParameterSpace().set_index_parameter(index, "nprobe", 4)
        index.train(xt)
        index.add(xb)

        self.run_search_and_reconstruct(index, xb, xq, eps=1.0)

    def test_IndexTransform(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset(d, nb, nt, nq)

        index = faiss.index_factory(d, "L2norm,PCA8,IVF32,PQ8np")
        faiss.ParameterSpace().set_index_parameter(index, "nprobe", 4)
        index.train(xt)
        index.add(xb)

        self.run_search_and_reconstruct(index, xb, xq)


class TestDistancesPositive(unittest.TestCase):

    def test_l2_pos(self):
        """
        roundoff errors occur only with the L2 decomposition used
        with BLAS, ie. in IndexFlatL2 and with
        n * d > distance_compute_blas_threshold
        """

        d = 128
        n = 5000

        rs = np.random.RandomState(1234)
        x = rs.rand(n, d).astype("float32")

        index = faiss.IndexFlatL2(d)
        index.add(x)

        D, I = index.search(x, 10)

        assert np.all(D >= 0)


class TestShardReplicas(unittest.TestCase):
    def test_shard_flag_propagation(self):
        d = 64
        nb = 1000
        rs = np.random.RandomState(1234)
        xb = rs.rand(nb, d).astype("float32")
        nlist = 10
        quantizer1 = faiss.IndexFlatL2(d)
        quantizer2 = faiss.IndexFlatL2(d)
        index1 = faiss.IndexIVFFlat(quantizer1, d, nlist)
        index2 = faiss.IndexIVFFlat(quantizer2, d, nlist)

        index = faiss.IndexShards(d, True)
        index.add_shard(index1)
        index.add_shard(index2)

        self.assertFalse(index.is_trained)
        index.train(xb)
        self.assertTrue(index.is_trained)

        self.assertEqual(index.ntotal, 0)
        index.add(xb)
        self.assertEqual(index.ntotal, nb)

        index.remove_shard(index2)
        self.assertEqual(index.ntotal, nb / 2)
        index.remove_shard(index1)
        self.assertEqual(index.ntotal, 0)

    def test_replica_flag_propagation(self):
        d = 64
        nb = 1000
        rs = np.random.RandomState(1234)
        xb = rs.rand(nb, d).astype("float32")
        nlist = 10
        quantizer1 = faiss.IndexFlatL2(d)
        quantizer2 = faiss.IndexFlatL2(d)
        index1 = faiss.IndexIVFFlat(quantizer1, d, nlist)
        index2 = faiss.IndexIVFFlat(quantizer2, d, nlist)

        index = faiss.IndexReplicas(d, True)
        index.add_replica(index1)
        index.add_replica(index2)

        self.assertFalse(index.is_trained)
        index.train(xb)
        self.assertTrue(index.is_trained)

        self.assertEqual(index.ntotal, 0)
        index.add(xb)
        self.assertEqual(index.ntotal, nb)

        index.remove_replica(index2)
        self.assertEqual(index.ntotal, nb)
        index.remove_replica(index1)
        self.assertEqual(index.ntotal, 0)


class TestReconsException(unittest.TestCase):

    def test_recons_exception(self):

        d = 64
        nb = 1000
        rs = np.random.RandomState(1234)
        xb = rs.rand(nb, d).astype("float32")
        nlist = 10
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quantizer, d, nlist)
        index.train(xb)
        index.add(xb)
        index.make_direct_map()

        index.reconstruct(9)

        self.assertRaises(RuntimeError, index.reconstruct, 100001)
        invlists = index.invlists
        self.assertRaises(RuntimeError, invlists.list_size, nlist)
        self.assertRaises(RuntimeError, invlists.get_ids, nlist)
        self.assertRaises(RuntimeError, invlists.get_codes, nlist)
        self.assertRaises(RuntimeError, invlists.is_empty, nlist)

    def test_reconstruct_after_add(self):
        index = faiss.index_factory(10, "IVF5,SQfp16")
        index.train(faiss.randn((100, 10), 123))
        index.add(faiss.randn((100, 10), 345))
        index.make_direct_map()
        index.add(faiss.randn((100, 10), 678))

        # should not raise an exception
        index.reconstruct(5)
        index.reconstruct(150)

    def test_reconstruct_larger_ntotal(self):
        vect_dim = 5
        n_vectors = 10

        data = np.random.randint(100, size=(n_vectors, vect_dim))

        index = faiss.IndexFlatL2(vect_dim)
        index.add(data)

        index.reconstruct(9)

        self.assertRaises(RuntimeError, index.reconstruct, 10)
        self.assertRaises(RuntimeError, index.reconstruct, -1)


class TestDirectMapAdd(unittest.TestCase):

    def do_test_sq_fastscan(self, qtype, map_type):
        """ A direct map updated by add() must match one built after it """
        d = 32
        xb = faiss.randn((200, d), 123)
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFSQFastScan(quantizer, d, 5, qtype)
        index.train(xb)

        index.add(xb)
        index.set_direct_map_type(map_type)
        ref = [index.reconstruct(i) for i in range(200)]

        index.reset()
        index.add(xb[:100])
        index.add(xb[100:])
        new = [index.reconstruct(i) for i in range(200)]
        np.testing.assert_array_equal(new, ref)

    def test_IVFSQFastScan_4bit(self):
        for map_type in faiss.DirectMap.Array, faiss.DirectMap.Hashtable:
            self.do_test_sq_fastscan(faiss.ScalarQuantizer.QT_4bit, map_type)

    def test_IVFSQFastScan_8bit(self):
        for map_type in faiss.DirectMap.Array, faiss.DirectMap.Hashtable:
            self.do_test_sq_fastscan(faiss.ScalarQuantizer.QT_8bit, map_type)

    def test_IVFSQFastScan_fp16(self):
        for map_type in faiss.DirectMap.Array, faiss.DirectMap.Hashtable:
            self.do_test_sq_fastscan(faiss.ScalarQuantizer.QT_fp16, map_type)

    def test_hashtable_nan(self):
        xb = faiss.randn((200, 32), 123)
        index = faiss.index_factory(32, "IVF5,Flat")
        index.train(xb)
        xb[7] = np.nan  # not assigned to any list
        index.set_direct_map_type(faiss.DirectMap.Hashtable)
        index.add(xb)
        self.assertEqual(index.remove_ids(np.array([7, 8])), 1)


class TestReconsHash(unittest.TestCase):

    def do_test(self, index_key):
        d = 32
        index = faiss.index_factory(d, index_key)
        index.train(faiss.randn((100, d), 123))

        index.add(faiss.randn((100, d), 345))
        index.add(faiss.randn((100, d), 678))
        ref_recons = index.reconstruct_n(0, 200)

        index.reset()
        rs = np.random.RandomState(123)
        ids = rs.choice(10000, size=200, replace=False).astype(np.int64)
        index.add_with_ids(faiss.randn((100, d), 345), ids[:100])
        index.set_direct_map_type(faiss.DirectMap.Hashtable)
        index.add_with_ids(faiss.randn((100, d), 678), ids[100:])

        for i in range(0, 200, 13):
            recons = index.reconstruct(int(ids[i]))
            self.assertTrue(np.all(recons == ref_recons[i]))

        buf = faiss.serialize_index(index)
        index2 = faiss.deserialize_index(buf)

        for i in range(0, 200, 13):
            recons = index2.reconstruct(int(ids[i]))
            self.assertTrue(np.all(recons == ref_recons[i]))

        toremove = np.ascontiguousarray(ids[0:200:3])

        sel = faiss.IDSelectorArray(50, faiss.swig_ptr(toremove[:50]))

        # test both ways of removing elements
        nremove = index2.remove_ids(sel)
        nremove += index2.remove_ids(toremove[50:])

        self.assertEqual(nremove, len(toremove))

        for i in range(0, 200, 13):
            if i % 3 == 0:
                self.assertRaises(RuntimeError, index2.reconstruct, int(ids[i]))
            else:
                recons = index2.reconstruct(int(ids[i]))
                self.assertTrue(np.all(recons == ref_recons[i]))

        self.assertRaises(RuntimeError, index.reconstruct, 20000)

    def test_IVFFlat(self):
        self.do_test("IVF5,Flat")

    def test_hashtable_implicit_ids(self):
        d = 16
        xt = faiss.randn((200, d), 123)
        xb = faiss.randn((90, d), 456)
        for desc in ("IVF5,Flat", "IVF5,SQ8"):
            idx = faiss.index_factory(d, desc)
            idx.train(xt)
            idx.set_direct_map_type(faiss.DirectMap.Hashtable)
            idx.add(xb[:30])
            idx.add(xb[30:60])
            codes = idx.sa_encode(xb[60:])
            idx.add_sa_codes(codes)

            ref = faiss.clone_index(idx)
            ref.reset()
            ref.set_direct_map_type(faiss.DirectMap.Array)
            ref.add(xb)
            for i in range(90):
                np.testing.assert_allclose(
                    idx.reconstruct(i), ref.reconstruct(i), atol=1e-6
                )

    def test_IVFSQ(self):
        self.do_test("IVF5,SQfp16")

    def test_IVFPQ(self):
        self.do_test("IVF5,PQ4x4np")


class TestValidIndexParams(unittest.TestCase):

    def test_IndexIVFPQ(self):
        d = 32
        nb = 1000
        nt = 1500
        nq = 200

        (xt, xb, xq) = get_dataset_2(d, nt, nb, nq)

        coarse_quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFPQ(coarse_quantizer, d, 32, 8, 8)
        index.cp.min_points_per_centroid = 5  # quiet warning
        index.train(xt)
        index.add(xb)

        index.nprobe = 0
        k = 10
        self.assertRaises(RuntimeError, index.search, xq, k)

        index.nprobe = 4
        k = -10
        self.assertRaises(AssertionError, index.search, xq, k)


class TestLargeRangeSearch(unittest.TestCase):

    def test_range_search(self):
        # test for https://github.com/facebookresearch/faiss/issues/1889
        d = 256
        nq = 16
        nb = 1000000

        saved_nt = faiss.omp_get_max_threads()
        try:
            faiss.omp_set_num_threads(1)

            index = faiss.IndexFlatL2(d)
            xb = np.zeros((nb, d), dtype="float32")
            index.add(xb)

            xq = np.zeros((nq, d), dtype="float32")
            lims, D, I = index.range_search(xq, 1.0)
        finally:
            faiss.omp_set_num_threads(saved_nt)

        assert len(D) == len(xb) * len(xq)


class TestRandomIndex(unittest.TestCase):

    def test_random(self):
        index = faiss.IndexRandom(32, 1000000000)
        (xt, xb, xq) = get_dataset_2(32, 0, 0, 10)

        Dref, Iref = index.search(xq, 10)
        self.assertTrue(np.all(Dref[:, 1:] >= Dref[:, :-1]))

        Dnew, Inew = index.search(xq, 10)
        np.testing.assert_array_equal(Dref, Dnew)
        np.testing.assert_array_equal(Iref, Inew)


class TestReadOnlyOutputs(unittest.TestCase):

    def _make_readonly(self, shape, dtype):
        arr = np.zeros(shape, dtype=dtype)
        arr.setflags(write=False)
        return arr

    def test_reconstruct_rejects_readonly_array(self):
        d = 8
        xb = np.arange(80, dtype="float32").reshape(10, d) + 1.0
        index = faiss.IndexFlatL2(d)
        index.add(xb)

        out1 = self._make_readonly((d,), np.float32)
        with self.assertRaisesRegex(ValueError, "read-only"):
            index.reconstruct(0, out1)
        np.testing.assert_array_equal(out1, 0.0)

        out_n = self._make_readonly((4, d), np.float32)
        with self.assertRaisesRegex(ValueError, "read-only"):
            index.reconstruct_n(0, 4, out_n)
        np.testing.assert_array_equal(out_n, 0.0)

        keys = np.array([0, 2, 4], dtype=np.int64)
        keys.setflags(write=False)
        out_b = self._make_readonly((3, d), np.float32)
        with self.assertRaisesRegex(ValueError, "read-only"):
            index.reconstruct_batch(keys, out_b)
        np.testing.assert_array_equal(out_b, 0.0)

        # Writable output buffers still work in-place (with read-only keys)
        writable = np.empty((3, d), dtype=np.float32)
        res = index.reconstruct_batch(keys, writable)
        self.assertIs(res, writable)
        np.testing.assert_array_equal(writable, xb[[0, 2, 4]])

    def test_reconstruct_rejects_readonly_mmap(self):
        import mmap
        import tempfile

        d = 8
        xb = np.arange(80, dtype="float32").reshape(10, d) + 1.0
        index = faiss.IndexFlatL2(d)
        index.add(xb)

        with tempfile.TemporaryFile() as f:
            f.write(b"\x00" * 4096)
            f.flush()
            mm = mmap.mmap(f.fileno(), 4 * d * 4, access=mmap.ACCESS_READ)
            try:
                out_single = np.frombuffer(mm, dtype=np.float32, count=d)
                with self.assertRaisesRegex(ValueError, "read-only"):
                    index.reconstruct(0, out_single)

                out_batch = np.frombuffer(
                    mm, dtype=np.float32, count=4 * d
                ).reshape(4, d)
                with self.assertRaisesRegex(ValueError, "read-only"):
                    index.reconstruct_n(0, 4, out_batch)
            finally:
                out_single = None
                out_batch = None
                mm.close()

    def test_search_and_codec_reject_readonly_outputs(self):
        d, nb, nq, k = 8, 40, 5, 3
        rs = np.random.RandomState(42)
        xb = rs.rand(nb, d).astype("float32")
        xq = rs.rand(nq, d).astype("float32")
        # Verify read-only inputs continue to work
        xb.setflags(write=False)
        xq.setflags(write=False)

        index = faiss.IndexFlatL2(d)
        index.add(xb)

        ro_D = self._make_readonly((nq, k), np.float32)
        ro_I = self._make_readonly((nq, k), np.int64)
        ro_R = self._make_readonly((nq, k, d), np.float32)

        with self.assertRaisesRegex(ValueError, "read-only"):
            index.search(xq, k, D=ro_D)
        with self.assertRaisesRegex(ValueError, "read-only"):
            index.search(xq, k, I=ro_I)
        with self.assertRaisesRegex(ValueError, "read-only"):
            index.assign(xq, k, labels=ro_I)
        with self.assertRaisesRegex(ValueError, "read-only"):
            index.search_and_reconstruct(xq, k, R=ro_R)

        ro_codes = self._make_readonly((nq, index.sa_code_size()), np.uint8)
        with self.assertRaisesRegex(ValueError, "read-only"):
            index.sa_encode(xq, codes=ro_codes)

        codes = index.sa_encode(xq)
        codes.setflags(write=False)
        ro_dec = self._make_readonly((nq, d), np.float32)
        with self.assertRaisesRegex(ValueError, "read-only"):
            index.sa_decode(codes, x=ro_dec)

        # IVF search_and_return_codes & search_preassigned
        quantizer = faiss.IndexFlatL2(d)
        ivf = faiss.IndexIVFFlat(quantizer, d, 4)
        ivf.train(xb)
        ivf.add(xb)
        ivf.nprobe = 2
        ro_ivf_codes = self._make_readonly((nq, k, ivf.code_size), np.uint8)
        with self.assertRaisesRegex(ValueError, "read-only"):
            ivf.search_and_return_codes(xq, k, codes=ro_ivf_codes)
        Dq, Iq = quantizer.search(xq, ivf.nprobe)
        with self.assertRaisesRegex(ValueError, "read-only"):
            ivf.search_preassigned(xq, k, Iq, Dq, D=ro_D)
        with self.assertRaisesRegex(ValueError, "read-only"):
            ivf.search_preassigned(xq, k, Iq, Dq, I=ro_I)

        # Binary index outputs
        bxb = rs.randint(0, 256, size=(nb, 4), dtype=np.uint8)
        bxq = rs.randint(0, 256, size=(nq, 4), dtype=np.uint8)
        bindex = faiss.IndexBinaryFlat(32)
        bindex.add(bxb)
        ro_brec = self._make_readonly((3, 4), np.uint8)
        with self.assertRaisesRegex(ValueError, "read-only"):
            bindex.reconstruct_n(0, 3, x=ro_brec)
        with self.assertRaisesRegex(ValueError, "read-only"):
            bindex.assign(bxq, k, labels=ro_I)

        # In-place utility wrappers
        with self.assertRaisesRegex(ValueError, "read-only"):
            faiss.normalize_L2(xq)
        ro_tab = self._make_readonly((4, 3), np.int64)
        with self.assertRaisesRegex(ValueError, "read-only"):
            faiss.matrix_bucket_sort_inplace(ro_tab)
