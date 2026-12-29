# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

from __future__ import absolute_import, division, print_function

import numpy as np

import faiss
import unittest

from common_faiss_tests import for_all_simd_levels, NoneSIMDLevel


@for_all_simd_levels
class TestProductQuantizer(unittest.TestCase):

    def test_pq(self):
        d = 64
        n = 2000
        cs = 4
        np.random.seed(123)
        x = np.random.random(size=(n, d)).astype("float32")
        pq = faiss.ProductQuantizer(d, cs, 8)
        pq.train(x)
        codes = pq.compute_codes(x)
        x2 = pq.decode(codes)
        diff = ((x - x2) ** 2).sum()

        # diff= 4418.0562
        self.assertGreater(5000, diff)

        pq10 = faiss.ProductQuantizer(d, cs, 10)
        assert pq10.code_size == 5
        pq10.verbose = True
        pq10.cp.verbose = True
        pq10.train(x)
        codes = pq10.compute_codes(x)

        x10 = pq10.decode(codes)
        diff10 = ((x - x10) ** 2).sum()
        self.assertGreater(diff, diff10)

    def do_test_codec(self, nbit):
        pq = faiss.ProductQuantizer(16, 2, nbit)

        # simulate training
        rs = np.random.RandomState(123)
        centroids = rs.rand(2, 1 << nbit, 8).astype("float32")
        faiss.copy_array_to_vector(centroids.ravel(), pq.centroids)

        idx = rs.randint(1 << nbit, size=(100, 2))
        # can be encoded exactly
        x = np.hstack((centroids[0, idx[:, 0]], centroids[1, idx[:, 1]]))

        codes = pq.compute_codes(x)
        xr = pq.decode(codes)
        assert np.all(xr == x)

        assign_index = faiss.IndexFlatL2(8)
        pq.assign_index = assign_index
        codes2 = np.empty((100, pq.code_size), dtype="uint8")
        pq.compute_codes_with_assign_index(
            faiss.swig_ptr(x), faiss.swig_ptr(codes2), 100
        )
        assert np.all(codes == codes2)

    def test_codec(self):
        for i in range(16):
            self.do_test_codec(i + 1)

    def test_codes_match_none(self):
        """dsub = 16 takes the BLAS encode path, whose codes must be
        bit-identical at every SIMD level."""
        if not faiss.SIMDConfig.is_simd_level_available(faiss.SIMDLevel_NONE):
            self.skipTest("SIMDLevel.NONE not available")
        d, cs = 64, 4
        np.random.seed(123)
        x = np.random.random(size=(2000, d)).astype("float32")
        for nbits in (4, 6, 8):
            with self.subTest(nbits=nbits):
                pq = faiss.ProductQuantizer(d, cs, nbits)
                pq.train(x)
                codes = pq.compute_codes(x)
                with NoneSIMDLevel():
                    codes_none = pq.compute_codes(x)
                np.testing.assert_array_equal(codes, codes_none)


class TestPQTrainParallel(unittest.TestCase):

    def setUp(self):
        faiss.omp_set_num_threads(4)
        self.x = np.random.RandomState(123).rand(256, 32)
        self.pq = faiss.ProductQuantizer(32, 8, 2)

    def test_parallel_training_gives_sequential_centroids(self):
        centroids = []
        for assign_index in (None, faiss.IndexFlatL2(4)):
            self.pq.assign_index = assign_index
            self.pq.train(self.x)
            centroids.append(faiss.vector_to_array(self.pq.centroids))
        np.testing.assert_array_equal(centroids[0], centroids[1])

    def test_parallel_training_error(self):
        with self.assertRaises(RuntimeError):
            self.pq.train(self.x[:3])

    def test_parallel_training_timeout(self):
        with faiss.TimeoutGuard(1e-6), self.assertRaises(RuntimeError):
            self.pq.train(self.x)


@for_all_simd_levels
class TestPQTransposedCentroids(unittest.TestCase):

    def do_test(self, d, dsub):
        M = d // dsub
        pq = faiss.ProductQuantizer(d, M, 8)
        xt = faiss.randn((max(1000, pq.ksub * 50), d), 123)
        pq.cp.niter = 4  # to avoid timeouts in tests
        pq.train(xt)

        codes = pq.compute_codes(xt)
        table = self.distance_table(pq, xt[0])

        pq.sync_transposed_centroids()
        codes_transposed = pq.compute_codes(xt)
        table_transposed = self.distance_table(pq, xt[0])

        pq.clear_transposed_centroids()
        codes_cleared = pq.compute_codes(xt)

        assert np.all(codes == codes_transposed)
        assert np.all(codes == codes_cleared)

        centroids = faiss.vector_to_array(pq.centroids)
        centroids = centroids.reshape(M, pq.ksub, dsub)
        ref = ((centroids - xt[0].reshape(M, 1, dsub)) ** 2).sum(2).ravel()
        np.testing.assert_allclose(table, ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(table_transposed, ref, rtol=1e-5, atol=1e-5)

    @staticmethod
    def distance_table(pq, x):
        table = np.empty(pq.M * pq.ksub, dtype="float32")
        pq.compute_distance_table(faiss.swig_ptr(x), faiss.swig_ptr(table))
        return table

    def test_dsub2(self):
        self.do_test(16, 2)

    def test_dsub5(self):
        self.do_test(20, 5)

    def test_dsub4(self):
        self.do_test(32, 4)

    def test_dsub40(self):
        self.do_test(80, 40)


@for_all_simd_levels
class TestPQTables(unittest.TestCase):

    def do_test(self, d, dsub, nbit=8, metric=None):
        if metric is None:
            self.do_test(d, dsub, nbit, faiss.METRIC_INNER_PRODUCT)
            self.do_test(d, dsub, nbit, faiss.METRIC_L2)
            return

        M = d // dsub
        pq = faiss.ProductQuantizer(d, M, nbit)
        xt = faiss.randn((max(1000, pq.ksub * 50), d), 123)
        pq.cp.niter = 4  # to avoid timeouts in tests
        pq.train(xt)

        centroids = faiss.vector_to_array(pq.centroids)
        centroids = centroids.reshape(pq.M, pq.ksub, pq.dsub)

        nx = 100
        x = faiss.randn((nx, d), 555)

        ref_tab = np.zeros((nx, M, pq.ksub), "float32")

        for sq in range(M):
            i0, i1 = sq * dsub, (sq + 1) * dsub
            xsub = x[:, i0:i1]
            centsq = centroids[sq, :, :]
            if metric == faiss.METRIC_INNER_PRODUCT:
                ref_tab[:, sq, :] = xsub @ centsq.T
            elif metric == faiss.METRIC_L2:
                xsub3 = xsub.reshape(nx, 1, dsub)
                cent3 = centsq.reshape(1, pq.ksub, dsub)
                ref_tab[:, sq, :] = ((xsub3 - cent3) ** 2).sum(2)
            else:
                raise AssertionError()

        sp = faiss.swig_ptr

        new_tab = np.zeros((nx, M, pq.ksub), "float32")
        if metric == faiss.METRIC_INNER_PRODUCT:
            pq.compute_inner_prod_tables(nx, sp(x), sp(new_tab))
        elif metric == faiss.METRIC_L2:
            pq.compute_distance_tables(nx, sp(x), sp(new_tab))
        else:
            raise AssertionError()

        cent1 = np.expand_dims(centroids, axis=2)  # [M, ksub, 1, dsub]
        cent2 = np.expand_dims(centroids, axis=1)  # [M, 1, ksub, dsub]
        if metric == faiss.METRIC_INNER_PRODUCT:
            ref_sdc_tab = (cent1 * cent2).sum(3)
        else:
            ref_sdc_tab = ((cent1 - cent2) ** 2).sum(3)

        pq.compute_sdc_table(metric)
        new_sdc_tab = faiss.vector_to_array(pq.sdc_table)
        new_sdc_tab = new_sdc_tab.reshape(M, pq.ksub, pq.ksub)

        np.testing.assert_array_almost_equal(ref_tab, new_tab, decimal=5)
        np.testing.assert_array_almost_equal(
            ref_sdc_tab, new_sdc_tab, decimal=5
        )

    def test_dsub2(self):
        self.do_test(16, 2)

    def test_dsub5(self):
        self.do_test(20, 5)

    def test_dsub4(self):
        self.do_test(32, 4)

    def test_dsub2_4bit(self):
        # ksub = 16, so the SIMD dsub2 kernels run.
        self.do_test(16, 2, nbit=4)

    def test_dsub2_4bit_odd(self):
        # M = 9 leaves a partial group of subquantizers in the dsub2 kernels.
        self.do_test(18, 2, nbit=4)

    def test_dsub2_2bit(self):
        # ksub = 4 is not a multiple of 8, so the dsub2 kernels must be
        # skipped in favour of the generic path
        self.do_test(16, 2, nbit=2)


@for_all_simd_levels
class TestPQDistancesToCodes(unittest.TestCase):
    def check(self, index, xt, n=203):
        codes = index.pq.compute_codes(xt[:n])
        scanner = index.get_InvertedListScanner(False, None, None)
        scanner.set_query(faiss.swig_ptr(xt[0]))
        scanner.set_list(0, 0)
        distances = np.empty(n, dtype="float32")
        scanner.distances_to_codes(
            n, faiss.swig_ptr(codes), faiss.swig_ptr(distances)
        )
        np.testing.assert_allclose(
            distances,
            [scanner.distance_to_code(faiss.swig_ptr(c)) for c in codes],
            rtol=1e-5,
        )

    def test_8bit(self):
        # With scalar_gather clear, M = 30 takes the block kernel (M % 4 != 0
        # reaches its tail) and M = 128 the per-code fallback. n = 203 is not
        # a multiple of the block size; n = 15 is below kPQBlockMinCodes and
        # takes the per-code fallback. Inner product makes dis0 nonzero.
        rs = np.random.RandomState(456)
        original = faiss.cvar.SIMDConfig_scalar_gather
        faiss.cvar.SIMDConfig_scalar_gather = False
        try:
            for M in [30, 128]:
                xt = rs.rand(10000, 4 * M).astype("float32")
                index = faiss.index_factory(
                    4 * M, f"IVF1,PQ{M}np", faiss.METRIC_INNER_PRODUCT
                )
                index.train(xt)
                for n in [15, 203]:
                    with self.subTest(M=M, n=n):
                        self.check(index, xt, n=n)
        finally:
            faiss.cvar.SIMDConfig_scalar_gather = original

    def test_fastscan(self):
        rs = np.random.RandomState(456)
        xt = rs.rand(2000, 32).astype("float32")
        index = faiss.index_factory(32, "IVF1,PQ16x4fs")
        index.train(xt)
        self.check(index, xt, n=50)

    def test_fastscan_odd_M(self):
        # the last byte of a code holds one sub-quantizer
        rs = np.random.RandomState(456)
        xt = rs.rand(2000, 30).astype("float32")
        index = faiss.index_factory(30, "IVF1,PQ15x4fs")
        index.train(xt)
        self.check(index, xt, n=50)

    def do_test_fastscan_large_M(self, M):
        rs = np.random.RandomState(456)
        xt = rs.rand(2000, M).astype("float32")
        index = faiss.index_factory(M, f"IVF1,PQ{M}x4fs")
        index.train(xt)
        self.check(index, xt, n=100)

    def test_fastscan_M384(self):
        # chunks of 32 codes
        self.do_test_fastscan_large_M(384)

    def test_fastscan_M768(self):
        # a block of 32 codes does not fit in the stack buffer
        self.do_test_fastscan_large_M(768)

    def test_fastscan_sums_above_uint16(self):
        # At M = 131072, the uint8 table entries of a code can add up to
        # more than the uint16 sums of the FastScan kernel can hold.
        M = 131072
        index = faiss.index_factory(
            M, f"IVF1,PQ{M}x4fs", faiss.METRIC_INNER_PRODUCT
        )
        index.quantizer.add(np.zeros((1, M), dtype="float32"))
        # Centroid j of each sub-quantizer is j. With a query of ones, the
        # distance of a code is the sum of its 4-bit values.
        centroids = np.tile(np.arange(16, dtype="float32"), M)
        faiss.copy_array_to_vector(centroids, index.pq.centroids)
        index.is_trained = True
        rs = np.random.RandomState(123)
        codes = rs.randint(256, size=(40, M // 2)).astype("uint8")
        expected = (codes & 15).sum(axis=1) + (codes >> 4).sum(axis=1)
        scanner = index.get_InvertedListScanner(False, None, None)
        query = np.ones(M, dtype="float32")
        scanner.set_query(faiss.swig_ptr(query))
        scanner.set_list(0, 0)
        distances = np.empty(len(codes), dtype="float32")
        scanner.distances_to_codes(
            len(codes), faiss.swig_ptr(codes), faiss.swig_ptr(distances)
        )
        np.testing.assert_allclose(distances, expected, rtol=1e-6)

    def do_test_fastscan_search(self, metric):
        # The scanner gives the distances of search. M = 64 gives 32-byte
        # codes, which take the SIMD packing. by_residual adds the coarse
        # distance (inner product) or changes the tables (L2) per list.
        d, nlist = 128, 8
        rs = np.random.RandomState(123)
        xb = rs.rand(3000, d).astype("float32")
        xq = rs.rand(10, d).astype("float32")
        # with the inner product, all the tables of a zero query are 0
        xq[0] = 0
        quantizer = faiss.IndexFlat(d, metric)
        ivfpq = faiss.IndexIVFPQ(quantizer, d, nlist, 64, 4, metric)
        ivfpq.train(xb)
        ivfpq.add(xb)
        index = faiss.IndexIVFPQFastScan(ivfpq)
        self.assertTrue(index.by_residual)
        index.nprobe = 1
        D, I = index.search(xq, 20)
        Dq, Iq = quantizer.search(xq, 1)
        scanner = index.get_InvertedListScanner(False, None, None)
        for q in range(len(xq)):
            invlists = ivfpq.invlists
            n = invlists.list_size(int(Iq[q, 0]))
            ids = faiss.rev_swig_ptr(invlists.get_ids(int(Iq[q, 0])), n)
            codes = faiss.rev_swig_ptr(
                invlists.get_codes(int(Iq[q, 0])), n * ivfpq.code_size
            ).reshape(n, ivfpq.code_size)
            scanner.set_query(faiss.swig_ptr(xq[q]))
            scanner.set_list(int(Iq[q, 0]), float(Dq[q, 0]))
            dis = np.empty(len(ids), dtype="float32")
            scanner.distances_to_codes(
                len(ids), faiss.swig_ptr(codes), faiss.swig_ptr(dis)
            )
            one_by_one = [
                scanner.distance_to_code(faiss.swig_ptr(c)) for c in codes
            ]
            np.testing.assert_array_equal(dis, one_by_one)
            self.assertTrue(np.all(np.isfinite(dis)))
            by_id = dict(zip(ids, dis))
            found = I[q] >= 0
            np.testing.assert_allclose(
                D[q][found],
                [by_id[i] for i in I[q][found]],
                rtol=1e-5,
                atol=1e-4,
            )

    def test_fastscan_search_L2(self):
        self.do_test_fastscan_search(faiss.METRIC_L2)

    def test_fastscan_search_IP(self):
        self.do_test_fastscan_search(faiss.METRIC_INNER_PRODUCT)
