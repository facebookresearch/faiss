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
        ref_sdc_tab = ((cent1 - cent2) ** 2).sum(3)

        pq.compute_sdc_table()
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
        # the default distances_to_codes steps by code_size
        rs = np.random.RandomState(456)
        xt = rs.rand(2000, 32).astype("float32")
        index = faiss.index_factory(32, "IVF1,PQ16x4fs")
        index.train(xt)
        self.check(index, xt, n=50)


@for_all_simd_levels
class TestPQApproxDistancesToCodes(unittest.TestCase):
    """approx_distances_to_codes returns a bound on its error. With
    scalar_gather set and a SIMD level with AVX512_VBMI, M % 16 == 0 and
    n >= 16 run the uint8 table kernel; the other cases return the
    distances_to_codes values and a bound of 0."""

    def setUp(self):
        super().setUp()
        self.scalar_gather = faiss.cvar.SIMDConfig_scalar_gather
        faiss.cvar.SIMDConfig_scalar_gather = True

    def tearDown(self):
        faiss.cvar.SIMDConfig_scalar_gather = self.scalar_gather
        super().tearDown()

    def make_index(self, M, metric, use_precomputed_table=0):
        rs = np.random.RandomState(123)
        d = 4 * M
        xt = rs.rand(5000, d).astype("float32") - 0.5
        index = faiss.index_factory(d, f"IVF4,PQ{M}np", metric)
        index.train(xt)
        index.use_precomputed_table = use_precomputed_table
        index.precompute_table()
        return index, xt

    def vbmi_level(self):
        return faiss.SIMDConfig.get_level() in (
            faiss.SIMDLevel_AVX512_VPOPCNT,
            faiss.SIMDLevel_AVX512_SPR,
        )

    def run_test(self, M, metric, use_precomputed_table=0):
        index, xt = self.make_index(M, metric, use_precomputed_table)
        uses_kernel = self.vbmi_level() and M % 16 == 0
        scanner = index.get_InvertedListScanner(False, None, None)
        for q in (0, 1):
            scanner.set_query(faiss.swig_ptr(xt[q]))
            # list 1 after list 0: the L2 tables change with the list
            for list_no in (0, 1):
                scanner.set_list(list_no, 0.25)
                for n in (15, 64, 203):
                    with self.subTest(q=q, list_no=list_no, n=n):
                        codes = index.pq.compute_codes(xt[100:100 + n])
                        self.check(scanner, codes, uses_kernel and n >= 16)

    def check(self, scanner, codes, uses_kernel):
        n = len(codes)
        approx = np.empty(n, dtype="float32")
        bound = scanner.approx_distances_to_codes(
            n, faiss.swig_ptr(codes), faiss.swig_ptr(approx)
        )
        block = np.empty(n, dtype="float32")
        scanner.distances_to_codes(
            n, faiss.swig_ptr(codes), faiss.swig_ptr(block)
        )
        if not uses_kernel:
            self.assertEqual(bound, 0)
            np.testing.assert_array_equal(approx, block)
            return
        # the codes that can enter the results get the distances_to_codes
        # values
        recomputed = np.array(
            [scanner.block_distance_to_code(faiss.swig_ptr(c)) for c in codes],
            dtype="float32",
        )
        np.testing.assert_array_equal(recomputed, block)
        err = np.abs(approx.astype("float64") - block)
        self.assertGreater(bound, 0)
        self.assertLessEqual(err.max(), bound)
        # the rounding errors of the M entries mostly cancel
        self.assertLess(err.mean(), 0.25 * bound)

    def test_tiny_table(self):
        # A table range below 255 * FLT_MIN has no normal float scale.
        index, xt = self.make_index(16, faiss.METRIC_INNER_PRODUCT)
        scanner = index.get_InvertedListScanner(False, None, None)
        query = xt[0] * np.float32(1e-37)
        scanner.set_query(faiss.swig_ptr(query))
        scanner.set_list(0, 0)
        self.check(scanner, index.pq.compute_codes(xt[100:164]), False)

    def test_level_change(self):
        # The scanner checks the SIMD level at each call, not when it is
        # created.
        if faiss.SIMDConfig.get_level() != faiss.SIMDLevel_AVX512_VPOPCNT:
            self.skipTest("needs AVX512_VPOPCNT")
        index, xt = self.make_index(16, faiss.METRIC_INNER_PRODUCT)
        scanner = index.get_InvertedListScanner(False, None, None)
        scanner.set_query(faiss.swig_ptr(xt[0]))
        scanner.set_list(0, 0.25)
        faiss.SIMDConfig.set_level(faiss.SIMDLevel_AVX512)
        self.check(scanner, index.pq.compute_codes(xt[100:164]), False)

    def test_IP_M16(self):
        self.run_test(16, faiss.METRIC_INNER_PRODUCT)

    def test_IP_M32(self):
        self.run_test(32, faiss.METRIC_INNER_PRODUCT)

    def test_IP_M128(self):
        self.run_test(128, faiss.METRIC_INNER_PRODUCT)

    def test_IP_M30(self):
        # M % 16 != 0 keeps distances_to_codes
        self.run_test(30, faiss.METRIC_INNER_PRODUCT)

    def test_L2_M32(self):
        self.run_test(32, faiss.METRIC_L2)

    def test_L2_M32_precomputed(self):
        self.run_test(32, faiss.METRIC_L2, use_precomputed_table=1)
