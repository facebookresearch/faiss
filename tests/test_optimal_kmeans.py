# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of contrib/optimal_kmeans (CPU versions)."""

import gc
import itertools
import os
import tempfile
import unittest

import numpy as np

import faiss
from faiss.contrib.optimal_kmeans import chain_schedule, optimal_kmeans
from faiss.contrib.optimal_kmeans import reference

from common_faiss_tests import for_all_simd_levels


def random_points(n, d=6, seed=0, clusters=4):
    rs = np.random.RandomState(seed)
    centers = rs.randn(clusters, d) * 4
    return (centers[rs.randint(clusters, size=n)] + rs.randn(n, d)).astype("float32")


def sse(x, assign):
    """SSE of a labeling, in float64."""
    x = x.astype("float64")
    return sum(((x[assign == c] - x[assign == c].mean(0)) ** 2).sum()
               for c in np.unique(assign))


def brute_force_kmeans(x, k):
    """Smallest SSE over all labelings with k non-empty clusters (float64)."""
    n = len(x)
    best = np.inf
    for lab in itertools.product(range(k), repeat=n - 1):
        assign = np.array((0,) + lab)
        if len(np.unique(assign)) == k:
            best = min(best, sse(x, assign))
    return best


def brute_force_combine(A, B):
    """Min-plus combination by direct enumeration, lexicographic (cost, split)."""
    N = len(A)
    C = np.zeros(N, dtype="float32")
    split = np.zeros(N, dtype=np.int64)
    for S in range(N):
        best = None
        L = S
        while True:
            c = A[L] + B[S ^ L]
            if best is None or c < best[0] or (c == best[0] and L < best[1]):
                best = (c, L)
            if L == 0:
                break
            L = (L - 1) & S
        C[S], split[S] = best
    return C, split


def random_table(N, kind, rs):
    if kind == "ties":           # few distinct values, many exact ties, signed zeros
        t = rs.choice(np.array([-1, -0.0, 0.0, 0.5, 1, 2], dtype="float32"), N)
    elif kind == "monotone":     # k-means-like: grows with the number of points
        t = np.array([bin(i).count("1") for i in range(N)], dtype="float32")
        t += rs.rand(N).astype("float32")
    elif kind == "huge":         # sums overflow to +inf
        t = (rs.rand(N) * 3e38).astype("float32")
    elif kind == "offset":       # large common part: rounding of the sums matters
        t = np.array([bin(i).count("1") for i in range(N)], dtype="float32") * 1000
        t += rs.randint(4, size=N).astype("float32") * np.float32(2 ** -12)
    else:
        t = rs.randn(N).astype("float32")
    return t.astype("float32")


def same_bits(a, b):
    return np.array_equal(np.asarray(a, dtype="float32").view(np.uint32),
                          np.asarray(b, dtype="float32").view(np.uint32))


def add_test(cls, name, method, *args):
    """Add the test cls.test_<name> that calls cls.<method>(*args), so that
    each variant is a separate test."""
    setattr(cls, "test_" + name, lambda self: getattr(self, method)(*args))


class TestReference(unittest.TestCase):

    def test_chain_schedule(self):
        self.assertEqual(chain_schedule(1), [])
        self.assertEqual(chain_schedule(7), [(1, 1), (1, 2), (3, 3), (1, 6)])
        self.assertEqual(chain_schedule(8), [(1, 1), (2, 2), (4, 4)])
        for k in range(1, 40):
            c = 1
            for a, b in chain_schedule(k):
                self.assertTrue(a == b == c or (a == 1 and b == c))
                c = a + b
            self.assertEqual(c, k)

    def test_cost1(self):
        x = random_points(9, seed=1)
        T1 = reference.cost1_table(x)
        self.assertEqual(T1[0], 0)
        for S in range(1, 1 << 9):
            pts = x[[b for b in range(9) if S >> b & 1]].astype("float64")
            ref = ((pts - pts.mean(0)) ** 2).sum()
            self.assertAlmostEqual(T1[S], ref, delta=1e-4 * (1 + ref))

    def subtest_combine(self, kind, seed):
        rs = np.random.RandomState(seed)
        for n in range(0, 8):
            A = random_table(1 << n, kind, rs)
            B = A if rs.rand() < 0.3 else random_table(1 << n, kind, rs)
            C, split = reference.combine(A, B)
            C2, split2 = brute_force_combine(A, B)
            self.assertTrue(same_bits(C, C2), n)
            self.assertTrue(np.array_equal(split, split2), n)
            if n > 0:
                c, s = reference.combine_full_set(A, B)
                self.assertTrue(same_bits(c, C2[-1]))
                self.assertEqual(s, split2[-1])

    def subtest_vs_brute_force(self, n, k, seed):
        x = random_points(n, seed=seed)
        cost, assign = optimal_kmeans(x, k)
        self.assertEqual(len(np.unique(assign)), k)
        ref = brute_force_kmeans(x, k)
        self.assertAlmostEqual(cost, ref, delta=1e-4 * (1 + ref))
        self.assertAlmostEqual(sse(x, assign), ref, delta=1e-4 * (1 + ref))

    def test_return_what_and_errors(self):
        x = random_points(6)
        cost = optimal_kmeans(x, 3, return_what="cost")
        assign, stats = optimal_kmeans(x, 3, return_what="assign,stats")
        self.assertEqual(len(assign), 6)
        self.assertEqual(stats["schedule"], chain_schedule(3))
        self.assertAlmostEqual(cost, sse(x, assign), delta=1e-4 * (1 + cost))
        self.assertEqual(optimal_kmeans(x, 1, return_what="assign").max(), 0)
        with self.assertRaises(ValueError):
            optimal_kmeans(x, 7)
        with self.assertRaises(ValueError):
            optimal_kmeans(x, 2, version="nope")
        with self.assertRaises(ValueError):
            optimal_kmeans(x, 2, version="py", options={"bad_option": 1})
        with self.assertRaises(ValueError):
            optimal_kmeans(x, 2, return_what="cost,nope")
        for rows in (np.zeros((2, 1), dtype="float32"),
                     np.array([[-0.0], [0.0]], dtype="float32"),
                     np.array([[1.0], [1.0 + 2**-30]], dtype="float64")):
            with self.assertRaisesRegex(ValueError, "duplicate rows"):
                optimal_kmeans(rows, 2)


for i, kind in enumerate(("ties", "monotone", "normal")):
    add_test(TestReference, f"combine_{kind}", "subtest_combine", kind, 123 + i)

for n, k, seed in ((6, 2, 0), (7, 3, 1), (8, 3, 2), (7, 4, 3), (6, 6, 4)):
    add_test(TestReference, f"vs_brute_force_n{n}_k{k}", "subtest_vs_brute_force",
             n, k, seed)


def combine_by_blocks(A, B, L, params, sym=False, acc0=None):
    """Whole combination assembled from optimal_kmeans_combine_block calls."""
    N = len(A)
    n = N.bit_length() - 1
    C = np.full(N, np.inf, dtype="float32")
    split = np.zeros(N, dtype="uint64")
    if acc0 is not None:
        C[:], split[:] = acc0
    st = faiss.OptimalKMeansStats()
    for s_hi in range(1 << (n - L)):
        sl = slice(s_hi << L, (s_hi + 1) << L)
        c, s = C[sl].copy(), split[sl].copy()
        faiss.optimal_kmeans_combine_block(
            n, L, s_hi, faiss.swig_ptr(A), faiss.swig_ptr(B), sym,
            faiss.swig_ptr(c), faiss.swig_ptr(s), params, st)
        C[sl], split[sl] = c, s
    return C, split, st


def check_same_result(test, x, k, version, options=None, ref_version="py"):
    c0, a0 = optimal_kmeans(x, k, version=ref_version)
    c1, a1 = optimal_kmeans(x, k, version=version, options=options)
    test.assertTrue(same_bits(c0, c1), (version, k, c0, c1))
    test.assertTrue(np.array_equal(a0, a1), (version, k))


def duplicate_points():
    """duplicate points: exact ties and T1 values that round below zero"""
    x = random_points(10, seed=5)
    x[5:] = x[:5]
    return x


class CppTests:
    """Version "C": C++ kernels, whole tables, single thread. Run at every
    SIMD level available (TestCpp_NONE, TestCpp_AVX512, ...)."""

    version = "C"

    def setUp(self):
        # "huge" tables: the sums of the reference overflow to +inf
        self.errstate = np.errstate(over="ignore")
        self.errstate.__enter__()

    def tearDown(self):
        self.errstate.__exit__(None, None, None)

    def get_params(self):
        return faiss.OptimalKMeansCombineParams()

    def subtest_cost1(self, n, seed):
        x = random_points(n, d=7, seed=seed)
        gen = faiss.OptimalKMeansCost1(n, 7, faiss.swig_ptr(x))
        ref = reference.cost1_table(x)
        T1 = np.empty(1 << n, dtype="float32")
        gen.range(0, 1 << n, faiss.swig_ptr(T1))
        self.assertTrue(same_bits(T1, ref))
        # unaligned ranges and single entries
        lo, hi = (1 << n) // 3, (1 << n) - 5
        if lo < hi:
            part = np.empty(hi - lo, dtype="float32")
            gen.range(lo, hi, faiss.swig_ptr(part))
            self.assertTrue(same_bits(part, ref[lo:hi]))
        for S in (0, (1 << n) - 1, (1 << n) // 2):
            self.assertTrue(same_bits(gen.entry(S), ref[S]))

    def subtest_combine_whole(self, kind, seed):
        """optimal_kmeans_combine (numpy wrapper): the whole table at once"""
        rs = np.random.RandomState(seed)
        for n in range(1, 9):
            A = random_table(1 << n, kind, rs)
            sym = rs.rand() < 0.3
            B = A if sym else random_table(1 << n, kind, rs)
            C0, s0 = reference.combine(A, B)
            st = faiss.OptimalKMeansStats()
            C1, s1 = faiss.optimal_kmeans_combine(A, B, sym, self.get_params(), st)
            self.assertTrue(same_bits(C0, C1), n)
            self.assertTrue(np.array_equal(s0, s1.astype(np.int64)), n)
            self.assertEqual(st.candidates_total, 3 ** n)

    def subtest_combine_blocks(self, n, seed):
        rs = np.random.RandomState(seed)
        for L in sorted({1, 3, n - 2, n - 1, n}):
            for kind in ("ties", "monotone"):
                A = random_table(1 << n, kind, rs)
                sym = rs.rand() < 0.3
                B = A if sym else random_table(1 << n, kind, rs)
                C0, s0 = reference.combine(A, B)
                C1, s1, st = combine_by_blocks(A, B, L, self.get_params(), sym)
                self.assertTrue(same_bits(C0, C1), (L, kind))
                self.assertTrue(np.array_equal(s0, s1.astype(np.int64)))
                self.assertEqual(st.candidates_total, 3 ** n)

    def test_combine_initial_acc(self):
        """Entry values of the accumulator take part in the minimum (ties
        included): random real divisions and random values below the optimum."""
        rs = np.random.RandomState(7)
        n = 8
        N = 1 << n
        A = random_table(N, "ties", rs)
        B = random_table(N, "ties", rs)
        C0, s0 = reference.combine(A, B)
        acc_c = np.full(N, np.inf, dtype="float32")
        acc_s = np.zeros(N, dtype="uint64")
        sel = rs.rand(N) < 0.5
        S = np.arange(N)
        Lr = S & rs.randint(N, size=N)        # a real division of S
        acc_c[sel] = (A[Lr] + B[S ^ Lr])[sel]
        acc_s[sel] = Lr[sel]
        low = rs.rand(N) < 0.1                 # values below the optimum win
        acc_c[low] = C0[low] - 1
        acc_s[low] = rs.randint(N, size=low.sum())
        C1, s1, _ = combine_by_blocks(A, B, n - 2, self.get_params(),
                                      acc0=(acc_c, acc_s))
        # expected: lexicographic min of the entry and of the true optimum
        ref_c, ref_s = C0.copy(), s0.astype("uint64")
        better = (acc_c < C0) | ((acc_c == C0) & (acc_s < ref_s))
        ref_c[better], ref_s[better] = acc_c[better], acc_s[better]
        self.assertTrue(np.array_equal(C1, ref_c))
        self.assertTrue(np.array_equal(s1, ref_s))

    def test_full_set_row(self):
        rs = np.random.RandomState(8)
        A = random_table(1 << 10, "ties", rs)
        B = random_table(1 << 10, "ties", rs)
        c0, s0 = reference.combine_full_set(A, B)
        cost = np.array([np.inf], dtype="float32")
        split = np.zeros(1, dtype="uint64")
        for lo in range(0, 1 << 10, 100):      # by chunks
            faiss.optimal_kmeans_full_set_row(
                10, faiss.swig_ptr(A[lo:]), faiss.swig_ptr(B), lo, min(lo + 100, 1 << 10),
                faiss.swig_ptr(cost), faiss.swig_ptr(split))
        self.assertTrue(same_bits(cost[0], c0))
        self.assertEqual(int(split[0]), s0)

    def test_full_set_cost1(self):
        # last combination (1, c) with T1 generated by chunks of 2^20
        from faiss.contrib.optimal_kmeans.cpu import CBackend
        rs = np.random.RandomState(9)
        x = random_points(22, seed=9)
        B = random_table(1 << 22, "monotone", rs)
        be = CBackend(set(), {})
        c0, s0, _ = be.combine_full_set(be.cost1(x), B)
        c1, s1, _ = be.combine_full_set_cost1(x, B)
        self.assertTrue(same_bits(c0, c1))
        self.assertEqual(s0, s1)

    def subtest_vs_py(self, n, k, seed, options=None):
        check_same_result(self, random_points(n, seed=seed), k, self.version,
                          options=options)

    def subtest_vs_py_duplicates(self, k):
        for version in ("py", self.version):
            with self.assertRaisesRegex(ValueError, "duplicate rows"):
                optimal_kmeans(duplicate_points(), k, version=version)


Cpp = CppTests
for n, seed in ((1, 0), (5, 1), (11, 2), (14, 3)):
    add_test(Cpp, f"cost1_n{n}", "subtest_cost1", n, seed)
for i, kind in enumerate(("ties", "monotone", "normal", "huge")):
    add_test(Cpp, f"combine_whole_{kind}", "subtest_combine_whole", kind, 5 + i)
for i, n in enumerate((5, 9, 11)):
    add_test(Cpp, f"combine_blocks_n{n}", "subtest_combine_blocks", n, 6 + i)
for n, k, seed in ((9, 2, 0), (11, 3, 1), (12, 5, 2), (10, 7, 3), (8, 8, 4)):
    add_test(Cpp, f"vs_py_n{n}_k{k}", "subtest_vs_py", n, k, seed)
for k in (2, 3, 5, 6):
    add_test(Cpp, f"vs_py_duplicates_k{k}", "subtest_vs_py_duplicates", k)


def pruned_params(**kw):
    p = faiss.OptimalKMeansCombineParams()
    p.pruned = True
    for k, v in kw.items():
        setattr(p, k, v)
    return p


class PrunedTests(CppTests):
    """Version "C,pruned": the same tests, plus variations of the parameters
    that exercise every path of the search."""

    version = "C,pruned"

    def get_params(self):
        return pruned_params()

    def subtest_combine_variant(self, kw):
        rs = np.random.RandomState(9)
        for n in (4, 6, 9, 12):
            for L in sorted({1, 4, 5, n - 3, n - 1, n} & set(range(1, n + 1))):
                for kind in ("ties", "monotone", "normal", "huge", "offset"):
                    A = random_table(1 << n, kind, rs)
                    sym = rs.rand() < 0.4
                    B = A if sym else random_table(1 << n, kind, rs)
                    C0, s0 = reference.combine(A, B)
                    C1, s1, st = combine_by_blocks(
                        A, B, L, pruned_params(**kw), sym)
                    msg = (n, L, kind, sym)
                    self.assertTrue(same_bits(C0, C1), msg)
                    self.assertTrue(np.array_equal(s0, s1.astype(np.int64)), msg)

    def subtest_initial_acc_variant(self, kw):
        """Accumulators with arbitrary splits (also above the optimum, with
        ties) and values below the optimum."""
        rs = np.random.RandomState(10)
        n = 10
        N = 1 << n
        for kind in ("ties", "offset"):
            A = random_table(N, kind, rs)
            B = random_table(N, kind, rs)
            C0, s0 = reference.combine(A, B)
            acc_c = np.full(N, np.inf, dtype="float32")
            acc_s = np.zeros(N, dtype="uint64")
            sel = rs.rand(N) < 0.5
            acc_c[sel] = C0[sel]                       # optimum, wrong split
            acc_s[sel] = rs.randint(N, size=sel.sum())
            low = rs.rand(N) < 0.05
            acc_c[low] = C0[low] - 1
            ref_c, ref_s = C0.copy(), s0.astype("uint64")
            better = (acc_c < C0) | ((acc_c == C0) & (acc_s < ref_s))
            ref_c[better], ref_s[better] = acc_c[better], acc_s[better]
            for L in (4, 7, 10):
                C1, s1, _ = combine_by_blocks(
                    A, B, L, pruned_params(**kw), acc0=(acc_c, acc_s))
                self.assertTrue(same_bits(C1, ref_c), (kind, L))
                self.assertTrue(np.array_equal(s1, ref_s), (kind, L))

    def test_prunes(self):
        """On k-means tables, most candidates are skipped."""
        x = random_points(16, d=8, seed=1)
        _, _, stats = optimal_kmeans(x, 4, version=self.version,
                                     return_what="cost,assign,stats")
        st = stats["combinations"][0]
        self.assertLess(st["candidates_evaluated"], st["candidates_total"] / 10)


Pruned = PrunedTests
# parameter sets of the search: default, never dense, always dense, small
# regions with several items per region, frequent tree rebuilds, no guess pass
pruned_variants = {
    "default": {},
    "never_dense": {"dense_rate": 2.0},
    "always_dense": {"dense_rate": 0.0},
    "small_regions": {"region_level": 4, "nthreads_hint": 8},
    "regions_never_dense": {"region_level": 8, "nthreads_hint": 3, "dense_rate": 2.0},
    "rebuilds": {"rebuild_shift": 30, "samples": 1},
    "no_guess": {"guess_bits": 0, "dense_rate": 2.0},
}
for name, kw in pruned_variants.items():
    add_test(Pruned, f"combine_{name}", "subtest_combine_variant", kw)
    add_test(Pruned, f"initial_acc_{name}", "subtest_initial_acc_variant", kw)
add_test(Pruned, "vs_py_n14_k4", "subtest_vs_py", 14, 4, 5)
add_test(Pruned, "vs_py_options", "subtest_vs_py", 12, 4, 6,
         {"dense_rate": 2.0, "guess_bits": 2})


@for_all_simd_levels
class TestCpp(CppTests, unittest.TestCase):
    pass


@for_all_simd_levels
class TestPruned(PrunedTests, unittest.TestCase):
    pass


class TestThreads(unittest.TestCase):
    """Version "C,pruned,threads": blocks in waves, Python threads."""

    def setUp(self):
        self.errstate = np.errstate(over="ignore")
        self.errstate.__enter__()

    def tearDown(self):
        self.errstate.__exit__(None, None, None)

    def subtest_engine_items(self, n, L, kind, seed):
        """The items of a phase run in any order, by ranges, from several
        threads; with context guesses read from the finished blocks."""
        from concurrent.futures import ThreadPoolExecutor
        rs = np.random.RandomState(seed)
        pool = ThreadPoolExecutor(4)
        A = random_table(1 << n, kind, rs)
        sym = rs.rand() < 0.5
        B = A if sym else random_table(1 << n, kind, rs)
        C0, s0 = reference.combine(A, B)
        for kw in ({}, {"region_level": 4, "nthreads_hint": 4},
                   {"region_level": 4, "nthreads_hint": 1},
                   {"dense_rate": 0.0, "nthreads_hint": 3}):
            C = np.full(1 << n, np.inf, dtype="float32")
            split = np.zeros(1 << n, dtype="uint64")
            # predecessors first (blocks.block_deps)
            order = sorted(range(1 << (n - L)), key=lambda s: bin(s).count("1"))
            for s_hi in order:
                sl = slice(s_hi << L, (s_hi + 1) << L)
                c, sp = C[sl], split[sl]
                bc = faiss.optimal_kmeans_block_combiner(
                    n, L, s_hi, faiss.swig_ptr(A), faiss.swig_ptr(B), sym,
                    faiss.swig_ptr(c), faiss.swig_ptr(sp), pruned_params(**kw))
                bc.set_context(faiss.swig_ptr(split))
                bc.setup()
                while True:
                    ni = bc.next_phase()
                    if ni == 0:
                        break
                    sts = [faiss.OptimalKMeansStats() for _ in range(3)]
                    if rs.rand() < 0.5:     # items claimed dynamically
                        nrun = list(pool.map(bc.run_pending_items, sts))
                        self.assertEqual(sum(nrun), ni)
                        continue
                    cuts = sorted(set(rs.randint(0, ni + 1, size=3)) | {0, ni})
                    ranges = list(zip(cuts[:-1], cuts[1:]))
                    rs.shuffle(ranges)
                    sts = [faiss.OptimalKMeansStats() for _ in ranges]
                    list(pool.map(
                        lambda r, bc=bc: bc.run_items(
                            int(r[0][0]), int(r[0][1]), r[1]), zip(ranges, sts)))
                bc.finish(faiss.OptimalKMeansStats())
            self.assertTrue(same_bits(C, C0), kw)
            self.assertTrue(np.array_equal(split.astype(np.int64), s0), kw)

    def subtest_vs_py(self, n, k, seed, bb):
        x = random_points(n, seed=seed)
        for nt in (1, 3, 8):
            opts = {"nthreads": nt, "block_bits": bb,
                    "region_level": [0, 4, 8][nt % 3]}
            check_same_result(self, x, k, "C,pruned,threads", options=opts)
        check_same_result(self, x, k, "C,threads", options={"block_bits": bb})

    def subtest_vs_py_duplicates(self, k):
        x = random_points(12, seed=5)
        x[6:] = x[:6]
        with self.assertRaisesRegex(ValueError, "duplicate rows"):
            optimal_kmeans(x, k, version="C,pruned,threads",
                           options={"nthreads": 4, "block_bits": 5})

    def test_context_guesses(self):
        """Blocks get guesses for their context points: most entries are at
        their optimum before the search."""
        x = random_points(16, d=8, seed=1)
        _, stats = optimal_kmeans(x, 4, version="C,pruned,threads",
                                  options={"block_bits": 10},
                                  return_what="cost,stats")
        st = stats["combinations"][0]
        self.assertLess(st["candidates_evaluated"], st["candidates_total"] / 10)
        _, stats0 = optimal_kmeans(x, 4, version="C,pruned,threads",
                                   options={"block_bits": 10, "guess_bits_ctx": 0},
                                   return_what="cost,stats")
        self.assertLess(st["candidates_evaluated"],
                        stats0["combinations"][0]["candidates_evaluated"])

    def test_run_tasks_errors(self):
        from faiss.contrib.optimal_kmeans import blocks
        done = []

        def ok(add):
            done.append(1)
            add(lambda add: done.append(2))

        def bad(add):
            raise RuntimeError("boom")

        blocks.run_tasks(4, [ok] * 10)
        self.assertEqual(len(done), 20)
        done.clear()
        blocks.run_tasks(1, [ok] * 10)
        self.assertEqual(len(done), 20)
        blocks.run_tasks(4, [])
        with self.assertRaises(RuntimeError):
            blocks.run_tasks(4, [ok, bad, ok])


for n, L, kind in ((10, 6, "ties"), (11, 4, "monotone"), (12, 8, "offset"),
                   (9, 9, "normal")):
    add_test(TestThreads, f"engine_items_n{n}_L{L}", "subtest_engine_items",
             n, L, kind, 12 + n)
for n, k, seed, bb in ((10, 3, 0, 4), (12, 5, 1, 6), (13, 4, 2, 8),
                       (11, 7, 3, 11), (14, 6, 4, 10)):
    add_test(TestThreads, f"vs_py_n{n}_k{k}", "subtest_vs_py", n, k, seed, bb)
for k in (2, 5, 7):
    add_test(TestThreads, f"vs_py_duplicates_k{k}", "subtest_vs_py_duplicates", k)


def compressed_levels(x, k, L, f=0.1, q=4, g=8, sub_bits=6, seed=0,
                      disk=None):
    """The intermediate levels of the chain of k, compressed from the exact
    tables of the reference (CPU only: the GPU combines decoded blocks).
    disk: (directory, OptimalKMeansDiskCache) to store the levels on disk."""
    from faiss.contrib.optimal_kmeans.blocks import fit_offsets
    n, d = x.shape
    gen = faiss.OptimalKMeansCost1(n, d, faiss.swig_ptr(x))
    T1 = np.empty(1 << n, dtype="float32")
    gen.range(0, 1 << n, faiss.swig_ptr(T1))
    codec = faiss.OptimalKMeansCodec(L, g, q, sub_bits)
    ops = chain_schedule(k)
    tables, levels = {1: T1}, {}
    for i, (a, b) in enumerate(ops[:-1]):
        c = a + b
        C, split = reference.combine(tables[a], tables[b])
        tables[c] = C
        lv = faiss.OptimalKMeansCompressedLevel(c, a, b, n, codec)
        if disk is not None:
            d = os.path.join(disk[0], f"L{c}")
            os.makedirs(d)
            lv.set_disk_cache(d, disk[1])
        o = fit_offsets(L, [C[:1 << L]])
        lv.set_offsets(faiss.swig_ptr(o))
        U = (1 << n) - 1
        for s in range(1 << (n - L)):
            S = np.arange(s << L, (s + 1) << L)
            cc = np.ascontiguousarray(C[S])
            ss = split[S].astype("uint64")
            other = None
            if i == len(ops) - 2:     # last stored level: final candidates
                fa = ops[-1][0]
                other = np.ascontiguousarray(tables[fa][U ^ S])
            faiss.optimal_kmeans_encode_block(
                lv, s, faiss.swig_ptr(cc), faiss.swig_ptr(ss),
                levels.get(a), levels.get(b), f,
                None if other is None else faiss.swig_ptr(other))
        levels[c] = lv
    return gen, tables, levels


class TestCompressed(unittest.TestCase):
    """Compressed levels on the CPU (chapter 7)."""

    def setUp(self):
        self.errstate = np.errstate(all="ignore")
        self.errstate.__enter__()

    def tearDown(self):
        self.errstate.__exit__(None, None, None)

    def subtest_groups(self, L, g, sb):
        """group(z): the entries of equal popcount of each sub-block, in
        increasing order, by groups of g"""
        codec = faiss.OptimalKMeansCodec(L, g, 4, sb)
        sb = min(sb, L)
        z = np.arange(1 << L)
        key = (z >> sb) * (L + 1) + np.bitwise_count(z)
        gid = np.empty(1 << L, dtype=int)
        ng = 0
        for kk in np.unique(key):
            members = z[key == kk]        # increasing
            gid[members] = ng + np.arange(len(members)) // g
            ng += (len(members) + g - 1) // g
        got = np.array([codec.group(int(v)) for v in z])
        np.testing.assert_array_equal(got, gid)

    def check_level(self, lv, C, split):
        L = lv.L
        for s in range(len(C) >> L):
            cc = C[s << L:(s + 1) << L]
            out = np.empty(1 << L, dtype="float32")
            ex = np.empty(1 << L, dtype="uint8")
            faiss.optimal_kmeans_decode_block(lv, s, faiss.swig_ptr(out),
                                              faiss.swig_ptr(ex))
            self.assertTrue(np.all(out <= cc))
            exact = ex.astype(bool)
            self.assertTrue(same_bits(out[exact], cc[exact]))
            eo = np.flatnonzero(exact)
            for z in range(1 << L):
                Y = (s << L) | z
                self.assertEqual(lv.is_exact(Y), exact[z])
                self.assertTrue(same_bits(lv.lower(Y), out[z]))
            for i in range(0, len(eo), 7):
                self.assertEqual(lv.exact_split(s, i), split[(s << L) | eo[i]])

    def subtest_encode_decode(self, q, f):
        x = random_points(11, d=4, seed=2)
        _, tables, levels = compressed_levels(x, 6, 7, f=f, q=q)
        for _c, lv in levels.items():
            C, split = reference.combine(tables[lv.a], tables[lv.b])
            self.check_level(lv, C, split)

    def subtest_encode_decode_table(self, kind):
        """tables with negative entries (no clamp), ties"""
        rs = np.random.RandomState(1)
        A = random_table(1 << 10, kind, rs)
        C, split = reference.combine(A, A)
        codec = faiss.OptimalKMeansCodec(6, 5, 2, 4)
        lv = faiss.OptimalKMeansCompressedLevel(2, 1, 1, 10, codec)
        lv.set_offsets(faiss.swig_ptr(rs.randn(6)))
        for s in range(16):
            cc = np.ascontiguousarray(C[s << 6:(s + 1) << 6])
            ss = split[s << 6:(s + 1) << 6].astype("uint64")
            faiss.optimal_kmeans_encode_block(
                lv, s, faiss.swig_ptr(cc), faiss.swig_ptr(ss), None, None,
                0.2, None)
        self.check_level(lv, C, split)

    def test_disk_cache(self):
        """levels stored on disk, with a budget smaller than the levels
        (chapter 9)"""
        x = random_points(12, d=4, seed=5)
        k, L = 7, 7
        with tempfile.TemporaryDirectory() as tmp:
            dc = faiss.OptimalKMeansDiskCache(3000)
            gen, tables, levels = compressed_levels(x, k, L, f=0.05,
                                                    disk=(tmp, dc))
            self.assertTrue(os.path.exists(os.path.join(tmp, "L2", "b3.blk")))
            self.assertLessEqual(dc.bytes(), 3000 + 2000)
            for _c, lv in levels.items():
                C, split = reference.combine(tables[lv.a], tables[lv.b])
                self.check_level(lv, C, split)
            self.assertGreater(dc.loads(), 0)
            eng = faiss.OptimalKMeansExactEngine(gen, 12, L)
            for lv in levels.values():
                eng.add_level(lv)
            del gen, levels, dc, lv
            gc.collect()
            fa, fb = chain_schedule(k)[-1]
            cost = np.zeros(1, dtype="float32")
            split = np.zeros(1, dtype="uint64")
            eng.row((1 << 12) - 1, fa, fb, faiss.swig_ptr(cost),
                    faiss.swig_ptr(split))
            c0, s0 = reference.combine_full_set(tables[fa], tables[fb])
            self.assertTrue(same_bits(cost[0], c0))
            self.assertEqual(split[0], s0)
            del eng

    def test_drop_block(self):
        """dead blocks released from memory, read back from their files
        (chapter 9)"""
        x = random_points(12, d=4, seed=5)
        with tempfile.TemporaryDirectory() as tmp:
            dc = faiss.OptimalKMeansDiskCache(1 << 30)
            _, tables, levels = compressed_levels(x, 7, 7, f=0.05,
                                                  disk=(tmp, dc))
            lv = levels[2]
            nb = int(faiss.vector_to_array(lv.block_nbytes).sum())
            b0 = dc.bytes()
            for s in range(1 << 5):
                lv.drop_block(s)
            self.assertEqual(dc.bytes(), b0 - nb)
            lv.drop_block(3)         # already released
            self.assertEqual(dc.bytes(), b0 - nb)
            loads = dc.loads()
            C, split = reference.combine(tables[1], tables[1])
            self.check_level(lv, C, split)
            self.assertGreater(dc.loads(), loads)
        # RAM mode: nothing to release
        _, tables, levels = compressed_levels(x, 3, 7, f=0.05)
        levels[2].drop_block(3)
        C, split = reference.combine(tables[1], tables[1])
        self.check_level(levels[2], C, split)

    def test_serialize(self):
        """blocks sent to another machine (chapter 10): RAM -> disk -> RAM"""
        x = random_points(11, d=4, seed=6)
        _, tables, levels = compressed_levels(x, 5, 6, f=0.1)
        with tempfile.TemporaryDirectory() as tmp:
            dc = faiss.OptimalKMeansDiskCache(1 << 20)
            for c, lv in levels.items():
                lv2 = faiss.OptimalKMeansCompressedLevel(c, lv.a, lv.b, 11, lv.codec)
                lv2.set_offsets(faiss.swig_ptr(faiss.vector_to_array(lv.o)))
                os.makedirs(f"{tmp}/{c}")
                lv2.set_disk_cache(f"{tmp}/{c}", dc)
                lv3 = faiss.OptimalKMeansCompressedLevel(c, lv.a, lv.b, 11, lv.codec)
                lv3.set_offsets(faiss.swig_ptr(faiss.vector_to_array(lv.o)))
                for s in range(1 << 5):
                    v = faiss.UInt8Vector()
                    lv.serialize_block(s, v)
                    a = faiss.vector_to_array(v)
                    lv2.store_serialized_block(s, len(a), faiss.swig_ptr(a))
                    v2 = faiss.UInt8Vector()
                    lv2.serialize_block(s, v2)
                    self.assertTrue(np.array_equal(faiss.vector_to_array(v),
                                                   faiss.vector_to_array(v2)))
                    a2 = faiss.vector_to_array(v2)
                    lv3.store_serialized_block(s, len(a2), faiss.swig_ptr(a2))
                C, split = reference.combine(tables[lv.a], tables[lv.b])
                self.check_level(lv2, C, split)
                self.check_level(lv3, C, split)

    def subtest_exact_engine(self, n, k, L, f, seed, nt):
        """Final row and recomputed entries equal to the exact tables, also
        when few entries are exact"""
        x = random_points(n, d=4, seed=seed)
        gen, tables, levels = compressed_levels(x, k, L, f=f)
        p = faiss.OptimalKMeansExactEngineParams()
        p.nthreads = nt
        p.max_candidates = 64     # several passes
        eng = faiss.OptimalKMeansExactEngine(gen, n, L, p)
        for lv in levels.values():
            eng.add_level(lv)
        fa, fb = chain_schedule(k)[-1]
        cost = np.zeros(1, dtype="float32")
        split = np.zeros(1, dtype="uint64")
        U = (1 << n) - 1
        eng.row(U, fa, fb, faiss.swig_ptr(cost), faiss.swig_ptr(split))
        c0, s0 = reference.combine_full_set(tables[fa], tables[fb])
        self.assertTrue(same_bits(cost[0], c0))
        self.assertEqual(split[0], s0)
        rs = np.random.RandomState(seed)
        for c, lv in levels.items():
            C, sp = reference.combine(tables[lv.a], tables[lv.b])
            for Y in rs.randint(0, 1 << n, 30):
                eng.value(c, int(Y), faiss.swig_ptr(cost), faiss.swig_ptr(split))
                self.assertTrue(same_bits(cost[0], C[Y]), (c, Y))
                self.assertEqual(split[0], sp[Y])


for L, g, sb in ((6, 4, 4), (9, 7, 9), (10, 64, 16), (11, 3, 5)):
    add_test(TestCompressed, f"groups_L{L}_g{g}_sb{sb}", "subtest_groups", L, g, sb)
for q, f in ((4, 0.1), (0, 0.3), (1, 0.0), (2, 1.0), (8, 0.05)):
    add_test(TestCompressed, f"encode_decode_q{q}_f{round(f * 100)}",
             "subtest_encode_decode", q, f)
for kind in ("ties", "normal"):
    add_test(TestCompressed, f"encode_decode_{kind}", "subtest_encode_decode_table",
             kind)
for n, k, L, f, seed in ((10, 3, 6, 0.1, 0), (11, 5, 6, 0.02, 1),
                         (12, 6, 7, 0.0, 2), (12, 7, 8, 0.1, 3),
                         (13, 8, 6, 0.05, 4)):
    for nt in (1, 4):
        add_test(TestCompressed, f"exact_engine_n{n}_k{k}_nt{nt}",
                 "subtest_exact_engine", n, k, L, f, seed, nt)
