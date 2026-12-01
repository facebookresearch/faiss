# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of contrib/optimal_kmeans (CPU versions)."""

import itertools
import unittest

import numpy as np

import faiss
from faiss.contrib.optimal_kmeans import chain_schedule, optimal_kmeans
from faiss.contrib.optimal_kmeans import reference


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


for i, kind in enumerate(("ties", "monotone", "normal")):
    add_test(TestReference, f"combine_{kind}", "subtest_combine", kind, 123 + i)

for n, k, seed in ((6, 2, 0), (7, 3, 1), (8, 3, 2), (7, 4, 3), (6, 6, 4)):
    add_test(TestReference, f"vs_brute_force_n{n}_k{k}", "subtest_vs_brute_force",
             n, k, seed)
