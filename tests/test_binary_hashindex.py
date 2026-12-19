# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest
import numpy as np
import faiss

from common_faiss_tests import for_all_simd_levels, make_binary_dataset


def bitvec_shuffle(a, order):
    n, d = a.shape
    (db,) = order.shape
    b = np.empty((n, db // 8), dtype="uint8")
    faiss.bitvec_shuffle(
        n,
        d * 8,
        db,
        faiss.swig_ptr(order),
        faiss.swig_ptr(a),
        faiss.swig_ptr(b),
    )
    return b


class TestSmallFuncs(unittest.TestCase):

    def test_shuffle(self):
        d = 256
        n = 1000
        rs = np.random.RandomState(123)
        o = rs.permutation(d).astype("int32")

        x = rs.randint(256, size=(n, d // 8)).astype("uint8")

        y1 = bitvec_shuffle(x, o[:128])
        y2 = bitvec_shuffle(x, o[128:])
        y = np.hstack((y1, y2))

        oinv = np.empty(d, dtype="int32")
        oinv[o] = np.arange(d)
        z = bitvec_shuffle(y, oinv)

        np.testing.assert_array_equal(x, z)


@for_all_simd_levels
class TestRange(unittest.TestCase):

    def test_hash(self):
        d = 128
        nq = 100
        nb = 2000

        (_, xb, xq) = make_binary_dataset(d, 0, nb, nq)

        index_ref = faiss.IndexBinaryFlat(d)
        index_ref.add(xb)

        radius = 55

        Lref, Dref, Iref = index_ref.range_search(xq, radius)

        index = faiss.IndexBinaryHash(d, 10)
        index.add(xb)
        nfound = []
        for n_bitflips in range(index.b + 1):
            index.nflip = n_bitflips
            Lnew, Dnew, Inew = index.range_search(xq, radius)
            for i in range(nq):
                ref = Iref[Lref[i] : Lref[i + 1]]
                new = Inew[Lnew[i] : Lnew[i + 1]]
                snew = set(new)
                self.assertTrue(len(new) == len(snew))
                self.assertTrue(snew <= set(ref))
            nfound.append(Lnew[-1])
        nfound = np.array(nfound)
        self.assertTrue(nfound[-1] == Lref[-1])
        self.assertTrue(np.all(nfound[1:] >= nfound[:-1]))

    def test_multihash(self):
        d = 128
        nq = 100
        nb = 2000

        (_, xb, xq) = make_binary_dataset(d, 0, nb, nq)

        index_ref = faiss.IndexBinaryFlat(d)
        index_ref.add(xb)

        radius = 55

        Lref, Dref, Iref = index_ref.range_search(xq, radius)

        nfound = []

        for nh in 1, 3, 5:
            index = faiss.IndexBinaryMultiHash(d, nh, 10)
            index.add(xb)
            index.nflip = 2
            Lnew, Dnew, Inew = index.range_search(xq, radius)
            for i in range(nq):
                ref = Iref[Lref[i] : Lref[i + 1]]
                new = Inew[Lnew[i] : Lnew[i + 1]]
                snew = set(new)
                self.assertTrue(len(new) == len(snew))
                self.assertTrue(snew <= set(ref))
            nfound.append(Lnew[-1])
        nfound = np.array(nfound)
        self.assertTrue(np.all(nfound[1:] >= nfound[:-1]))


@for_all_simd_levels
class TestKnn(unittest.TestCase):

    def test_hash_and_multihash(self):
        d = 128
        nq = 100
        nb = 2000

        (_, xb, xq) = make_binary_dataset(d, 0, nb, nq)

        index_ref = faiss.IndexBinaryFlat(d)
        index_ref.add(xb)
        k = 10
        Dref, Iref = index_ref.search(xq, k)

        nfound = {}
        for nh in 0, 1, 3, 5:

            for nbit in 4, 7:
                if nh == 0:
                    index = faiss.IndexBinaryHash(d, nbit)
                else:
                    index = faiss.IndexBinaryMultiHash(d, nh, nbit)
                index.add(xb)
                index.nflip = 2
                Dnew, Inew = index.search(xq, k)
                nf = 0
                for i in range(nq):
                    ref = Iref[i]
                    new = Inew[i]
                    snew = set(new)
                    self.assertTrue(len(new) == len(snew))
                    nf += len(set(ref) & snew)
                nfound[(nh, nbit)] = nf
            self.assertGreater(nfound[(nh, 4)], nfound[(nh, 7)])

            index2 = faiss.deserialize_index_binary(
                faiss.serialize_index_binary(index)
            )

            D2, I2 = index2.search(xq, k)
            np.testing.assert_array_equal(Inew, I2)
            np.testing.assert_array_equal(Dnew, D2)

            # Verify deserialized index is serializable again
            index3 = faiss.deserialize_index_binary(
                faiss.serialize_index_binary(index2)
            )
            D3, I3 = index3.search(xq, k)
            np.testing.assert_array_equal(Inew, I3)
            np.testing.assert_array_equal(Dnew, D3)

        self.assertGreater(3, abs(nfound[(0, 7)] - nfound[(1, 7)]))
        self.assertGreater(nfound[(3, 7)], nfound[(1, 7)])
        self.assertGreater(nfound[(5, 7)], nfound[(3, 7)])

    def test_multihash_shortlist(self):
        # A sparse query, a query whose second bucket makes the shortlist
        # dense, and a miss. Several ids occur in both tables.
        xb = np.full((4097, 4), 42, dtype="uint8")
        xb[[0, 63, 64, -1], :2] = 0
        xb[128:256, 1] = 0
        xb[[7, 300], :2] = 255
        xq = np.array([[255] * 4, [0] * 4, [1] * 4], dtype="uint8")
        index = faiss.IndexBinaryMultiHash(32, 2, 8)
        index.add(xb)

        # Use the exact distances over the union of both matching buckets.
        match = (xb[:, :2] == xq[:, None, :2]).any(axis=2)
        stats = faiss.cvar.indexBinaryHash_stats
        before = stats.ndis
        D, I = index.search(xq, 5)
        lims, Dr, Ir = index.range_search(xq, 33)
        self.assertEqual(stats.ndis - before, 2 * match.sum())
        for j, q in enumerate(xq):
            ids = np.flatnonzero(match[j])
            dis = np.unpackbits(xb[ids] ^ q, axis=1).sum(axis=1)
            r = slice(lims[j], lims[j + 1])
            order = np.argsort(Ir[r])
            np.testing.assert_array_equal(Ir[r][order], ids)
            np.testing.assert_array_equal(Dr[r][order], dis)
            k = min(len(ids), 5)
            np.testing.assert_array_equal(D[j, :k], np.sort(dis)[:k])
            self.assertEqual(len(set(I[j, :k]) & set(ids)), k)
            np.testing.assert_array_equal(I[j, k:], -1)

    def test_multihash_serialize_single_bucket(self):
        # when all the vectors fall in the same bucket, the bucket size is
        # ntotal, which must survive serialization also when ntotal is a
        # power of 2
        d = 64
        for nb in 1, 2, 4, 5, 8:
            xb = np.zeros((nb, d // 8), dtype="uint8")
            index = faiss.IndexBinaryMultiHash(d, 2, 8)
            index.add(xb)
            D, I = index.search(xb[:1], nb)
            np.testing.assert_array_equal(np.sort(I[0]), np.arange(nb))

            index2 = faiss.deserialize_index_binary(
                faiss.serialize_index_binary(index)
            )
            D2, I2 = index2.search(xb[:1], nb)
            np.testing.assert_array_equal(I, I2)
            np.testing.assert_array_equal(D, D2)

    def subtest_result_order(self, nh):

        d = 128
        nq = 10
        nb = 200

        (_, xb, xq) = make_binary_dataset(d, 0, nb, nq)

        nbit = 10
        if nh == 0:
            index = faiss.IndexBinaryHash(d, nbit)
        else:
            index = faiss.IndexBinaryMultiHash(d, nh, nbit)
        index.add(xb)
        index.nflip = 5
        k = 10
        Do, Io = index.search(xq, k)
        self.assertTrue(np.all(Do[:, 1:] >= Do[:, :-1]))

    def test_result_order_binhash(self):
        self.subtest_result_order(0)

    def test_result_order_multihash(self):
        self.subtest_result_order(3)
