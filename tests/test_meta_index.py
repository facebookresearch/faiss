# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import os
import numpy as np
import faiss
import unittest

from common_faiss_tests import Randu10k

from faiss.contrib.datasets import SyntheticDataset

ru = Randu10k()

xb = ru.xb
xt = ru.xt
xq = ru.xq
nb, d = xb.shape
nq, d = xq.shape


class IDRemap(unittest.TestCase):

    def test_id_remap_ivf(self):
        coarse_quantizer = faiss.IndexFlatIP(d)
        ncentroids = 25

        index = faiss.IndexIVFPQ(coarse_quantizer, d, ncentroids, 8, 8)
        index.nprobe = 5
        k = 10
        index.train(xt)
        index.add(xb)
        _Dref, Iref = index.search(xq, k)

        ids = np.arange(nb)[::-1].copy().astype("int64")

        index2 = faiss.IndexIVFPQ(coarse_quantizer, d, ncentroids, 8, 8)
        index2.nprobe = 5

        index2.train(xt)
        index2.add_with_ids(xb, ids)

        _D, I = index2.search(xq, k)
        assert np.all(I == nb - 1 - Iref)


class Shards(unittest.TestCase):

    def add_flat_shards(
        self,
        shard_index,
        xbase,
        metric=faiss.METRIC_L2,
        metric_arg=0,
        ni=3,
        wrap=None,
    ):
        """Split xbase over ni IndexFlat shards of shard_index. xbase may be
        None to leave the shards empty, e.g. to fill them via shard_index.add()
        """
        for i in range(ni):
            n = 0 if xbase is None else len(xbase)
            shard = faiss.IndexFlat(shard_index.d, metric)
            shard.metric_arg = metric_arg
            if xbase is not None:
                shard.add(xbase[i * n // ni : (i + 1) * n // ni])
            shard_index.add_shard(shard if wrap is None else wrap(shard))

    @unittest.skipIf(
        os.name == "posix" and os.uname().sysname == "Darwin",
        "There is a bug in the OpenMP implementation on OSX.",
    )
    def test_shards(self):
        k = 32
        ref_index = faiss.IndexFlatL2(d)

        ref_index.add(xb)
        _Dref, Iref = ref_index.search(xq, k)

        shard_index_nonthreaded = faiss.IndexShards(d, False)
        shard_index_threaded = faiss.IndexShards(d, True)
        shard_index_2 = faiss.IndexShards(d, True, False)

        self.add_flat_shards(shard_index_nonthreaded, xb)
        self.add_flat_shards(shard_index_threaded, xb)
        # populated below by the parallel add rather than shard by shard
        self.add_flat_shards(shard_index_2, None, wrap=faiss.IndexIDMap)

        shard_index_2.verbose = True
        shard_index_2.add(xb)

        for test_no in range(3):
            with_threads = test_no == 1

            if with_threads:
                remember_nt = faiss.omp_get_max_threads()
                faiss.omp_set_num_threads(1)
                test_index = shard_index_threaded
            else:
                test_index = shard_index_nonthreaded

            if test_no != 2:
                _D, I = test_index.search(xq, k)
            else:
                _D, I = shard_index_2.search(xq, k)

            if with_threads:
                faiss.omp_set_num_threads(remember_nt)

            ndiff = (I != Iref).sum()
            # IndexShards merges per-shard top-k by distance; float32 ULP ties
            # at the k=32 boundary reorder neighbors vs. the unsharded
            # IndexFlatL2 reference (amplified by the threaded shard merge).
            # Allow ~1% mismatches; a real merge regression collapses
            # thousands of the nq*k cells, far above this floor.
            assert ndiff < nq * k / 100.0, f"too many mismatches: {ndiff}"

    def test_shards_metrics(self):
        # IndexShards merges the per-shard results itself, so it has to know
        # whether the metric ranks by similarity (largest first) or by distance
        # (smallest first). Only METRIC_L2 used to be treated as a distance, so
        # every other dis-similarity metric returned the FARTHEST vectors once
        # results crossed a shard boundary.
        rs = np.random.RandomState(123)
        dim, n, nquery, k = 16, 600, 50, 10
        # Components in [0, 1) keep every metric well-defined: Jaccard needs
        # positive components and GOWER numeric dimensions in [0, 1].
        base = rs.rand(n, dim).astype("float32")
        queries = rs.rand(nquery, dim).astype("float32")
        p = 1.5  # metric_arg for METRIC_Lp

        for metric in (
            faiss.METRIC_INNER_PRODUCT,
            faiss.METRIC_L2,
            faiss.METRIC_L1,
            faiss.METRIC_Linf,
            faiss.METRIC_Lp,
            faiss.METRIC_Canberra,
            faiss.METRIC_BrayCurtis,
            faiss.METRIC_JensenShannon,
            faiss.METRIC_Jaccard,
            faiss.METRIC_NaNEuclidean,
            faiss.METRIC_GOWER,
        ):
            with self.subTest(metric=metric):
                ref_index = faiss.IndexFlat(dim, metric)
                ref_index.metric_arg = p
                ref_index.add(base)
                Dref, _Iref = ref_index.search(queries, k)

                shard_index = faiss.IndexShards(dim, False, True)
                self.add_flat_shards(shard_index, base, metric, metric_arg=p)
                D, _I = shard_index.search(queries, k)

                if faiss.is_similarity_metric(metric):
                    self.assertTrue(np.all(D[:, :-1] >= D[:, 1:]))
                else:
                    self.assertTrue(np.all(D[:, :-1] <= D[:, 1:]))
                # Same neighbors as the unsharded index. Distances are compared
                # rather than labels so equidistant neighbors may come in
                # either order.
                np.testing.assert_array_almost_equal(D, Dref, decimal=5)

    def test_shards_ivf(self):
        ds = SyntheticDataset(32, 1000, 100, 20)
        ref_index = faiss.index_factory(ds.d, "IVF32,SQ8")
        ref_index.train(ds.get_train())
        xb = ds.get_database()
        ref_index.add(ds.get_database())

        Dref, Iref = ref_index.search(ds.get_database(), 10)
        ref_index.reset()

        sharded_index = faiss.IndexShardsIVF(
            ref_index.quantizer, ref_index.nlist, False, True
        )
        for shard in range(3):
            index_i = faiss.clone_index(ref_index)
            index_i.add(xb[shard * ds.nb // 3 : (shard + 1) * ds.nb // 3])
            sharded_index.add_shard(index_i)

        Dnew, Inew = sharded_index.search(ds.get_database(), 10)

        np.testing.assert_equal(Inew, Iref)
        np.testing.assert_allclose(Dnew, Dref)

    def test_shards_negative_ids(self):
        # Only -1 marks a missing result, so the merge keeps other negative
        # ids.
        ds = SyntheticDataset(32, 0, 900, 20)
        xb = ds.get_database()
        ids = -np.arange(1, ds.nb + 1, dtype="int64") * 1000
        ref_index = faiss.IndexIDMap(faiss.IndexFlatL2(ds.d))
        ref_index.add_with_ids(xb, ids)
        Dref, Iref = ref_index.search(ds.get_queries(), 10)

        sharded_index = faiss.IndexShards(ds.d, False, False)
        for shard in range(3):
            index_i = faiss.IndexIDMap(faiss.IndexFlatL2(ds.d))
            sl = slice(shard * ds.nb // 3, (shard + 1) * ds.nb // 3)
            index_i.add_with_ids(xb[sl], ids[sl])
            sharded_index.add_shard(index_i)
        Dnew, Inew = sharded_index.search(ds.get_queries(), 10)

        np.testing.assert_equal(Inew, Iref)
        np.testing.assert_allclose(Dnew, Dref, rtol=1e-5)

    def test_shards_ivf_train_add(self):
        ds = SyntheticDataset(32, 1000, 600, 20)
        quantizer = faiss.IndexFlatL2(ds.d)
        sharded_index = faiss.IndexShardsIVF(quantizer, 40, False, False)

        for _ in range(3):
            sharded_index.add_shard(faiss.index_factory(ds.d, "IVF40,Flat"))

        sharded_index.train(ds.get_train())
        sharded_index.add(ds.get_database())
        Dnew, Inew = sharded_index.search(ds.get_queries(), 10)

        index_ref = faiss.IndexIVFFlat(quantizer, ds.d, sharded_index.nlist)
        index_ref.train(ds.get_train())
        index_ref.add(ds.get_database())
        Dref, Iref = index_ref.search(ds.get_queries(), 10)
        np.testing.assert_equal(Inew, Iref)
        np.testing.assert_allclose(Dnew, Dref)

        # mess around with the quantizer's centroids
        centroids = quantizer.reconstruct_n()
        centroids = centroids[::-1].copy()
        quantizer.reset()
        quantizer.add(centroids)

        D2, I2 = sharded_index.search(ds.get_queries(), 10)
        self.assertFalse(np.all(I2 == Inew))


class SplitVectors(unittest.TestCase):

    def make_split_index(self, metric, xa, xb):
        """IndexSplitVectors over two IndexFlat sub-indexes, and the
        Cartesian product of their vectors"""
        index = faiss.IndexSplitVectors(xa.shape[1] + xb.shape[1])
        # keep the sub-indexes alive, IndexSplitVectors does not own them
        index.referenced_objects = []
        for x in xa, xb:
            sub_index = faiss.IndexFlat(x.shape[1], metric)
            sub_index.add(x)
            index.add_sub_index(sub_index)
            index.referenced_objects.append(sub_index)
        # id a + b * len(xa) matches the IndexSplitVectors label encoding
        product = np.array(
            [np.hstack((va, vb)) for vb in xb for va in xa], dtype="float32"
        )
        return index, product

    def test_split_vectors_metrics(self):
        rs = np.random.RandomState(123)
        xa = rs.rand(5, 4).astype("float32")
        xb = rs.rand(5, 3).astype("float32")
        xq = rs.rand(20, 7).astype("float32")
        for metric in faiss.METRIC_L2, faiss.METRIC_L1, faiss.METRIC_Linf:
            index, product = self.make_split_index(metric, xa, xb)
            ref = faiss.IndexFlat(index.d, metric)
            ref.add(product)
            D, I = index.search(xq, 1)
            Dref, Iref = ref.search(xq, 1)
            np.testing.assert_allclose(D, Dref, rtol=1e-5, err_msg=metric)
            if metric == faiss.METRIC_Linf:
                # Linf has many ties, so check the distance to the returned
                # vector rather than the id
                Dfound = np.abs(product[I[:, 0]] - xq).max(axis=1)
                np.testing.assert_allclose(D[:, 0], Dfound, rtol=1e-5)
            else:
                np.testing.assert_array_equal(I, Iref, err_msg=metric)

    def test_split_vectors_unsupported_metrics(self):
        rs = np.random.RandomState(123)
        xa = rs.rand(5, 4).astype("float32")
        xb = rs.rand(5, 3).astype("float32")
        xq = rs.rand(2, 7).astype("float32")
        for metric in (
            faiss.METRIC_Jaccard,
            faiss.METRIC_BrayCurtis,
            faiss.METRIC_NaNEuclidean,
            faiss.METRIC_GOWER,
        ):
            index, _ = self.make_split_index(metric, xa, xb)
            with self.assertRaises(RuntimeError):
                index.search(xq, 1)
