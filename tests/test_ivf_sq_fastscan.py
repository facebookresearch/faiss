#!/usr/bin/env python3
# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import unittest

import faiss
from faiss.contrib.datasets import SyntheticDataset


class TestIndexIVFSQFastScanRecall(unittest.TestCase):

    def _compare_recall(self, qtype, nlist=16, nprobe=16):
        ds = SyntheticDataset(d=32, nt=2000, nb=2000, nq=50, seed=42)
        k = 10

        gt_idx = faiss.IndexFlatL2(ds.d)
        gt_idx.add(ds.get_database())
        D_gt, I_gt = gt_idx.search(ds.get_queries(), k)

        # Shared coarse quantizer ensures same IVF assignment
        quantizer = faiss.IndexFlatL2(ds.d)

        ref = faiss.IndexIVFScalarQuantizer(
            quantizer, ds.d, nlist, qtype
        )
        ref.train(ds.get_train())

        test = faiss.IndexIVFSQFastScan(
            quantizer, ds.d, nlist, qtype
        )
        test.sq = ref.sq
        test.is_trained = True
        test.add(ds.get_database())
        self.assertEqual(test.ntotal, ds.nb)
        test.nprobe = nprobe
        D_test, I_test = test.search(ds.get_queries(), k)

        recall_test = np.mean([
            len(set(I_test[i]) & set(I_gt[i])) / k
            for i in range(ds.nq)
        ])

        return recall_test

    def test_recall_4bit(self):
        recall_test = self._compare_recall(
            faiss.ScalarQuantizer.QT_4bit
        )
        self.assertGreater(recall_test, 0.5)

    def test_recall_8bit(self):
        recall_test = self._compare_recall(
            faiss.ScalarQuantizer.QT_8bit
        )
        self.assertGreater(recall_test, 0.7)

    def test_recall_6bit(self):
        recall_test = self._compare_recall(
            faiss.ScalarQuantizer.QT_6bit
        )
        self.assertGreater(recall_test, 0.6)

    def test_recall_fp16(self):
        recall_test = self._compare_recall(
            faiss.ScalarQuantizer.QT_fp16
        )
        self.assertGreater(recall_test, 0.9)


class TestIndexIVFSQFastScanFactory(unittest.TestCase):

    def test_factory_strings(self):
        d = 32
        for s in ("IVF16,SQ4fs", "IVF16,SQ6fs", "IVF16,SQfp16fs"):
            with self.subTest(s=s):
                idx = faiss.index_factory(d, s)
                self.assertIsInstance(idx, faiss.IndexIVFSQFastScan)

    def test_factory_with_bbs(self):
        d = 32
        idx = faiss.index_factory(d, "IVF16,SQ8fs_64")
        self.assertIsInstance(idx, faiss.IndexIVFSQFastScan)
        self.assertEqual(idx.bbs, 64)

    def test_factory_train_search(self):
        ds = SyntheticDataset(d=32, nt=1000, nb=1000, nq=10, seed=42)

        idx = faiss.index_factory(ds.d, "IVF16,SQ8fs")
        idx.train(ds.get_train())
        idx.add(ds.get_database())
        idx.nprobe = 16
        D, I = idx.search(ds.get_queries(), 5)
        self.assertTrue(np.all(I >= 0))


class TestIndexIVFSQFastScanIP(unittest.TestCase):

    def test_inner_product(self):
        ds = SyntheticDataset(d=32, nt=1000, nb=1000, nq=10, seed=42)

        for qtype in (faiss.ScalarQuantizer.QT_4bit,
                      faiss.ScalarQuantizer.QT_8bit):
            with self.subTest(qtype=qtype):
                quantizer = faiss.IndexFlatIP(ds.d)
                idx = faiss.IndexIVFSQFastScan(
                    quantizer, ds.d, 8, qtype, faiss.METRIC_INNER_PRODUCT
                )
                idx.train(ds.get_train())
                idx.add(ds.get_database())
                idx.nprobe = 8
                D, I = idx.search(ds.get_queries(), 10)
                self.assertTrue(np.all(I >= 0))


class TestIndexIVFSQFastScanIO(unittest.TestCase):

    def test_io_roundtrip(self):
        ds = SyntheticDataset(d=32, nt=500, nb=500, nq=5, seed=42)

        for qtype in (faiss.ScalarQuantizer.QT_4bit,
                      faiss.ScalarQuantizer.QT_8bit):
            with self.subTest(qtype=qtype):
                quantizer = faiss.IndexFlatL2(ds.d)
                idx = faiss.IndexIVFSQFastScan(quantizer, ds.d, 8, qtype)
                idx.train(ds.get_train())
                idx.add(ds.get_database())
                idx.nprobe = 8

                D1, I1 = idx.search(ds.get_queries(), 5)

                idx2 = faiss.deserialize_index(faiss.serialize_index(idx))
                idx2.nprobe = 8
                D2, I2 = idx2.search(ds.get_queries(), 5)
                np.testing.assert_array_equal(I1, I2)
                np.testing.assert_allclose(D1, D2, rtol=1e-5)


class TestIndexIVFSQFastScanReset(unittest.TestCase):

    def test_reset(self):
        ds = SyntheticDataset(d=32, nt=500, nb=500, nq=0, seed=42)

        quantizer = faiss.IndexFlatL2(ds.d)
        idx = faiss.IndexIVFSQFastScan(
            quantizer, ds.d, 8, faiss.ScalarQuantizer.QT_8bit
        )
        idx.train(ds.get_train())
        idx.add(ds.get_database())

        idx.reset()
        self.assertEqual(idx.ntotal, 0)

        idx.add(ds.get_database())
        self.assertEqual(idx.ntotal, ds.nb)


class TestIndexIVFSQFastScanReconstruct(unittest.TestCase):

    def test_reconstruct(self):
        ds = SyntheticDataset(d=32, nt=200, nb=200, nq=0, seed=42)

        for qtype, tol in ((faiss.ScalarQuantizer.QT_4bit, 5.0),
                           (faiss.ScalarQuantizer.QT_8bit, 1.0)):
            with self.subTest(qtype=qtype):
                quantizer = faiss.IndexFlatL2(ds.d)
                idx = faiss.IndexIVFSQFastScan(quantizer, ds.d, 8, qtype)
                idx.train(ds.get_train())
                idx.add(ds.get_database())
                idx.make_direct_map()

                recon = idx.reconstruct(0)
                err = np.linalg.norm(recon - ds.get_database()[0])
                self.assertLess(err, tol)


class TestIndexIVFSQFastScanSaCodes(unittest.TestCase):

    def test_sa_codes_match_ivfsq(self):
        # Standalone codes are the list number followed by the full sq
        # code, as in IndexIVFScalarQuantizer, for every qtype.
        d, nlist = 30, 8
        ds = SyntheticDataset(d=d, nt=500, nb=50, nq=0, seed=42)
        xb = ds.get_database()
        SQ = faiss.ScalarQuantizer
        for qtype in (SQ.QT_4bit, SQ.QT_6bit, SQ.QT_8bit,
                      SQ.QT_8bit_uniform, SQ.QT_fp16):
            with self.subTest(qtype=qtype):
                quantizer = faiss.IndexFlatL2(d)
                ref = faiss.IndexIVFScalarQuantizer(
                    quantizer, d, nlist, qtype, faiss.METRIC_L2, False)
                ref.train(ds.get_train())
                idx = faiss.IndexIVFSQFastScan(
                    quantizer, d, nlist, qtype, faiss.METRIC_L2, 32, False)
                idx.sq = ref.sq
                idx.is_trained = True

                self.assertEqual(idx.sa_code_size(), ref.sa_code_size())
                codes = idx.sa_encode(xb)
                np.testing.assert_array_equal(codes, ref.sa_encode(xb))
                np.testing.assert_array_equal(
                    idx.sa_decode(codes), ref.sa_decode(codes))

                # same after a write / read round trip
                idx2 = faiss.deserialize_index(faiss.serialize_index(idx))
                self.assertEqual(idx2.sa_code_size(), ref.sa_code_size())
                np.testing.assert_array_equal(
                    idx2.sa_decode(codes), ref.sa_decode(codes))


class TestIndexIVFSQFastScanSearchAndReconstruct(unittest.TestCase):

    def test_search_and_reconstruct(self):
        ds = SyntheticDataset(d=32, nt=1000, nb=500, nq=10, seed=42)
        # non-sequential ids so that an id is not a valid (list, offset) pair
        ids = np.arange(ds.nb, dtype="int64") * 7 + 3
        k = 10

        for qtype in (faiss.ScalarQuantizer.QT_8bit,
                      faiss.ScalarQuantizer.QT_6bit,
                      faiss.ScalarQuantizer.QT_fp16):
            for metric in (faiss.METRIC_L2, faiss.METRIC_INNER_PRODUCT):
                with self.subTest(qtype=qtype, metric=metric):
                    quantizer = faiss.IndexFlat(ds.d, metric)
                    idx = faiss.IndexIVFSQFastScan(
                        quantizer, ds.d, 8, qtype, metric
                    )
                    idx.train(ds.get_train())
                    idx.add_with_ids(ds.get_database(), ids)
                    idx.nprobe = 8
                    if idx.direct_map.type == faiss.DirectMap.NoMap:
                        idx.set_direct_map_type(faiss.DirectMap.Hashtable)

                    # reference: same coarse assignment, without store_pairs
                    xq = ds.get_queries()
                    Dq, Iq = quantizer.search(xq, idx.nprobe)
                    D_ref, I_ref = idx.search_preassigned(xq, k, Iq, Dq)
                    D, I, R = idx.search_and_reconstruct(xq, k)
                    np.testing.assert_array_equal(I, I_ref)
                    np.testing.assert_allclose(D, D_ref, rtol=1e-5)
                    R_ref = idx.reconstruct_batch(I_ref.ravel())
                    np.testing.assert_allclose(
                        R.reshape(-1, ds.d), R_ref, rtol=1e-5, atol=1e-5
                    )


class TestIndexIVFSQFastScanRemoveIds(unittest.TestCase):
    def test_remove_across_blocks_and_add(self):
        rng = np.random.default_rng(42)
        xb = rng.standard_normal((66, 32), dtype=np.float32)
        quantizer = faiss.IndexFlatL2(32)
        index = faiss.IndexIVFSQFastScan(
            quantizer, 32, 1, faiss.ScalarQuantizer.QT_8bit, faiss.METRIC_L2, 64
        )
        index.train(xb)
        index.add(xb[:65])
        before = index.reconstruct_batch(np.arange(65, dtype="int64"))
        last = before[-1]
        with self.assertRaisesRegex(RuntimeError, "IDSelectorArray"):
            index.remove_ids(faiss.IDSelectorRange(0, 1))
        with self.assertRaisesRegex(RuntimeError, "update_vectors"):
            index.update_vectors(np.array([0, 99], dtype="int64"), xb[:2])
        for ids in ([0, 65], [65, 65]):
            with self.assertRaisesRegex(RuntimeError, "duplicate ID"):
                index.add_with_ids(xb[:2], np.array(ids, dtype="int64"))
        self.assertEqual(index.ntotal, 65)
        np.testing.assert_array_equal(
            index.reconstruct_batch(np.arange(65, dtype="int64")), before
        )

        # Move ID 64 to offset 0 and release the second block.
        deleted = np.array([0, 0, 99], dtype="int64")
        self.assertEqual(index.remove_ids(deleted), 1)
        np.testing.assert_array_equal(index.reconstruct(64), last)
        with self.assertRaisesRegex(RuntimeError, "implicit ID already exists"):
            index.add(xb[65:])
        self.assertEqual(index.ntotal, 64)

        index.add_with_ids(xb[65:], np.array([65], dtype="int64"))
        np.testing.assert_array_equal(index.reconstruct(64), last)
        self.assertEqual(index.ntotal, 65)
        self.assertEqual(index.remove_ids(np.arange(1, 66, dtype="int64")), 65)
        self.assertEqual(index.ntotal, 0)

    def test_idmap_rejects_removal_without_changing_labels(self):
        rng = np.random.default_rng(42)
        xb = rng.standard_normal((64, 32), dtype=np.float32)
        index = faiss.index_factory(32, "IDMap2,IVF1,SQ8fs")
        index.train(xb)
        ids = 100 + np.arange(len(xb), dtype="int64")
        index.add_with_ids(xb, ids)
        _, before = index.search(xb[:3], 1)
        with self.assertRaisesRegex(RuntimeError, "IDSelectorArray"):
            index.remove_ids(ids[:1])
        self.assertEqual(index.ntotal, len(xb))
        _, after = index.search(xb[:3], 1)
        np.testing.assert_array_equal(after, before)

    def test_split_codes_and_direct_map(self):
        ds = SyntheticDataset(d=32, nt=1000, nb=500, nq=10, seed=42)
        qtype = faiss.ScalarQuantizer.QT_6bit
        quantizer = faiss.IndexFlatL2(ds.d)
        index = faiss.IndexIVFSQFastScan(
            quantizer, ds.d, 8, qtype, faiss.METRIC_L2, 64
        )
        index.train(ds.get_train())
        index.nprobe = 8
        xb = ds.get_database()
        ids = np.arange(ds.nb, dtype="int64") * 7 + 3
        index.add_with_ids(xb[:400], ids[:400])
        before = index.reconstruct_batch(ids[:400])

        removed = ids[:400:4]
        self.assertEqual(index.remove_ids(removed), len(removed))
        self.assertEqual(index.remove_ids(removed), 0)
        with self.assertRaises(RuntimeError):
            index.reconstruct(int(removed[0]))
        keep = np.arange(400) % 4 != 0
        survivors = ids[:400][keep]
        np.testing.assert_array_equal(
            index.reconstruct_batch(survivors), before[keep]
        )

        index.add_with_ids(xb[400:], ids[400:])
        ref = faiss.IndexIVFSQFastScan(
            quantizer, ds.d, 8, qtype, faiss.METRIC_L2, 64
        )
        ref.sq = index.sq
        ref.is_trained = True
        ref.nprobe = index.nprobe
        all_ids = np.concatenate((survivors, ids[400:]))
        ref.add_with_ids(np.concatenate((xb[:400][keep], xb[400:])), all_ids)
        np.testing.assert_array_equal(
            index.reconstruct_batch(all_ids), ref.reconstruct_batch(all_ids)
        )
        index.rerank_factor = ref.rerank_factor = 64
        distances, labels = index.search(ds.get_queries(), 10)
        ref_distances, ref_labels = ref.search(ds.get_queries(), 10)
        np.testing.assert_array_equal(labels, ref_labels)
        np.testing.assert_allclose(distances, ref_distances)


class TestIndexIVFSQFastScanEdgeCases(unittest.TestCase):

    def test_single_vector(self):
        ds = SyntheticDataset(d=32, nt=100, nb=1, nq=1, seed=42)

        quantizer = faiss.IndexFlatL2(ds.d)
        idx = faiss.IndexIVFSQFastScan(
            quantizer, ds.d, 4, faiss.ScalarQuantizer.QT_4bit
        )
        idx.train(ds.get_train())
        idx.add(ds.get_database())
        idx.nprobe = 4
        D, I = idx.search(ds.get_queries(), 1)
        self.assertEqual(I[0, 0], 0)

    def test_odd_dimension(self):
        ds = SyntheticDataset(d=33, nt=500, nb=500, nq=10, seed=42)

        quantizer = faiss.IndexFlatL2(ds.d)
        idx = faiss.IndexIVFSQFastScan(
            quantizer, ds.d, 8, faiss.ScalarQuantizer.QT_4bit
        )
        idx.train(ds.get_train())
        idx.add(ds.get_database())
        idx.nprobe = 8
        D, I = idx.search(ds.get_queries(), 5)
        self.assertTrue(np.all(I >= 0))


if __name__ == "__main__":
    unittest.main()
