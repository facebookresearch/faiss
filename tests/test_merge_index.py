# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest
import faiss
import numpy as np
from faiss.contrib.datasets import SyntheticDataset

from common_faiss_tests import for_all_simd_levels, Randu10k

ru = Randu10k()
xb = ru.xb
xt = ru.xt
xq = ru.xq
nb, d = xb.shape
nq, d = xq.shape


@for_all_simd_levels
class TestMerge1(unittest.TestCase):
    def make_index_for_merge(self, quant, master_index):
        index = faiss.IndexIVFPQR(quant, d, 40, 4, 8, 8, 8)
        if master_index:
            index.pq = master_index.pq
            index.refine_pq = master_index.refine_pq
            index.is_trained = True
        return index

    def test_merge(self):
        k = 16
        quant = faiss.IndexFlatL2(d)
        ref_index = self.make_index_for_merge(quant, None)
        ref_index.train(xt)
        ref_index.add(xb)
        _Dref, Iref = ref_index.search(xq, k)

        indexes = []
        ni = 3
        for i in range(ni):
            i0 = int(i * nb / ni)
            i1 = int((i + 1) * nb / ni)
            index = self.make_index_for_merge(quant, ref_index)
            index.is_trained = True
            index.add(xb[i0:i1])
            indexes.append(index)

        index = indexes[0]

        for i in range(1, ni):
            index.merge_from(indexes[i], index.ntotal)

        _D, I = index.search(xq, k)

        ndiff = (I != Iref).sum()
        assert ndiff < nq * k / 1000.0


@for_all_simd_levels
class TestMerge2(unittest.TestCase):

    def test_merge_PreTransform(self):
        ds = SyntheticDataset(32, 300, 300, 100)
        index1 = faiss.index_factory(ds.d, "PCA16,SQ4")
        index1.train(ds.get_train())
        index1.add(ds.get_database())
        _, Iref = index1.search(ds.get_queries(), 5)
        index1.reset()
        index2 = faiss.clone_index(index1)
        index1.add(ds.get_database()[:100])
        index2.add(ds.get_database()[100:])
        index1.merge_from(index2)
        _, Inew = index1.search(ds.get_queries(), 5)
        np.testing.assert_array_equal(Inew, Iref)

    def do_fast_scan_test(self, factory_key, size1, with_add_id=False):
        ds = SyntheticDataset(110, 1000, 1000, 100)
        index_trained = faiss.index_factory(ds.d, factory_key)
        index_trained.train(ds.get_train())
        index1 = faiss.deserialize_index(faiss.serialize_index(index_trained))

        index1.add(ds.get_database())
        _, Iref = index1.search(ds.get_queries(), 5)
        index1.reset()
        index2 = faiss.clone_index(index_trained)
        index1.add(ds.get_database()[:size1])
        index2.add(ds.get_database()[size1:])
        if with_add_id:
            index1.merge_from(index2, add_id=index1.ntotal)
        else:
            index1.merge_from(index2)
        _, Inew = index1.search(ds.get_queries(), 5)
        np.testing.assert_array_equal(Inew, Iref)

    def test_merge_IndexFastScan_complete_block(self):
        self.do_fast_scan_test("PQ5x4fs", 320)

    def test_merge_IndexFastScan_not_complete_block(self):
        self.do_fast_scan_test("PQ11x4fs", 310)

    def test_merge_IndexFastScan_even_M(self):
        self.do_fast_scan_test("PQ10x4fs", 500)

    def test_merge_IVFFastScan(self):
        self.do_fast_scan_test("IVF20,PQ5x4fs", 123, with_add_id=True)

    def test_merge_IVFFastScan_n_per_block_aligned(self):
        # Single list so the destination list size equals n_per_block (32),
        # which is block-aligned even though 32 % block_size (96) != 0.
        self.do_fast_scan_test("IVF1,PQ5x4fs", 32, with_add_id=True)

    def test_merge_IVFFastScan_block_size_aligned(self):
        # Single list with size1 = 384 = 4 * block_size (96 for PQ5x4fs):
        # copying n_block * block_size bytes at offset o_block * block_size
        # overflows AlignedTable's 4096-byte allocation and over-reads source.
        self.do_fast_scan_test("IVF1,PQ5x4fs", 384, with_add_id=True)

    def test_merge_IVFFastScan_then_add(self):
        # Non-block-aligned merge growing into a new block must zero-initialize
        # trailing slots; a later add() ORs new codes into padding via
        # pq4_pack_codes_range.
        ds = SyntheticDataset(110, 1000, 160, 100)
        xb = ds.get_database()
        index_trained = faiss.index_factory(ds.d, "IVF1,PQ5x4fs")
        index_trained.train(ds.get_train())

        ref = faiss.clone_index(index_trained)
        ref.add(-xb[:96])
        ref.add(xb[96:])
        _, Iref = ref.search(ds.get_queries(), 5)

        index1 = faiss.clone_index(index_trained)
        index2 = faiss.clone_index(index_trained)
        # Populate 5 blocks (480 B, capacity 512 B) with codes from -xb and
        # shrink back to 3 blocks (288 B, same 512 B capacity) so block 4 holds
        # distinct nonzero bytes in spare capacity without reallocation.
        index1.add(-xb)
        bil1 = faiss.downcast_InvertedLists(index1.invlists)
        bil1.resize(0, 96)
        index1.ntotal = 96

        # Add 4 vectors into block 3 (zeroed by resize), leaving block 4 dirty.
        index1.add(xb[96:100])
        index2.add(xb[100:135])
        # Non-block-aligned merge (o=100 -> 135) expands into block 4.
        index1.merge_from(index2, add_id=100)
        # Appending remaining vectors ORs into slots [135..159] of block 4.
        index1.add(xb[135:160])
        _, Inew = index1.search(ds.get_queries(), 5)
        np.testing.assert_array_equal(Inew, Iref)

    def do_test_with_ids(self, factory_key):
        ds = SyntheticDataset(32, 300, 300, 100)
        rs = np.random.RandomState(123)
        ids = rs.choice(10000, ds.nb, replace=False).astype("int64")
        index1 = faiss.index_factory(ds.d, factory_key)
        index1.train(ds.get_train())
        index1.add_with_ids(ds.get_database(), ids)
        _, Iref = index1.search(ds.get_queries(), 5)
        index1.reset()
        index2 = faiss.clone_index(index1)
        index1.add_with_ids(ds.get_database()[:100], ids[:100])
        index2.add_with_ids(ds.get_database()[100:], ids[100:])
        index1.merge_from(index2)
        _, Inew = index1.search(ds.get_queries(), 5)
        np.testing.assert_array_equal(Inew, Iref)
        if "IDMap2" in factory_key:
            index1.check_consistency()

    def test_merge_IDMap(self):
        self.do_test_with_ids("Flat,IDMap")

    def test_merge_IDMap2(self):
        self.do_test_with_ids("Flat,IDMap2")

    def test_merge_IVFFlatPanorama(self):
        d = 32
        nb = 400
        nt = 500
        nq = 50
        nlevels = 4
        ds = SyntheticDataset(d, nt, nb, nq)
        train_x = ds.get_train()
        db_x = ds.get_database()
        q_x = ds.get_queries()

        split = nb // 2
        xb1 = db_x[:split]
        xb2 = db_x[split:]

        quantizer1 = faiss.IndexFlatL2(d)
        index1 = faiss.IndexIVFFlatPanorama(quantizer1, d, 16, nlevels)
        index1.cp.min_points_per_centroid = 1
        index1.nprobe = 4
        index1.train(train_x)
        index1.add(xb1)

        quantizer2 = faiss.IndexFlatL2(d)
        index2 = faiss.IndexIVFFlatPanorama(quantizer2, d, 16, nlevels)
        index2.cp.min_points_per_centroid = 1
        index2.nprobe = 4
        index2.train(train_x)
        index2.add(xb2)

        # Reference index
        quantizer_ref = faiss.IndexFlatL2(d)
        index_ref = faiss.IndexIVFFlat(quantizer_ref, d, 16)
        index_ref.cp.min_points_per_centroid = 1
        index_ref.nprobe = 4
        index_ref.train(train_x)
        index_ref.add(db_x)

        index1.merge_from(index2, split)

        self.assertEqual(index1.ntotal, nb)
        self.assertEqual(index2.ntotal, 0)

        index1.make_direct_map()

        # Verify reconstruct
        for i in range(nb):
            np.testing.assert_allclose(
                index1.reconstruct(i), db_x[i], rtol=1e-5, atol=1e-5
            )

        # Verify search
        D_ref, I_ref = index_ref.search(q_x, 5)
        D_pano, I_pano = index1.search(q_x, 5)
        np.testing.assert_allclose(D_pano, D_ref, rtol=1e-5, atol=1e-5)
        np.testing.assert_array_equal(I_pano, I_ref)



@for_all_simd_levels
class TestRemoveFastScan(unittest.TestCase):

    def do_fast_scan_test(
        self, factory_key, direct_map_type=faiss.DirectMap.NoMap
    ):
        ds = SyntheticDataset(110, 1000, 1000, 100)
        index = faiss.index_factory(ds.d, factory_key)
        index.train(ds.get_train())

        tokeep = [i % 3 == 0 for i in range(ds.nb)]
        index.add_with_ids(
            ds.get_database()[tokeep], np.arange(ds.nb)[tokeep]
        )
        faiss.extract_index_ivf(index).nprobe = 5
        _, Iref = index.search(ds.get_queries(), 5)

        index.reset()
        index.add_with_ids(ds.get_database(), np.arange(ds.nb))
        index.set_direct_map_type(direct_map_type)
        faiss.extract_index_ivf(index).nprobe = 5
        index.remove_ids(np.where(np.logical_not(tokeep))[0])
        _, Inew = index.search(ds.get_queries(), 5)
        np.testing.assert_array_equal(Inew, Iref)

    def test_remove_IVFPQFastScan(self):
        self.do_fast_scan_test("IVF20,PQ5x4fs")

    def test_remove_IVFPQFastScan_2(self):
        self.assertRaisesRegex(
            Exception,
            ".*not supported.*",
            self.do_fast_scan_test,
            "IVF20,PQ5x4fs",
            faiss.DirectMap.Hashtable,
        )


class TestBlockInvertedLists(unittest.TestCase):

    def test_add_entries_without_packer(self):
        n_per_block = 32
        block_size = 64
        bil = faiss.BlockInvertedLists(1, n_per_block, block_size)

        ids0 = np.arange(n_per_block, dtype="int64")
        blk0 = np.arange(block_size, dtype="uint8")
        ids1 = np.arange(n_per_block, 3 * n_per_block, dtype="int64")
        blk1 = np.arange(block_size, 3 * block_size, dtype="uint8")
        ids2 = np.arange(3 * n_per_block, 3 * n_per_block + 5, dtype="int64")
        blk2 = np.zeros(block_size, dtype="uint8")
        blk2[:10] = np.arange(1, 11, dtype="uint8")

        self.assertEqual(
            bil.add_entries(
                0, n_per_block, faiss.swig_ptr(ids0), faiss.swig_ptr(blk0)
            ),
            0,
        )
        # o = n_per_block (32) is block-aligned despite 32 % block_size != 0.
        self.assertEqual(
            bil.add_entries(
                0, 2 * n_per_block, faiss.swig_ptr(ids1), faiss.swig_ptr(blk1)
            ),
            n_per_block,
        )
        # 4th block fills AlignedTable's exact 256-byte capacity boundary.
        self.assertEqual(
            bil.add_entries(0, 5, faiss.swig_ptr(ids2), faiss.swig_ptr(blk2)),
            3 * n_per_block,
        )
        total = 3 * n_per_block + 5
        expected_ids = np.concatenate([ids0, ids1, ids2])
        expected_codes = np.concatenate([blk0, blk1, blk2])
        self.assertEqual(bil.list_size(0), total)
        np.testing.assert_array_equal(
            faiss.rev_swig_ptr(bil.get_ids(0), total), expected_ids
        )
        np.testing.assert_array_equal(
            faiss.rev_swig_ptr(bil.get_codes(0), 4 * block_size), expected_codes
        )

        # Non-block-aligned append crossing a block boundary without a packer
        # must raise without mutating ids or codes.
        ids3 = np.arange(total, total + n_per_block, dtype="int64")
        blk3 = np.full(block_size, 0x33, dtype="uint8")
        with self.assertRaisesRegex(RuntimeError, "missing code packer"):
            bil.add_entries(
                0, n_per_block, faiss.swig_ptr(ids3), faiss.swig_ptr(blk3)
            )
        self.assertEqual(bil.list_size(0), total)
        np.testing.assert_array_equal(
            faiss.rev_swig_ptr(bil.get_ids(0), total), expected_ids
        )
        np.testing.assert_array_equal(
            faiss.rev_swig_ptr(bil.get_codes(0), 4 * block_size), expected_codes
        )
        # Round-trip serialization checks codes[0].size() stayed 4 * block_size.
        writer = faiss.VectorIOWriter()
        faiss.write_InvertedLists(bil, writer)
        reader = faiss.VectorIOReader()
        reader.data = writer.data
        loaded = faiss.downcast_InvertedLists(faiss.read_InvertedLists(reader))
        self.assertEqual(loaded.list_size(0), total)

    def test_add_entries_padded_block_size(self):
        # block_size (160) > n_per_block * packer->code_size (32 * 4 = 128).
        # Appending at o = 160 (a multiple of both n_per_block and block_size)
        # exercises the byte offset (o / n_per_block) * block_size = 800 vs
        # the buggy o * packer->code_size = 640.
        n_per_block = 32
        block_size = 160
        packer = faiss.CodePackerFlat(4)
        packer.nvec = n_per_block
        packer.block_size = block_size
        packer.thisown = False
        bil = faiss.BlockInvertedLists(1, packer)

        n0 = 5 * n_per_block
        ids0 = np.arange(n0, dtype="int64")
        blk0 = (np.arange(5 * block_size, dtype="uint16") % 256).astype(
            "uint8"
        )
        ids1 = np.arange(n0, n0 + n_per_block, dtype="int64")
        blk1 = ((np.arange(block_size, dtype="uint16") + 100) % 256).astype(
            "uint8"
        )

        self.assertEqual(
            bil.add_entries(
                0, n0, faiss.swig_ptr(ids0), faiss.swig_ptr(blk0)
            ),
            0,
        )
        self.assertEqual(
            bil.add_entries(
                0, n_per_block, faiss.swig_ptr(ids1), faiss.swig_ptr(blk1)
            ),
            n0,
        )
        got_codes = faiss.rev_swig_ptr(bil.get_codes(0), 6 * block_size)
        np.testing.assert_array_equal(got_codes[: 5 * block_size], blk0)
        np.testing.assert_array_equal(got_codes[5 * block_size :], blk1)

    def do_test_invalid_block_params(self, n_per_block, block_size):
        ids = np.array([0], dtype="int64")
        blk = np.zeros(64, dtype="uint8")
        bil = faiss.BlockInvertedLists(1, n_per_block, block_size)
        with self.assertRaises(RuntimeError):
            bil.add_entries(0, 1, faiss.swig_ptr(ids), faiss.swig_ptr(blk))

    def test_add_entries_zero_n_per_block(self):
        self.do_test_invalid_block_params(0, 64)

    def test_add_entries_zero_block_size(self):
        self.do_test_invalid_block_params(32, 0)
