# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""make sure that the referenced objects are kept"""

import numpy as np
import unittest
import faiss
import sys
import gc

d = 10
xt = np.random.rand(100, d).astype("float32")
xb = np.random.rand(20, d).astype("float32")


class TestReferenced(unittest.TestCase):

    def test_IndexIVF(self):
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quantizer, d, 10)
        index.train(xt)
        index.add(xb)
        del quantizer
        gc.collect()
        index.add(xb)

    def test_count_refs(self):
        quantizer = faiss.IndexFlatL2(d)
        index = faiss.IndexIVFFlat(quantizer, d, 10)
        refc1 = sys.getrefcount(quantizer)
        del index
        gc.collect()
        refc2 = sys.getrefcount(quantizer)
        assert refc2 == refc1 - 1

    def test_IndexPreTransform(self):
        ltrans = faiss.NormalizationTransform(d)
        sub_index = faiss.IndexFlatL2(d)
        index = faiss.IndexPreTransform(ltrans, sub_index)
        index.add(xb)
        del ltrans
        gc.collect()
        index.add(xb)
        del sub_index
        gc.collect()
        index.add(xb)

    def test_IndexPreTransform_2(self):
        sub_index = faiss.IndexFlatL2(d)
        index = faiss.IndexPreTransform(sub_index)
        ltrans = faiss.NormalizationTransform(d)
        index.prepend_transform(ltrans)
        index.add(xb)
        del ltrans
        gc.collect()
        index.add(xb)
        del sub_index
        gc.collect()
        index.add(xb)

    def test_IDMap(self):
        sub_index = faiss.IndexFlatL2(d)
        index = faiss.IndexIDMap(sub_index)
        index.add_with_ids(xb, np.arange(len(xb), dtype="int64"))
        del sub_index
        gc.collect()
        index.add_with_ids(xb, np.arange(len(xb), dtype="int64"))

    def test_shards(self):
        index = faiss.IndexShards(d)
        for _i in range(3):
            sub_index = faiss.IndexFlatL2(d)
            sub_index.add(xb)
            index.add_shard(sub_index)
        gc.collect()
        index.search(xb, 10)

    def check_reference(self, sub_index, make_index):
        refc = sys.getrefcount(sub_index)
        index = make_index(sub_index)
        self.assertEqual(sys.getrefcount(sub_index), refc + 1)
        del index
        gc.collect()
        self.assertEqual(sys.getrefcount(sub_index), refc)

    def test_SearchParameters_setattr_no_leak(self):
        # Regression: assigning IDSelectorBatch to params.sel after
        # construction must not leak. Before the fix, the SWIG property
        # setter flipped IDSelectorBatch.thisown to 0 but
        # SearchParameters never freed it, orphaning the selector.
        n_ids = 5_000_000
        n_iters = 10

        def body():
            params = faiss.SearchParameters()
            sel = faiss.IDSelectorBatch(np.arange(n_ids))
            params.sel = sel
            # The leak mechanism itself: Python must still own the
            # selector, or nothing ever deletes it.
            self.assertTrue(sel.thisown)
            del params, sel

        body()  # warmup: prime allocator
        gc.collect()
        start_kb = faiss.get_mem_usage_kb()
        for _ in range(n_iters):
            body()
            gc.collect()
        growth_mb = (faiss.get_mem_usage_kb() - start_kb) / 1024.0
        # One leaked IDSelectorBatch of 5M ids is 150 MB or more (hash
        # set nodes and buckets plus a 32 MB bloom filter), so 10 iters
        # leak over 1.5 GB. Without a leak the allocator still keeps
        # about one iteration's freed pages resident: up to 257 MB was
        # seen on T1_MLN Cogwheel hosts (T300715314), so a 200 MB cap
        # flaked. 600 MB is well clear of both.
        self.assertLess(growth_mb, 600)

    def test_SearchParameters_reassignment_no_accumulation(self):
        # reassigning a field must release the previous selector
        params = faiss.SearchParameters()
        sel1 = faiss.IDSelectorBatch(np.arange(10))
        sel2 = faiss.IDSelectorBatch(np.arange(10))
        before1 = sys.getrefcount(sel1)
        params.sel = sel1
        params.sel = sel2
        self.assertEqual(sys.getrefcount(sel1), before1)

    def test_SearchParameters_setattr_else_branch(self):
        # None drops the ref of that field only
        params = faiss.SearchParametersIVF()
        sel = faiss.IDSelectorBatch(np.arange(10))
        quant = faiss.SearchParameters()
        sel_before = sys.getrefcount(sel)
        quant_before = sys.getrefcount(quant)

        params.sel = sel
        params.quantizer_params = quant
        self.assertEqual(sys.getrefcount(sel) - sel_before, 1)
        self.assertEqual(sys.getrefcount(quant) - quant_before, 1)

        params.sel = None
        self.assertEqual(sys.getrefcount(sel), sel_before)
        self.assertEqual(sys.getrefcount(quant) - quant_before, 1)


dbin = 32
xtbin = np.random.randint(256, size=(100, int(dbin / 8))).astype("uint8")
xbbin = np.random.randint(256, size=(20, int(dbin / 8))).astype("uint8")


def add_reference_test(name, make_sub_index, make_index):
    def test(self):
        self.check_reference(make_sub_index(), make_index)

    setattr(TestReferenced, "test_reference_" + name, test)


def add_constructor_test(name, make_sub_index, *args):
    add_reference_test(
        name, make_sub_index, lambda sub: getattr(faiss, name)(sub, *args)
    )


def add_method_test(name, method, make_sub_index, *args):
    def make_index(sub_index):
        index = getattr(faiss, name)(*args)
        getattr(index, method)(sub_index)
        return index

    add_reference_test(name + "_" + method, make_sub_index, make_index)


def make_flat():
    return faiss.IndexFlatL2(d)


def make_binary():
    return faiss.IndexBinaryFlat(16)


def make_ivf():
    return faiss.IndexIVFFlat(make_flat(), d, 4)


def make_replicas_by_keyword(sub_index):
    index = faiss.IndexReplicas(d, False)
    index.add_replica(index=sub_index)
    return index


for quantizer_type in "Residual", "LocalSearch":
    for suffix in "", "FastScan":
        name = f"IndexIVFProduct{quantizer_type}Quantizer{suffix}"
        add_constructor_test(name, make_flat, d, 4, 2, 2, 4)
add_constructor_test("IndexHNSW2Level", make_flat, 4, 5, 16)
add_constructor_test("IndexNSG", make_flat, 16)
add_constructor_test("IndexNNDescent", make_flat, 16)
add_constructor_test("IndexShardsIVF", make_flat, 4)
add_constructor_test("IndexBinaryHNSW", make_binary, 16)

add_method_test("IndexShards", "addIndex", make_flat, d)
add_method_test("IndexShardsIVF", "addIndex", make_ivf, make_flat(), 4)
add_method_test("IndexSplitVectors", "add_sub_index", make_flat, d)
add_method_test("IndexReplicas", "add_replica", make_flat, d, False)
add_method_test("IndexBinaryShards", "addIndex", make_binary, 16)
add_method_test("IndexBinaryReplicas", "add_replica", make_binary, 16, False)

add_reference_test(
    "constructor_keyword",
    make_flat,
    lambda sub: faiss.IndexShardsIVF(quantizer=sub, nlist=4),
)
add_reference_test("method_keyword", make_flat, make_replicas_by_keyword)


class TestReferencedBinary(unittest.TestCase):

    def test_binary_ivf(self):
        index = faiss.IndexBinaryIVF(faiss.IndexBinaryFlat(dbin), dbin, 10)
        gc.collect()
        index.train(xtbin)

    def test_wrap(self):
        index = faiss.IndexBinaryFromFloat(faiss.IndexFlatL2(dbin))
        gc.collect()
        index.add(xbbin)


if __name__ == "__main__":
    unittest.main()
