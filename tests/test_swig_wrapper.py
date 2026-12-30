# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import gc
import platform
import unittest
import weakref

import numpy as np

import faiss


class TestSWIGWrap(unittest.TestCase):

    def test_system_info(self):
        report = faiss.get_system_info()
        self.assertIn(f"OS: {platform.platform()}", report)
        self.assertIn(platform.python_version(), report)
        self.assertIn(f"Faiss version: {faiss.__version__}", report)
        options = faiss.get_compile_options().strip() or "unknown"
        self.assertIn(f"Faiss compilation options: {options}", report)
        self.assertIn("- [ ] CPU\n- [ ] GPU", report)
        self.assertIn("- [x] Python", report)

    def test_id_map_at(self):
        # issue 1020
        n_features = 100
        feature_dims = 10

        features = np.random.random((n_features, feature_dims)).astype(
            np.float32
        )
        idx = np.arange(n_features).astype(np.int64)

        index = faiss.IndexFlatL2(feature_dims)
        index = faiss.IndexIDMap2(index)
        index.add_with_ids(features, idx)

        ids = [index.id_map.at(int(i)) for i in range(index.ntotal)]
        self.assertEqual(ids, idx.tolist())

    def test_maybe_owned_vector_matches_std_vector(self):
        index = faiss.IndexHNSWFlat(8, 4)
        index.add(np.random.random((50, 8)).astype(np.float32))
        offsets = index.hnsw.offsets
        levels = index.hnsw.levels
        self.assertTrue(offsets.is_owned)
        self.assertIsInstance(offsets.at(1), int)
        self.assertGreater(offsets.at(1) - offsets.at(0), 0)
        self.assertIsInstance(levels.at(0), int)
        np.testing.assert_array_equal(
            [levels.at(i) for i in range(levels.size())],
            faiss.vector_to_array(levels),
        )
        with self.assertRaises(RuntimeError):
            offsets.at(offsets.size())

        a = faiss.MaybeOwnedVectorInt64()
        b = faiss.MaybeOwnedVectorInt64()
        a.push_back(7)
        a.push_back(-3)
        b.push_back(1)
        a.swap(b)
        self.assertEqual([a.at(i) for i in range(a.size())], [1])
        self.assertEqual([b.at(i) for i in range(b.size())], [7, -3])
        c = faiss.MaybeOwnedVectorInt64(a)
        self.assertEqual([c.at(i) for i in range(c.size())], [1])
        b.clear()
        self.assertEqual(b.size(), 0)

    def test_downcast_Refine(self):

        index = faiss.IndexRefineFlat(
            faiss.IndexScalarQuantizer(10, faiss.ScalarQuantizer.QT_8bit)
        )

        index2 = faiss.deserialize_index(faiss.serialize_index(index))

        assert isinstance(index2, faiss.IndexRefineFlat)

        index3 = faiss.deserialize_index(faiss.serialize_index(index2))
        assert isinstance(index3, faiss.IndexRefineFlat)

    def do_test_array_type(self, dtype):
        """tests swig_ptr and rev_swig_ptr for this type of array"""
        a = np.arange(12).astype(dtype)
        ptr = faiss.swig_ptr(a)
        a2 = faiss.rev_swig_ptr(ptr, 12)
        np.testing.assert_array_equal(a, a2)

    def test_all_array_types(self):
        self.do_test_array_type("float32")
        self.do_test_array_type("float64")
        self.do_test_array_type("int8")
        self.do_test_array_type("uint8")
        self.do_test_array_type("int16")
        self.do_test_array_type("uint16")
        self.do_test_array_type("int32")
        self.do_test_array_type("uint32")
        self.do_test_array_type("int64")
        self.do_test_array_type("uint64")

    def test_int64(self):
        # see https://github.com/facebookresearch/faiss/issues/1529
        v = faiss.Int64Vector()

        for i in range(10):
            v.push_back(i)
        a = faiss.vector_to_array(v)
        assert a.dtype == "int64"
        np.testing.assert_array_equal(a, np.arange(10, dtype="int64"))

    def test_SWIG_version(self):
        self.assertLess(faiss.swig_version(), 0x050000)

    def test_attribute_validation(self):
        index = faiss.index_factory(256, "OPQ64,IVF16384,PQ64")

        with self.assertRaises(AttributeError) as cm:
            index.nprobe = 16

        error_msg = str(cm.exception)
        self.assertIn("IndexPreTransform", error_msg)
        self.assertIn("nprobe", error_msg)

        index.verbose = True
        self.assertEqual(index.verbose, True)

    def test_ivfsq_turboq_search_parameters(self):
        params = faiss.IVFSQTurboQSearchParameters()
        self.assertEqual(params.qb, 0)
        self.assertFalse(params.int_qjl)

    def test_scalar_quantizer_qtype_values(self):
        # qtype is serialized as an int: these values must not change
        sq = faiss.ScalarQuantizer
        self.assertEqual(sq.QT_0bit, 9)
        self.assertEqual(sq.QT_2bit_tq, 15)
        self.assertEqual(sq.QT_3bit_tq, 16)
        self.assertEqual(sq.QT_4bit_tq, 17)
        self.assertEqual(sq.QT_5bit_tq, 18)


class TestRevSwigPtr(unittest.TestCase):

    def test_rev_swig_ptr(self):

        index = faiss.IndexFlatL2(4)
        xb0 = np.vstack(
            [i * 10 + np.array([1, 2, 3, 4], dtype="float32") for i in range(5)]
        )
        index.add(xb0)
        xb = faiss.rev_swig_ptr(index.get_xb(), 4 * 5).reshape(5, 4)
        self.assertEqual(np.abs(xb0 - xb).sum(), 0)


class TestException(unittest.TestCase):

    def test_exception(self):

        index = faiss.IndexFlatL2(10)

        a = np.zeros((5, 10), dtype="float32")
        b = np.zeros(5, dtype="int64")

        # an unsupported operation for IndexFlat
        self.assertRaises(RuntimeError, index.add_with_ids, a, b)

    def test_exception_2(self):
        self.assertRaises(
            RuntimeError, faiss.index_factory, 12, "IVF256,Flat,PQ8"
        )


class TestAddSACodes(unittest.TestCase):
    """Regression tests for add_sa_codes and sa_encode wrapper correctness."""

    D = 32
    NB = 200

    def setUp(self):
        rng = np.random.default_rng(42)
        self.xb = rng.random((self.NB, self.D), dtype=np.float32)
        self.xtrain = rng.random((500, self.D), dtype=np.float32)
        self.index = faiss.index_factory(self.D, "IDMap2,PQ8x2")
        self.index.train(self.xtrain)

    def test_add_sa_codes_int32_ids_stored_correctly(self):
        """int32 ids must be coerced to int64 before the C++ boundary.

        Without coercion swig_ptr hands the C++ side a pointer to 4-byte
        int32 data; C++ interprets every 8 bytes as one idx_t, producing
        garbage ids with no exception."""
        codes = self.index.index.sa_encode(self.xb)

        ids_int64 = np.arange(self.NB, dtype="int64") + 1000
        ids_int32 = ids_int64.astype("int32")

        self.index.add_sa_codes(codes, ids_int32)

        stored = faiss.vector_to_array(self.index.id_map)
        np.testing.assert_array_equal(stored, ids_int64)

    def test_sa_encode_preallocated_matches_auto_allocated(self):
        """sa_encode into a caller buffer returns that buffer with the same
        codes."""
        inner = self.index.index
        codes_auto = inner.sa_encode(self.xb)

        buf = np.empty_like(codes_auto)
        codes_pre = inner.sa_encode(self.xb, buf)

        np.testing.assert_array_equal(codes_auto, codes_pre)
        self.assertIs(codes_pre, buf)


class TestDistanceComputer(unittest.TestCase):
    """NumPy wrappers for set_query / distance_to_code (issue 3415)."""

    D = 32
    NB = 100

    def setUp(self):
        rng = np.random.default_rng(42)
        self.xb = rng.random((self.NB, self.D), dtype=np.float32)
        xtrain = rng.random((4000, self.D), dtype=np.float32)
        self.index = faiss.IndexPQ(self.D, 8, 8)
        self.index.train(xtrain)
        self.index.add(self.xb)
        self.codes = self.index.sa_encode(self.xb)
        self.dc = self.index.get_FlatCodesDistanceComputer()

    def test_distance_to_code_matches_search(self):
        self.dc.set_query(self.xb[0])
        distances = np.array(
            [self.dc.distance_to_code(code) for code in self.codes]
        )
        # search() ranks the same asymmetric distances
        D, I = self.index.search(self.xb[:1], self.NB)
        np.testing.assert_allclose(distances[I[0]], D[0], rtol=1e-5)

    def test_set_query_keeps_query_alive(self):
        query = self.xb[0].copy()
        self.dc.set_query(query)
        expected = self.dc.distance_to_code(self.codes[0])
        query_ref = weakref.ref(query)
        del query
        gc.collect()
        # the C++ computer dereferences the query pointer, so the
        # wrapper must retain the array
        self.assertIsNotNone(query_ref())
        self.assertEqual(self.dc.distance_to_code(self.codes[0]), expected)
        # replacing the query releases the previous array
        self.dc.set_query(self.xb[1])
        gc.collect()
        self.assertIsNone(query_ref())

    def test_set_query_non_contiguous(self):
        self.dc.set_query(self.xb[0])
        expected = self.dc.distance_to_code(self.codes[0])
        base = np.zeros((self.D, 2), dtype=np.float32)
        base[:, 0] = self.xb[0]
        self.dc.set_query(base[:, 0])
        del base
        gc.collect()
        self.assertEqual(self.dc.distance_to_code(self.codes[0]), expected)

    def test_set_query_rejects_wrong_dtype_and_shape(self):
        with self.assertRaises(TypeError):
            self.dc.set_query(self.xb[0].astype(np.float64))
        with self.assertRaises(TypeError):
            self.dc.set_query(self.xb[:1])
        with self.assertRaises(TypeError):
            self.dc.set_query(self.xb[0].tolist())
        with self.assertRaises(ValueError):
            self.dc.set_query(np.empty(0, dtype=np.float32))

    def test_distance_to_code_rejects_wrong_dtype_and_shape(self):
        self.dc.set_query(self.xb[0])
        with self.assertRaises(TypeError):
            self.dc.distance_to_code(self.codes[0].astype(np.int32))
        with self.assertRaises(TypeError):
            # one code at a time, not a batch of codes
            self.dc.distance_to_code(self.codes[:5])
        with self.assertRaises(TypeError):
            self.dc.distance_to_code(self.codes[0].tolist())
        with self.assertRaises(ValueError):
            self.dc.distance_to_code(self.codes[0][:-1])
        with self.assertRaises(ValueError):
            self.dc.distance_to_code(
                np.empty(self.dc.code_size + 1, dtype=np.uint8)
            )

    def test_get_distance_computer_set_query(self):
        index = faiss.IndexFlatL2(4)
        index.add(np.eye(4, dtype=np.float32))
        dc = index.get_distance_computer()
        dc.set_query(np.zeros(4, dtype=np.float32))
        self.assertEqual(dc.symmetric_dis(0, 1), 2.0)
        with self.assertRaises(TypeError):
            dc.set_query(np.zeros(4, dtype=np.float64))

    def test_negative_distance_computer_set_query(self):
        # NegativeDistanceComputer redeclares set_query in SWIG, so it
        # needs the wrapper registered separately from the base class
        index = faiss.IndexFlatL2(4)
        index.add(np.eye(4, dtype=np.float32))
        inner = index.get_distance_computer()
        # NegativeDistanceComputer owns and deletes the inner computer
        inner.thisown = False
        dc = faiss.NegativeDistanceComputer(inner)
        dc.set_query(np.zeros(4, dtype=np.float32))
        self.assertEqual(dc.symmetric_dis(0, 1), -2.0)
        del dc


class TestSearchPreassignedDqNone(unittest.TestCase):
    """Dq=None must behave like Dq=zeros for search_preassigned and
    range_search_preassigned (regression: swig_ptr(None) raised ValueError)."""

    def _check(self, index, xq, Iq, k, thresh, zero_dtype):
        Dq_zero = np.zeros(Iq.shape, dtype=zero_dtype)
        _, I_zero = index.search_preassigned(xq, k, Iq, Dq_zero)
        _, I_none = index.search_preassigned(xq, k, Iq, None)
        np.testing.assert_array_equal(I_zero, I_none)
        lz, _, Iz = index.range_search_preassigned(xq, thresh, Iq, Dq_zero)
        ln, _, In = index.range_search_preassigned(xq, thresh, Iq, None)
        np.testing.assert_array_equal(lz, ln)
        np.testing.assert_array_equal(Iz, In)

    def test_float_ivf(self):
        rng = np.random.default_rng(42)
        xb = rng.random((200, 16), dtype=np.float32)
        xq = rng.random((10, 16), dtype=np.float32)
        index = faiss.index_factory(16, "IVF4,Flat")
        index.train(xb)
        index.add(xb)
        index.nprobe = 2
        _, Iq = index.quantizer.search(xq, 2)
        self._check(index, xq, Iq, k=5, thresh=2.0, zero_dtype=np.float32)

    def test_binary_ivf(self):
        rng = np.random.default_rng(42)
        xb = rng.integers(0, 256, size=(200, 8), dtype=np.uint8)
        xq = rng.integers(0, 256, size=(10, 8), dtype=np.uint8)
        index = faiss.IndexBinaryIVF(faiss.IndexBinaryFlat(64), 64, 4)
        index.train(xb)
        index.add(xb)
        index.nprobe = 2
        _, Iq = index.quantizer.search(xq, 2)
        self._check(index, xq, Iq, k=5, thresh=20, zero_dtype=np.int32)


@unittest.skipIf(
    faiss.swig_version() < 0x040000,
    "swig < 4 does not support Doxygen comments",
)
class TestDoxygen(unittest.TestCase):

    def test_doxygen_comments(self):
        maxheap_array = faiss.float_maxheap_array_t()

        self.assertTrue(
            "a template structure for a set of [min|max]-heaps"
            in maxheap_array.__doc__
        )


class TestMapLong2Long(unittest.TestCase):
    def test_add_and_search_multiple_coerce_int32(self):
        m = faiss.MapLong2Long()
        keys = np.arange(5, dtype=np.int32)
        vals = np.arange(5, dtype=np.int32) + 300
        m.add(keys, vals)
        result = m.search_multiple(keys)
        np.testing.assert_array_equal(result, vals)


class TestInvertedListsDowncast(unittest.TestCase):
    def test_downcast_ArrayInvertedListsPanorama(self):
        # downcast_InvertedLists() triggers the typemap; raw .invlists access
        # does not (typemap applies to function returns, not member getters).
        d, nlist, n_levels = 32, 8, 2
        index = faiss.IndexIVFFlatPanorama(
            faiss.IndexFlatL2(d), d, nlist, n_levels
        )
        il = faiss.downcast_InvertedLists(index.invlists)
        self.assertIsInstance(il, faiss.ArrayInvertedListsPanorama)
        self.assertEqual(il.n_levels, n_levels)

    def test_downcast_SliceInvertedLists(self):
        d, nlist = 4, 4
        # code_size = d * sizeof(float)
        backing = faiss.ArrayInvertedLists(nlist, d * 4)
        sil = faiss.SliceInvertedLists(backing, 0, nlist)
        index = faiss.IndexIVFFlat(faiss.IndexFlatL2(d), d, nlist)
        # own=False: index doesn't delete sil; Python locals keep both alive.
        index.replace_invlists(sil, False)
        inner = faiss.downcast_InvertedLists(index.invlists)
        self.assertIsInstance(inner, faiss.SliceInvertedLists)
        self.assertEqual((inner.i0, inner.i1), (0, nlist))
