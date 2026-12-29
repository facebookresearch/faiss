# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import faiss
import numpy as np

from faiss.loader import (
    DirectMap,
    IDSelector,
    IDSelectorArray,
    IDSelectorBatch,
    OperatingPoints,
    RangeSearchResult,
    rev_swig_ptr,
    swig_ptr,
    try_extract_index_ivf,
)

##################################################################
# The functions below add or replace some methods for classes
# this is to be able to pass in numpy arrays directly
# The C++ version of the classnames will be suffixed with _c
#
# The docstrings in the wrappers are intended to be similar to numpy
# comments, they will appear with help(Class.method) or ?Class.method
# For methods that are not replaced, the C++ documentation will be used if
# swig 4.x is run with -doxygen.
##################################################################

# For most arrays we force the convesion to the target type with
# np.ascontiguousarray, but for uint8 codes, we raise a type error
# because it is unclear how the conversion should occur: with a view
# (= cast) or conversion?


def _check_dtype_uint8(codes):
    if codes.dtype != "uint8":
        raise TypeError(
            "Input argument %s must be ndarray of dtype "
            " uint8, but found %s" % ("codes", codes.dtype)
        )
    return np.ascontiguousarray(codes)


def _check_writable(arr, name=None):
    """Ensure a caller-supplied output buffer is a writable NumPy array."""
    if not isinstance(arr, np.ndarray):
        raise ValueError("input not a numpy array")
    if not arr.flags.writeable:
        if name is not None:
            raise ValueError(f"output array '{name}' is read-only")
        raise ValueError("output array is read-only")


def _numeric_to_str(numeric_type):
    if numeric_type == faiss.Float32:
        return "float32"
    elif numeric_type == faiss.Float16:
        return "float16"
    elif numeric_type == faiss.Int8:
        return "int8"
    else:
        raise ValueError(
            "numeric type must be either faiss.Float32, faiss.Float16, "
            "or faiss.Int8"
        )


def replace_method(the_class, name, replacement, ignore_missing=False):
    """Replaces a method in a class with another version. The old method
    is renamed to method_name_c (because presumably it was implemented in C)"""
    try:
        orig_method = getattr(the_class, name)
    except AttributeError:
        if ignore_missing:
            return
        raise
    if orig_method.__name__ == "replacement_" + name:
        # replacement was done in parent class
        return
    setattr(the_class, name + "_c", orig_method)
    setattr(the_class, name, replacement)


def handle_Dataset(the_class):
    """NumPy adapters for the existing Dataset storage operations."""
    numeric_types = {
        np.dtype("float32"): faiss.Float32,
        np.dtype("float16"): faiss.Float16,
        np.dtype("int8"): faiss.Int8,
        np.dtype("uint8"): faiss.UInt8,
    }
    dtypes = {value: key for key, value in numeric_types.items()}

    def replacement_viewHost(x):
        """View a two-dimensional NumPy array without copying it.

        Supports float32, float16, int8 and uint8, with contiguous columns
        and a positive row stride. Dimensions and strides are in elements;
        binary vectors use uint8 with a dimension in bytes, not bits.
        The Dataset retains the array. Keep its contents unchanged while
        in use. For caller-managed raw pointers use viewHost_c.
        """
        if not isinstance(x, np.ndarray) or x.ndim != 2:
            raise TypeError(
                "Dataset.viewHost requires a two-dimensional NumPy array"
            )
        if x.dtype not in numeric_types:
            raise TypeError("Dataset supports float32, float16, int8 and uint8")
        n, d = x.shape
        if x.size and (
            x.strides[1] != x.itemsize
            or x.strides[0] < d * x.itemsize
            or x.strides[0] % x.itemsize
        ):
            raise ValueError(
                "Dataset requires contiguous columns and nonoverlapping rows"
            )
        stride = x.strides[0] // x.itemsize if x.size else d
        result = the_class.viewHost_c(
            faiss.cast_integer_to_void_ptr(x.ctypes.data),
            n,
            d,
            numeric_types[x.dtype],
            stride,
        )
        result.referenced_objects = [x]
        return result

    def replacement_view(self):
        """Return a non-owning Dataset view that retains its source Dataset."""
        result = self.view_c()
        result.referenced_objects = [self]
        return result

    def replacement_copyToHost(self):
        """Return a packed NumPy copy, waiting for device work to finish.

        The result owns its storage and has the Dataset's logical shape
        and dtype. For a caller-supplied raw destination use copyToHost_c.
        """
        result = np.empty(
            (self.getNumRows(), self.getDim()),
            dtype=dtypes[self.getNumericType()],
        )
        self.copyToHost_c(swig_ptr(result))
        return result

    the_class.viewHost_c = staticmethod(the_class.viewHost)
    the_class.viewHost = staticmethod(replacement_viewHost)
    replace_method(the_class, "view", replacement_view)
    replace_method(the_class, "copyToHost", replacement_copyToHost)


def handle_GpuIndexCagra(the_class):
    """Use Dataset build overloads and retain the current Dataset in Python."""
    # Declare this attribute for handle_Index's checked __setattr__.
    the_class._dataset = None

    def replacement_train(self, dataset):
        """Build the entire graph from a Dataset, borrowing its vector storage.

        Compatible device storage makes the index search ready. Otherwise,
        attach populated padded device storage with updateDataset before
        searching. The index retains the Dataset until replacement or reset.
        """
        if not isinstance(dataset, faiss.Dataset):
            raise TypeError(
                "CAGRA train requires a Dataset; "
                "use Dataset.viewHost or makeDevicePadded"
            )
        if self.is_trained:
            return
        self.train_c(dataset)
        self._dataset = dataset

    def replacement_add(self, dataset):
        """Build from a Dataset, with the same semantics as train(dataset).

        Incremental additions are unsupported; reset before rebuilding.
        """
        if not isinstance(dataset, faiss.Dataset):
            raise TypeError(
                "CAGRA add requires a Dataset; "
                "use Dataset.viewHost or makeDevicePadded"
            )
        if self.is_trained:
            return
        self.add_c(dataset)
        self._dataset = dataset

    def replacement_updateDataset(self, dataset):
        """Attach populated device storage and retain its Dataset."""
        self.updateDataset_c(dataset)
        self._dataset = dataset

    def replacement_copyFrom(self, index, dataset=None):
        """Import a CPU graph, optionally filling and retaining a Dataset.

        Without a Dataset, the import is graph-only and not search ready.
        """
        self.copyFrom_c(index, dataset)
        self._dataset = dataset

    def replacement_reset(self):
        """Clear the index and release its reference to the Dataset."""
        self.reset_c()
        self._dataset = None

    # handle_Index / handle_IndexBinary already preserved the SWIG methods.
    the_class.train = replacement_train
    the_class.add = replacement_add
    replace_method(the_class, "updateDataset", replacement_updateDataset)
    replace_method(the_class, "copyFrom", replacement_copyFrom)
    replace_method(the_class, "reset", replacement_reset)


def handle_IndexIDMapDataset(the_class):
    """Forward Dataset builds and keep storage alive on the wrapped index."""
    original_train = the_class.train
    original_add_with_ids = the_class.add_with_ids
    the_class._dataset = None

    def dataset_owner(self):
        # Constructors retain the original Python child. Cloned IDMaps own
        # their C++ child instead, so retain the Dataset on that IDMap.
        owner = self
        while isinstance(owner, (faiss.IndexIDMap, faiss.IndexBinaryIDMap)):
            refs = getattr(owner, "referenced_objects", ())
            if not refs or not isinstance(refs[0], (faiss.Index, faiss.IndexBinary)):
                break
            owner = refs[0]
        return owner

    def replacement_train(self, x, *args, **kwargs):
        if not isinstance(x, faiss.Dataset):
            return original_train(self, x, *args, **kwargs)
        if args or kwargs:
            raise TypeError("Dataset training takes no additional arguments")
        owner = dataset_owner(self)
        was_trained = owner.is_trained
        self.train_dataset(x)
        if not was_trained:
            owner._dataset = x

    def replacement_add_with_ids(self, x, ids, *args, **kwargs):
        if not isinstance(x, faiss.Dataset):
            return original_add_with_ids(self, x, ids, *args, **kwargs)
        if args or kwargs:
            raise TypeError("Dataset addition takes no additional arguments")
        owner = dataset_owner(self)
        was_trained = owner.is_trained
        n = self.index.ntotal - self.ntotal if was_trained else x.getNumRows()
        ids = np.ascontiguousarray(ids, dtype="int64")
        if ids.shape != (n,):
            raise ValueError("expected one ID for each unmapped vector")
        self.add_with_ids_c(x, swig_ptr(ids))
        if not was_trained:
            owner._dataset = x

    def replacement_reset(self):
        owner = dataset_owner(self)
        self.reset_c()
        if hasattr(owner, "_dataset"):
            owner._dataset = None

    the_class.train = replacement_train
    the_class.add_with_ids = replacement_add_with_ids
    replace_method(the_class, "reset", replacement_reset)


def handle_Clustering(the_class):

    def replacement_train(self, x, index, weights=None):
        """Perform clustering on a set of vectors. The index is used for
        assignment.

        Parameters
        ----------
        x : array_like
            Training vectors, shape (n, self.d). `dtype` must be float32.
        index : faiss.Index
            Index used for assignment. The dimension of the index
            should be `self.d`.
        weights : array_like, optional
            Per training sample weight (size n) used when computing
            the weighted average to obtain the centroid (default is
            1 for all training vectors).
        """
        n, d = x.shape
        x = np.ascontiguousarray(x, dtype="float32")
        assert d == self.d
        if weights is not None:
            weights = np.ascontiguousarray(weights, dtype="float32")
            assert weights.shape == (n,)
            self.train_c(n, swig_ptr(x), index, swig_ptr(weights))
        else:
            self.train_c(n, swig_ptr(x), index)

    def replacement_train_encoded(self, x, codec, index, weights=None):
        """Perform clustering on a set of compressed vectors. The index is
        used for assignment.
        The decompression is performed on-the-fly.

        Parameters
        ----------
        x : array_like
            Training vectors, shape (n, codec.code_size()). `dtype` must
            be `uint8`.
        codec : faiss.Index
            Index used to decode the vectors. Should have dimension `self.d`.
        index : faiss.Index
            Index used for assignment. The dimension of the index
            should be `self.d`.
        weights : array_like, optional
            Per training sample weight (size n) used when computing
            the weighted average to obtain the centroid (default is
            1 for all training vectors).
        """
        n, d = x.shape
        x = _check_dtype_uint8(x)
        assert d == codec.sa_code_size()
        assert codec.d == index.d
        if weights is not None:
            weights = np.ascontiguousarray(weights, dtype="float32")
            assert weights.shape == (n,)
            self.train_encoded_c(
                n, swig_ptr(x), codec, index, swig_ptr(weights)
            )
        else:
            self.train_encoded_c(n, swig_ptr(x), codec, index)

    replace_method(the_class, "train", replacement_train)
    replace_method(the_class, "train_encoded", replacement_train_encoded)


def handle_SuperKMeans(the_class):

    def replacement_train(self, x, *, numeric_type=faiss.Float32):
        """Perform SuperKMeans clustering on a set of vectors.

        Parameters
        ----------
        x : array_like
            Training vectors, shape (n, self.d).
        numeric_type : faiss.NumericType, optional
            Numeric type of the input vectors.
        """
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype=_numeric_to_str(numeric_type))
        if numeric_type == faiss.Float32:
            self.train_c(n, swig_ptr(x))
        else:
            self.train_ex(n, swig_ptr(x), numeric_type)

    replace_method(the_class, "train", replacement_train)


def handle_Emeans(the_class):

    def replacement_init(self, d, k, **kwargs):
        """Keyword arguments set fields of EmeansParameters, as in
        NumpyEmeans: batch_law is "auto", "throughput" or "quality"."""
        self.__init___c(d, k)
        for name, value in kwargs.items():
            # AttributeError for a misspelled name
            getattr(faiss.EmeansParameters, name)
            if name == "batch_law":
                value = getattr(faiss, "EmeansBatchLaw_" + value.upper())
            setattr(self, name, value)

    def _prep_init(self, init_centroids):
        if init_centroids is None:
            return None
        init_centroids = np.require(
            init_centroids, dtype="float32", requirements=["C", "A"]
        )
        if init_centroids.shape != (self.k, self.d):
            raise ValueError(
                f"expected init_centroids shape {(self.k, self.d)}, "
                f"got {init_centroids.shape}"
            )
        return init_centroids

    def _train_result(self):
        labels = (
            faiss.vector_to_array(self.assignments)
            if self.capture_assignments
            else None
        )
        return (
            faiss.vector_to_array(self.centroids).reshape(self.k, self.d),
            labels,
        )

    def replacement_train(
        self, x, init_centroids=None, *, numeric_type=faiss.Float32
    ):
        """Train e-means on the vectors x, shape (n, self.d), from
        init_centroids, shape (k, d), or from k random rows of x.

        Pass numeric_type=faiss.Float16 to train on packed float16 vectors
        without materializing a float32 copy.

        Returns the centroids, shape (k, d), and the label of each vector in
        the last pass (-1 for rows it skipped), shape (n,), or None without
        capture_assignments.
        """
        x = np.require(
            x, dtype=_numeric_to_str(numeric_type), requirements=["C", "A"]
        )
        if x.ndim != 2 or x.shape[1] != self.d:
            raise ValueError(
                f"expected x of shape (n, {self.d}), got {x.shape}"
            )
        n = x.shape[0]
        init_centroids = _prep_init(self, init_centroids)
        if numeric_type == faiss.Float32:
            if init_centroids is not None:
                self.train_c(n, swig_ptr(x), swig_ptr(init_centroids))
            else:
                self.train_c(n, swig_ptr(x))
        else:
            if init_centroids is not None:
                self.train_ex(
                    n, swig_ptr(x), numeric_type, swig_ptr(init_centroids)
                )
            else:
                self.train_ex(n, swig_ptr(x), numeric_type)
        return _train_result(self)

    def replacement_train_encoded(self, x, codec, init_centroids=None):
        """Train e-means on encoded vectors x, shape (n, codec.sa_code_size()),
        decoded in bounded chunks with codec.

        Returns (centroids, labels) with the same contract as train().
        """
        x = _check_dtype_uint8(x)
        expected_code_size = codec.sa_code_size()
        if x.ndim != 2 or x.shape[1] != expected_code_size:
            raise ValueError(
                f"expected encoded x of shape (n, {expected_code_size}), "
                f"got {x.shape}"
            )
        n = x.shape[0]
        init_centroids = _prep_init(self, init_centroids)
        if init_centroids is not None:
            self.train_encoded_c(
                n, swig_ptr(x), codec, swig_ptr(init_centroids)
            )
        else:
            self.train_encoded_c(n, swig_ptr(x), codec)
        return _train_result(self)

    def replacement_begin(self, n, init_centroids):
        init_centroids = np.ascontiguousarray(init_centroids, dtype="float32")
        assert init_centroids.shape == (self.k, self.d)
        self.begin_c(n, swig_ptr(init_centroids))

    def replacement_accumulate(self, x):
        """Returns the nearest current centroid of each row of x."""
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")
        labels = np.empty(n, dtype="int64")
        self.accumulate_c(n, swig_ptr(x), swig_ptr(labels))
        return labels

    def replacement_assign(self, x):
        """Returns the distance to the nearest final centroid of each row of
        x (inner product if spherical) and its id."""
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")
        distances = np.empty(n, dtype="float32")
        labels = np.empty(n, dtype="int64")
        self.assign_c(n, swig_ptr(x), swig_ptr(distances), swig_ptr(labels))
        return distances, labels

    replace_method(the_class, "__init__", replacement_init)
    replace_method(the_class, "train", replacement_train)
    replace_method(the_class, "train_encoded", replacement_train_encoded)
    replace_method(the_class, "begin", replacement_begin)
    replace_method(the_class, "accumulate", replacement_accumulate)
    replace_method(the_class, "assign", replacement_assign)


def handle_Clustering1D(the_class):

    def replacement_train_exact(self, x):
        """Perform clustering on a set of 1D vectors.

        Parameters
        ----------
        x : array_like
            Training vectors, shape (n, 1). `dtype` must be float32.
        """
        n, d = x.shape
        x = np.ascontiguousarray(x, dtype="float32")
        assert d == self.d
        self.train_exact_c(n, swig_ptr(x))

    replace_method(the_class, "train_exact", replacement_train_exact)


def handle_Quantizer(the_class):

    def replacement_train(self, x):
        """Train the quantizer on a set of training vectors.

        Parameters
        ----------
        x : array_like
            Training vectors, shape (n, self.d). `dtype` must be float32.
        """
        n, d = x.shape
        x = np.ascontiguousarray(x, dtype="float32")
        assert d == self.d
        self.train_c(n, swig_ptr(x))

    def replacement_compute_codes(self, x):
        """Compute the codes corresponding to a set of vectors.

        Parameters
        ----------
        x : array_like
            Vectors to encode, shape (n, self.d). `dtype` must be float32.

        Returns
        -------
        codes : array_like
            Corresponding code for each vector, shape (n, self.code_size)
            and `dtype` uint8.
        """
        n, d = x.shape
        x = np.ascontiguousarray(x, dtype="float32")
        assert d == self.d
        codes = np.empty((n, self.code_size), dtype="uint8")
        self.compute_codes_c(swig_ptr(x), swig_ptr(codes), n)
        return codes

    def replacement_decode(self, codes):
        """Reconstruct an approximation of vectors given their codes.

        Parameters
        ----------
        codes : array_like
            Codes to decode, shape (n, self.code_size). `dtype` must be uint8.

        Returns
        -------
            Reconstructed vectors for each code, shape `(n, d)` and
            `dtype` float32.
        """
        n, cs = codes.shape
        codes = _check_dtype_uint8(codes)
        assert cs == self.code_size
        x = np.empty((n, self.d), dtype="float32")
        self.decode_c(swig_ptr(codes), swig_ptr(x), n)
        return x

    replace_method(the_class, "train", replacement_train)
    replace_method(the_class, "compute_codes", replacement_compute_codes)
    replace_method(the_class, "decode", replacement_decode)


def handle_DistanceComputer(the_class):
    """NumPy adapter for DistanceComputer.set_query."""

    def replacement_set_query(self, x):
        """Set the current query vector.

        Parameters
        ----------
        x : array_like
            Query vector, shape (d,) where d is the dimension of the
            index the distance computer was obtained from. `dtype`
            must be float32.

        Notes
        -----
        The C++ distance computer keeps a pointer to `x` rather than
        copying it, so this wrapper retains a reference to the array
        (or to the contiguous copy made for a non-contiguous input)
        until the next `set_query` call. Mutating `x` in place after
        this call may therefore change subsequent distances, and
        implementations that precompute query-dependent tables in
        `set_query` will not see such mutations: call `set_query`
        again after changing the query. For a caller-managed raw
        pointer use `set_query_c`.
        """
        if not isinstance(x, np.ndarray) or x.ndim != 1:
            raise TypeError(
                "set_query requires a one-dimensional NumPy array, "
                "got %s"
                % (
                    "shape %s" % (x.shape,)
                    if isinstance(x, np.ndarray)
                    else type(x).__name__
                )
            )
        if x.dtype != np.float32:
            raise TypeError(
                "set_query requires dtype float32, got %s" % x.dtype
            )
        if x.size == 0:
            raise ValueError("set_query requires a non-empty query vector")
        x = np.ascontiguousarray(x)
        self.set_query_c(swig_ptr(x))
        # The C++ object dereferences this pointer on later calls, so
        # keep the array alive for as long as it is the current query.
        self._query = x

    replace_method(the_class, "set_query", replacement_set_query)


def handle_FlatCodesDistanceComputer(the_class):
    """NumPy adapter for FlatCodesDistanceComputer.distance_to_code."""

    def replacement_distance_to_code(self, code):
        """Compute the distance from the current query to an encoded
        vector.

        Call `set_query` first. This computes one distance at a time,
        matching the underlying C++ function.

        Parameters
        ----------
        code : array_like
            Encoded vector, shape (self.code_size,), for example one
            row of the codes returned by `Index.sa_encode`. `dtype`
            must be uint8.

        Returns
        -------
        distance : float
            Distance between the current query and `code`, in the
            metric of the index the distance computer was obtained
            from. For a caller-managed raw pointer use
            `distance_to_code_c`.
        """
        if not isinstance(code, np.ndarray) or code.ndim != 1:
            raise TypeError(
                "distance_to_code requires a one-dimensional NumPy "
                "array, got %s"
                % (
                    "shape %s" % (code.shape,)
                    if isinstance(code, np.ndarray)
                    else type(code).__name__
                )
            )
        code = _check_dtype_uint8(code)
        if code.shape[0] != self.code_size:
            raise ValueError(
                "distance_to_code requires a code of length "
                "code_size=%d, got length %d" % (self.code_size, code.shape[0])
            )
        return self.distance_to_code_c(swig_ptr(code))

    replace_method(the_class, "distance_to_code", replacement_distance_to_code)


def handle_NSG(the_class):

    def replacement_build(self, x, graph):
        n, d = x.shape
        assert d == self.d
        assert graph.ndim == 2
        assert graph.shape[0] == n
        K = graph.shape[1]
        x = np.ascontiguousarray(x, dtype="float32")
        graph = np.ascontiguousarray(graph, dtype="int64")
        self.build_c(n, swig_ptr(x), swig_ptr(graph), K)

    replace_method(the_class, "build", replacement_build)


def handle_Index(the_class):

    def replacement_setattr(self, name, value):
        # Prevent silent failures when setting attributes that don't exist
        # as described in GitHub issue 3766

        # Allow SWIG internal attributes that are essential for object
        # functionality
        if name in ["this", "thisown"]:
            return original_setattr(self, name, value)

        # Allow internal Faiss attributes used during construction/operation
        if name in ["referenced_objects"]:
            return original_setattr(self, name, value)

        # Check if the attribute already exists (valid attribute)
        try:
            # Check if it exists on the instance or class
            if hasattr(self, name) or hasattr(self.__class__, name):
                return original_setattr(self, name, value)
        except (AttributeError, TypeError, SystemError):
            # During object construction, hasattr might fail, so be permissive
            return original_setattr(self, name, value)

        # If we reach here, the attribute doesn't exist on the object
        # This is the core issue: SWIG classes silently accept unknown
        # attributes
        # We should generally block this to prevent silent failures

        # Block unknown attributes to prevent silent failures
        # This is the general solution that doesn't rely on hardcoded names
        raise AttributeError(
            f"'{self.__class__.__name__}' object has no attribute '{name}'."
        )

    def replacement_add(self, x, numeric_type=faiss.Float32):
        """Adds vectors to the index.
        The index must be trained before vectors can be added to it.
        The vectors are implicitly numbered in sequence. When `n`
        vectors are added to the index, they are given ids `ntotal`,
        `ntotal + 1`, ..., `ntotal + n - 1`.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        """

        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype=_numeric_to_str(numeric_type))
        if numeric_type == faiss.Float32:
            self.add_c(n, swig_ptr(x))
        else:
            self.add_ex(n, swig_ptr(x), numeric_type)

    def replacement_add_with_ids(self, x, ids, numeric_type=faiss.Float32):
        """Adds vectors with arbitrary ids to the index (not all indexes
        support this).
        The index must be trained before vectors can be added to it.
        Vector `i` is stored in `x[i]` and has id `ids[i]`.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        ids : array_like
            Array if ids of size n. The ids must be of type `int64`.
            Note that `-1` is reserved in result lists to mean "not
            found" so it's better to not use it as an id.
        """
        n, d = x.shape
        assert d == self.d
        assert ids.shape == (n,), "not same nb of vectors as ids"
        x = np.ascontiguousarray(x, dtype=_numeric_to_str(numeric_type))
        ids = np.ascontiguousarray(ids, dtype="int64")
        if numeric_type == faiss.Float32:
            self.add_with_ids_c(n, swig_ptr(x), swig_ptr(ids))
        else:
            self.add_with_ids_ex(n, swig_ptr(x), numeric_type, swig_ptr(ids))

    def replacement_assign(self, x, k, labels=None):
        """Find the k nearest neighbors of the set of vectors x in the index.
        This is the same as the `search` method, but discards the distances.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        k : int
            Number of nearest neighbors.
        labels : array_like, optional
            Labels array to store the results.

        Returns
        -------
        labels: array_like
            Labels of the nearest neighbors, shape (n, k).
            When not enough results are found, the label is set to -1
        """
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")

        if labels is None:
            labels = np.empty((n, k), dtype=np.int64)
        else:
            _check_writable(labels, "labels")
            assert labels.shape == (n, k)

        self.assign_c(n, swig_ptr(x), swig_ptr(labels), k)
        return labels

    def replacement_train(
        self, x, *, numeric_type=faiss.Float32, xq_train=None
    ):
        """Trains the index on a representative set of vectors.
        The index must be trained before vectors can be added to it.
        Optionally accepts numeric_type to specify the type of
        input vectors.
        Optionally accepts a set of training query vectors for
        out-of-distribution training.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate
            for the index. `dtype` must be float32.
        numeric_type : type
            Numeric type of the input vectors.
        xq_train : array_like, optional
            Training query vectors, shape (n_train_q, d) where
            d is appropriate for the index.
            `dtype` must be float32.
        """
        # Prepare training data
        n, d = x.shape
        assert d == self.d
        x = np.require(
            x, dtype=_numeric_to_str(numeric_type), requirements=["C", "A"]
        )

        # Prepare training queries if provided
        n_train_q, train_q = 0, None
        if xq_train is not None:
            if numeric_type != faiss.Float32:
                raise TypeError(
                    "xq_train is only supported for numeric_type faiss.Float32"
                )
            n_train_q, d_train = xq_train.shape
            assert d_train == self.d
            xq_train = np.require(
                xq_train,
                dtype=_numeric_to_str(numeric_type),
                requirements=["C", "A"],
            )
            train_q = swig_ptr(xq_train)

        # Dispatch to train_c / train_with_queries / train_ex
        if numeric_type == faiss.Float32:
            if train_q is not None:
                self.train_with_queries(n, swig_ptr(x), n_train_q, train_q)
            else:
                self.train_c(n, swig_ptr(x))
        else:
            self.train_ex(n, swig_ptr(x), numeric_type)

    def replacement_search(
        self, x, k, *, params=None, D=None, I=None, numeric_type=faiss.Float32
    ):
        """Find the k nearest neighbors of the set of vectors x in the index.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        k : int
            Number of nearest neighbors.
        params : SearchParameters
            Search parameters of the current search (overrides the
            class-level params)
        D : array_like, optional
            Distance array to store the result.
        I : array_like, optional
            Labels array to store the results.

        Returns
        -------
        D : array_like
            Distances of the nearest neighbors, shape (n, k). When
            not enough results are found the label is set to +Inf or
            -Inf.
        I : array_like
            Labels of the nearest neighbors, shape (n, k).
            When not enough results are found, the label is set to -1
        """

        n, d = x.shape
        x = np.ascontiguousarray(x, _numeric_to_str(numeric_type))
        assert d == self.d

        assert k > 0

        if D is None:
            D = np.empty((n, k), dtype=np.float32)
        else:
            _check_writable(D, "D")
            assert D.shape == (n, k)

        if I is None:
            I = np.empty((n, k), dtype=np.int64)
        else:
            _check_writable(I, "I")
            assert I.shape == (n, k)

        if numeric_type == faiss.Float32:
            self.search_c(n, swig_ptr(x), k, swig_ptr(D), swig_ptr(I), params)
        else:
            self.search_ex(
                n,
                swig_ptr(x),
                numeric_type,
                k,
                swig_ptr(D),
                swig_ptr(I),
                params,
            )
        return D, I

    def replacement_search_and_reconstruct(
        self, x, k, *, params=None, D=None, I=None, R=None
    ):
        """Find the k nearest neighbors of the set of vectors x in the index,
        and return an approximation of these vectors.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        k : int
            Number of nearest neighbors.
        params : SearchParameters
            Search parameters of the current search (overrides the
            class-level params)
        D : array_like, optional
            Distance array to store the result.
        I : array_like, optional
            Labels array to store the result.
        R : array_like, optional
            reconstruction array to store

        Returns
        -------
        D : array_like
            Distances of the nearest neighbors, shape (n, k). When
            not enough results are found the label is set to +Inf or
            -Inf.
        I : array_like
            Labels of the nearest neighbors, shape (n, k). When not
            enough results are found, the label is set to -1
        R : array_like
            Approximate (reconstructed) nearest neighbor vectors,
            shape (n, k, d).
        """
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")

        assert k > 0

        if D is None:
            D = np.empty((n, k), dtype=np.float32)
        else:
            _check_writable(D, "D")
            assert D.shape == (n, k)

        if I is None:
            I = np.empty((n, k), dtype=np.int64)
        else:
            _check_writable(I, "I")
            assert I.shape == (n, k)

        if R is None:
            R = np.empty((n, k, d), dtype=np.float32)
        else:
            _check_writable(R, "R")
            assert R.shape == (n, k, d)

        self.search_and_reconstruct_c(
            n, swig_ptr(x), k, swig_ptr(D), swig_ptr(I), swig_ptr(R), params
        )
        return D, I, R

    def replacement_search_and_return_codes(
        self,
        x,
        k,
        *,
        include_listnos=False,
        params=None,
        D=None,
        I=None,
        codes=None,
    ):
        """Find the k nearest neighbors of the set of vectors x in the index,
        and return the codes stored for these vectors

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        k : int
            Number of nearest neighbors.
        params : SearchParameters
            Search parameters of the current search (overrides the
            class-level params)
        include_listnos : bool, optional
            whether to include the list ids in the first bytes of each code
        D : array_like, optional
            Distance array to store the result.
        I : array_like, optional
            Labels array to store the result.
        codes : array_like, optional
            codes array to store

        Returns
        -------
        D : array_like
            Distances of the nearest neighbors, shape (n, k). When
            not enough results are found the label is set to +Inf or
            -Inf.
        I : array_like
            Labels of the nearest neighbors, shape (n, k). When not
            enough results are found, the label is set to -1
        R : array_like
            Approximate (reconstructed) nearest neighbor vectors,
            shape (n, k, d).
        """
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")

        assert k > 0

        if D is None:
            D = np.empty((n, k), dtype=np.float32)
        else:
            _check_writable(D, "D")
            assert D.shape == (n, k)

        if I is None:
            I = np.empty((n, k), dtype=np.int64)
        else:
            _check_writable(I, "I")
            assert I.shape == (n, k)

        code_size_1 = self.code_size
        if include_listnos:
            code_size_1 += self.coarse_code_size()

        if codes is None:
            codes = np.empty((n, k, code_size_1), dtype=np.uint8)
        else:
            _check_writable(codes, "codes")
            assert codes.shape == (n, k, code_size_1)

        self.search_and_return_codes_c(
            n,
            swig_ptr(x),
            k,
            swig_ptr(D),
            swig_ptr(I),
            swig_ptr(codes),
            include_listnos,
            params,
        )
        return D, I, codes

    def replacement_remove_ids(self, x):
        """Remove some ids from the index.
        This is a O(ntotal) operation by default, so could be expensive.

        Parameters
        ----------
        x : array_like or faiss.IDSelector
            Either an IDSelector that returns True for vectors to remove, or a
            list of ids to reomove (1D array of int64). When `x` is a list,
            it is wrapped into an IDSelector.

        Returns
        -------
        n_remove: int
            number of vectors that were removed
        """
        if isinstance(x, IDSelector):
            sel = x
        else:
            assert x.ndim == 1
            index_ivf = try_extract_index_ivf(self)
            x = np.ascontiguousarray(x, dtype="int64")
            if index_ivf and index_ivf.direct_map.type == DirectMap.Hashtable:
                sel = IDSelectorArray(x.size, swig_ptr(x))
            else:
                sel = IDSelectorBatch(x.size, swig_ptr(x))
        return self.remove_ids_c(sel)

    def replacement_reconstruct(self, key, x=None):
        """Approximate reconstruction of one vector from the index.

        Parameters
        ----------
        key : int
            Id of the vector to reconstruct
        x : array_like, optional
            pre-allocated array to store the results

        Returns
        -------
        x : array_like reconstructed vector, size `self.d`, `dtype`=float32
        """
        if x is None:
            x = np.empty(self.d, dtype=np.float32)
        else:
            _check_writable(x, "x")
            assert x.shape == (self.d,)

        self.reconstruct_c(key, swig_ptr(x))
        return x

    def replacement_reconstruct_batch(self, key, x=None):
        """Approximate reconstruction of several vectors from the index.

        Parameters
        ----------
        key : array of ints
            Ids of the vectors to reconstruct
        x : array_like, optional
            pre-allocated array to store the results

        Returns
        -------
        x : array_like
            reconstrcuted vectors, size `len(key), self.d`
        """
        key = np.ascontiguousarray(key, dtype="int64")
        (n,) = key.shape
        if x is None:
            x = np.empty((n, self.d), dtype=np.float32)
        else:
            _check_writable(x, "x")
            assert x.shape == (n, self.d)
        self.reconstruct_batch_c(n, swig_ptr(key), swig_ptr(x))
        return x

    def replacement_reconstruct_n(self, n0=0, ni=-1, x=None):
        """Approximate reconstruction of vectors `n0` ... `n0 + ni - 1`
        from the index.
        Missing vectors trigger an exception.

        Parameters
        ----------
        n0 : int
            Id of the first vector to reconstruct (default 0)
        ni : int
            Number of vectors to reconstruct (-1 = default = ntotal)
        x : array_like, optional
            pre-allocated array to store the results

        Returns
        -------
        x : array_like
            Reconstructed vectors, size (`ni`, `self.d`), `dtype`=float32
        """
        if ni == -1:
            ni = self.ntotal - n0
        if x is None:
            x = np.empty((ni, self.d), dtype=np.float32)
        else:
            _check_writable(x, "x")
            assert x.shape == (ni, self.d)

        self.reconstruct_n_c(n0, ni, swig_ptr(x))
        return x

    def replacement_update_vectors(self, keys, x):
        n = keys.size
        assert keys.shape == (n,)
        assert x.shape == (n, self.d)
        x = np.ascontiguousarray(x, dtype="float32")
        keys = np.ascontiguousarray(keys, dtype="int64")
        self.update_vectors_c(n, swig_ptr(keys), swig_ptr(x))

    # No support passed-in for output buffers
    def replacement_range_search(self, x, thresh, *, params=None):
        """Search vectors that are within a distance of the query vectors.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        thresh : float
            Threshold to select neighbors. All elements within this
            radius are returned, except for maximum inner product
            indexes, where the elements above the threshold are
            returned
        params : SearchParameters
            Search parameters of the current search (overrides the
            class-level params)


        Returns
        -------
        lims: array_like
            Starting index of the results for each query vector, size n+1.
        D : array_like
            Distances of the nearest neighbors, shape `lims[n]`. The
            distances for query i are in `D[lims[i]:lims[i+1]]`.
        I : array_like
            Labels of nearest neighbors, shape `lims[n]`. The labels for query i
            are in `I[lims[i]:lims[i+1]]`.

        """
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")
        thresh = float(thresh)

        res = RangeSearchResult(n)
        self.range_search_c(n, swig_ptr(x), thresh, res, params)
        # get pointers and copy them
        lims = rev_swig_ptr(res.lims, n + 1).copy()
        nd = int(lims[-1])
        D = rev_swig_ptr(res.distances, nd).copy()
        I = rev_swig_ptr(res.labels, nd).copy()
        return lims, D, I

    def replacement_search_preassigned(
        self, x, k, Iq, Dq, *, params=None, D=None, I=None
    ):
        """Find the k nearest neighbors of the set of vectors x in an IVF index,
        with precalculated coarse quantization assignment.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        k : int
            Number of nearest neighbors.
        Dq : array_like, optional
            Distance array to the centroids, size (n, nprobe)
        Iq : array_like, optional
            Nearest centroids, size (n, nprobe)

        params : SearchParameters
            Search parameters of the current search (overrides the
            class-level params)
        D : array_like, optional
            Distance array to store the result.
        I : array_like, optional
            Labels array to store the results.

        Returns
        -------
        D : array_like
            Distances of the nearest neighbors, shape (n, k). When
            not enough results are found the label is set to +Inf or
            -Inf.
        I : array_like
            Labels of the nearest neighbors, shape (n, k).
            When not enough results are found, the label is set to -1
        """
        n, d = x.shape
        x = np.ascontiguousarray(x, dtype="float32")
        assert d == self.d
        assert k > 0

        if D is None:
            D = np.empty((n, k), dtype=np.float32)
        else:
            _check_writable(D, "D")
            assert D.shape == (n, k)

        if I is None:
            I = np.empty((n, k), dtype=np.int64)
        else:
            _check_writable(I, "I")
            assert I.shape == (n, k)

        Iq = np.ascontiguousarray(Iq, dtype="int64")
        assert params is None, "params not supported"
        assert Iq.shape == (n, self.nprobe)

        if Dq is not None:
            Dq = np.ascontiguousarray(Dq, dtype="float32")
            assert Dq.shape == Iq.shape
        else:
            Dq = np.zeros(Iq.shape, dtype="float32")

        self.search_preassigned_c(
            n,
            swig_ptr(x),
            k,
            swig_ptr(Iq),
            swig_ptr(Dq),
            swig_ptr(D),
            swig_ptr(I),
            False,
        )
        return D, I

    def replacement_range_search_preassigned(
        self, x, thresh, Iq, Dq, *, params=None
    ):
        """Search vectors that are within a distance of the query vectors.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        thresh : float
            Threshold to select neighbors. All elements within this
            radius are returned, except for maximum inner product
            indexes, where the elements above the threshold are
            returned
        Iq : array_like, optional
            Nearest centroids, size (n, nprobe)
        Dq : array_like, optional
            Distance array to the centroids, size (n, nprobe)
        params : SearchParameters
            Search parameters of the current search (overrides the
            class-level params)


        Returns
        -------
        lims: array_like
            Starting index of the results for each query vector, size n+1.
        D : array_like
            Distances of the nearest neighbors, shape `lims[n]`. The
            distances for query i are in `D[lims[i]:lims[i+1]]`.
        I : array_like
            Labels of nearest neighbors, shape `lims[n]`. The labels for query i
            are in `I[lims[i]:lims[i+1]]`.

        """
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")

        Iq = np.ascontiguousarray(Iq, dtype="int64")
        assert params is None, "params not supported"
        assert Iq.shape == (n, self.nprobe)

        if Dq is not None:
            Dq = np.ascontiguousarray(Dq, dtype="float32")
            assert Dq.shape == Iq.shape
        else:
            Dq = np.zeros(Iq.shape, dtype="float32")

        thresh = float(thresh)
        res = RangeSearchResult(n)
        self.range_search_preassigned_c(
            n, swig_ptr(x), thresh, swig_ptr(Iq), swig_ptr(Dq), res
        )
        # get pointers and copy them
        lims = rev_swig_ptr(res.lims, n + 1).copy()
        nd = int(lims[-1])
        D = rev_swig_ptr(res.distances, nd).copy()
        I = rev_swig_ptr(res.labels, nd).copy()
        return lims, D, I

    def replacement_sa_encode(self, x, codes=None):
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")
        code_size = self.sa_code_size()

        if codes is None:
            codes = np.empty((n, code_size), dtype=np.uint8)
        else:
            _check_writable(codes, "codes")
            assert codes.shape == (n, code_size)

        self.sa_encode_c(n, swig_ptr(x), swig_ptr(codes))
        return codes

    def replacement_sa_decode(self, codes, x=None):
        n, cs = codes.shape
        assert cs == self.sa_code_size()
        codes = _check_dtype_uint8(codes)

        if x is None:
            x = np.empty((n, self.d), dtype=np.float32)
        else:
            _check_writable(x, "x")
            assert x.shape == (n, self.d)

        self.sa_decode_c(n, swig_ptr(codes), swig_ptr(x))
        return x

    def replacement_add_sa_codes(self, codes, ids=None):
        n, cs = codes.shape
        assert cs == self.sa_code_size()
        codes = _check_dtype_uint8(codes)

        ids_ptr = None
        if ids is not None:
            assert ids.shape == (n,)
            ids = np.ascontiguousarray(ids, dtype="int64")
            ids_ptr = swig_ptr(ids)
        self.add_sa_codes_c(n, swig_ptr(codes), ids_ptr)

    def replacement_permute_entries(self, perm):
        (n,) = perm.shape
        assert n == self.ntotal
        perm = np.ascontiguousarray(perm, dtype="int64")
        self.permute_entries_c(faiss.swig_ptr(perm))

    def replacement_add_level_0_links_from_sample(
        self, x, *, params=None, numeric_type=faiss.Float32
    ):
        """Adds level-0 links so that the HNSW search no longer stops at
        sinks. See IndexHNSW::add_level_0_links_from_sample.
        """
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype=_numeric_to_str(numeric_type))
        if params is None:
            params = faiss.HNSWLevel0LinkParameters()
        return self.add_level_0_links_from_sample_ex(
            n, swig_ptr(x), numeric_type, params
        )

    replace_method(the_class, "add", replacement_add)
    replace_method(the_class, "add_with_ids", replacement_add_with_ids)
    replace_method(the_class, "assign", replacement_assign)
    replace_method(the_class, "train", replacement_train)
    replace_method(the_class, "search", replacement_search)
    replace_method(the_class, "remove_ids", replacement_remove_ids)
    replace_method(the_class, "reconstruct", replacement_reconstruct)
    replace_method(
        the_class, "reconstruct_batch", replacement_reconstruct_batch
    )
    replace_method(the_class, "reconstruct_n", replacement_reconstruct_n)
    replace_method(the_class, "range_search", replacement_range_search)
    replace_method(
        the_class,
        "update_vectors",
        replacement_update_vectors,
        ignore_missing=True,
    )
    replace_method(
        the_class,
        "search_and_reconstruct",
        replacement_search_and_reconstruct,
        ignore_missing=True,
    )
    replace_method(
        the_class,
        "search_and_return_codes",
        replacement_search_and_return_codes,
        ignore_missing=True,
    )

    # these ones are IVF-specific
    replace_method(
        the_class,
        "search_preassigned",
        replacement_search_preassigned,
        ignore_missing=True,
    )
    replace_method(
        the_class,
        "range_search_preassigned",
        replacement_range_search_preassigned,
        ignore_missing=True,
    )
    replace_method(the_class, "sa_encode", replacement_sa_encode)
    replace_method(the_class, "sa_decode", replacement_sa_decode)
    replace_method(the_class, "add_sa_codes", replacement_add_sa_codes)
    replace_method(
        the_class,
        "permute_entries",
        replacement_permute_entries,
        ignore_missing=True,
    )
    replace_method(
        the_class,
        "add_level_0_links_from_sample",
        replacement_add_level_0_links_from_sample,
        ignore_missing=True,
    )

    # Store the original __setattr__ method
    original_setattr = (
        the_class.__setattr__
        if hasattr(the_class, "__setattr__")
        else object.__setattr__
    )

    the_class.__setattr__ = replacement_setattr

    # get/set state for pickle
    # the data is serialized to std::vector -> numpy array -> python bytes
    # so not very efficient for now.

    def index_getstate(self):
        return {"this": faiss.serialize_index(self).tobytes()}

    def index_setstate(self, st):
        index2 = faiss.deserialize_index(
            np.frombuffer(st["this"], dtype="uint8")
        )
        self.this = index2.this

    the_class.__getstate__ = index_getstate
    the_class.__setstate__ = index_setstate


def handle_IndexBinary(the_class):

    def replacement_add(self, x):
        n, d = x.shape
        x = _check_dtype_uint8(x)
        assert d == self.code_size
        self.add_c(n, swig_ptr(x))

    def replacement_add_with_ids(self, x, ids):
        n, d = x.shape
        x = _check_dtype_uint8(x)
        ids = np.ascontiguousarray(ids, dtype="int64")
        assert d == self.code_size
        assert ids.shape == (n,), "not same nb of vectors as ids"
        self.add_with_ids_c(n, swig_ptr(x), swig_ptr(ids))

    def replacement_train(self, x):
        n, d = x.shape
        x = _check_dtype_uint8(x)
        assert d == self.code_size
        self.train_c(n, swig_ptr(x))

    def replacement_reconstruct(self, key):
        x = np.empty(self.code_size, dtype=np.uint8)
        self.reconstruct_c(key, swig_ptr(x))
        return x

    def replacement_reconstruct_n(self, n0=0, ni=-1, x=None):
        if ni == -1:
            ni = self.ntotal - n0
        if x is None:
            x = np.empty((ni, self.code_size), dtype=np.uint8)
        else:
            _check_writable(x, "x")
            assert x.shape == (ni, self.code_size)

        self.reconstruct_n_c(n0, ni, swig_ptr(x))
        return x

    def replacement_add_level_0_links_from_sample(self, x, *, params=None):
        """Adds level-0 links so that the HNSW search no longer stops at
        sinks. See IndexBinaryHNSW::add_level_0_links_from_sample.
        """
        n, d = x.shape
        x = _check_dtype_uint8(x)
        assert d == self.code_size
        if params is None:
            params = faiss.HNSWLevel0LinkParameters()
        return self.add_level_0_links_from_sample_c(n, swig_ptr(x), params)

    def replacement_search(self, x, k, *, params=None):
        x = _check_dtype_uint8(x)
        n, d = x.shape
        assert d == self.code_size
        assert k > 0
        distances = np.empty((n, k), dtype=np.int32)
        labels = np.empty((n, k), dtype=np.int64)
        self.search_c(
            n, swig_ptr(x), k, swig_ptr(distances), swig_ptr(labels), params
        )
        return distances, labels

    def replacement_search_preassigned(self, x, k, Iq, Dq):
        n, d = x.shape
        x = _check_dtype_uint8(x)
        assert d == self.code_size
        assert k > 0

        D = np.empty((n, k), dtype=np.int32)
        I = np.empty((n, k), dtype=np.int64)

        Iq = np.ascontiguousarray(Iq, dtype="int64")
        assert Iq.shape == (n, self.nprobe)

        if Dq is not None:
            Dq = np.ascontiguousarray(Dq, dtype="int32")
            assert Dq.shape == Iq.shape
        else:
            Dq = np.zeros(Iq.shape, dtype="int32")

        self.search_preassigned_c(
            n,
            swig_ptr(x),
            k,
            swig_ptr(Iq),
            swig_ptr(Dq),
            swig_ptr(D),
            swig_ptr(I),
            False,
        )
        return D, I

    def replacement_range_search(self, x, thresh, *, params=None):
        n, d = x.shape
        x = _check_dtype_uint8(x)
        assert d == self.code_size
        res = RangeSearchResult(n)
        self.range_search_c(n, swig_ptr(x), thresh, res, params=params)
        # get pointers and copy them
        lims = rev_swig_ptr(res.lims, n + 1).copy()
        nd = int(lims[-1])
        D = rev_swig_ptr(res.distances, nd).copy()
        I = rev_swig_ptr(res.labels, nd).copy()
        return lims, D, I

    def replacement_range_search_preassigned(
        self, x, thresh, Iq, Dq, *, params=None
    ):
        n, d = x.shape
        x = _check_dtype_uint8(x)
        assert d == self.code_size

        Iq = np.ascontiguousarray(Iq, dtype="int64")
        assert params is None, "params not supported"
        assert Iq.shape == (n, self.nprobe)

        if Dq is not None:
            Dq = np.ascontiguousarray(Dq, dtype="int32")
            assert Dq.shape == Iq.shape
        else:
            Dq = np.zeros(Iq.shape, dtype="int32")

        thresh = int(thresh)
        res = RangeSearchResult(n)
        self.range_search_preassigned_c(
            n, swig_ptr(x), thresh, swig_ptr(Iq), swig_ptr(Dq), res
        )
        # get pointers and copy them
        lims = rev_swig_ptr(res.lims, n + 1).copy()
        nd = int(lims[-1])
        D = rev_swig_ptr(res.distances, nd).copy()
        I = rev_swig_ptr(res.labels, nd).copy()
        return lims, D, I

    def replacement_remove_ids(self, x):
        if isinstance(x, IDSelector):
            sel = x
        else:
            assert x.ndim == 1
            x = np.ascontiguousarray(x, dtype="int64")
            sel = IDSelectorBatch(x.size, swig_ptr(x))
        return self.remove_ids_c(sel)

    def replacement_assign(self, x, k, labels=None):
        """Find the k nearest neighbors of the set of vectors x in the index.
        This is the same as the `search` method, but discards the distances.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be uint8.
        k : int
            Number of nearest neighbors.
        labels : array_like, optional
            Labels array to store the results.

        Returns
        -------
        labels: array_like
            Labels of the nearest neighbors, shape (n, k).
            When not enough results are found, the label is set to -1
        """
        n, d = x.shape
        x = _check_dtype_uint8(x)
        assert d == self.code_size
        assert k > 0

        if labels is None:
            labels = np.empty((n, k), dtype=np.int64)
        else:
            _check_writable(labels, "labels")
            assert labels.shape == (n, k)

        self.assign_c(n, swig_ptr(x), swig_ptr(labels), k)
        return labels

    replace_method(the_class, "add", replacement_add)
    replace_method(the_class, "add_with_ids", replacement_add_with_ids)
    replace_method(the_class, "train", replacement_train)
    replace_method(the_class, "search", replacement_search)
    replace_method(the_class, "assign", replacement_assign)
    replace_method(the_class, "range_search", replacement_range_search)
    replace_method(the_class, "reconstruct", replacement_reconstruct)
    replace_method(the_class, "reconstruct_n", replacement_reconstruct_n)
    replace_method(the_class, "remove_ids", replacement_remove_ids)
    replace_method(
        the_class,
        "search_preassigned",
        replacement_search_preassigned,
        ignore_missing=True,
    )
    replace_method(
        the_class,
        "range_search_preassigned",
        replacement_range_search_preassigned,
        ignore_missing=True,
    )
    replace_method(
        the_class,
        "add_level_0_links_from_sample",
        replacement_add_level_0_links_from_sample,
        ignore_missing=True,
    )


def handle_VectorTransform(the_class):

    def apply_method(self, x):
        n, d = x.shape
        x = np.ascontiguousarray(x, dtype="float32")
        assert d == self.d_in
        y = np.empty((n, self.d_out), dtype=np.float32)
        self.apply_noalloc(n, swig_ptr(x), swig_ptr(y))
        return y

    def replacement_reverse_transform(self, x):
        n, d = x.shape
        x = np.ascontiguousarray(x, dtype="float32")
        assert d == self.d_out
        y = np.empty((n, self.d_in), dtype=np.float32)
        self.reverse_transform_c(n, swig_ptr(x), swig_ptr(y))
        return y

    def replacement_vt_train(self, x):
        n, d = x.shape
        x = np.ascontiguousarray(x, dtype="float32")
        assert d == self.d_in
        self.train_c(n, swig_ptr(x))

    replace_method(the_class, "train", replacement_vt_train)
    # apply is reserved in Python...
    the_class.apply_py = apply_method
    the_class.apply = apply_method
    replace_method(
        the_class, "reverse_transform", replacement_reverse_transform
    )


def handle_AutoTuneCriterion(the_class):
    def replacement_set_groundtruth(self, D, I):
        if D is not None:
            assert I.shape == D.shape
        self.nq, self.gt_nnn = I.shape
        self.set_groundtruth_c(
            self.gt_nnn, swig_ptr(D) if D is not None else None, swig_ptr(I)
        )

    def replacement_evaluate(self, D, I):
        assert I.shape == D.shape
        assert I.shape == (self.nq, self.nnn)
        return self.evaluate_c(swig_ptr(D), swig_ptr(I))

    replace_method(the_class, "set_groundtruth", replacement_set_groundtruth)
    replace_method(the_class, "evaluate", replacement_evaluate)


def handle_ParameterSpace(the_class):
    def replacement_explore(self, index, xq, crit):
        assert xq.shape == (crit.nq, index.d)
        xq = np.ascontiguousarray(xq, dtype="float32")
        ops = OperatingPoints()
        self.explore_c(index, crit.nq, swig_ptr(xq), crit, ops)
        return ops

    replace_method(the_class, "explore", replacement_explore)


def handle_MatrixStats(the_class):
    original_init = the_class.__init__

    def replacement_init(self, m):
        assert len(m.shape) == 2
        m = np.ascontiguousarray(m, dtype="float32")
        original_init(self, m.shape[0], m.shape[1], swig_ptr(m))

    the_class.__init__ = replacement_init


def handle_IOWriter(the_class):
    """add a write_bytes method"""

    def write_bytes(self, b):
        return self(swig_ptr(b), 1, len(b))

    the_class.write_bytes = write_bytes


def handle_IOReader(the_class):
    """add a read_bytes method"""

    def read_bytes(self, totsz):
        buf = bytearray(totsz)
        was_read = self(swig_ptr(buf), 1, len(buf))
        return bytes(buf[:was_read])

    the_class.read_bytes = read_bytes


def handle_IndexRowwiseMinMax(the_class):
    def replacement_train_inplace(self, x):
        """Trains the index on a representative set of vectors inplace.
        The index must be trained before vectors can be added to it.

        This call WILL change the values in the input array, because
        of two scaling procedures being performed inplace.

        Parameters
        ----------
        x : array_like
            Query vectors, shape (n, d) where d is appropriate for the index.
            `dtype` must be float32.
        """
        _check_writable(x, "x")
        n, d = x.shape
        assert d == self.d
        x = np.ascontiguousarray(x, dtype="float32")
        self.train_inplace_c(n, swig_ptr(x))

    replace_method(the_class, "train_inplace", replacement_train_inplace)


def handle_CodePacker(the_class):

    def replacement_pack_1(self, x, offset, block):
        _check_writable(block, "block")
        assert x.shape == (self.code_size,)
        nblock, block_size = block.shape
        assert block_size == self.block_size
        assert 0 <= offset < block_size * self.nvec
        self.pack_1_c(swig_ptr(x), offset, faiss.swig_ptr(block))

    def replacement_unpack_1(self, block, offset):
        nblock, block_size = block.shape
        assert block_size == self.block_size
        assert 0 <= offset < block_size * self.nvec
        x = np.zeros(self.code_size, dtype="uint8")
        self.unpack_1_c(faiss.swig_ptr(block), offset, swig_ptr(x))
        return x

    replace_method(the_class, "pack_1", replacement_pack_1)
    replace_method(the_class, "unpack_1", replacement_unpack_1)


######################################################
# MapLong2Long interface
######################################################


def handle_MapLong2Long(the_class):

    def replacement_map_add(self, keys, vals):
        (n,) = keys.shape
        assert (n,) == vals.shape
        keys = np.ascontiguousarray(keys, dtype="int64")
        vals = np.ascontiguousarray(vals, dtype="int64")
        self.add_c(n, swig_ptr(keys), swig_ptr(vals))

    def replacement_map_search_multiple(self, keys):
        (n,) = keys.shape
        keys = np.ascontiguousarray(keys, dtype="int64")
        vals = np.empty(n, dtype="int64")
        self.search_multiple_c(n, swig_ptr(keys), swig_ptr(vals))
        return vals

    replace_method(the_class, "add", replacement_map_add)
    replace_method(
        the_class, "search_multiple", replacement_map_search_multiple
    )


######################################################
# SearchParameters and related interface
######################################################


def add_to_referenced_objects(self, ref):
    if not hasattr(self, "referenced_objects"):
        self.referenced_objects = [ref]
    else:
        self.referenced_objects.append(ref)


class RememberSwigOwnership:
    """
    SWIG's seattr transfers ownership of SWIG wrapped objects to the class
    (btw this seems to contradict
    https://www.swig.org/Doc1.3/Python.html#Python_nn22
    31.4.2)
    This interferes with how we manage ownership: with the referenced_objects
    table. Therefore, we reset the thisown field in this context manager.
    """

    def __init__(self, obj):
        self.obj = obj

    def __enter__(self):
        if hasattr(self.obj, "thisown"):
            self.old_thisown = self.obj.thisown
        else:
            self.old_thisown = None

    def __exit__(self, *ignored):
        if self.old_thisown is not None:
            self.obj.thisown = self.old_thisown


def handle_SearchParameters(the_class):
    """Protect SearchParameters from leaking SWIG-owned sub-objects assigned
    via either kwargs construction (SearchParametersXX(sel=x)) or bare
    attribute assignment (params.sel = x).
    """
    the_class.original_init = the_class.__init__

    def replacement_init(self, **args):
        self.original_init()
        for k, v in args.items():
            assert hasattr(self, k)
            setattr(self, k, v)

    the_class.__init__ = replacement_init

    # Install __setattr__ once per hierarchy; subclasses inherit via MRO.
    if getattr(the_class, "_protected_setattr", False):
        return
    parent_setattr = the_class.__setattr__

    def replacement_setattr(self, k, v):
        # Per-field ref dict. Reassigning the same field drops the prior
        # ref instead of accumulating, so a long-lived SearchParameters
        # with repeated `params.sel = ...` does not leak.
        if v is not None and hasattr(v, "thisown"):
            if not hasattr(self, "_sp_field_refs"):
                parent_setattr(self, "_sp_field_refs", {})
            with RememberSwigOwnership(v):
                parent_setattr(self, k, v)
            self._sp_field_refs[k] = v
        else:
            parent_setattr(self, k, v)
            if hasattr(self, "_sp_field_refs"):
                self._sp_field_refs.pop(k, None)

    the_class.__setattr__ = replacement_setattr
    the_class._protected_setattr = True


def handle_IDSelectorSubset(the_class, class_owns, force_int64=True):
    the_class.original_init = the_class.__init__

    def replacement_init(self, *args):
        if len(args) == 1:
            # assume it's an array
            (subset,) = args
            if force_int64:
                subset = np.ascontiguousarray(subset, dtype="int64")
            args = (len(subset), faiss.swig_ptr(subset))
            if not class_owns:
                add_to_referenced_objects(self, subset)
        self.original_init(*args)

    the_class.__init__ = replacement_init


def handle_CodeSet(the_class):

    def replacement_insert(self, codes, inserted=None):
        n, d = codes.shape
        assert d == self.d
        codes = np.ascontiguousarray(codes, dtype=np.uint8)

        if inserted is None:
            inserted = np.empty(n, dtype=bool)
        else:
            _check_writable(inserted, "inserted")
            assert inserted.shape == (n,)

        self.insert_c(n, swig_ptr(codes), swig_ptr(inserted))
        return inserted

    replace_method(the_class, "insert", replacement_insert)


######################################################
# Syntactic sugar for NeuralNet classes
######################################################


def handle_Tensor2D(the_class):
    the_class.original_init = the_class.__init__

    def replacement_init(self, *args):
        if len(args) == 1:
            (array,) = args
            n, d = array.shape
            self.original_init(n, d)
            faiss.copy_array_to_vector(
                np.ascontiguousarray(array).ravel(), self.v
            )
        else:
            self.original_init(*args)

    def numpy(self):
        shape = np.zeros(2, dtype=np.int64)
        faiss.memcpy(faiss.swig_ptr(shape), self.shape, shape.nbytes)
        return faiss.vector_to_array(self.v).reshape(shape[0], shape[1])

    the_class.__init__ = replacement_init
    the_class.numpy = numpy


def handle_Embedding(the_class):
    the_class.original_init = the_class.__init__

    def replacement_init(self, *args):
        if len(args) != 1 or args[0].__class__ == the_class:
            self.original_init(*args)
            return
        # assume it's a torch.Embedding
        emb = args[0]
        self.original_init(emb.num_embeddings, emb.embedding_dim)
        self.from_torch(emb)

    def from_torch(self, emb):
        """copy weights from torch.Embedding"""
        assert emb.weight.shape == (self.num_embeddings, self.embedding_dim)
        faiss.copy_array_to_vector(
            np.ascontiguousarray(emb.weight.data).ravel(), self.weight
        )

    def from_array(self, array):
        """copy weights from numpy array"""
        assert array.shape == (self.num_embeddings, self.embedding_dim)
        faiss.copy_array_to_vector(
            np.ascontiguousarray(array).ravel(), self.weight
        )

    the_class.from_array = from_array
    the_class.from_torch = from_torch
    the_class.__init__ = replacement_init


def handle_Linear(the_class):
    the_class.original_init = the_class.__init__

    def replacement_init(self, *args):
        if len(args) != 1 or args[0].__class__ == the_class:
            self.original_init(*args)
            return
        # assume it's a torch.Linear
        linear = args[0]
        bias = linear.bias is not None
        self.original_init(linear.in_features, linear.out_features, bias)
        self.from_torch(linear)

    def from_torch(self, linear):
        """copy weights from torch.Linear"""
        assert linear.weight.shape == (self.out_features, self.in_features)
        faiss.copy_array_to_vector(
            linear.weight.data.numpy().ravel(), self.weight
        )
        if linear.bias is not None:
            assert linear.bias.shape == (self.out_features,)
            faiss.copy_array_to_vector(linear.bias.data.numpy(), self.bias)

    def from_array(self, array, bias=None):
        """copy weights from numpy array"""
        assert array.shape == (self.out_features, self.in_features)
        faiss.copy_array_to_vector(
            np.ascontiguousarray(array).ravel(), self.weight
        )
        if bias is not None:
            assert bias.shape == (self.out_features,)
            faiss.copy_array_to_vector(bias, self.bias)

    the_class.__init__ = replacement_init
    the_class.from_array = from_array
    the_class.from_torch = from_torch


######################################################
# Syntactic sugar for QINCo and QINCoStep
######################################################


def handle_QINCoStep(the_class):
    the_class.original_init = the_class.__init__

    def replacement_init(self, *args):
        if len(args) != 1 or args[0].__class__ == the_class:
            self.original_init(*args)
            return
        step = args[0]
        # assume it's a Torch QINCoStep
        self.original_init(step.d, step.K, step.L, step.h)
        self.from_torch(step)

    def from_torch(self, step):
        """copy weights from torch.QINCoStep"""
        assert (step.d, step.K, step.L, step.h) == (
            self.d,
            self.K,
            self.L,
            self.h,
        )
        self.codebook.from_torch(step.codebook)
        self.MLPconcat.from_torch(step.MLPconcat)

        for l in range(step.L):
            src = step.residual_blocks[l]
            dest = self.get_residual_block(l)
            dest.linear1.from_torch(src[0])
            dest.linear2.from_torch(src[2])

    the_class.__init__ = replacement_init
    the_class.from_torch = from_torch


def handle_QINCo(the_class):
    the_class.original_init = the_class.__init__

    def replacement_init(self, *args):
        if len(args) != 1 or args[0].__class__ == the_class:
            self.original_init(*args)
            return

        # assume it's a Torch QINCo
        qinco = args[0]
        self.original_init(qinco.d, qinco.K, qinco.L, qinco.M, qinco.h)
        self.from_torch(qinco)

    def from_torch(self, qinco):
        """copy weights from torch.QINCo"""
        assert (qinco.d, qinco.K, qinco.L, qinco.M, qinco.h) == (
            self.d,
            self.K,
            self.L,
            self.M,
            self.h,
        )
        self.codebook0.from_torch(qinco.codebook0)
        for m in range(qinco.M - 1):
            self.get_step(m).from_torch(qinco.steps[m])

    the_class.__init__ = replacement_init
    the_class.from_torch = from_torch


def handle_shard_ivf_index_centroids(func):
    def wrapper(*args, **kwargs):
        args = list(args)
        if len(args) > 3 and args[3] is not None:
            args[3] = faiss.PyCallbackShardingFunction(args[3])
        return func(*args, **kwargs)

    return wrapper
