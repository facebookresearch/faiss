# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import numpy as np
import faiss

from faiss.contrib.inspect_tools import get_invlist_sizes


def add_preassigned(index_ivf, x, a, ids=None):
    """
    Add elements to an IVF index, where the assignment is already computed
    """
    n, d = x.shape
    assert a.shape == (n,)
    if isinstance(index_ivf, faiss.IndexBinaryIVF):
        d *= 8
    assert d == index_ivf.d
    if ids is not None:
        assert ids.shape == (n,)
        ids = faiss.swig_ptr(ids)
    index_ivf.add_core(n, faiss.swig_ptr(x), ids, faiss.swig_ptr(a))


def search_preassigned(index_ivf, xq, k, list_nos, coarse_dis=None):
    """
    Perform a search in the IVF index, with predefined lists to search into.
    Supports indexes with pretransforms (as opposed to the
    IndexIVF.search_preassigned, that cannot be applied with pretransform).
    """
    if isinstance(index_ivf, faiss.IndexPreTransform):
        assert index_ivf.chain.size() == 1, "chain must have only one component"
        transform = faiss.downcast_VectorTransform(index_ivf.chain.at(0))
        xq = transform.apply(xq)
        index_ivf = faiss.downcast_index(index_ivf.index)
    n, d = xq.shape
    if isinstance(index_ivf, faiss.IndexBinaryIVF):
        d *= 8

    assert d == index_ivf.d
    assert list_nos.shape == (n, index_ivf.nprobe)

    # the coarse distances enter the result for some indexes (eg. IVFPQ,
    # IVF with inner product), so compute them if they are not provided
    if coarse_dis is None:
        coarse_dis = _coarse_distances(index_ivf, xq, list_nos)
    else:
        assert coarse_dis.shape == (n, index_ivf.nprobe)

    return index_ivf.search_preassigned(xq, k, list_nos, coarse_dis)


def range_search_preassigned(index_ivf, x, radius, list_nos, coarse_dis=None):
    """
    Perform a range search in the IVF index, with predefined lists to
    search into
    """
    n, d = x.shape
    if isinstance(index_ivf, faiss.IndexBinaryIVF):
        d *= 8

    assert d == index_ivf.d
    assert list_nos.shape == (n, index_ivf.nprobe)

    # see search_preassigned
    if coarse_dis is None:
        coarse_dis = _coarse_distances(index_ivf, x, list_nos)
    else:
        assert coarse_dis.shape == (n, index_ivf.nprobe)

    res = faiss.RangeSearchResult(n)
    sp = faiss.swig_ptr

    index_ivf.range_search_preassigned_c(
        n, sp(x), radius, sp(list_nos), sp(coarse_dis), res
    )
    # get pointers and copy them
    lims = faiss.rev_swig_ptr(res.lims, n + 1).copy()
    num_results = int(lims[-1])
    dist = faiss.rev_swig_ptr(res.distances, num_results).copy()
    indices = faiss.rev_swig_ptr(res.labels, num_results).copy()
    return lims, dist, indices


def replace_ivf_quantizer(index_ivf, new_quantizer):
    """replace the IVF quantizer with a flat quantizer and return the
    old quantizer"""
    if new_quantizer.ntotal == 0:
        centroids = index_ivf.quantizer.reconstruct_n()
        new_quantizer.train(centroids)
        new_quantizer.add(centroids)
    else:
        assert new_quantizer.ntotal == index_ivf.nlist

    # cleanly dealloc old quantizer
    old_own = index_ivf.own_fields
    index_ivf.own_fields = False
    old_quantizer = faiss.downcast_index(index_ivf.quantizer)
    old_quantizer.this.own(old_own)
    index_ivf.quantizer = new_quantizer

    if hasattr(index_ivf, "referenced_objects"):
        index_ivf.referenced_objects.append(new_quantizer)
    else:
        index_ivf.referenced_objects = [new_quantizer]
    return old_quantizer


def permute_invlists(index_ivf, perm):
    """Apply some permutation to the inverted lists, and modify the quantizer
    entries accordingly.
    Perm is an array of size nlist, where old_index = perm[new_index]
    """
    # extract_index_ivf returns an IndexIVF, whatever the actual type is
    index_ivf = faiss.downcast_index(index_ivf)
    (nlist,) = perm.shape
    assert index_ivf.nlist == nlist
    quantizer = faiss.downcast_index(index_ivf.quantizer)
    assert quantizer.ntotal == index_ivf.nlist
    perm = np.ascontiguousarray(perm, dtype="int64")

    # just make sure it's a permutation...
    bc = np.bincount(perm, minlength=nlist)
    assert np.all(bc == np.ones(nlist, dtype=int))

    # check this before the quantizer is modified
    invlists = faiss.downcast_InvertedLists(index_ivf.invlists)
    assert isinstance(invlists, faiss.ArrayInvertedLists)

    # handle quantizer
    quantizer.permute_entries(perm)

    # handle inverted lists
    invlists.permute_invlists(faiss.swig_ptr(perm))

    # handle the other data indexed by list number
    if isinstance(index_ivf, faiss.IndexIVFPQ):
        if index_ivf.use_precomputed_table > 0:
            index_ivf.precompute_table()
    if isinstance(index_ivf, faiss.IndexIVFSpectralHash):
        if index_ivf.trained.size() > 0:  # one row of thresholds per list
            trained = faiss.vector_to_array(index_ivf.trained)
            trained = trained.reshape(-1, index_ivf.nbit)
            trained[:nlist] = trained[perm]
            faiss.copy_array_to_vector(trained.ravel(), index_ivf.trained)

    # rebuild the direct map (does nothing if there is none)
    direct_map_type = index_ivf.direct_map.type
    index_ivf.set_direct_map_type(faiss.DirectMap.NoMap)
    index_ivf.set_direct_map_type(direct_map_type)


def sort_invlists_by_size(index_ivf):
    invlist_sizes = get_invlist_sizes(index_ivf.invlists)
    perm = np.argsort(invlist_sizes)
    permute_invlists(index_ivf, perm)


def _coarse_distances(index_ivf, x, list_nos):
    """Distances between x and the centroids of list_nos, as a search in the
    coarse quantizer returns them."""
    n, nprobe = list_nos.shape
    if isinstance(index_ivf, faiss.IndexBinaryIVF):
        return np.zeros((n, nprobe), dtype="int32")
    quantizer = index_ivf.quantizer
    centroids = quantizer.reconstruct_n(0, quantizer.ntotal)
    x = np.ascontiguousarray(x, dtype="float32")
    list_nos = np.ascontiguousarray(list_nos, dtype="int64")
    dis = np.empty((n, nprobe), dtype="float32")
    if quantizer.metric_type == faiss.METRIC_INNER_PRODUCT:
        by_idx = faiss.fvec_inner_products_by_idx
    else:
        by_idx = faiss.fvec_L2sqr_by_idx
    sp = faiss.swig_ptr
    by_idx(sp(dis), sp(x), sp(centroids), sp(list_nos), x.shape[1], n, nprobe)
    return dis
