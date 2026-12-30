# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""HNSW search with a selector: recall and QPS with and without
SearchParametersHNSW.two_hop_filtering, on SIFT1M and one search thread."""

import time

import faiss
import numpy as np

try:
    from faiss.contrib.datasets_fb import DatasetSIFT1M
except ImportError:
    from faiss.contrib.datasets import DatasetSIFT1M

k = 10
ncluster = 20

ds = DatasetSIFT1M()
xb = ds.get_database()
xq = ds.get_queries()[:1000]
nq = len(xq)

index = faiss.IndexHNSWFlat(ds.d, 16)
index.hnsw.efConstruction = 100
index.add(xb)
exact = faiss.IndexFlatL2(ds.d)
exact.add(xb)

nt = faiss.omp_get_max_threads()


def evaluate(name, masks, mask_no):
    """query i is searched with the filter masks[mask_no[i]]"""
    sels = [
        faiss.IDSelectorBitmap(np.packbits(mask, bitorder="little"))
        for mask in masks
    ]
    gt = np.empty((nq, k), dtype="int64")
    for m in np.unique(mask_no):
        params = faiss.SearchParameters(sel=sels[m])
        _, gt[mask_no == m] = exact.search(xq[mask_no == m], k, params=params)

    faiss.omp_set_num_threads(1)
    for two_hop_filtering in False, True:
        for efSearch in 10, 20, 40, 80, 160, 320, 640:
            params = [
                faiss.SearchParametersHNSW(
                    sel=sel,
                    efSearch=efSearch,
                    two_hop_filtering=two_hop_filtering,
                )
                for sel in sels
            ]
            I = np.empty((nq, k), dtype="int64")
            t0 = time.time()
            for i in range(nq):
                _, I[i : i + 1] = index.search(
                    xq[i : i + 1], k, params=params[mask_no[i]]
                )
            qps = nq / (time.time() - t0)
            recall = faiss.eval_intersection(I, gt) / gt.size
            print(
                f"{name:16s} two_hop_filtering={two_hop_filtering!s:5s} "
                f"{efSearch=:<4d} {recall=:.4f} {qps=:.0f}"
            )
    faiss.omp_set_num_threads(nt)


rs = np.random.RandomState(123)
for selectivity in 0.5, 0.2, 0.1, 0.05, 0.01:
    mask = rs.rand(len(xb)) < selectivity
    evaluate(f"random {selectivity}", [mask], np.zeros(nq, dtype=int))

# filters that are correlated with the vectors: one cluster is accepted, the
# nearest to the query or one at a medium distance
km = faiss.Kmeans(ds.d, ncluster)
km.train(xb)
_, assign = km.index.search(xb, 1)
_, ranked = km.index.search(xq, ncluster)
masks = [assign.ravel() == c for c in range(ncluster)]
evaluate("near cluster", masks, ranked[:, 0])
evaluate("distant cluster", masks, ranked[:, ncluster // 2])
