# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Single-thread QPS and recall@10 of a multi-bit RaBitQ index.

Prints one JSON line per operating point (nprobe for IVF, efSearch for HNSW).
Run the same command with each build to compare builds.

With the default OpenMP build, the queries go in one call on one OpenMP
thread. With the OpenMP mock, each call searches one query on the calling
thread, as a service that manages its own threads does. --per_call changes
the number of queries per call.

Example:
    bench_rabitq_multibit --db bigann1M --factory HR,IVF4096,RaBitQ6 \\
        --indexfile /tmp/bigann1M.HR_IVF4096_RaBitQ6.index --params 4,16,64
"""

import argparse
import json
import os
import time

import faiss
import numpy as np

try:
    from faiss.contrib.datasets_fb import dataset_from_name
except ImportError:
    from faiss.contrib.datasets import dataset_from_name


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--db", default="bigann1M")
    parser.add_argument("--factory", default="HR,RaBitQ6")
    parser.add_argument(
        "--indexfile", default="", help="read the index here, or build it"
    )
    parser.add_argument("--maxtrain", type=int, default=500_000)
    parser.add_argument("--nq", type=int, default=0, help="0: all queries")
    parser.add_argument(
        "--params",
        default="",
        help="comma-separated nprobe (IVF) or efSearch (HNSW) values; "
        "default: the value of the index",
    )
    parser.add_argument("--qb", type=int, default=-1, help="-1: index default")
    parser.add_argument(
        "--int8_full_distance",
        action="store_true",
        help="compute the full distances with an int8 query",
    )
    parser.add_argument(
        "--per_call",
        type=int,
        default=-1,
        help="queries per search call; -1: all with OpenMP, 1 with the mock",
    )
    parser.add_argument("--tag", default="")
    return parser.parse_args()


def get_index(args, ds):
    if args.indexfile and os.path.exists(args.indexfile):
        return faiss.read_index(args.indexfile)
    index = faiss.index_factory(ds.d, args.factory)
    t0 = time.time()
    index.train(ds.get_train(maxtrain=args.maxtrain))
    index.add(ds.get_database())
    print(json.dumps({"build_seconds": time.time() - t0}), flush=True)
    if args.indexfile:
        faiss.write_index(index, args.indexfile)
    return index


def configure(index, param, args):
    """Sets the search options on the RaBitQ index under the transforms.
    Returns the nprobe (IVF) or efSearch (HNSW) of the search, which param
    replaces when it is not None."""
    if isinstance(index, faiss.IndexPreTransform):
        index = faiss.downcast_index(index.index)
    rabitq = index
    used = param
    if isinstance(index, faiss.IndexIVF):
        if param is not None:
            index.nprobe = param
        used = index.nprobe
    elif isinstance(index, faiss.IndexHNSW):
        if param is not None:
            index.hnsw.efSearch = param
        used = index.hnsw.efSearch
        rabitq = faiss.downcast_index(index.storage)
    if args.qb >= 0:
        rabitq.qb = args.qb
    if args.int8_full_distance:
        rabitq.int8_full_distance = True
    return used


def search(index, xq, k, per_call):
    nq = len(xq)
    D = np.empty((nq, k), dtype="float32")
    I = np.empty((nq, k), dtype="int64")
    t0 = time.perf_counter()
    c0 = time.thread_time()
    for i0 in range(0, nq, per_call):
        n = min(per_call, nq - i0)
        index.search_c(
            n,
            faiss.swig_ptr(xq[i0:]),
            k,
            faiss.swig_ptr(D[i0:]),
            faiss.swig_ptr(I[i0:]),
        )
    return I, time.perf_counter() - t0, time.thread_time() - c0


def main():
    args = parse_args()
    ds = dataset_from_name(args.db)
    index = get_index(args, ds)
    # check_openmp() sets the number of threads, so call it before the
    # single-thread setting.
    openmp = faiss.check_openmp()
    faiss.omp_set_num_threads(1)
    xq = ds.get_queries()
    if args.nq > 0:
        xq = xq[: args.nq]
    xq = np.ascontiguousarray(xq, dtype="float32")
    k = 10
    gt = ds.get_groundtruth(k)[: len(xq)]
    params = [int(p) for p in args.params.split(",")] if args.params else [None]
    per_call = args.per_call
    if per_call < 0:
        per_call = len(xq) if openmp else 1
    for param in params:
        param = configure(index, param, args)
        I, seconds, cpu_seconds = search(index, xq, k, per_call)
        recall = faiss.eval_intersection(I, gt) / gt.size
        row = {
            "tag": args.tag,
            "db": args.db,
            "factory": args.factory,
            "param": param,
            "int8_full_distance": args.int8_full_distance,
            "openmp": openmp,
            "threads": faiss.omp_get_max_threads(),
            "nq": len(xq),
            "per_call": per_call,
            "recall": recall,
            "qps": len(xq) / seconds,
            "qps_cpu": len(xq) / cpu_seconds,
        }
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
