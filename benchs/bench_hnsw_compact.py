# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Measure HNSW memory, Recall@10 and QPS before and after L0 compaction.

Run from the directory containing data/ with a build exposing compact_level0().
Use a fresh process for each RSS measurement, for example
python benchs/bench_hnsw_compact.py sift1M --M 32 --storage SQ8 --rss

Pass --index-dir to save each graph before compaction and reuse it on later
runs. Use a separate directory for each version of the dataset.
"""

import argparse
import sys
import time
from pathlib import Path

import faiss
import numpy as np
from faiss.contrib import datasets
from faiss.contrib.evaluation import knn_intersection_measure


def load(name, need_base=True):
    ds = datasets.dataset_from_name(name)
    # Also accept the ANN-Benchmarks packaging of GIST.
    gist = Path(datasets.dataset_basedir) / "gist-960-euclidean.hdf5"
    if name == "gist1M" and gist.exists():
        import h5py

        with h5py.File(gist, "r") as f:
            return (
                f["train"][:] if need_base else None,
                f["test"][:],
                f["neighbors"][:, :10],
                faiss.METRIC_L2,
            )
    metric = {"L2": faiss.METRIC_L2, "IP": faiss.METRIC_INNER_PRODUCT}[
        ds.metric
    ]
    xb = ds.get_database() if need_base else None
    xq = ds.get_queries()
    try:
        gt = ds.get_groundtruth(k=10)
    except FileNotFoundError:
        if xb is None:
            xb = ds.get_database()
        gt = faiss.knn(xq, xb, 10, metric=metric)[1]
    return xb, xq, gt, metric


def storage_bytes(index):
    # Logical payload, excluding allocator overhead and temporary buffers.
    h = index.hnsw
    neighbors = h.neighbors.size() * np.dtype("int32").itemsize
    offsets = h.offsets.size() * np.dtype("uintp").itemsize
    levels = h.levels.size() * np.dtype("int32").itemsize
    storage = faiss.downcast_index(index.storage)
    codes = storage.codes.size()
    if isinstance(storage, faiss.IndexScalarQuantizer):
        codes += storage.sq.trained.size() * np.dtype("float32").itemsize
    return neighbors, codes + neighbors + offsets + levels


def saved(before, after):
    diff = before - after
    return f"{diff / 1e6:.2f} ({diff / before:.2%})"


def measure_search(index, xq, runs):
    # Warm up the same query batch on each layout before timing search only.
    distances, ids = index.search(xq, 10)
    rates = []
    for _ in range(runs):
        start = time.perf_counter()
        index.search(xq, 10)
        rates.append(len(xq) / (time.perf_counter() - start))
    print("QPS samples:", *(round(q) for q in rates), file=sys.stderr)
    return distances, ids, np.median(rates)


def run(name, m, storage, args):
    path = None
    if args.index_dir:
        path = (
            args.index_dir
            / f"{name}-{m}-{args.ef_construction}-{storage}.index"
        )
    cached = path is not None and path.exists()
    xb, xq, gt, metric = load(name, need_base=not cached)
    if cached:
        index = faiss.read_index(str(path))
    else:
        index = faiss.index_factory(xb.shape[1], f"HNSW{m},{storage}", metric)
        index.hnsw.efConstruction = args.ef_construction
        if not index.is_trained:
            index.train(xb)
        index.add(xb)
        if path is not None:
            faiss.write_index(index, str(path))
    del xb
    index.hnsw.efSearch = args.ef_search
    d0, i0, qps0 = measure_search(index, xq, args.runs)
    n0, b0 = storage_bytes(index)
    rss = ""
    if args.rss:
        import psutil

        process = psutil.Process()
        rss0 = process.memory_info().rss
    index.compact_level0()
    if args.rss:
        rss1 = process.memory_info().rss
        rss = f" {rss0/1e6:.2f} → {rss1/1e6:.2f} | {saved(rss0, rss1)} |"
    n1, b1 = storage_bytes(index)
    d1, i1, qps1 = measure_search(index, xq, args.runs)
    if i0.tobytes() != i1.tobytes() or d0.tobytes() != d1.tobytes():
        raise RuntimeError(
            f"{name} {storage} M={m}: top-10 IDs or distances changed"
        )
    if not index.hnsw.compact_l0 or b0 - b1 != n0 - n1 or n1 > n0:
        raise RuntimeError("Unexpected change in index storage")
    r0 = knn_intersection_measure(i0, gt)
    r1 = knn_intersection_measure(i1, gt)
    print(
        f"| {name} | {index.ntotal:,} × {index.d} | {storage} | {m} "
        f"| {index.hnsw.efConstruction} | {r0:.2%} → {r1:.2%} "
        f"| {qps0:,.0f} → {qps1:,.0f} ({qps1/qps0 - 1:+.2%}) "
        f"| {1 - n1/n0:.2%} | {saved(b0, b1)} |{rss}",
        flush=True,
    )
    print(
        f"{name} {storage} M={m}: {len(xq):,} identical top-10 queries",
        file=sys.stderr,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", nargs="*", default=["sift1M"])
    parser.add_argument("--M", type=int, nargs="+", default=[16, 32])
    parser.add_argument(
        "--storage",
        nargs="+",
        choices=["Flat", "SQ8"],
        default=["Flat", "SQ8"],
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        help="Save and reuse indexes before compaction",
    )
    parser.add_argument("--ef-construction", type=int, default=64)
    parser.add_argument("--ef-search", type=int, default=64)
    parser.add_argument(
        "--runs", type=int, default=7, help="Timed query batches per layout"
    )
    parser.add_argument(
        "--rss",
        action="store_true",
        help="Include process RSS in the table (requires psutil)",
    )
    args = parser.parse_args()
    if min(*args.M, args.ef_construction, args.ef_search, args.runs) < 1:
        parser.error("M, efConstruction, efSearch and runs must be positive")
    if args.index_dir:
        args.index_dir.mkdir(parents=True, exist_ok=True)
    header = (
        "| Dataset | Vectors × dim | Storage | M | efConstruction "
        "| Recall@10 before → after | QPS before → after (change) "
        "| Neighbor reduction | Index saved (MB) |"
    )
    if args.rss:
        header += " RSS before → after (MB) | RSS saved (MB) |"
    print(header)
    print("|---|" + "---:|" * (header.count("|") - 2))
    for name in args.datasets:
        for m in args.M:
            for storage in args.storage:
                run(name, m, storage, args)
