# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Benchmark the C++ `faiss.Emeans` against the Python `NumpyEmeans`, Lloyd's
k-means (`faiss.Kmeans`) and `faiss.SuperKmeans` on an .fvecs file whose last
10,000 vectors are held out. Reports the training time and the mean squared
error of the final centroids on the training and held-out vectors.

Example:
    python bench_emeans.py /path/to/sift_base.fvecs --k 4096
"""

import argparse
import time
from functools import partial

import faiss
from datasets import fvecs_read
from faiss.contrib.e_means import NumpyEmeans

NHELDOUT = 10_000


def mse(x, centroids):
    return faiss.knn(x, centroids, 1)[0].mean()


def train_cpp(x, k, nepochs):
    return faiss.Emeans(x.shape[1], k, nepochs=nepochs).train(x)[0]


def train_python(x, k, nepochs):
    return NumpyEmeans(x.shape[1], k, nepochs=nepochs).train(x)[0]


def train_kmeans(kmeans_class, x, k, niter):
    # all rows, as e-means
    kmeans = kmeans_class(
        x.shape[1], k, niter=niter, max_points_per_centroid=len(x))
    kmeans.train(x)
    return kmeans.centroids


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("fvecs")
    ap.add_argument("--k", type=int, default=1024)
    ap.add_argument("--nepochs", type=float, default=3)
    ap.add_argument("--niter", type=int, default=25)
    args = ap.parse_args()

    x = fvecs_read(args.fvecs)
    xt, xh = x[:-NHELDOUT], x[-NHELDOUT:]
    print(f"n={len(xt)} d={x.shape[1]} k={args.k} nepochs={args.nepochs} "
          f"niter={args.niter} threads={faiss.omp_get_max_threads()}")

    for method, train, budget in [
        ("cpp", train_cpp, args.nepochs),
        ("python", train_python, args.nepochs),
        ("lloyd", partial(train_kmeans, faiss.Kmeans), args.niter),
        ("superkmeans", partial(train_kmeans, faiss.SuperKmeans), args.niter),
    ]:
        t0 = time.perf_counter()
        centroids = train(xt, args.k, budget)
        seconds = time.perf_counter() - t0
        print(f"{method:11s} {seconds:8.2f} s  "
              f"train MSE {mse(xt, centroids):.6g}  "
              f"held-out MSE {mse(xh, centroids):.6g}", flush=True)


if __name__ == "__main__":
    main()
