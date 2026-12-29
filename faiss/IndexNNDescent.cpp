/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/IndexNNDescent.h>

#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <memory>

#include <faiss/IndexFlat.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/NSG.h>
#include <faiss/impl/VisitedTable.h>

namespace faiss {

/**************************************************************
 * IndexNNDescent implementation
 **************************************************************/

IndexNNDescent::IndexNNDescent(int d_in, int K, MetricType metric)
        : Index(d_in, metric) {
    nndescent.K = K;
    nndescent.d = d_in;
    nndescent.max_rounds = 10;
    nndescent.seed = 2021;
}

IndexNNDescent::IndexNNDescent(Index* storage_in, int K)
        : IndexNNDescent(storage_in->d, K, storage_in->metric_type) {
    storage = storage_in;
}

IndexNNDescent::~IndexNNDescent() {
    if (own_fields) {
        delete storage;
    }
}

void IndexNNDescent::train(idx_t n, const float* x) {
    FAISS_THROW_IF_NOT_MSG(
            storage,
            "Please use IndexNNDescentFlat (or variants) "
            "instead of IndexNNDescent directly");
    // nndescent structure does not require training
    storage->train(n, x);
    is_trained = true;
}

void IndexNNDescent::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    FAISS_THROW_IF_MSG(params, "search params not supported for this index");
    FAISS_THROW_IF_NOT_MSG(
            storage,
            "Please use IndexNNDescentFlat (or variants) "
            "instead of IndexNNDescent directly");
    if (verbose) {
        printf("Parameters: k=%" PRId64 ", search_L=%d\n",
               k,
               nndescent.search_L);
    }

    idx_t check_period =
            InterruptCallback::get_period_hint(d * nndescent.search_L);

    for (idx_t i0 = 0; i0 < n; i0 += check_period) {
        idx_t i1 = std::min(i0 + check_period, n);

        std::exception_ptr ex;
        std::atomic<bool> interrupt{false};
#pragma omp parallel
        {
            std::unique_ptr<DistanceComputer> dis;
            std::unique_ptr<VisitedTable> vt;
            try {
                vt = VisitedTable::create(ntotal);
                dis.reset(nsg::storage_distance_computer(storage));
            } catch (...) {
                omp_capture_exception(ex, [&] { interrupt = true; });
            }

#pragma omp for
            for (idx_t i = i0; i < i1; i++) {
                if (interrupt.load(std::memory_order_relaxed)) {
                    continue;
                }
                try {
                    idx_t* idxi = labels + i * k;
                    float* simi = distances + i * k;
                    dis->set_query(x + i * d);

                    nndescent.search(
                            *dis, static_cast<int>(k), idxi, simi, *vt);
                } catch (...) {
                    omp_capture_exception(ex, [&] { interrupt = true; });
                }
            }
        }
        omp_rethrow_if_exception(ex);
        InterruptCallback::check();
    }

    if (is_similarity_metric(metric_type)) {
        // we need to revert the negated distances
        for (idx_t i = 0; i < k * n; i++) {
            distances[i] = -distances[i];
        }
    }
}

void IndexNNDescent::add(idx_t n, const float* x) {
    FAISS_THROW_IF_NOT_MSG(
            storage,
            "Please use IndexNNDescentFlat (or variants) "
            "instead of IndexNNDescent directly");
    FAISS_THROW_IF_NOT(is_trained);

    if (ntotal != 0) {
        fprintf(stderr,
                "WARNING NNDescent does not support dynamic insertions,"
                "multiple insertions would lead to re-building the index");
    }

    // IndexPreTransform::reconstruct reverses the transform, but the distances
    // are those of the transformed vectors
    const Index* base = storage;
    while (auto* pt = dynamic_cast<const IndexPreTransform*>(base)) {
        base = pt->index;
    }

    // check everything before the storage changes
    nndescent.check_params();
    const idx_t new_ntotal = storage->ntotal + n;
    FAISS_THROW_IF_NOT_FMT(
            new_ntotal > nndescent.K,
            "IndexNNDescent: need more than K = %d vectors",
            nndescent.K);
    // the search indexes the graph with int
    FAISS_THROW_IF_NOT_MSG(
            new_ntotal * nndescent.K < (idx_t(1) << 31),
            "IndexNNDescent: ntotal * K must be < 2^31");

    storage->add(n, x);
    ntotal = storage->ntotal;
    nndescent.reset();
    DeterministicNNDescent builder = nndescent;
    builder.verbose = verbose;
    const bool exact = dynamic_cast<const IndexFlat*>(base) &&
            (metric_type == METRIC_L2 || metric_type == METRIC_INNER_PRODUCT);
    if (builder.R == 0 && !exact) {
        // slower distances: fewer reverse neighbors give the same search recall
        builder.R = builder.K;
    }
    builder.build(*base);
    // the search needs only the ids
    nndescent.ids = std::move(builder.ids);
    nndescent.n = ntotal;
}

void IndexNNDescent::reset() {
    nndescent.reset();
    FAISS_THROW_IF_NOT_MSG(
            storage,
            "Please use IndexNNDescentFlat (or variants) "
            "instead of IndexNNDescent directly");
    storage->reset();
    ntotal = 0;
}

void IndexNNDescent::reconstruct(idx_t key, float* recons) const {
    FAISS_THROW_IF_NOT_MSG(
            storage,
            "Please use IndexNNDescentFlat (or variants) "
            "instead of IndexNNDescent directly");
    storage->reconstruct(key, recons);
}

/**************************************************************
 * IndexNNDescentFlat implementation
 **************************************************************/

IndexNNDescentFlat::IndexNNDescentFlat() {
    is_trained = true;
}

IndexNNDescentFlat::IndexNNDescentFlat(int d_in, int M, MetricType metric)
        : IndexNNDescent(new IndexFlat(d_in, metric), M) {
    own_fields = true;
    is_trained = true;
}

} // namespace faiss
