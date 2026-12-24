/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/IndexNNDescent.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <memory>
#include <random>

#include <faiss/IndexFlat.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/DeterministicNNDescent.h>
#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/NSG.h>
#include <faiss/impl/VisitedTable.h>

namespace faiss {

/**************************************************************
 * NNDescent implementation
 **************************************************************/

namespace {

struct Neighbor {
    int id;
    float distance;
    bool flag; // not expanded yet

    bool operator<(const Neighbor& other) const {
        return distance < other.distance;
    }
};

/// size distinct random ids of [0, N)
std::vector<int> random_ids(int seed, int size, int N) {
    FAISS_THROW_IF_NOT_FMT(
            size > 0 && size <= N,
            "NNDescent: max(search_L, k) = %d must be in [1, ntotal = %d]",
            size,
            N);
    std::mt19937 rng(seed);
    std::vector<int> ids(size);
    for (int& id : ids) {
        id = size == N ? 0 : rng() % (N - size);
    }
    std::sort(ids.begin(), ids.end());
    for (int i = 1; i < size; ++i) {
        ids[i] = std::max(ids[i], ids[i - 1] + 1);
    }
    const int off = rng() % N;
    for (int& id : ids) {
        id = (id + off) % N;
    }
    return ids;
}

} // namespace

NNDescent::NNDescent(int d_in, int K_in) : K(K_in), d(d_in) {}

void NNDescent::search(
        DistanceComputer& qdis,
        int topk,
        idx_t* indices,
        float* dists,
        VisitedTable& vt) const {
    FAISS_THROW_IF_NOT_MSG(has_built, "The index is not build yet.");
    const int L = std::max(search_L, topk);

    // the L best nodes so far, by distance, from L random nodes
    std::vector<Neighbor> pool;
    pool.reserve(L);
    for (int id : random_ids(random_seed, L, ntotal)) {
        vt.set(id);
        pool.push_back({id, qdis(id), true});
    }
    std::sort(pool.begin(), pool.end());

    // expand the nearest node that is not expanded, until there is none
    int k = 0;
    while (k < L) {
        int next = k + 1;
        if (pool[k].flag) {
            pool[k].flag = false;
            const int* neighbors = final_graph.data() + size_t(pool[k].id) * K;
            for (int m = 0; m < K; ++m) {
                const int id = neighbors[m];
                if (vt.get(id)) {
                    continue;
                }
                vt.set(id);
                const Neighbor nn = {id, qdis(id), true};
                if (nn.distance >= pool.back().distance) {
                    continue;
                }
                pool.pop_back();
                const auto pos = pool.insert(
                        std::upper_bound(pool.begin(), pool.end(), nn), nn);
                next = std::min(next, int(pos - pool.begin()));
            }
        }
        k = next;
    }
    for (int i = 0; i < topk; i++) {
        indices[i] = pool[i].id;
        dists[i] = pool[i].distance;
    }
    vt.advance();
}

void NNDescent::reset() {
    has_built = false;
    ntotal = 0;
    final_graph.clear();
}

/**************************************************************
 * IndexNNDescent implementation
 **************************************************************/

IndexNNDescent::IndexNNDescent(int d_in, int K, MetricType metric)
        : Index(d_in, metric),
          nndescent(d_in, K),
          own_fields(false),
          storage(nullptr) {}

IndexNNDescent::IndexNNDescent(Index* storage_in, int K)
        : Index(storage_in->d, storage_in->metric_type),
          nndescent(storage_in->d, K),
          own_fields(false),
          storage(storage_in) {}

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

    DeterministicNNDescent builder;
    builder.K = nndescent.K;
    builder.max_rounds = nndescent.iter;
    builder.seed = nndescent.random_seed;
    builder.verbose = verbose;
    const bool exact = dynamic_cast<const IndexFlat*>(storage) &&
            (metric_type == METRIC_L2 || metric_type == METRIC_INNER_PRODUCT);
    if (!exact) {
        // slower distances: fewer reverse neighbors give the same search recall
        builder.R = nndescent.K;
    }

    // check everything before the storage changes
    builder.check_params();
    const idx_t new_ntotal = storage->ntotal + n;
    FAISS_THROW_IF_NOT_FMT(
            new_ntotal > nndescent.K,
            "IndexNNDescent: need more than K = %d vectors",
            nndescent.K);
    // NNDescent::search indexes final_graph with int
    FAISS_THROW_IF_NOT_MSG(
            new_ntotal * nndescent.K < (idx_t(1) << 31),
            "IndexNNDescent: ntotal * K must be < 2^31");

    nndescent.has_built = false; // until the new graph is complete
    storage->add(n, x);
    ntotal = storage->ntotal;
    builder.build(*storage);
    nndescent.final_graph = std::move(builder.ids);
    nndescent.ntotal = static_cast<int>(ntotal);
    nndescent.has_built = true;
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
