/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#pragma once

#include <faiss/IndexFlat.h>
#include <faiss/impl/DeterministicNNDescent.h>

namespace faiss {

/** A random-access index with an NNDescent graph for search.
 * add() builds the graph. nndescent has the parameters of the build and of the
 * search; of its graph, it keeps only n, d and ids. If R is 0, add() uses R = K
 * for storage other than IndexFlat and metrics other than L2 and inner product.
 */
struct IndexNNDescent : Index {
    // the link structure
    DeterministicNNDescent nndescent;

    // the sequential storage
    bool own_fields = false;
    Index* storage = nullptr;

    explicit IndexNNDescent(
            int d = 0,
            int K = 32,
            MetricType metric = METRIC_L2);
    explicit IndexNNDescent(Index* storage, int K = 32);

    ~IndexNNDescent() override;

    void add(idx_t n, const float* x) override;

    /// Trains the storage if needed
    void train(idx_t n, const float* x) override;

    /// entry point for search
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void reconstruct(idx_t key, float* recons) const override;

    void reset() override;
};

/** Flat index topped with with a NNDescent structure to access elements
 *  more efficiently.
 */

struct IndexNNDescentFlat : IndexNNDescent {
    IndexNNDescentFlat();
    IndexNNDescentFlat(int d, int K, MetricType metric = METRIC_L2);
};

} // namespace faiss
