/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#pragma once

#include <vector>

#include <faiss/IndexFlat.h>

namespace faiss {

struct DistanceComputer;
struct VisitedTable;

/// The KNN graph of IndexNNDescent, with its build and search parameters.
struct NNDescent {
    explicit NNDescent(int d, int K);

    void search(
            DistanceComputer& qdis,
            int topk,
            idx_t* indices,
            float* dists,
            VisitedTable& vt) const;

    void reset();

    bool has_built = false;

    int iter = 10;          // maximum number of rounds of the build
    int search_L = 0;       // size of candidate pool in searching
    int random_seed = 2021; // random seed for generators

    int K; // K in KNN graph
    int d; // dimensions

    int ntotal = 0;

    std::vector<int> final_graph;
};

/** A random-access index with an NNDescent graph for search.
 * add() builds the graph with DeterministicNNDescent, from the K, iter and
 * random_seed of nndescent.
 */
struct IndexNNDescent : Index {
    // the link structure
    NNDescent nndescent;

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
