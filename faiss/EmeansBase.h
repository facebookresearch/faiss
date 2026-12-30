/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstdint>
#include <vector>

#include <faiss/Clustering.h>
#include <faiss/utils/random.h>

namespace faiss {

enum class EmeansBatchLaw {
    AUTO,       ///< QUALITY at d <= 16, THROUGHPUT above
    THROUGHPUT, ///< fewer, larger batches: faster training
    QUALITY,    ///< batches about 8 times smaller: lower error
};

struct EmeansCommonParameters {
    EmeansBatchLaw batch_law = EmeansBatchLaw::AUTO;
    /// batch size; 0 = chosen by batch_law
    size_t batch_size = 0;
    /// initial EMA step; 0 = chosen by the step law from the batch size
    double alpha0 = 0;
    /// train() samples at most max_points_per_centroid * k rows; 0 = all rows
    int max_points_per_centroid = 0;
    /// seeds all random draws
    int64_t seed = 1234;
    bool verbose = false;
    /// train() fills assignments
    bool capture_assignments = true;
    /// max rows decoded per codec->sa_decode() call in train_encoded();
    /// must be > 0 when using a codec
    size_t decode_block_size = 32768;
};

/// Training plan, set by begin().
struct EmeansRecipe {
    size_t batch_size = 0;
    double alpha0 = 0;
    /// rows of each pass: nepochs = 2.3 gives {n, 0.3 n, n}; below 1 pass,
    /// {nepochs * n}
    std::vector<size_t> epoch_rows;
    size_t total_steps = 0;
};

namespace detail {
struct EmeansRowSource;
} // namespace detail

/// Results, training state and steps shared by the e-means classes; it holds
/// no settings, so the steps take them as arguments.
struct EmeansBase {
    size_t d; ///< dimension of the vectors
    size_t k; ///< number of centroids

    /// final centroids (k * d), set by finalize()
    std::vector<float> centroids;
    /// labels of train() (n, -1 for rows it skipped), if capture_assignments
    std::vector<int64_t> assignments;
    /// one entry per pass; time_search stays 0
    std::vector<ClusteringIterationStats> iteration_stats;
    size_t n_splits = 0; ///< number of revived centroids

    // Training state, between begin() and finalize().
    std::vector<float> positions;    ///< EMA centroids (k * d)
    std::vector<float> usage;        ///< EMA masses (k)
    std::vector<double> pass_counts; ///< counts of the current pass (k)
    double objective = 0;            ///< error of the current pass
    size_t step = 0;                 ///< updates so far
    size_t epoch = 0;                ///< current pass
    size_t splits_before = 0;        ///< n_splits at the start of the pass
    double t0 = 0;                   ///< begin() time, in ms
    RandomGenerator split_rng;       ///< draws of the mass-based revival

    EmeansBase(int d, int k);
    virtual ~EmeansBase() = default;

    /// train() on all n rows; labels gets one label per row if
    /// capture_assignments, else is left empty
    virtual void train_rows(
            size_t n,
            const detail::EmeansRowSource& rows,
            const float* init_centroids,
            std::vector<int64_t>& labels) = 0;

    /** Body of train(), train_ex() and train_encoded(): the checks of the
     * input, the max_points_per_centroid sampling and the draw of the initial
     * centroids around train_rows(). x holds n rows of numeric_type (Float32
     * or Float16), or of codec->sa_code_size() bytes if codec is not null.
     * Without export_assignments, assignments is left empty. */
    void train_sampled(
            const EmeansCommonParameters& p,
            idx_t n,
            const uint8_t* x,
            NumericType numeric_type,
            const Index* codec,
            const float* init_centroids,
            bool export_assignments = true);

    /// Shared part of begin()
    void start_training(int64_t seed, const float* init_centroids);

    void start_pass();

    /// Move min(nreceivers, donors.size()) donors, drawn without replacement
    /// in proportion to usage, to the front of donors; returns their number.
    size_t draw_donors(std::vector<int64_t>& donors, size_t nreceivers);

    /// Append the stats of the pass that ends, over rows rows, and move to
    /// the next pass.
    ClusteringIterationStats end_pass(double rows);

    void free_training_state();
};

#ifndef SWIG
namespace emeans_detail {

/** Train e-means centroids without exporting the full-input assignments vector.
 *
 * Used by IndexIVF, which only consumes em.centroids: closing handover still
 * runs on the sampled subset when em.capture_assignments is true, producing
 * bit-identical centroids to train_ex() / train_encoded() while avoiding the
 * O(n) em.assignments allocation. Leaves em.assignments empty.
 */
template <class Em>
void train_emeans_centroids(
        Em& em,
        idx_t n,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec) {
    em.train_sampled(em, n, x, numeric_type, codec, nullptr, false);
}

} // namespace emeans_detail
#endif

} // namespace faiss
