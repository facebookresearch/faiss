/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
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

struct EmeansParameters {
    /// passes over the training set, may be fractional
    double nepochs = 5;
    EmeansBatchLaw batch_law = EmeansBatchLaw::AUTO;
    /// batch size; 0 = chosen by batch_law
    size_t batch_size = 0;
    /// initial EMA step; 0 = chosen by the step law from the batch size
    double alpha0 = 0;
    /// < 0: centroids cheap to remove move to split the clusters with the
    /// longest axes (cost-based revival); 0: no revival; > 0: clusters whose
    /// mass is below this fraction of the mean move to split heavy clusters
    double unused_threshold = -1;
    /// train() samples at most max_points_per_centroid * k rows; 0 = all rows
    int max_points_per_centroid = 0;
    /// seeds all random draws
    int64_t seed = 1234;
    bool verbose = false;
    /// assign by inner product with the unit centroids, return unit centroids
    bool spherical = false;
    /// train() returns each row's label from the last pass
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

/** E-means clustering (mini-batch k-means with EMA updates), C++ port of
 * NumpyEmeans (faiss/contrib/e_means) with the same settings.
 *
 * train() runs the whole loop. A caller that streams the data calls begin(),
 * then accumulate() and update() for each batch of the recipe, end_epoch()
 * after each pass, and finalize().
 */
struct Emeans : EmeansParameters {
    size_t d; ///< dimension of the vectors
    size_t k; ///< number of centroids

    /// final centroids (k * d), set by finalize()
    std::vector<float> centroids;
    /// labels of the last pass of train() (n, -1 for rows it skipped), if
    /// capture_assignments
    std::vector<int64_t> assignments;
    /// one entry per pass; time_search stays 0
    std::vector<ClusteringIterationStats> iteration_stats;
    EmeansRecipe recipe;
    size_t n_splits = 0; ///< number of revived centroids

    // Training state, between begin() and finalize().
    size_t n = 0;                      ///< training rows
    std::vector<float> positions;      ///< EMA centroids (k * d)
    std::vector<float> usage;          ///< EMA masses (k)
    std::vector<float> unit_positions; ///< spherical: unit centroids (k * d)
    std::vector<float> batch_stats;    ///< batch sums | counts (k * (d + 1))
    std::vector<double> wide_stats;    ///< batch_stats in FP64, batches > 2^24
    double batch_objective = 0;        ///< error of the batch so far
    size_t pending_rows = 0;           ///< rows in the batch so far
    std::vector<double> pass_counts;   ///< counts of the current pass (k)
    std::vector<double> pass_sums;     ///< sums of the last pass (k * d)
    double objective = 0;              ///< error of the current pass
    size_t step = 0;                   ///< updates so far
    size_t epoch = 0;                  ///< current pass
    size_t epoch_rows_done = 0;        ///< rows updated in the current pass
    size_t splits_before = 0;          ///< n_splits at the start of the pass
    double t0 = 0;                     ///< begin() time, in ms

    // Revival state. removal_stats rows are [U | R]: the EMAs of the Oja
    // long-axis sums p y and of the removal cost (sum of d2 - d1 over the
    // cluster's rows); batch_removal holds their batch sums.
    std::vector<float> removal_stats; ///< k * (d + 1)
    std::vector<float> batch_removal; ///< k * (d + 1)
    std::vector<float> axes;          ///< unit long axes (k * d)
    RandomGenerator split_rng;        ///< draws of the mass-based revival

    // Closing handover of train(): for each centroid, how many last-pass
    // rows were assigned when it was last revived (-1: never); each split's
    // (donor, rows assigned before it, revived centroid).
    std::vector<int64_t> moved_at;
    std::vector<std::array<int64_t, 3>> split_events;

    Emeans(int d, int k, const EmeansParameters& params = {});

    /** Train on n vectors.
     *
     * @param x               training vectors, size n * d
     * @param init_centroids  initial centroids (k * d), or nullptr to draw k
     *                        random rows of x (needs n >= k)
     */
    void train(idx_t n, const float* x, const float* init_centroids = nullptr);

    /** Train on n vectors stored as numeric_type (Float32 or Float16).
     *
     * Float16 rows are widened in bounded chunks without materializing an
     * n * d float32 copy. On finite float16 inputs, results are bit-identical
     * to train() on the widened float32 vectors; non-finite float16 values
     * anywhere in x are rejected upfront (matching Clustering::train_ex).
     *
     * @param x               training vectors, size n * d elements of
     *                        numeric_type
     * @param numeric_type    Float32 or Float16 (other types throw)
     * @param init_centroids  initial centroids (k * d floats), or nullptr to
     *                        draw k random rows of x (needs n >= k)
     */
    void train_ex(
            idx_t n,
            const void* x,
            NumericType numeric_type,
            const float* init_centroids = nullptr);

    /** Train on n vectors encoded with codec.
     *
     * Rows are gathered and decoded in bounded chunks via codec->sa_decode().
     * For deterministic, row-wise, batch-size-independent codecs on finite
     * decoded vectors, results are bit-identical to train() on the decoded
     * float32 vectors.
     *
     * @param x               encoded training vectors, size n *
     *                        codec->sa_code_size() bytes
     * @param codec           trained codec with codec->d == d (must not be
     *                        null)
     * @param init_centroids  initial centroids (k * d floats), or nullptr to
     *                        draw k random rows of x (needs n >= k)
     */
    void train_encoded(
            idx_t n,
            const uint8_t* x,
            const Index* codec,
            const float* init_centroids = nullptr);

    /// Start a caller-driven run on n training rows from init_centroids
    /// (k * d, not null).
    /// Unlike train(), it ends without the closing handover.
    void begin(idx_t n, const float* init_centroids);

    /** Assign rows of the next batch to the current centroids and add them
     * to the batch statistics. A batch may come in several calls, up to its
     * remaining rows.
     *
     * @param labels  output nearest centroid of each row (size n), or nullptr
     */
    void accumulate(idx_t n, const float* x, int64_t* labels = nullptr);

    /// Apply the batch once it is complete (the last batch of a pass may be
    /// shorter than recipe.batch_size).
    void update();

    /// End a pass once all its batches are applied.
    void end_epoch();

    /// After the last pass: each centroid becomes the mean of the rows that
    /// pass assigned to it (unchanged if none); frees the training state.
    void finalize();

    /** Nearest final centroid of each vector.
     *
     * @param distances  output squared L2 distances (inner products if
     *                   spherical), size n
     * @param labels     output centroid ids, size n
     */
    void assign(idx_t n, const float* x, float* distances, int64_t* labels)
            const;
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
void train_emeans_centroids(
        Emeans& em,
        idx_t n,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec);

} // namespace emeans_detail
#endif

} // namespace faiss
