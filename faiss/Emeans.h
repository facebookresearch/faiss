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

#include <faiss/EmeansBase.h>

namespace faiss {

struct EmeansParameters : EmeansCommonParameters {
    /// passes over the training set, may be fractional
    double nepochs = 5;
    /// < 0: centroids cheap to remove move to split the clusters with the
    /// longest axes (cost-based revival); 0: no revival; > 0: clusters whose
    /// mass is below this fraction of the mean move to split heavy clusters
    double unused_threshold = -1;
    /// assign by inner product with the unit centroids, return unit centroids
    bool spherical = false;
};

/** E-means clustering (mini-batch k-means with EMA updates), C++ port of
 * NumpyEmeans (faiss/contrib/e_means) with the same settings.
 *
 * train() runs the whole loop. A caller that streams the data calls begin(),
 * then accumulate() and update() for each batch of the recipe, end_epoch()
 * after each pass, and finalize().
 */
struct Emeans : EmeansParameters, EmeansBase {
    EmeansRecipe recipe;

    // Training state, between begin() and finalize().
    size_t n = 0;                      ///< training rows
    std::vector<float> unit_positions; ///< spherical: unit centroids (k * d)
    std::vector<float> batch_stats;    ///< batch sums | counts (k * (d + 1))
    std::vector<double> wide_stats;    ///< batch_stats in FP64, batches > 2^24
    double batch_objective = 0;        ///< error of the batch so far
    size_t pending_rows = 0;           ///< rows in the batch so far
    std::vector<double> pass_sums;     ///< sums of the last pass (k * d)
    size_t epoch_rows_done = 0;        ///< rows updated in the current pass

    // Revival state. removal_stats rows are [U | R]: the EMAs of the Oja
    // long-axis sums p y and of the removal cost (sum of d2 - d1 over the
    // cluster's rows); batch_removal holds their batch sums.
    std::vector<float> removal_stats; ///< k * (d + 1)
    std::vector<float> batch_removal; ///< k * (d + 1)
    std::vector<float> axes;          ///< unit long axes (k * d)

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

    void train_rows(
            size_t n,
            const detail::EmeansRowSource& rows,
            const float* init_centroids,
            std::vector<int64_t>& labels) override;
};

} // namespace faiss
