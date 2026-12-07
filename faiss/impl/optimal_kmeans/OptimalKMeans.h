/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

/** Exact k-means by dynamic programming over the subsets of the points.
 *
 * The Python driver is contrib/optimal_kmeans (documentation: README.md
 * there). A group of n <= 40 points is an n-bit integer S (bit b set if point
 * b is in the group). A cost table has 2^n float32 entries indexed by the
 * group. Splits (the A part of the best division of a group) are uint64.
 */

namespace faiss {

/** Single-cluster costs T1[S] of all the groups of n points.
 *
 * T1[S] = float(s2 - sg / |S|) with s2 = sum of |x_b|^2 and sg = |sum of x_b|^2
 * over the points b of S, both accumulated in double with a fixed order of
 * operations (see 01_reference.md), so that the NumPy, C++ and CUDA tables
 * are the same. T1[0] = 0.
 */
struct OptimalKMeansCost1 {
    int n = 0;
    /// Gram matrix of the points in double (n x n, row-major)
    std::vector<double> gram;

    OptimalKMeansCost1() = default;

    /// @param x  points, size (n, d)
    OptimalKMeansCost1(int n, int d, const float* x);

    /// T1 of one group
    float entry(uint64_t S) const;

    /** out[i - lo] = T1[i] for lo <= i < hi.
     * Aligned power-of-two pieces cost O(1) per entry. */
    void range(uint64_t lo, uint64_t hi, float* out) const;

    /// recursion of range() over the nbits low points
    void range_rec(
            int nbits,
            uint64_t i,
            int ns,
            double s2,
            double sg,
            const double* cross,
            float* out) const;
};

/** Parameters of a combination (see the chapters of the documentation). */
struct OptimalKMeansCombineParams {
    /// skip the candidates that cannot win (03_pruned.md)
    bool pruned = false;
    /// guess pass: leave out each of the guess_bits highest points of a group
    int guess_bits = 3;
    /// ... guess_bits_ctx instead for the blocks with >= 2 context points
    /// when their context is given (OptimalKMeansBlockCombiner::set_context)
    int guess_bits_ctx = 2;
    /// a pair is evaluated densely if the sampled fraction of its candidates
    /// that are below the accumulator exceeds dense_rate (>= 1: never)
    double dense_rate = 0.3;
    /// level-4 nodes sampled per pair to measure that fraction
    int samples = 32;
    /// rebuild the region trees after 2^(Lp - rebuild_shift) updates
    int rebuild_shift = 3;
    /// outputs are processed by regions of 2^region_level entries (rounded
    /// down to a multiple of 4); 0: the whole block is one region
    int region_level = 0;
    /// expected number of threads that run the items of a block
    int nthreads_hint = 1;

    OptimalKMeansCombineParams() {}
};

/** Counters of the combination of one or several blocks. */
struct OptimalKMeansStats {
    uint64_t pairs_total = 0;          ///< upper divisions processed
    uint64_t candidates_total = 0;     ///< 3^L per pair
    uint64_t candidates_evaluated = 0; ///< by the dense and bottom tests
    uint64_t entries_improved = 0;     ///< accumulator entries changed
    // pruning (03_pruned.md)
    uint64_t pairs_skipped = 0;    ///< removed by the pair test (or mirrored)
    uint64_t pairs_dense = 0;      ///< evaluated without pruning
    uint64_t pairs_pruned = 0;     ///< evaluated with the depth-first search
    uint64_t guess_candidates = 0; ///< candidates of the guess pass
    uint64_t guess_improved = 0;   ///< accumulator updates of the guess pass
    uint64_t nodes_tested = 0;     ///< nodes of the search that were tested
    uint64_t nodes_kept = 0;       ///< ... and not skipped
    uint64_t bottom_nodes = 0;     ///< level-4 nodes evaluated
    uint64_t bottom_passes = 0;    ///< their candidates <= accumulator
    uint64_t items = 0;            ///< work items
    // GPU engine (06_gpu.md)
    uint64_t roots_tested = 0; ///< pruned engine: roots (level 11) tested
    uint64_t roots_kept = 0;   ///< ... and kept
    uint64_t leaf_hits = 0;    ///< level-3 candidates <= threshold
    uint64_t samples = 0;      ///< nodes sampled to classify the pairs
    uint64_t samples_kept = 0; ///< ... that survived the bound test

    void reset();
    void add(const OptimalKMeansStats& other);
};

/** Combine the block s_hi of two cost tables into its accumulator.
 *
 * The block holds the 2^L groups S = (s_hi << L) | z. A pair (l_hi, r_hi)
 * with l_hi | r_hi = s_hi, l_hi & r_hi = 0 fixes the context points of the
 * divisions; its 3^L candidates are (L, S ^ L) with L = (l_hi << L) | x,
 * x subset of z. On return, for every z:
 *
 *     (acc_cost[z], acc_split[z]) = lexicographic minimum of the entry value
 *         and of (A[L] + B[S ^ L], L) over all candidates of all pairs
 *
 * (float32 sums rounded to nearest; smallest cost, then smallest split).
 *
 * @param n          number of points (n <= 40)
 * @param L          block bits (1 <= L <= n); L = n: the whole table
 * @param s_hi       block number, < 2^(n - L)
 * @param A, B       cost tables of 2^n entries (only the blocks that are
 *                   sub-groups of s_hi are read)
 * @param sym        A and B are the same table (may skip mirrored candidates)
 * @param acc_cost   in/out, 2^L entries
 * @param acc_split  in/out, 2^L entries (full n-bit splits)
 */
void optimal_kmeans_combine_block(
        int n,
        int L,
        uint64_t s_hi,
        const float* A,
        const float* B,
        bool sym,
        float* acc_cost,
        uint64_t* acc_split,
        const OptimalKMeansCombineParams& params,
        OptimalKMeansStats* stats = nullptr);

/** The combination of one block, in steps, so that the work items can be run
 * by several threads (05_threads.md). Usage:
 *
 *     c->setup();
 *     while (std::size_t n = c->next_phase()) {
 *         c->run_items(i0, i1, stats) for ranges covering [0, n), or
 *         c->run_pending_items(stats), from one or several threads at the
 *         same time
 *     }
 *     c->finish(stats);
 *
 * The items of a phase can run in any order; a phase must be finished before
 * next_phase() is called. The stats objects passed to concurrent calls must
 * be different. */
struct OptimalKMeansBlockCombiner {
    /** Optional, before setup(): the split table of the whole output
     * (2^n entries). For each context point b of the block, the entries of
     * the block s_hi ^ (1 << (b - L)) must be final; they are used as
     * guesses. */
    virtual void set_context(const uint64_t* split) = 0;
    /// guess pass, offsets, trees, list of pairs
    virtual void setup() = 0;
    /// start the next phase, return its number of items (0: done)
    virtual std::size_t next_phase() = 0;
    /// run the items [i0, i1) of the current phase
    virtual void run_items(
            std::size_t i0,
            std::size_t i1,
            OptimalKMeansStats* stats = nullptr) = 0;
    /** run the items of the current phase that no other call has claimed
     * (items are claimed one by one, from an atomic counter), until there
     * are none left. Several threads can call it at the same time; do not
     * mix with run_items in the same phase. Returns the number of items
     * run. */
    virtual std::size_t run_pending_items(
            OptimalKMeansStats* stats = nullptr) = 0;
    /// add the counters of the setup and of the result to stats
    virtual void finish(OptimalKMeansStats* stats = nullptr) = 0;
    virtual ~OptimalKMeansBlockCombiner() {}
};

/** Engine for the block combination (same arguments as
 * optimal_kmeans_combine_block, which it implements); the arrays must stay
 * valid until finish(). The caller owns the returned object. The kernels
 * are those of the current SIMD level of Faiss (SIMDConfig, 04_simd.md). */
OptimalKMeansBlockCombiner* optimal_kmeans_block_combiner(
        int n,
        int L,
        uint64_t s_hi,
        const float* A,
        const float* B,
        bool sym,
        float* acc_cost,
        uint64_t* acc_split,
        const OptimalKMeansCombineParams& params);

/** Combine two whole tables: C[S], split[S] for all 2^n groups (the block
 * combination with L = n, starting from (+inf, 0)). */
void optimal_kmeans_combine(
        int n,
        const float* A,
        const float* B,
        bool sym,
        float* C,
        uint64_t* split,
        const OptimalKMeansCombineParams& params,
        OptimalKMeansStats* stats = nullptr);

/** Row of the full set U = 2^n - 1, restricted to lo <= L < hi:
 * the lexicographic minimum of (A[L] + B[U ^ L], L), merged into
 * (*cost, *split). Used for the last combination, by chunks.
 * @param A  entries lo..hi-1 of the first table (A[0] is entry lo), so that
 *           a chunk of T1 can be generated just before the call
 * @param B  the whole second table */
void optimal_kmeans_full_set_row(
        int n,
        const float* A,
        const float* B,
        uint64_t lo,
        uint64_t hi,
        float* cost,
        uint64_t* split);

} // namespace faiss
