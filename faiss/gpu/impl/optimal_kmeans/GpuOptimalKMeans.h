/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/impl/optimal_kmeans/OptimalKMeans.h>
#include <faiss/impl/optimal_kmeans/OptimalKMeansCompressed.h>

#include <cstdint>
#include <memory>

/** GPU version of the block combination of the optimal k-means
 * (contrib/optimal_kmeans/06_gpu.md). All the tables are in the memory of
 * one GPU; the pointers passed to the functions below are device pointers.
 * Splits are uint64 (n <= 40). */

namespace faiss {
namespace gpu {

class GpuResourcesProvider;
struct GpuOptimalKMeansState;

/** Parameters of the GPU engine (all of them change only the speed). */
struct GpuOptimalKMeansParams {
    /// 0: automatic, 1: every pair dense (no pruning), 2: pruned engine for
    /// every pair that is not skipped
    int mode = 0;
    /// a pair is dense if the sampled fraction of its level-3 nodes that
    /// survive the bound test exceeds dense_rate
    float dense_rate = 0.06f;
    /// blocks with fewer than 2^dense_work_log2 candidates are evaluated
    /// densely (the pruning setup costs more)
    int dense_work_log2 = 34;
    /// guess pass over the block points (leave one point out)
    bool guess_low = true;
    /// guess pass over the context points: at most this many points per
    /// group (needs the context split table)
    int guess_bits_ctx = 64;
    /// scale of the global offsets
    float offset_scale = 1.0f;
    /// test the 9 level-9 descendants of a root before loading its tiles
    bool root9 = true;
    /// split bits held by the 64-bit keys; n > group_bits processes the
    /// pairs by groups of equal high split bits (tests use small values)
    int group_bits = 32;

    GpuOptimalKMeansParams() {}
};

/// shared memory per block needed by the combination kernels
size_t gpu_optimal_kmeans_shared_bytes();

/** Whether the GPU can run the combination kernels: they need
 * gpu_optimal_kmeans_shared_bytes() of shared memory per block (85 KB:
 * compute capability 8.0 or later). The other functions of this file run on
 * any GPU. */
bool gpu_optimal_kmeans_supported(int device);

/** Block combinations on one GPU (same semantics as
 * optimal_kmeans_combine_block). The work is enqueued on the default
 * stream of the device in the resources; the object can be reused for many
 * blocks, but by one thread at a time. */
struct GpuOptimalKMeansCombiner {
    GpuOptimalKMeansCombiner(
            GpuResourcesProvider* prov,
            int device,
            int L_max,
            int n_max,
            const GpuOptimalKMeansParams& params = GpuOptimalKMeansParams());
    ~GpuOptimalKMeansCombiner();

    /** Combine the block s_hi of A and B into (acc_cost, acc_split).
     *
     * @param A, B       device tables of 2^n entries
     * @param ctx_split  optional device split table of the whole output
     *                   (2^n entries): the blocks s_hi ^ (1 << j), j bit of
     *                   s_hi, must be final; used for the context guesses
     * @param acc_cost   device, 2^L entries, in/out
     * @param acc_split  device, 2^L entries, in/out
     */
    void combine_block(
            int n,
            int L,
            uint64_t s_hi,
            const float* A,
            const float* B,
            bool sym,
            const uint64_t* ctx_split,
            float* acc_cost,
            uint64_t* acc_split);

    /** Streaming combination of one block (07_compressed.md): the input
     * blocks are given per pair, in device memory, instead of whole tables:
     *
     *     block_begin(n, L, s_hi, sym, acc_cost, acc_split);
     *     block_pairs(...);   // one or several batches
     *     block_end();
     *
     * Every pair (l_hi, r_hi) of s_hi must be given once (sym: l_hi < r_hi,
     * plus (0, 0) for s_hi = 0). The guess pass only uses the candidates of
     * the first batch. Same result as combine_block. */
    void block_begin(
            int n,
            int L,
            uint64_t s_hi,
            bool sym,
            float* acc_cost,
            uint64_t* acc_split);

    /** A batch of pairs.
     *
     * @param l_hi, r_hi      host arrays of npairs upper divisions of s_hi
     * @param slots           device array of blocks of 2^L floats
     * @param a_slot, b_slot  host arrays: the A block of pair i is
     *                        slots + a_slot[i] * 2^L, its B block
     *                        slots + b_slot[i] * 2^L
     * The blocks must stay unchanged until the work is done (stream order).
     */
    void block_pairs(
            size_t npairs,
            const uint64_t* l_hi,
            const uint64_t* r_hi,
            const float* slots,
            const int32_t* a_slot,
            const int32_t* b_slot);

    void block_end();

    /// add the counters of the blocks combined so far (synchronizes)
    void get_stats(OptimalKMeansStats* stats, bool reset = true);

    /// synchronize with the work enqueued so far
    void synchronize();

    GpuOptimalKMeansParams params;
    int device;
    std::shared_ptr<GpuOptimalKMeansState> state;
};

/** T1 of the 2^L groups (blk << L) | z, written to out (device), computed
 * on the GPU with the double operations of OptimalKMeansCost1, so the
 * result is the same as on the CPU. */
void gpu_optimal_kmeans_cost1(
        GpuResourcesProvider* prov,
        int device,
        const OptimalKMeansCost1& gen,
        int L,
        uint64_t blk,
        float* out);

struct GpuOptimalKMeansBlockLoaderState;

/** Input blocks of 2^L entries generated on the GPU (07_compressed.md):
 * T1, or a block of a compressed level decoded with the same operations as
 * optimal_kmeans_decode_block. The work is enqueued
 * on the default stream of the device in the resources. */
struct GpuOptimalKMeansBlockLoader {
    GpuOptimalKMeansBlockLoader(
            GpuResourcesProvider* prov,
            int device,
            const OptimalKMeansCost1& t1,
            int L);
    ~GpuOptimalKMeansBlockLoader();

    /// T1 of the 2^L groups (blk << L) | z into out (device)
    void cost1_block(uint64_t blk, float* out);

    /// decoded block s of the level into out (device, 2^L floats)
    void decode_block(
            const OptimalKMeansCompressedLevel& level,
            uint64_t s,
            float* out);

    int device;
    int L;
    std::shared_ptr<GpuOptimalKMeansBlockLoaderState> state;
};

} // namespace gpu
} // namespace faiss
