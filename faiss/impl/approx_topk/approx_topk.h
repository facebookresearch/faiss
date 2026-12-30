/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Approximate top-k search using bucketed heaps with SIMD acceleration.
//
// HeapWithBuckets<C, NBUCKETS, N> splits n elements into NBUCKETS buckets,
// tracks the top-N per bucket using SIMD, then merges into a regular heap.
// This trades a small accuracy loss for significant speedup.
//
// The core idea is the following.
// Say we need to find beam_size indices with the minimal distance
// values. It is done via heap (priority_queue) using the following
// pseudocode:
//
//   def baseline():
//     distances = np.empty([beam_size * n], dtype=float)
//     indices = np.empty([beam_size * n], dtype=int)
//
//     heap = Heap(max_heap_size=beam_size)
//
//     for i in range(0, beam_size * n):
//         heap.push(distances[i], indices[i])
//
// Basically, this is what heap_addn() function from utils/Heap.h does.
//
// The following scheme can be used for approximate beam search.
// Say, we need to find elements with min distance.
// Basically, we split n elements of every beam into NBUCKETS buckets
// and track the index with the minimal distance for every bucket.
// This can be effectively SIMD-ed and significantly lowers the number
// of operations, but yields approximate results for beam_size >= 2.
//
//  def approximate_v1():
//    distances = np.empty([beam_size * n], dtype=float)
//    indices = np.empty([beam_size * n], dtype=int)
//
//    heap = Heap(max_heap_size=beam_size)
//
//    for beam in range(0, beam_size):
//      # The value of 32 is just an example.
//      # The value may be varied: the larger the value is,
//      #  the slower and the more precise vs baseline beam search is
//      NBUCKETS = 32
//
//     local_min_distances = [HUGE_VALF] * NBUCKETS
//     local_min_indices = [0] * NBUCKETS
//
//      for i in range(0, n / NBUCKETS):
//        for j in range(0, NBUCKETS):
//          idx = beam * n + i * NBUCKETS + j
//          if distances[idx] < local_min_distances[j]:
//            local_min_distances[j] = distances[idx]
//            local_min_indices[j] = indices[idx]
//
//    for j in range(0, NBUCKETS):
//      heap.push(local_min_distances[j], local_min_indices[j])
//
// The accuracy can be improved by tracking min-2 elements for every
// bucket. Such a min-2 implementation with NBUCKETS buckets provides
// better accuracy than top-1 implementation with 2 * NBUCKETS buckets.
// Min-3 is also doable. One can use min-N approach, but I'm not sure
// whether min-4 and above are practical, because of the lack of SIMD
// registers (unless AVX-512 version is used).
//
// C++ template for top-N implementation is provided. The code
// assumes that indices[idx] == idx. One can write a code that lifts
// such an assumption easily.
//
// Currently, the code that tracks elements with min distances is implemented
//    (Max Heap). Min Heap option can be added easily.
//
// Dispatch:
//   AVX2 / ARM_NEON  →  HeapWithBucketsCMaxFloat (simdlib256-inl.h)
//   NONE (scalar)    →  HeapWithBucketsGenericCMaxFloat (generic.h)
//
// The SIMD definitions live in simdlib256-inl.h (only included by per-ISA
// .cpp files). Common TUs see only declarations here, so no extern template
// suppression is needed.

#pragma once

#include <cstdint>

#include <faiss/impl/approx_topk/approx_topk_types.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/simd_levels.h>

// -----------------------------------------------------------------------
// HeapWithBuckets dispatch
// -----------------------------------------------------------------------

namespace faiss {

// Primary template — not implemented for arbitrary comparators.
template <typename C, uint32_t NBUCKETS, uint32_t N>
struct HeapWithBuckets {
    static_assert(
            sizeof(C) == 0,
            "HeapWithBuckets: unsupported comparator type");
};

// Partial specialization for CMax<float, int> that dispatches
// via with_simd_level.
template <uint32_t NBUCKETS, uint32_t N>
struct HeapWithBuckets<CMax<float, int>, NBUCKETS, N> {
    template <SIMDLevel SL>
    using PerLevel = HeapWithBucketsCMaxFloat<NBUCKETS, N, SL>;

    static void addn(
            const uint32_t n,
            const float* const __restrict distances,
            const uint32_t k,
            float* const __restrict bh_val,
            int32_t* const __restrict bh_ids) {
        bs_addn(1, n, distances, k, bh_val, bh_ids);
    }

    static void bs_addn(
            const uint32_t beam_size,
            const uint32_t n_per_beam,
            const float* const __restrict distances,
            const uint32_t k,
            float* const __restrict bh_val,
            int32_t* const __restrict bh_ids) {
        with_simd_level(
                [&]<SIMDLevel SL, class = decltype(&PerLevel<SL>::bs_addn)>() {
                    PerLevel<SL>::bs_addn(
                            beam_size,
                            n_per_beam,
                            distances,
                            k,
                            bh_val,
                            bh_ids);
                });
    }
};

// -----------------------------------------------------------------------
// approx_topk_by_mode: consolidates the mode switch + dispatch pattern
// used by residual_quantizer_encode_steps.cpp and other callers.
// -----------------------------------------------------------------------

// Per-level version.
template <SIMDLevel SL, class Enable = ApproxTopKSIMDLevel<SL>>
inline void approx_topk_by_mode(
        ApproxTopK_mode_t mode,
        uint32_t beam_size,
        uint32_t n_per_beam,
        const float* distances,
        uint32_t k,
        float* bh_val,
        int32_t* bh_ids) {
    using C = CMax<float, int>;
    auto approx = [&]<uint32_t NB, uint32_t ND>() {
        HeapWithBucketsCMaxFloat<NB, ND, SL>::bs_addn(
                beam_size, n_per_beam, distances, k, bh_val, bh_ids);
    };
    switch (mode) {
        case ApproxTopK_mode_t::APPROX_TOPK_BUCKETS_B8_D3:
            approx.template operator()<8, 3>();
            break;
        case ApproxTopK_mode_t::APPROX_TOPK_BUCKETS_B8_D2:
            approx.template operator()<8, 2>();
            break;
        case ApproxTopK_mode_t::APPROX_TOPK_BUCKETS_B16_D2:
            approx.template operator()<16, 2>();
            break;
        case ApproxTopK_mode_t::APPROX_TOPK_BUCKETS_B32_D2:
            approx.template operator()<32, 2>();
            break;
        default:
            heap_addn<C>(
                    k,
                    bh_val,
                    bh_ids,
                    distances,
                    nullptr,
                    beam_size * n_per_beam);
            break;
    }
}

// Selects the level for a single call.
inline void approx_topk_by_mode(
        ApproxTopK_mode_t mode,
        uint32_t beam_size,
        uint32_t n_per_beam,
        const float* distances,
        uint32_t k,
        float* bh_val,
        int32_t* bh_ids) {
    with_simd_level([&]<SIMDLevel SL,
                        class = decltype(&approx_topk_by_mode<SL>)>() {
        approx_topk_by_mode<SL>(
                mode, beam_size, n_per_beam, distances, k, bh_val, bh_ids);
    });
}

} // namespace faiss
