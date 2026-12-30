/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Dispatch-free declarations for approximate top-k: ApproxTopK_mode_t and
// HeapWithBucketsCMaxFloat. Public headers (such as utils/hamming.h) and
// per-SIMD-level headers (impl/approx_topk/simdlib256-inl.h) include this
// header instead of approx_topk.h so they do not pull in impl/simd_dispatch.h.

#pragma once

#include <cstdint>

#include <faiss/impl/approx_topk/generic.h>
#include <faiss/utils/simd_levels.h>

// -----------------------------------------------------------------------
// ApproxTopK_mode_t
// -----------------------------------------------------------------------

/// Represents the mode of use of approximate top-k computations
/// that allows to trade accuracy vs speed. So, every options
/// besides EXACT_TOPK increases the speed.
///
/// B represents the number of buckets.
/// D is the number of min-k elements to track within every bucket.
///
/// Default option is EXACT_TOPK.
/// APPROX_TOPK_BUCKETS_B16_D2 is worth starting from, if you'd like
/// to experiment a bit.
///
/// It seems that only the limited number of combinations are
/// meaningful, because of the limited supply of SIMD registers.
/// Also, certain combinations, such as B32_D1 and B16_D1, were concluded
/// to be not very precise in benchmarks, so they were not introduced.

enum ApproxTopK_mode_t : int {
    EXACT_TOPK = 0,
    APPROX_TOPK_BUCKETS_B32_D2 = 1,
    APPROX_TOPK_BUCKETS_B8_D3 = 2,
    APPROX_TOPK_BUCKETS_B16_D2 = 3,
    APPROX_TOPK_BUCKETS_B8_D2 = 4,
};

// -----------------------------------------------------------------------
// HeapWithBucketsCMaxFloat declarations
// -----------------------------------------------------------------------

namespace faiss {

template <SIMDLevel SL>
using ApproxTopKSIMDLevel =
        SIMDLevelIn<SL, SIMDLevel::AVX2, SIMDLevel::ARM_NEON>;

// Primary template: declared, bs_addn NOT defined here.
// The out-of-line definition lives in simdlib256-inl.h, which is only
// included by the per-ISA .cpp files (avx2.cpp, neon.cpp).
template <
        uint32_t NBUCKETS,
        uint32_t N,
        SIMDLevel SL,
        class Enable = ApproxTopKSIMDLevel<SL>>
struct HeapWithBucketsCMaxFloat {
    static_assert(
            (NBUCKETS) > 0 && ((NBUCKETS % 8) == 0),
            "Number of buckets needs to be 8, 16, 24, ...");

    static void addn(
            const uint32_t n,
            const float* const __restrict distances,
            const uint32_t k,
            float* const __restrict bh_val,
            int32_t* const __restrict bh_ids) {
        bs_addn(1, n, distances, k, bh_val, bh_ids);
    }

    // Declared but not defined — resolved at link time from avx2.cpp/neon.cpp.
    static void bs_addn(
            const uint32_t beam_size,
            const uint32_t n_per_beam,
            const float* const __restrict distances,
            const uint32_t k,
            float* const __restrict bh_val,
            int32_t* const __restrict bh_ids);
};

// NONE specialization: delegates to the scalar generic implementation.
template <uint32_t NBUCKETS, uint32_t N>
struct HeapWithBucketsCMaxFloat<NBUCKETS, N, SIMDLevel::NONE, void> {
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
        HeapWithBucketsGenericCMaxFloat<NBUCKETS, N>::bs_addn(
                beam_size, n_per_beam, distances, k, bh_val, bh_ids);
    }
};

} // namespace faiss
