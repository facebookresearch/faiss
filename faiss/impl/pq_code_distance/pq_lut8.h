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

#include <faiss/utils/simd_levels.h>

namespace faiss {
namespace pq_code_distance {

/** Approximate 8-bit PQ distances from a uint8 copy of the lookup table.
 *
 * Entry i of sub-quantizer m is round((sim_table[m][i] - min_m) / scale).
 * All sub-quantizers share one scale, so the sum of the M entries of a code
 * is an integer, and the approximate distance is
 * scale * sum + sum_m min_m + dis0. */
struct PQLut8 {
    size_t M = 0;
    std::vector<uint8_t> table; ///< M * 256 entries
    float scale = 0;
    float bias = 0; ///< sum over m of min_m
    /// sum over m of max_i |sim_table[m][i]|, for the float rounding bound
    float abs_sum = 0;
    /// false if the table has a value that is not finite, or a range too
    /// small for a normal float scale; then the table is not filled
    bool usable = false;

    /// Quantize the float table (M * 256 entries).
    void build(size_t M_in, const float* sim_table);

    /** Bound on |approximate distance - float distance| for one code, when
     * dis0 is added to both and the float sum runs in any order. It covers
     * the rounding of the table entries (scale / 2 per sub-quantizer) and
     * the float rounding of both sums. Valid only if usable. */
    float bound(float dis0) const;
};

/** True if pq_lut8_distances can run on this CPU for M sub-quantizers: the
 * runtime SIMD level includes AVX512_VBMI, the CPU prefers scalar table
 * lookups to gathers (SIMDConfig::scalar_gather), and M is a multiple of 16
 * up to 256 (the uint16 sums hold 256 entries of at most 255). */
bool pq_lut8_supported(size_t M);

/** distances[j] = approximate distance of code j, for n codes of M bytes in
 * the standard layout. Call only if pq_lut8_supported(lut.M). */
void pq_lut8_distances(
        const PQLut8& lut,
        float dis0,
        size_t n,
        const uint8_t* codes,
        float* distances);

/// Per-level kernel behind pq_lut8_distances.
template <SIMDLevel SL>
void pq_lut8_distances_impl(
        const PQLut8& lut,
        float dis0,
        size_t n,
        const uint8_t* codes,
        float* distances);

#ifdef COMPILE_SIMD_AVX512_VPOPCNT
template <>
void pq_lut8_distances_impl<SIMDLevel::AVX512_VPOPCNT>(
        const PQLut8& lut,
        float dis0,
        size_t n,
        const uint8_t* codes,
        float* distances);
#endif

} // namespace pq_code_distance
} // namespace faiss
