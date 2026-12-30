/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

#include <faiss/utils/simd_levels.h>

namespace faiss {
namespace pipnn {

/// Id of an empty top-k slot; sorts after every real id on equal distance.
constexpr int32_t kEmpty = std::numeric_limits<int32_t>::max();

template <SIMDLevel SL>
using PiPNNSIMDLevel = SIMDLevelIn<SL, SIMDLevel::AVX2, SIMDLevel::AVX512>;

/// leaf_knn at one level with distance max(0, ni + nj - 2 xi.xj) if is_l2,
/// else -xi.xj; NaN ranks +inf.
template <SIMDLevel SL, class Enable = PiPNNSIMDLevel<SL>>
void leaf_knn(
        const float* const* X,
        const float* norms,
        size_t s,
        size_t d,
        bool is_l2,
        size_t k,
        float* gram,
        int32_t* nn_idx,
        float* nn_dist);

/// stripe_assign at one level with rank a[j] + b[j] * p.l_j of leader j.
template <SIMDLevel SL, class Enable = PiPNNSIMDLevel<SL>>
void stripe_assign(
        const float* const* P,
        size_t S,
        const float* const* leaders,
        size_t L,
        size_t d,
        const float* a,
        const float* b,
        size_t f,
        float* scratch,
        uint16_t* out);

/// Hyperplanes::sketch_rows at one level.
template <SIMDLevel SL, class Enable = PiPNNSIMDLevel<SL>>
void sketch_rows(
        const float* const* X,
        size_t n,
        size_t d,
        const float* ht,
        float* out);

#ifdef COMPILE_SIMD_AVX2
template <>
void leaf_knn<SIMDLevel::AVX2>(
        const float* const* X,
        const float* norms,
        size_t s,
        size_t d,
        bool is_l2,
        size_t k,
        float* gram,
        int32_t* nn_idx,
        float* nn_dist);

template <>
void stripe_assign<SIMDLevel::AVX2>(
        const float* const* P,
        size_t S,
        const float* const* leaders,
        size_t L,
        size_t d,
        const float* a,
        const float* b,
        size_t f,
        float* scratch,
        uint16_t* out);

template <>
void sketch_rows<SIMDLevel::AVX2>(
        const float* const* X,
        size_t n,
        size_t d,
        const float* ht,
        float* out);
#endif

#ifdef COMPILE_SIMD_AVX512
template <>
void leaf_knn<SIMDLevel::AVX512>(
        const float* const* X,
        const float* norms,
        size_t s,
        size_t d,
        bool is_l2,
        size_t k,
        float* gram,
        int32_t* nn_idx,
        float* nn_dist);

template <>
void stripe_assign<SIMDLevel::AVX512>(
        const float* const* P,
        size_t S,
        const float* const* leaders,
        size_t L,
        size_t d,
        const float* a,
        const float* b,
        size_t f,
        float* scratch,
        uint16_t* out);

template <>
void sketch_rows<SIMDLevel::AVX512>(
        const float* const* X,
        size_t n,
        size_t d,
        const float* ht,
        float* out);
#endif

} // namespace pipnn
} // namespace faiss
