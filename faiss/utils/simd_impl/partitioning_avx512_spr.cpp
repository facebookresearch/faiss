/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/simd_impl/partitioning_bisect.h>

#include <algorithm>
#include <cassert>
#include <type_traits>

#include <immintrin.h>

namespace faiss {
namespace {

void find_minimax(
        const uint16_t* vals,
        size_t n,
        uint16_t& min_val,
        uint16_t& max_val) {
    __m512i lo = _mm512_set1_epi16(-1);
    __m512i hi = _mm512_setzero_si512();
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const auto v = _mm512_loadu_si512(vals + i);
        lo = _mm512_min_epu16(lo, v);
        hi = _mm512_max_epu16(hi, v);
    }
    alignas(64) uint16_t lower[32], upper[32];
    _mm512_store_si512(lower, lo);
    _mm512_store_si512(upper, hi);
    min_val = lower[0];
    max_val = upper[0];
    for (size_t lane = 1; lane < 32; ++lane) {
        min_val = std::min(min_val, lower[lane]);
        max_val = std::max(max_val, upper[lane]);
    }
    for (; i < n; ++i) {
        min_val = std::min(min_val, vals[i]);
        max_val = std::max(max_val, vals[i]);
    }
}

template <class C>
void count_candidates(
        const uint16_t* vals,
        size_t n,
        uint16_t thresh,
        size_t& n_lt,
        size_t& n_eq) {
    constexpr int cmp = C::is_max ? _MM_CMPINT_LT : _MM_CMPINT_GT;
    const auto t = _mm512_set1_epi16(thresh);
    n_lt = n_eq = 0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        const auto v = _mm512_loadu_si512(vals + i);
        n_lt += _mm_popcnt_u32(_mm512_cmp_epu16_mask(v, t, cmp));
        n_eq += _mm_popcnt_u32(_mm512_cmpeq_epi16_mask(v, t));
    }
    for (; i < n; ++i) {
        n_lt += C::cmp(thresh, vals[i]);
        n_eq += vals[i] == thresh;
    }
}

template <class C>
size_t compress_candidates(
        uint16_t* vals,
        typename C::TI* ids,
        size_t n,
        uint16_t thresh,
        size_t n_eq) {
    constexpr int cmp = C::is_max ? _MM_CMPINT_LT : _MM_CMPINT_GT;
    constexpr bool ids32 = std::is_same_v<typename C::TI, int>;
    constexpr size_t width = ids32 ? 16 : 8;
    auto keep_ties = [&](uint32_t keep, uint32_t eq) {
        const auto count = static_cast<size_t>(_mm_popcnt_u32(eq));
        if (count <= n_eq) {
            n_eq -= count;
            return keep | eq;
        }
        const uint32_t selected = _pdep_u32((1u << n_eq) - 1, eq);
        n_eq = 0;
        return keep | selected;
    };
    size_t wp = 0;
    size_t i = 0;
    for (; i + width <= n; i += width) {
        const auto id = _mm512_loadu_si512(ids + i);
        uint32_t keep;
        if constexpr (ids32) {
            const auto v = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(vals + i));
            const auto t = _mm256_set1_epi16(thresh);
            keep = _mm256_cmp_epu16_mask(v, t, cmp);
            if (n_eq > 0) {
                keep = keep_ties(keep, _mm256_cmpeq_epi16_mask(v, t));
            }
            _mm256_mask_compressstoreu_epi16(vals + wp, keep, v);
            _mm512_mask_compressstoreu_epi32(ids + wp, keep, id);
        } else {
            const auto v =
                    _mm_loadu_si128(reinterpret_cast<const __m128i*>(vals + i));
            const auto t = _mm_set1_epi16(thresh);
            keep = _mm_cmp_epu16_mask(v, t, cmp);
            if (n_eq > 0) {
                keep = keep_ties(keep, _mm_cmpeq_epi16_mask(v, t));
            }
            _mm_mask_compressstoreu_epi16(vals + wp, keep, v);
            _mm512_mask_compressstoreu_epi64(ids + wp, keep, id);
        }
        wp += _mm_popcnt_u32(keep);
    }
    for (; i < n; ++i) {
        const auto value = vals[i];
        if (C::cmp(thresh, value) || (n_eq > 0 && value == thresh)) {
            vals[wp] = value;
            ids[wp++] = ids[i];
            n_eq -= value == thresh;
        }
    }
    assert(n_eq == 0);
    return wp;
}

template <class C>
uint16_t partition_spr(
        uint16_t* vals,
        typename C::TI* ids,
        size_t n,
        size_t q_min,
        size_t q_max,
        size_t* q_out) {
    uint16_t min_val, max_val;
    find_minimax(vals, n, min_val, max_val);
    return simd_partition_fuzzy_with_bounds<
            C,
            count_candidates<C>,
            compress_candidates<C>>(
            vals, ids, n, q_min, q_max, q_out, min_val, max_val);
}

} // namespace

template <>
uint16_t partition_fuzzy_simd<SIMDLevel::AVX512_SPR, CMax<uint16_t, int64_t>>(
        uint16_t* vals,
        int64_t* ids,
        size_t n,
        size_t q_min,
        size_t q_max,
        size_t* q_out) {
    return partition_spr<CMax<uint16_t, int64_t>>(
            vals, ids, n, q_min, q_max, q_out);
}

template <>
uint16_t partition_fuzzy_simd<SIMDLevel::AVX512_SPR, CMin<uint16_t, int64_t>>(
        uint16_t* vals,
        int64_t* ids,
        size_t n,
        size_t q_min,
        size_t q_max,
        size_t* q_out) {
    return partition_spr<CMin<uint16_t, int64_t>>(
            vals, ids, n, q_min, q_max, q_out);
}

template <>
uint16_t partition_fuzzy_simd<SIMDLevel::AVX512_SPR, CMax<uint16_t, int>>(
        uint16_t* vals,
        int* ids,
        size_t n,
        size_t q_min,
        size_t q_max,
        size_t* q_out) {
    return partition_spr<CMax<uint16_t, int>>(
            vals, ids, n, q_min, q_max, q_out);
}

template <>
uint16_t partition_fuzzy_simd<SIMDLevel::AVX512_SPR, CMin<uint16_t, int>>(
        uint16_t* vals,
        int* ids,
        size_t n,
        size_t q_min,
        size_t q_max,
        size_t* q_out) {
    return partition_spr<CMin<uint16_t, int>>(
            vals, ids, n, q_min, q_max, q_out);
}

} // namespace faiss
