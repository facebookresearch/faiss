/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/**
 * @file rabitq_avx512_vpopcnt.cpp
 *
 * RaBitQ SIMD kernels specialized for SIMDLevel::AVX512_VPOPCNT.
 *
 * AVX-512 VPOPCNTDQ performs a per-lane 64-bit popcount in a single
 * instruction. It is available on CPUs including Ice Lake, Zen 4, and
 * Sapphire Rapids, independently of the other SPR-only extensions. This
 * replaces the multi-step shuffle-based popcount used by the generic
 * AVX-512 specialization in rabitq_avx512.cpp.
 *
 * The same CPUs have AVX-512 VBMI and VNNI, which the level also requires.
 * The multi-bit kernels unpack 64 extra-bit codes at a time with VBMI
 * vpermb + vpmultishiftqb, and the int8 query kernel multiplies them with
 * VNNI vpdpbusd.
 *
 * Build / dispatch behavior:
 *   - faiss_avx512 (AVX-512 only, no SPR features): NOT compiled.
 *     The existing AVX512 specialization in rabitq_avx512.cpp is used.
 *   - faiss_avx512_spr: compiled alongside the full SPR specialization and
 *     selected through the SPR -> VPOPCNT fallback.
 *   - faiss with FAISS_OPT_LEVEL=dd (dynamic dispatch): compiled with
 *     -mavx512vpopcntdq, -mavx512bitalg, -mavx512vbmi and -mavx512vnni as
 *     per-file flags. Selected at runtime when the CPU has all four.
 */

#include <faiss/impl/platform_macros.h>
#include <faiss/utils/popcount.h>
#include <faiss/utils/rabitq_simd.h>
#include <immintrin.h>
#include <cstdint>

#if defined(_MSC_VER)
#include <intrin.h>
#endif

namespace faiss::rabitq {

// Forward declarations for the AVX512 specializations defined in
// rabitq_avx512.cpp. They live in the same TU group in supported builds, so
// we can reuse them as a tail handler / fallback. Declaring rather
// than redefining avoids ODR risk and keeps a single source of truth
// for the floating-point kernel.
template <>
uint64_t bitwise_and_dot_product<SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb);
template <>
uint64_t bitwise_xor_dot_product<SIMDLevel::AVX512>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb);
template <>
uint64_t popcount<SIMDLevel::AVX512>(const uint8_t* data, size_t size);

template <>
void bitwise_q4_batch_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        BitwiseAndDotProductResult* results) {
    __m512i dots[4], pops[4];
    for (int i = 0; i < 4; ++i) {
        dots[i] = pops[i] = _mm512_setzero_si512();
    }
    for (size_t off = 0; off < size; off += 64) {
        const size_t count = std::min(size - off, size_t(64));
        const __mmask64 mask =
                count == 64 ? ~__mmask64(0) : (__mmask64(1) << count) - 1;
        __m512i x[4];
        for (int i = 0; i < 4; ++i) {
            x[i] = _mm512_maskz_loadu_epi8(mask, data[i] + off);
            pops[i] = _mm512_add_epi64(pops[i], _mm512_popcnt_epi64(x[i]));
        }
        for (int bit = 0; bit < 4; ++bit) {
            // Load each query plane once for four independent database codes.
            const __m512i q =
                    _mm512_maskz_loadu_epi8(mask, query + bit * size + off);
            for (int i = 0; i < 4; ++i) {
                const __m512i p =
                        _mm512_popcnt_epi64(_mm512_and_si512(q, x[i]));
                dots[i] = _mm512_add_epi64(dots[i], _mm512_slli_epi64(p, bit));
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        results[i] = {
                static_cast<uint64_t>(_mm512_reduce_add_epi64(dots[i])),
                static_cast<uint64_t>(_mm512_reduce_add_epi64(pops[i]))};
    }
}

namespace {

// 512-bit popcount using AVX-512 VPOPCNTDQ (vpopcntq).
// Single-instruction per-lane popcount on 8x uint64 lanes.
inline __m512i popcount_512_vpopcntdq(__m512i v) {
    return _mm512_popcnt_epi64(v);
}

// 256-bit popcount using AVX-512VL VPOPCNTDQ.
// Baseline AVX-512 includes AVX512VL, so VPOPCNTDQ is also available on
// 256-bit registers via _mm256_popcnt_epi64.
inline __m256i popcount_256_vpopcntdq(__m256i v) {
    return _mm256_popcnt_epi64(v);
}

// 128-bit popcount using AVX-512VL VPOPCNTDQ.
inline __m128i popcount_128_vpopcntdq(__m128i v) {
    return _mm_popcnt_epi64(v);
}

inline uint64_t reduce_add_256(__m256i v) {
    alignas(32) uint64_t lanes[4];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v);
    return lanes[0] + lanes[1] + lanes[2] + lanes[3];
}

inline uint64_t reduce_add_128(__m128i v) {
    alignas(16) uint64_t lanes[2];
    _mm_store_si128(reinterpret_cast<__m128i*>(lanes), v);
    return lanes[0] + lanes[1];
}

} // namespace

template <>
uint64_t bitwise_and_dot_product<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;

    // 512-bit main loop: vpopcntq replaces the shuffle-based popcount,
    // halving the instruction count per iteration relative to AVX512.
    if (size_t step = 512 / 8; offset + step <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (; offset + step <= size; offset += step) {
            __m512i v_x = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(
                                query + j * size + offset));
                __m512i v_and = _mm512_and_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512_vpopcntdq(v_and);
                __m512i v_shifted = _mm512_slli_epi64(v_popcnt, j);
                sum_512 = _mm512_add_epi64(sum_512, v_shifted);
            }
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }

    // 256-bit tail.
    if (size_t step = 256 / 8; offset + step <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (; offset + step <= size; offset += step) {
            __m256i v_x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(
                                query + j * size + offset));
                __m256i v_and = _mm256_and_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256_vpopcntdq(v_and);
                __m256i v_shifted = _mm256_slli_epi64(v_popcnt, j);
                sum_256 = _mm256_add_epi64(sum_256, v_shifted);
            }
        }
        sum += reduce_add_256(sum_256);
    }

    // 128-bit tail.
    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(data + offset));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(
                            query + j * size + offset));
            __m128i v_and = _mm_and_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128_vpopcntdq(v_and);
            __m128i v_shifted = _mm_slli_epi64(v_popcnt, j);
            sum_128 = _mm_add_epi64(sum_128, v_shifted);
        }
    }
    sum += reduce_add_128(sum_128);

    // 64-bit scalar tail.
    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        for (size_t j = 0; j < qb; j++) {
            uint64_t qv;
            std::memcpy(&qv, query + j * size + offset, sizeof(qv));
            sum += static_cast<uint64_t>(popcount64(qv & yv)) << j;
        }
    }
    // Byte tail.
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            sum += static_cast<uint64_t>(popcount32(qv & yv)) << j;
        }
    }
    return sum;
}

template <>
BitwiseAndDotProductResult bitwise_and_dot_product_with_popcount<
        SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t dot_product = 0;
    uint64_t popcount_sum = 0;
    size_t offset = 0;

    if (size_t step = 512 / 8; offset + step <= size) {
        __m512i dot_512 = _mm512_setzero_si512();
        __m512i pop_512 = _mm512_setzero_si512();
        for (; offset + step <= size; offset += step) {
            __m512i v_x = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(data + offset));
            pop_512 = _mm512_add_epi64(pop_512, popcount_512_vpopcntdq(v_x));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(
                                query + j * size + offset));
                __m512i v_and = _mm512_and_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512_vpopcntdq(v_and);
                __m512i v_shifted = _mm512_slli_epi64(v_popcnt, j);
                dot_512 = _mm512_add_epi64(dot_512, v_shifted);
            }
        }
        dot_product += _mm512_reduce_add_epi64(dot_512);
        popcount_sum += _mm512_reduce_add_epi64(pop_512);
    }

    if (size_t step = 256 / 8; offset + step <= size) {
        __m256i dot_256 = _mm256_setzero_si256();
        __m256i pop_256 = _mm256_setzero_si256();
        for (; offset + step <= size; offset += step) {
            __m256i v_x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data + offset));
            pop_256 = _mm256_add_epi64(pop_256, popcount_256_vpopcntdq(v_x));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(
                                query + j * size + offset));
                __m256i v_and = _mm256_and_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256_vpopcntdq(v_and);
                __m256i v_shifted = _mm256_slli_epi64(v_popcnt, j);
                dot_256 = _mm256_add_epi64(dot_256, v_shifted);
            }
        }
        dot_product += reduce_add_256(dot_256);
        popcount_sum += reduce_add_256(pop_256);
    }

    __m128i dot_128 = _mm_setzero_si128();
    __m128i pop_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(data + offset));
        pop_128 = _mm_add_epi64(pop_128, popcount_128_vpopcntdq(v_x));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(
                            query + j * size + offset));
            __m128i v_and = _mm_and_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128_vpopcntdq(v_and);
            __m128i v_shifted = _mm_slli_epi64(v_popcnt, j);
            dot_128 = _mm_add_epi64(dot_128, v_shifted);
        }
    }
    dot_product += reduce_add_128(dot_128);
    popcount_sum += reduce_add_128(pop_128);

    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        popcount_sum += popcount64(yv);
        for (size_t j = 0; j < qb; j++) {
            uint64_t qv;
            std::memcpy(&qv, query + j * size + offset, sizeof(qv));
            dot_product += static_cast<uint64_t>(popcount64(qv & yv)) << j;
        }
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        popcount_sum += popcount32(yv);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            dot_product += static_cast<uint64_t>(popcount32(qv & yv)) << j;
        }
    }
    return {dot_product, popcount_sum};
}

template <>
uint64_t bitwise_xor_dot_product<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    uint64_t sum = 0;
    size_t offset = 0;

    if (size_t step = 512 / 8; offset + step <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (; offset + step <= size; offset += step) {
            __m512i v_x = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m512i v_q = _mm512_loadu_si512(
                        reinterpret_cast<const __m512i*>(
                                query + j * size + offset));
                __m512i v_xor = _mm512_xor_si512(v_q, v_x);
                __m512i v_popcnt = popcount_512_vpopcntdq(v_xor);
                __m512i v_shifted = _mm512_slli_epi64(v_popcnt, j);
                sum_512 = _mm512_add_epi64(sum_512, v_shifted);
            }
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }

    if (size_t step = 256 / 8; offset + step <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (; offset + step <= size; offset += step) {
            __m256i v_x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data + offset));
            for (size_t j = 0; j < qb; j++) {
                __m256i v_q = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(
                                query + j * size + offset));
                __m256i v_xor = _mm256_xor_si256(v_q, v_x);
                __m256i v_popcnt = popcount_256_vpopcntdq(v_xor);
                __m256i v_shifted = _mm256_slli_epi64(v_popcnt, j);
                sum_256 = _mm256_add_epi64(sum_256, v_shifted);
            }
        }
        sum += reduce_add_256(sum_256);
    }

    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(data + offset));
        for (size_t j = 0; j < qb; j++) {
            __m128i v_q = _mm_loadu_si128(
                    reinterpret_cast<const __m128i*>(
                            query + j * size + offset));
            __m128i v_xor = _mm_xor_si128(v_q, v_x);
            __m128i v_popcnt = popcount_128_vpopcntdq(v_xor);
            __m128i v_shifted = _mm_slli_epi64(v_popcnt, j);
            sum_128 = _mm_add_epi64(sum_128, v_shifted);
        }
    }
    sum += reduce_add_128(sum_128);

    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        for (size_t j = 0; j < qb; j++) {
            uint64_t qv;
            std::memcpy(&qv, query + j * size + offset, sizeof(qv));
            sum += static_cast<uint64_t>(popcount64(qv ^ yv)) << j;
        }
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const auto qv = *(query + j * size + offset);
            sum += static_cast<uint64_t>(popcount32(qv ^ yv)) << j;
        }
    }
    return sum;
}

namespace {

// One accumulator per query plane and code, so the plane weight (<< j) is
// applied once per code rather than once per 64-byte chunk and plane.
template <size_t QB>
void bitwise_xor_batch_4_qb(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        uint64_t* results) {
    __m512i acc[QB][4];
    for (size_t j = 0; j < QB; ++j) {
        for (int i = 0; i < 4; ++i) {
            acc[j][i] = _mm512_setzero_si512();
        }
    }
    for (size_t off = 0; off < size; off += 64) {
        const size_t count = std::min(size - off, size_t(64));
        const __mmask64 mask =
                count == 64 ? ~__mmask64(0) : (__mmask64(1) << count) - 1;
        __m512i x[4];
        for (int i = 0; i < 4; ++i) {
            x[i] = _mm512_maskz_loadu_epi8(mask, data[i] + off);
        }
        for (size_t j = 0; j < QB; ++j) {
            const __m512i q =
                    _mm512_maskz_loadu_epi8(mask, query + j * size + off);
            for (int i = 0; i < 4; ++i) {
                acc[j][i] = _mm512_add_epi64(
                        acc[j][i],
                        _mm512_popcnt_epi64(_mm512_xor_si512(q, x[i])));
            }
        }
    }
    for (int i = 0; i < 4; ++i) {
        __m512i sum = acc[0][i];
        for (size_t j = 1; j < QB; ++j) {
            sum = _mm512_add_epi64(sum, _mm512_slli_epi64(acc[j][i], j));
        }
        results[i] = static_cast<uint64_t>(_mm512_reduce_add_epi64(sum));
    }
}

} // namespace

template <>
void bitwise_xor_batch_4<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* query,
        const uint8_t* const* data,
        size_t size,
        size_t qb,
        uint64_t* results) {
    switch (qb) {
        case 1:
            bitwise_xor_batch_4_qb<1>(query, data, size, results);
            return;
        case 2:
            bitwise_xor_batch_4_qb<2>(query, data, size, results);
            return;
        case 3:
            bitwise_xor_batch_4_qb<3>(query, data, size, results);
            return;
        case 4:
            bitwise_xor_batch_4_qb<4>(query, data, size, results);
            return;
        default:
            // More planes than fit in registers next to the four codes.
            for (int i = 0; i < 4; ++i) {
                results[i] = bitwise_xor_dot_product<SIMDLevel::AVX512_VPOPCNT>(
                        query, data[i], size, qb);
            }
    }
}

template <>
uint64_t popcount<SIMDLevel::AVX512_VPOPCNT>(const uint8_t* data, size_t size) {
    uint64_t sum = 0;
    size_t offset = 0;

    if (offset + 512 / 8 <= size) {
        __m512i sum_512 = _mm512_setzero_si512();
        for (size_t end; (end = offset + 512 / 8) <= size; offset = end) {
            __m512i v_x = _mm512_loadu_si512(
                    reinterpret_cast<const __m512i*>(data + offset));
            __m512i v_popcnt = popcount_512_vpopcntdq(v_x);
            sum_512 = _mm512_add_epi64(sum_512, v_popcnt);
        }
        sum += _mm512_reduce_add_epi64(sum_512);
    }

    if (offset + 256 / 8 <= size) {
        __m256i sum_256 = _mm256_setzero_si256();
        for (size_t end; (end = offset + 256 / 8) <= size; offset = end) {
            __m256i v_x = _mm256_loadu_si256(
                    reinterpret_cast<const __m256i*>(data + offset));
            __m256i v_popcnt = popcount_256_vpopcntdq(v_x);
            sum_256 = _mm256_add_epi64(sum_256, v_popcnt);
        }
        sum += reduce_add_256(sum_256);
    }

    __m128i sum_128 = _mm_setzero_si128();
    for (size_t step = 128 / 8; offset + step <= size; offset += step) {
        __m128i v_x = _mm_loadu_si128(
                reinterpret_cast<const __m128i*>(data + offset));
        sum_128 = _mm_add_epi64(sum_128, popcount_128_vpopcntdq(v_x));
    }
    sum += reduce_add_128(sum_128);

    for (size_t step = 64 / 8; offset + step <= size; offset += step) {
        uint64_t yv;
        std::memcpy(&yv, data + offset, sizeof(yv));
        sum += popcount64(yv);
    }
    for (; offset < size; ++offset) {
        const auto yv = *(data + offset);
        sum += popcount32(yv);
    }
    return sum;
}

} // namespace faiss::rabitq

namespace faiss::rabitq::multibit {

template <>
float compute_inner_product<SIMDLevel::AVX512>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb);

namespace {

/// vpermb and vpmultishiftqb controls that unpack 64 codes of ex_bits bits
/// into one byte each: qword k of the vpermb result holds the bytes from
/// byte k * ex_bits on, and byte m of qword k of the vpmultishiftqb result
/// starts at bit m * ex_bits of that qword.
struct UnpackControls {
    uint8_t perm[64];
    uint8_t shift[64];
};

constexpr UnpackControls make_unpack_controls(size_t ex_bits) {
    UnpackControls controls{};
    for (size_t k = 0; k < 8; k++) {
        for (size_t m = 0; m < 8; m++) {
            controls.perm[8 * k + m] = static_cast<uint8_t>(k * ex_bits + m);
            controls.shift[8 * k + m] = static_cast<uint8_t>(m * ex_bits);
        }
    }
    return controls;
}

alignas(64) constexpr UnpackControls kUnpackControls[8] = {
        make_unpack_controls(0),
        make_unpack_controls(1),
        make_unpack_controls(2),
        make_unpack_controls(3),
        make_unpack_controls(4),
        make_unpack_controls(5),
        make_unpack_controls(6),
        make_unpack_controls(7)};

/// The first n bytes of a 64-byte vector, n <= 64.
inline __mmask64 first_bytes(size_t n) {
    return _cvtu64_mask64(_bzhi_u64(~uint64_t(0), static_cast<unsigned>(n)));
}

/// The lanes of floats 16 * j .. 16 * j + 15 of a 64-dimension block of
/// which the first n dimensions exist.
inline __mmask16 block_lanes(size_t n, size_t j) {
    const size_t first = 16 * j;
    const size_t count = n <= first ? 0 : std::min(n - first, size_t(16));
    return _cvtu32_mask16(_bzhi_u32(0xffff, static_cast<unsigned>(count)));
}

/// The bits of the first n <= 64 dimensions at bits, one bit per dimension,
/// without reading the bytes after them.
inline uint64_t load_bits(const uint8_t* bits, size_t n) {
    const __mmask16 bytes = _cvtu32_mask16(
            _bzhi_u32(0xffff, static_cast<unsigned>((n + 7) / 8)));
    return static_cast<uint64_t>(
            _mm_cvtsi128_si64(_mm_maskz_loadu_epi8(bytes, bits)));
}

/// Unpacks the codes of 64 dimensions for ex_bits in [1, 7].
struct Unpacker {
    size_t ex_bits;
    __m512i perm;
    __m512i shift;
    __m512i mask;
    __m512i sign;

    explicit Unpacker(size_t ex_bits_in)
            : ex_bits(ex_bits_in),
              perm(_mm512_load_si512(kUnpackControls[ex_bits_in].perm)),
              shift(_mm512_load_si512(kUnpackControls[ex_bits_in].shift)),
              mask(_mm512_set1_epi8(static_cast<char>((1 << ex_bits_in) - 1))),
              sign(_mm512_set1_epi8(static_cast<char>(1 << ex_bits_in))) {}

    /// u_j = (sign_j << ex_bits) | ex_j of dimensions i .. i + 63, of which
    /// the first n exist; reads only their bytes of ex_code.
    __m512i unpack(const uint8_t* ex_code, uint64_t signs, size_t i, size_t n)
            const {
        const __m512i raw = _mm512_maskz_loadu_epi8(
                first_bytes((std::min(n, size_t(64)) * ex_bits + 7) / 8),
                ex_code + i / 8 * ex_bits);
        __m512i u = _mm512_permutexvar_epi8(perm, raw);
        u = _mm512_multishift_epi64_epi8(shift, u);
        u = _mm512_and_si512(u, mask);
        return _mm512_mask_add_epi8(u, _cvtu64_mask64(signs), u, sign);
    }
};

inline __m128i bytes_16(__m512i v, size_t j) {
    switch (j) {
        case 0:
            return _mm512_castsi512_si128(v);
        case 1:
            return _mm512_extracti32x4_epi32(v, 1);
        case 2:
            return _mm512_extracti32x4_epi32(v, 2);
        default:
            return _mm512_extracti32x4_epi32(v, 3);
    }
}

/// Sums rotated_q[i] * code_i over blocks of 64 dimensions and, with kSumQ,
/// rotated_q[i]. Two accumulators each, so that consecutive FMAs do not wait
/// on each other.
template <bool kSumQ>
struct FloatSums {
    __m512 ip[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};
    __m512 q[2] = {_mm512_setzero_ps(), _mm512_setzero_ps()};

    /// code_i = codes[i] + (kSign256 && sign bit i is set ? 256 : 0) for the
    /// first n of 64 dimensions.
    template <bool kSign256>
    void add_block(
            __m512i codes,
            uint64_t signs,
            const float* rotated_q,
            size_t n) {
        for (size_t j = 0; j < 4; j++) {
            const __m512 qj = n >= 64
                    ? _mm512_loadu_ps(rotated_q + 16 * j)
                    : _mm512_maskz_loadu_ps(
                              block_lanes(n, j), rotated_q + 16 * j);
            __m512 code = _mm512_cvtepi32_ps(
                    _mm512_cvtepu8_epi32(bytes_16(codes, j)));
            if constexpr (kSign256) {
                code = _mm512_mask_add_ps(
                        code,
                        _cvtu32_mask16(
                                static_cast<uint32_t>(signs >> (16 * j))),
                        code,
                        _mm512_set1_ps(256.0f));
            }
            ip[j % 2] = _mm512_fmadd_ps(qj, code, ip[j % 2]);
            if constexpr (kSumQ) {
                q[j % 2] = _mm512_add_ps(q[j % 2], qj);
            }
        }
    }

    float inner_product() const {
        return _mm512_reduce_add_ps(_mm512_add_ps(ip[0], ip[1]));
    }

    float q_sum() const {
        return _mm512_reduce_add_ps(_mm512_add_ps(q[0], q[1]));
    }
};

/// sum_i rotated_q[i] * (u_i + cb) for ex_bits in [2, 7], as
/// sum_i rotated_q[i] * u_i + cb * q_sum. With kSumQ, it computes q_sum
/// itself and ignores the argument. Not inlined, so that the callers are
/// tail calls that save no registers.
template <bool kSumQ>
FAISS_NOINLINE float ip_unpacked(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb,
        float q_sum) {
    const Unpacker unpacker(ex_bits);
    FloatSums<kSumQ> sums;
    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        uint64_t signs;
        memcpy(&signs, sign_bits + i / 8, sizeof(signs));
        sums.template add_block<false>(
                unpacker.unpack(ex_code, signs, i, 64), 0, rotated_q + i, 64);
    }
    if (i < d) {
        const size_t n = d - i;
        const uint64_t signs = load_bits(sign_bits + i / 8, n);
        sums.template add_block<false>(
                unpacker.unpack(ex_code, signs, i, n), 0, rotated_q + i, n);
    }
    if constexpr (kSumQ) {
        q_sum = sums.q_sum();
    }
    return sums.inner_product() + cb * q_sum;
}

/// sum_i rotated_q[i] * ((sign_i << 8) + ex_code[i] + cb) for ex_bits == 8:
/// one byte per extra code, so there is nothing to unpack. Not inlined, as
/// ip_unpacked.
FAISS_NOINLINE float ip_bytes(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float q_sum) {
    FloatSums<false> sums;
    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        uint64_t signs;
        memcpy(&signs, sign_bits + i / 8, sizeof(signs));
        sums.add_block<true>(
                _mm512_loadu_si512(ex_code + i), signs, rotated_q + i, 64);
    }
    if (i < d) {
        const size_t n = d - i;
        sums.add_block<true>(
                _mm512_maskz_loadu_epi8(first_bytes(n), ex_code + i),
                load_bits(sign_bits + i / 8, n),
                rotated_q + i,
                n);
    }
    return sums.inner_product() + cb * q_sum;
}

inline int64_t reduce_add_epi32(__m512i v) {
    const __m512i lo = _mm512_cvtepi32_epi64(_mm512_castsi512_si256(v));
    const __m512i hi = _mm512_cvtepi32_epi64(_mm512_extracti64x4_epi64(v, 1));
    return _mm512_reduce_add_epi64(_mm512_add_epi64(lo, hi));
}

// A vpdpbusd lane adds at most 4 * 255 * 127 per 64 dimensions. Summing
// 2^16 dimensions at a time keeps the int32 lanes from overflowing.
constexpr size_t kInt8ChunkDims = size_t(1) << 16;

/// sum_i qi[i] * u_i over [begin, end) for ex_bits in [1, 7]. begin is a
/// multiple of 64 and end - begin <= kInt8ChunkDims.
int64_t ip_int8_unpacked(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const int8_t* __restrict qi,
        size_t begin,
        size_t end,
        const Unpacker& unpacker) {
    __m512i acc = _mm512_setzero_si512();
    size_t i = begin;
    for (; i + 64 <= end; i += 64) {
        uint64_t signs;
        memcpy(&signs, sign_bits + i / 8, sizeof(signs));
        acc = _mm512_dpbusd_epi32(
                acc,
                unpacker.unpack(ex_code, signs, i, 64),
                _mm512_loadu_si512(qi + i));
    }
    if (i < end) {
        const size_t n = end - i;
        const uint64_t signs = load_bits(sign_bits + i / 8, n);
        acc = _mm512_dpbusd_epi32(
                acc,
                unpacker.unpack(ex_code, signs, i, n),
                _mm512_maskz_loadu_epi8(first_bytes(n), qi + i));
    }
    return reduce_add_epi32(acc);
}

/// sum_i qi[i] * ((sign_i << 8) + ex_code[i]) over [begin, end), with the
/// bounds of ip_int8_unpacked.
int64_t ip_int8_bytes(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const int8_t* __restrict qi,
        size_t begin,
        size_t end) {
    const __m512i ones = _mm512_set1_epi8(1);
    __m512i acc = _mm512_setzero_si512();
    __m512i acc_signs = _mm512_setzero_si512();
    auto add_block = [&](uint64_t signs, __m512i ex, __m512i q) {
        acc = _mm512_dpbusd_epi32(acc, ex, q);
        acc_signs = _mm512_dpbusd_epi32(
                acc_signs,
                _mm512_maskz_mov_epi8(_cvtu64_mask64(signs), ones),
                q);
    };
    size_t i = begin;
    for (; i + 64 <= end; i += 64) {
        uint64_t signs;
        memcpy(&signs, sign_bits + i / 8, sizeof(signs));
        add_block(
                signs,
                _mm512_loadu_si512(ex_code + i),
                _mm512_loadu_si512(qi + i));
    }
    if (i < end) {
        const size_t n = end - i;
        const __mmask64 bytes = first_bytes(n);
        add_block(
                load_bits(sign_bits + i / 8, n),
                _mm512_maskz_loadu_epi8(bytes, ex_code + i),
                _mm512_maskz_loadu_epi8(bytes, qi + i));
    }
    return reduce_add_epi32(acc) + 256 * reduce_add_epi32(acc_signs);
}

} // namespace

template <>
float compute_inner_product<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb) {
    if (ex_bits >= 2 && ex_bits <= 7) {
        return ip_unpacked<true>(
                sign_bits, ex_code, rotated_q, d, ex_bits, cb, 0);
    }
    // One extra bit or whole bytes need no unpacking: the AVX512 kernels
    // add cb with fewer instructions than a sum of rotated_q.
    return compute_inner_product<SIMDLevel::AVX512>(
            sign_bits, ex_code, rotated_q, d, ex_bits, cb);
}

template <>
float compute_inner_product_with_q_sum<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb,
        float q_sum) {
    if (ex_bits >= 2 && ex_bits <= 7) {
        return ip_unpacked<false>(
                sign_bits, ex_code, rotated_q, d, ex_bits, cb, q_sum);
    }
    if (ex_bits == 8) {
        return ip_bytes(sign_bits, ex_code, rotated_q, d, cb, q_sum);
    }
    // One extra bit needs no unpacking.
    return compute_inner_product<SIMDLevel::AVX512>(
            sign_bits, ex_code, rotated_q, d, ex_bits, cb);
}

template <>
int64_t compute_inner_product_int8<SIMDLevel::AVX512_VPOPCNT>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const int8_t* __restrict qi,
        size_t d,
        size_t ex_bits) {
    int64_t result = 0;
    if (ex_bits == 8) {
        for (size_t begin = 0; begin < d; begin += kInt8ChunkDims) {
            result += ip_int8_bytes(
                    sign_bits,
                    ex_code,
                    qi,
                    begin,
                    std::min(d, begin + kInt8ChunkDims));
        }
        return result;
    }
    const Unpacker unpacker(ex_bits);
    for (size_t begin = 0; begin < d; begin += kInt8ChunkDims) {
        result += ip_int8_unpacked(
                sign_bits,
                ex_code,
                qi,
                begin,
                std::min(d, begin + kInt8ChunkDims),
                unpacker);
    }
    return result;
}

} // namespace faiss::rabitq::multibit
