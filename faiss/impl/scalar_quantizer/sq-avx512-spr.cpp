/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#define THE_LEVEL_TO_DISPATCH SIMDLevel::AVX512_SPR
#include <faiss/impl/scalar_quantizer/sq-avx512-impl.h>
#include <faiss/utils/simd_impl/masked_sum-avx512.h>

namespace faiss {
namespace scalar_quantizer {

/**********************************************************
 * DistanceComputerByte: AVX512-VNNI
 *
 * Uses _mm512_dpbusd_epi32 to compute dot products of uint8 vectors
 * at 64 bytes per instruction (4x throughput vs generic AVX512).
 **********************************************************/

template <class Similarity>
struct DistanceComputerByte<Similarity, SIMDLevel::AVX512_SPR>
        : SQDistanceComputer {
    using Sim = Similarity;

    int d;
    std::vector<uint8_t> tmp;

    DistanceComputerByte(int d_in, const std::vector<float>&)
            : d(d_in), tmp(d_in) {}

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        if constexpr (Sim::metric_type == METRIC_INNER_PRODUCT) {
            __m512i accu = _mm512_setzero_si512();
            int i = 0;
            for (; i + 64 <= d; i += 64) {
                __m512i c1 = _mm512_loadu_si512(code1 + i);
                __m512i c2 = _mm512_loadu_si512(code2 + i);

                __m512i c2_signed = _mm512_sub_epi8(c2, _mm512_set1_epi8(-128));
                accu = _mm512_dpbusd_epi32(accu, c1, c2_signed);
            }
            int32_t sum_c1 = 0;
            for (int j = 0; j < i; j++) {
                sum_c1 += code1[j];
            }
            int32_t result = _mm512_reduce_add_epi32(accu) + 128 * sum_c1;

            for (; i < d; i++) {
                result += int(code1[i]) * code2[i];
            }
            return result;
        } else {
            __m512i accu = _mm512_setzero_si512();
            int i = 0;
            for (; i + 64 <= d; i += 64) {
                __m256i c1_lo = _mm256_loadu_si256((const __m256i*)(code1 + i));
                __m256i c2_lo = _mm256_loadu_si256((const __m256i*)(code2 + i));
                __m256i c1_hi =
                        _mm256_loadu_si256((const __m256i*)(code1 + i + 32));
                __m256i c2_hi =
                        _mm256_loadu_si256((const __m256i*)(code2 + i + 32));

                __m512i c1_16_lo = _mm512_cvtepu8_epi16(c1_lo);
                __m512i c2_16_lo = _mm512_cvtepu8_epi16(c2_lo);
                __m512i diff_lo = _mm512_sub_epi16(c1_16_lo, c2_16_lo);

                __m512i c1_16_hi = _mm512_cvtepu8_epi16(c1_hi);
                __m512i c2_16_hi = _mm512_cvtepu8_epi16(c2_hi);
                __m512i diff_hi = _mm512_sub_epi16(c1_16_hi, c2_16_hi);

                accu = _mm512_add_epi32(
                        accu, _mm512_madd_epi16(diff_lo, diff_lo));
                accu = _mm512_add_epi32(
                        accu, _mm512_madd_epi16(diff_hi, diff_hi));
            }
            for (; i + 32 <= d; i += 32) {
                __m256i c1v = _mm256_loadu_si256((const __m256i*)(code1 + i));
                __m256i c2v = _mm256_loadu_si256((const __m256i*)(code2 + i));
                __m512i c1_16 = _mm512_cvtepu8_epi16(c1v);
                __m512i c2_16 = _mm512_cvtepu8_epi16(c2v);
                __m512i diff = _mm512_sub_epi16(c1_16, c2_16);
                accu = _mm512_add_epi32(accu, _mm512_madd_epi16(diff, diff));
            }
            int32_t result = _mm512_reduce_add_epi32(accu);

            for (; i < d; i++) {
                int diff = int(code1[i]) - code2[i];
                result += diff * diff;
            }
            return result;
        }
    }

    void set_query(const float* x) final {
        for (int i = 0; i < d; i++) {
            tmp[i] = int(x[i]);
        }
    }

    int compute_distance(const float* x, const uint8_t* code) {
        set_query(x);
        return compute_code_distance(tmp.data(), code);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_code_distance(tmp.data(), code);
    }
};

/**********************************************************
 * DistanceComputerByteSigned: AVX512_SPR specialization for
 * QT_8bit_direct_signed.
 *
 * Storage convention (see Quantizer8bitDirectSigned):
 *     stored_byte = value + 128,  i.e.  value = stored_byte - 128
 *
 * L2: (s_a - 128) - (s_b - 128) == s_a - s_b, so the unsigned
 *     widened-madd kernel is bit-exact for the signed variant.
 *
 * IP: (s_a - 128) * (s_b - 128)
 *       = s_a*s_b - 128*(s_a + s_b) + 16384
 *     summed over d components:
 *       sum_ip_signed = sum_ip_unsigned
 *                       - 128 * (sum(s_a) + sum(s_b))
 *                       + 16384 * d
 *     sum(s_a), sum(s_b) are cheap via _mm512_sad_epu8 against zero.
 **********************************************************/

template <class Similarity>
struct DistanceComputerByteSigned<Similarity, SIMDLevel::AVX512_SPR>
        : SQDistanceComputer {
    using Sim = Similarity;

    int d;
    std::vector<uint8_t> tmp;

    DistanceComputerByteSigned(int d_in, const std::vector<float>&)
            : d(d_in), tmp(d_in) {}

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        if constexpr (Sim::metric_type == METRIC_INNER_PRODUCT) {
            __m512i accu = _mm512_setzero_si512();
            __m512i sum_a = _mm512_setzero_si512();
            __m512i sum_b = _mm512_setzero_si512();
            const __m512i zero = _mm512_setzero_si512();
            const __m512i bias = _mm512_set1_epi8(-128);

            int i = 0;
            for (; i + 64 <= d; i += 64) {
                __m512i c1 = _mm512_loadu_si512(code1 + i);
                __m512i c2 = _mm512_loadu_si512(code2 + i);

                sum_a = _mm512_add_epi64(sum_a, _mm512_sad_epu8(c1, zero));
                sum_b = _mm512_add_epi64(sum_b, _mm512_sad_epu8(c2, zero));

                __m512i c2_signed = _mm512_sub_epi8(c2, bias);
                accu = _mm512_dpbusd_epi32(accu, c1, c2_signed);
            }
            int32_t sum_c1_for_bias = int32_t(_mm512_reduce_add_epi64(sum_a));
            int32_t result =
                    _mm512_reduce_add_epi32(accu) + 128 * sum_c1_for_bias;

            int32_t tail_sum_a = 0, tail_sum_b = 0;
            for (; i < d; ++i) {
                result += int32_t(code1[i]) * int32_t(code2[i]);
                tail_sum_a += code1[i];
                tail_sum_b += code2[i];
            }

            int32_t total_sum_a = sum_c1_for_bias + tail_sum_a;
            int32_t total_sum_b =
                    int32_t(_mm512_reduce_add_epi64(sum_b)) + tail_sum_b;
            result -= 128 * (total_sum_a + total_sum_b);
            result += 16384 * d;
            return result;
        } else {
            __m512i accu = _mm512_setzero_si512();
            int i = 0;
            for (; i + 64 <= d; i += 64) {
                __m256i c1_lo = _mm256_loadu_si256((const __m256i*)(code1 + i));
                __m256i c2_lo = _mm256_loadu_si256((const __m256i*)(code2 + i));
                __m256i c1_hi =
                        _mm256_loadu_si256((const __m256i*)(code1 + i + 32));
                __m256i c2_hi =
                        _mm256_loadu_si256((const __m256i*)(code2 + i + 32));
                __m512i diff_lo = _mm512_sub_epi16(
                        _mm512_cvtepu8_epi16(c1_lo),
                        _mm512_cvtepu8_epi16(c2_lo));
                __m512i diff_hi = _mm512_sub_epi16(
                        _mm512_cvtepu8_epi16(c1_hi),
                        _mm512_cvtepu8_epi16(c2_hi));
                accu = _mm512_add_epi32(
                        accu, _mm512_madd_epi16(diff_lo, diff_lo));
                accu = _mm512_add_epi32(
                        accu, _mm512_madd_epi16(diff_hi, diff_hi));
            }
            for (; i + 32 <= d; i += 32) {
                __m256i c1v = _mm256_loadu_si256((const __m256i*)(code1 + i));
                __m256i c2v = _mm256_loadu_si256((const __m256i*)(code2 + i));
                __m512i diff = _mm512_sub_epi16(
                        _mm512_cvtepu8_epi16(c1v), _mm512_cvtepu8_epi16(c2v));
                accu = _mm512_add_epi32(accu, _mm512_madd_epi16(diff, diff));
            }
            int32_t result = _mm512_reduce_add_epi32(accu);
            for (; i < d; ++i) {
                int32_t diff = int32_t(code1[i]) - int32_t(code2[i]);
                result += diff * diff;
            }
            return result;
        }
    }

    void set_query(const float* x) final {
        for (int i = 0; i < d; ++i) {
            tmp[i] = uint8_t(int(x[i]) + 128);
        }
    }

    int compute_distance(const float* x, const uint8_t* code) {
        set_query(x);
        return compute_code_distance(tmp.data(), code);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_code_distance(tmp.data(), code);
    }
};

/**********************************************************
 * BF16 native distance helpers using VDPBF16PS
 **********************************************************/

static FAISS_ALWAYS_INLINE float bf16_vdpbf16ps(
        const uint16_t* a,
        const uint16_t* b,
        size_t d) {
    __m512 acc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512bh va = (__m512bh)_mm512_loadu_epi16(a + i);
        __m512bh vb = (__m512bh)_mm512_loadu_epi16(b + i);
        acc = _mm512_dpbf16_ps(acc, va, vb);
    }
    // Remainder: 16 elements (d % 16 == 0 but may not be % 32)
    if (i < d) {
        __m256i a_lo = _mm256_loadu_epi16(a + i);
        __m256i b_lo = _mm256_loadu_epi16(b + i);
        __m512bh va =
                (__m512bh)_mm512_inserti64x4(_mm512_setzero_si512(), a_lo, 0);
        __m512bh vb =
                (__m512bh)_mm512_inserti64x4(_mm512_setzero_si512(), b_lo, 0);
        acc = _mm512_dpbf16_ps(acc, va, vb);
    }
    return _mm512_reduce_add_ps(acc);
}

// The bf16 values at p in fp32. A bf16 value shifted left by 16 bits is its
// exact fp32 value.
static FAISS_ALWAYS_INLINE __m512 bf16_load_as_f32(const uint16_t* p) {
    return _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i*)p)), 16));
}

// Adds the squared differences between the 16 bf16 values at a and at b to
// acc.
static FAISS_ALWAYS_INLINE void bf16_squared_differences_block(
        const uint16_t* a,
        const uint16_t* b,
        __m512& acc) {
    const __m512 diff = _mm512_sub_ps(bf16_load_as_f32(a), bf16_load_as_f32(b));
    acc = _mm512_fmadd_ps(diff, diff, acc);
}

// ||a - b||^2 as the sum of the squared differences, in fp32 (d % 16 == 0).
// The 4 accumulators let consecutive FMAs run in parallel. Few codes come
// here, so the function is not inlined into the loops over the codes.
static FAISS_NOINLINE float bf16_L2_from_differences(
        const uint16_t* a,
        const uint16_t* b,
        size_t d) {
    __m512 acc0 = _mm512_setzero_ps(), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    size_t i = 0;
    for (; i + 64 <= d; i += 64) {
        bf16_squared_differences_block(a + i, b + i, acc0);
        bf16_squared_differences_block(a + i + 16, b + i + 16, acc1);
        bf16_squared_differences_block(a + i + 32, b + i + 32, acc2);
        bf16_squared_differences_block(a + i + 48, b + i + 48, acc3);
    }
    for (; i < d; i += 16) {
        bf16_squared_differences_block(a + i, b + i, acc0);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(
            _mm512_add_ps(acc0, acc1), _mm512_add_ps(acc2, acc3)));
}

// ||a - b||^2 = ||a||^2 + ||b||^2 - 2 <a, b>, or the sum of the squared
// differences if the expansion is not accurate (kBF16L2ExpansionMinRatio).
static FAISS_ALWAYS_INLINE float bf16_L2_finish(
        const uint16_t* a,
        const uint16_t* b,
        size_t d,
        float aa,
        float bb,
        float ab) {
    const float dis = aa + bb - 2.0f * ab;
    if (dis > kBF16L2ExpansionMinRatio * (aa + bb)) {
        return dis;
    }
    return bf16_L2_from_differences(a, b, d);
}

static FAISS_ALWAYS_INLINE float bf16_L2_asymmetric(
        const uint16_t* query_bf16,
        float query_norm_sq,
        const uint16_t* code,
        size_t d) {
    __m512 acc_qc = _mm512_setzero_ps();
    __m512 acc_cc = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512bh vq = (__m512bh)_mm512_loadu_epi16(query_bf16 + i);
        __m512bh vc = (__m512bh)_mm512_loadu_epi16(code + i);
        acc_qc = _mm512_dpbf16_ps(acc_qc, vq, vc);
        acc_cc = _mm512_dpbf16_ps(acc_cc, vc, vc);
    }
    if (i < d) {
        __m256i q_lo = _mm256_loadu_epi16(query_bf16 + i);
        __m256i c_lo = _mm256_loadu_epi16(code + i);
        __m512bh vq =
                (__m512bh)_mm512_inserti64x4(_mm512_setzero_si512(), q_lo, 0);
        __m512bh vc =
                (__m512bh)_mm512_inserti64x4(_mm512_setzero_si512(), c_lo, 0);
        acc_qc = _mm512_dpbf16_ps(acc_qc, vq, vc);
        acc_cc = _mm512_dpbf16_ps(acc_cc, vc, vc);
    }
    return bf16_L2_finish(
            query_bf16,
            code,
            d,
            query_norm_sq,
            _mm512_reduce_add_ps(acc_cc),
            _mm512_reduce_add_ps(acc_qc));
}

static FAISS_ALWAYS_INLINE float bf16_L2_symmetric(
        const uint16_t* a,
        const uint16_t* b,
        size_t d) {
    __m512 acc_ab = _mm512_setzero_ps();
    __m512 acc_aa = _mm512_setzero_ps();
    __m512 acc_bb = _mm512_setzero_ps();
    size_t i = 0;
    for (; i + 32 <= d; i += 32) {
        __m512bh va = (__m512bh)_mm512_loadu_epi16(a + i);
        __m512bh vb = (__m512bh)_mm512_loadu_epi16(b + i);
        acc_ab = _mm512_dpbf16_ps(acc_ab, va, vb);
        acc_aa = _mm512_dpbf16_ps(acc_aa, va, va);
        acc_bb = _mm512_dpbf16_ps(acc_bb, vb, vb);
    }
    if (i < d) {
        __m256i a_lo = _mm256_loadu_epi16(a + i);
        __m256i b_lo = _mm256_loadu_epi16(b + i);
        __m512bh va =
                (__m512bh)_mm512_inserti64x4(_mm512_setzero_si512(), a_lo, 0);
        __m512bh vb =
                (__m512bh)_mm512_inserti64x4(_mm512_setzero_si512(), b_lo, 0);
        acc_ab = _mm512_dpbf16_ps(acc_ab, va, vb);
        acc_aa = _mm512_dpbf16_ps(acc_aa, va, va);
        acc_bb = _mm512_dpbf16_ps(acc_bb, vb, vb);
    }
    return bf16_L2_finish(
            a,
            b,
            d,
            _mm512_reduce_add_ps(acc_aa),
            _mm512_reduce_add_ps(acc_bb),
            _mm512_reduce_add_ps(acc_ab));
}

/**********************************************************
 * BF16 + Inner Product distance computer (SPR)
 **********************************************************/

struct DCBF16_IP : SQDistanceComputer {
    using Sim = SimilarityIP<SIMDLevel::AVX512_SPR>;

    size_t d;
    std::vector<uint16_t> query_bf16;

    DCBF16_IP(size_t d_in, const std::vector<float>&)
            : d(d_in), query_bf16(d_in) {}

    void set_query(const float* x) final {
        q = x;
        encode_bf16_simd(x, query_bf16.data(), d);
    }

    float query_to_code(const uint8_t* code) const final {
        return bf16_vdpbf16ps(query_bf16.data(), (const uint16_t*)code, d);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return bf16_vdpbf16ps(
                (const uint16_t*)(codes + i * code_size),
                (const uint16_t*)(codes + j * code_size),
                d);
    }
};

/**********************************************************
 * BF16 + L2 distance computer (SPR)
 **********************************************************/

struct DCBF16_L2 : SQDistanceComputer {
    using Sim = SimilarityL2<SIMDLevel::AVX512_SPR>;

    size_t d;
    std::vector<uint16_t> query_bf16;
    float query_norm_sq;

    DCBF16_L2(size_t d_in, const std::vector<float>&)
            : d(d_in), query_bf16(d_in), query_norm_sq(0) {}

    void set_query(const float* x) final {
        q = x;
        encode_bf16_simd(x, query_bf16.data(), d);
        query_norm_sq = bf16_vdpbf16ps(query_bf16.data(), query_bf16.data(), d);
    }

    float query_to_code(const uint8_t* code) const final {
        return bf16_L2_asymmetric(
                query_bf16.data(), query_norm_sq, (const uint16_t*)code, d);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return bf16_L2_symmetric(
                (const uint16_t*)(codes + i * code_size),
                (const uint16_t*)(codes + j * code_size),
                d);
    }
};

template <>
struct DCTemplate<
        QuantizerBF16<SIMDLevel::AVX512_SPR>,
        SimilarityIP<SIMDLevel::AVX512_SPR>,
        SIMDLevel::AVX512_SPR> : DCBF16_IP {
    using Sim = SimilarityIP<SIMDLevel::AVX512_SPR>;
    using DCBF16_IP::DCBF16_IP;
};

template <>
struct DCTemplate<
        QuantizerBF16<SIMDLevel::AVX512_SPR>,
        SimilarityL2<SIMDLevel::AVX512_SPR>,
        SIMDLevel::AVX512_SPR> : DCBF16_L2 {
    using Sim = SimilarityL2<SIMDLevel::AVX512_SPR>;
    using DCBF16_L2::DCBF16_L2;
};

} // namespace scalar_quantizer
} // namespace faiss

#include <faiss/impl/scalar_quantizer/sq-dispatch.h>
