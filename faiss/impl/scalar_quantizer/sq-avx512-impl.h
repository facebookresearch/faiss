/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/impl/scalar_quantizer/codecs.h>
#include <faiss/impl/scalar_quantizer/distance_computers.h>
#include <faiss/impl/scalar_quantizer/quantizers.h>
#include <faiss/impl/scalar_quantizer/similarities.h>
#include <faiss/impl/scalar_quantizer/sq8_coefficients.h>
#include <faiss/impl/simdlib/simdlib_avx512.h>
#include <cstring>

namespace faiss {

namespace scalar_quantizer {

using simd16float32 = faiss::simd16float32_tpl<SIMDLevel::AVX512>;

namespace {

FAISS_ALWAYS_INLINE uint16_t load_u16(const uint8_t* ptr) {
    uint16_t value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

FAISS_ALWAYS_INLINE uint32_t load_u32(const uint8_t* ptr) {
    uint32_t value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

FAISS_ALWAYS_INLINE uint64_t load_u64(const uint8_t* ptr) {
    uint64_t value;
    std::memcpy(&value, ptr, sizeof(value));
    return value;
}

FAISS_ALWAYS_INLINE uint32_t load_u24(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0]) |
            (static_cast<uint32_t>(ptr[1]) << 8) |
            (static_cast<uint32_t>(ptr[2]) << 16);
}

FAISS_ALWAYS_INLINE __m256i unpack_8x3bit_to_u32(uint32_t packed) {
    const __m256i shifts = _mm256_setr_epi32(0, 3, 6, 9, 12, 15, 18, 21);
    const __m256i indices =
            _mm256_srlv_epi32(_mm256_set1_epi32(packed), shifts);
    return _mm256_and_si256(indices, _mm256_set1_epi32(0x7));
}

FAISS_ALWAYS_INLINE __m512i unpack_16x1bit_to_u32(const uint8_t* code, int i) {
    const uint32_t packed = load_u16(code + (static_cast<size_t>(i) >> 3));
    const __m512i shifts = _mm512_setr_epi32(
            0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m512i indices =
            _mm512_srlv_epi32(_mm512_set1_epi32(packed), shifts);
    return _mm512_and_si512(indices, _mm512_set1_epi32(0x1));
}

FAISS_ALWAYS_INLINE __m512i unpack_16x2bit_to_u32(const uint8_t* code, int i) {
    const uint32_t packed = load_u32(code + (static_cast<size_t>(i) >> 2));
    const __m512i shifts = _mm512_setr_epi32(
            0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i indices =
            _mm512_srlv_epi32(_mm512_set1_epi32(packed), shifts);
    return _mm512_and_si512(indices, _mm512_set1_epi32(0x3));
}

FAISS_ALWAYS_INLINE __m512i unpack_16x3bit_to_u32(const uint8_t* code, int i) {
    const size_t byte_offset = (static_cast<size_t>(i) >> 4) * 6;
    const __m256i low = unpack_8x3bit_to_u32(load_u24(code + byte_offset));
    const __m256i high = unpack_8x3bit_to_u32(load_u24(code + byte_offset + 3));
    __m512i indices = _mm512_castsi256_si512(low);
    return _mm512_inserti32x8(indices, high, 1);
}

FAISS_ALWAYS_INLINE __m512i unpack_16x4bit_to_u32(const uint8_t* code, int i) {
    const uint64_t packed = load_u64(code + (static_cast<size_t>(i) >> 1));
    const __m256i shifts = _mm256_setr_epi32(0, 4, 8, 12, 16, 20, 24, 28);
    const __m256i low = _mm256_and_si256(
            _mm256_srlv_epi32(_mm256_set1_epi32((uint32_t)packed), shifts),
            _mm256_set1_epi32(0xf));
    const __m256i high = _mm256_and_si256(
            _mm256_srlv_epi32(
                    _mm256_set1_epi32((uint32_t)(packed >> 32)), shifts),
            _mm256_set1_epi32(0xf));
    __m512i indices = _mm512_castsi256_si512(low);
    return _mm512_inserti32x8(indices, high, 1);
}

} // namespace

/**********************************************************
 * Codecs
 **********************************************************/

template <>
struct Codec8bit<THE_LEVEL_TO_DISPATCH> : Codec8bit<SIMDLevel::NONE> {
    static FAISS_ALWAYS_INLINE simd16float32
    decode_16_components(const uint8_t* code, size_t i) {
        const __m128i c16 = _mm_loadu_si128((__m128i*)(code + i));
        const __m512i i32 = _mm512_cvtepu8_epi32(c16);
        const __m512 f16 = _mm512_cvtepi32_ps(i32);
        const __m512 half_one_255 = _mm512_set1_ps(0.5f / 255.f);
        const __m512 one_255 = _mm512_set1_ps(1.f / 255.f);
        return simd16float32(_mm512_fmadd_ps(f16, one_255, half_one_255));
    }
};

template <>
struct Codec4bit<THE_LEVEL_TO_DISPATCH> : Codec4bit<SIMDLevel::NONE> {
    static FAISS_ALWAYS_INLINE simd16float32
    decode_16_components(const uint8_t* code, size_t i) {
        uint64_t c8 = *(uint64_t*)(code + (i >> 1));
        uint64_t mask = 0x0f0f0f0f0f0f0f0f;
        uint64_t c8ev = c8 & mask;
        uint64_t c8od = (c8 >> 4) & mask;

        __m128i c16 =
                _mm_unpacklo_epi8(_mm_set1_epi64x(c8ev), _mm_set1_epi64x(c8od));
        __m256i c8lo = _mm256_cvtepu8_epi32(c16);
        __m256i c8hi = _mm256_cvtepu8_epi32(_mm_srli_si128(c16, 8));
        __m512i i16 = _mm512_castsi256_si512(c8lo);
        i16 = _mm512_inserti32x8(i16, c8hi, 1);
        __m512 f16 = _mm512_cvtepi32_ps(i16);
        const __m512 half_one_255 = _mm512_set1_ps(0.5f / 15.f);
        const __m512 one_255 = _mm512_set1_ps(1.f / 15.f);
        return simd16float32(_mm512_fmadd_ps(f16, one_255, half_one_255));
    }
};

template <>
struct Codec6bit<THE_LEVEL_TO_DISPATCH> : Codec6bit<SIMDLevel::NONE> {
    static FAISS_ALWAYS_INLINE simd16float32
    decode_16_components(const uint8_t* code, size_t i) {
        // pure AVX512 implementation (not necessarily the fastest).
        // see:
        // https://github.com/zilliztech/knowhere/blob/main/thirdparty/faiss/faiss/impl/ScalarQuantizerCodec_avx512.h

        // clang-format off

        // 16 components, 16x6 bit=12 bytes
        const __m128i bit_6v =
                _mm_maskz_loadu_epi8(0b0000111111111111, code + (i >> 2) * 3);
        const __m256i bit_6v_256 = _mm256_broadcast_i32x4(bit_6v);

        // 00 01 02 03 04 05 06 07 08 09 0A 0B 0C 0D 0E 0F
        // 00          01          02          03
        const __m256i shuffle_mask = _mm256_setr_epi16(
                short(0xFF00), 0x0100, 0x0201, short(0xFF02),
                short(0xFF03), 0x0403, 0x0504, short(0xFF05),
                short(0xFF06), 0x0706, 0x0807, short(0xFF08),
                short(0xFF09), 0x0A09, 0x0B0A, short(0xFF0B));
        const __m256i shuffled = _mm256_shuffle_epi8(bit_6v_256, shuffle_mask);

        // 0: xxxxxxxx xx543210
        // 1: xxxx5432 10xxxxxx
        // 2: xxxxxx54 3210xxxx
        // 3: xxxxxxxx 543210xx
        const __m256i shift_right_v = _mm256_setr_epi16(
                0x0U, 0x6U, 0x4U, 0x2U,
                0x0U, 0x6U, 0x4U, 0x2U,
                0x0U, 0x6U, 0x4U, 0x2U,
                0x0U, 0x6U, 0x4U, 0x2U);
        __m256i shuffled_shifted = _mm256_srlv_epi16(shuffled, shift_right_v);

        // remove unneeded bits
        shuffled_shifted =
                _mm256_and_si256(shuffled_shifted, _mm256_set1_epi16(0x003F));

        // scale
        const __m512 f8 =
                _mm512_cvtepi32_ps(_mm512_cvtepi16_epi32(shuffled_shifted));
        const __m512 half_one_255 = _mm512_set1_ps(0.5f / 63.f);
        const __m512 one_255 = _mm512_set1_ps(1.f / 63.f);
        return simd16float32(_mm512_fmadd_ps(f8, one_255, half_one_255));

        // clang-format on
    }
};

/**********************************************************
 * Quantizers (uniform and non-uniform)
 **********************************************************/

template <class Codec>
struct QuantizerTemplate<
        Codec,
        scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
        THE_LEVEL_TO_DISPATCH>
        : QuantizerTemplate<
                  Codec,
                  scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
                  SIMDLevel::NONE> {
    QuantizerTemplate(size_t d_in, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
                      SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m512 xi = Codec::decode_16_components(code, i).f;
        return simd16float32(_mm512_fmadd_ps(
                xi, _mm512_set1_ps(this->vdiff), _mm512_set1_ps(this->vmin)));
    }

    /// Raw codec decode without denormalization
    FAISS_ALWAYS_INLINE simd16float32
    decode_16_raw(const uint8_t* code, int i) const {
        return Codec::decode_16_components(code, i);
    }
};

template <class Codec>
struct QuantizerTemplate<
        Codec,
        scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
        THE_LEVEL_TO_DISPATCH>
        : QuantizerTemplate<
                  Codec,
                  scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
                  SIMDLevel::NONE> {
    QuantizerTemplate(size_t d_in, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
                      SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m512 xi = Codec::decode_16_components(code, i).f;
        return simd16float32(_mm512_fmadd_ps(
                xi,
                _mm512_loadu_ps(this->vdiff + i),
                _mm512_loadu_ps(this->vmin + i)));
    }
};

/**********************************************************
 * Lloyd-Max scalar quantizer
 **********************************************************/

// 1-bit Lloyd-Max AVX512: 16 comparisons → 2 bytes via mask compare.
// NLT_UQ is !(x < b), matching the scalar upper_bound tie-break.
template <>
struct QuantizerLloydMax<1, THE_LEVEL_TO_DISPATCH>
        : QuantizerLloydMaxBase<1, THE_LEVEL_TO_DISPATCH> {
    using Base = QuantizerLloydMaxBase<1, THE_LEVEL_TO_DISPATCH>;

    QuantizerLloydMax(size_t d_in, const std::vector<float>& trained)
            : Base(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        return simd16float32(_mm512_i32gather_ps(
                unpack_16x1bit_to_u32(code, i),
                this->centroids,
                sizeof(float)));
    }

    void encode_vector(const float* x, uint8_t* code) const final {
        __m512 boundary = _mm512_set1_ps(this->boundaries[0]);
        for (size_t i = 0; i < this->d; i += 16) {
            __m512 vals = _mm512_loadu_ps(x + i);
            __mmask16 mask = _mm512_cmp_ps_mask(vals, boundary, _CMP_NLT_UQ);
            uint16_t bits = _cvtmask16_u32(mask);
            memcpy(code + i / 8, &bits, sizeof(uint16_t));
        }
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < this->d; i += 16) {
            simd16float32 xi =
                    reconstruct_16_components(code, static_cast<int>(i));
            _mm512_storeu_ps(x + i, xi.f);
        }
    }
};

// 2-4 bit Lloyd-Max AVX512: decode via gather, encode stays scalar.
#define DEFINE_LLOYD_MAX_AVX512_MULTIBIT(NBITS, UNPACK_EXPR)                  \
    template <>                                                               \
    struct QuantizerLloydMax<NBITS, THE_LEVEL_TO_DISPATCH>                    \
            : QuantizerLloydMaxBase<NBITS, THE_LEVEL_TO_DISPATCH> {           \
        using Base = QuantizerLloydMaxBase<NBITS, THE_LEVEL_TO_DISPATCH>;     \
                                                                              \
        QuantizerLloydMax(size_t d_in, const std::vector<float>& trained)     \
                : Base(d_in, trained) {                                       \
            assert(d_in % 16 == 0);                                           \
        }                                                                     \
                                                                              \
        FAISS_ALWAYS_INLINE simd16float32                                     \
        reconstruct_16_components(const uint8_t* code, int i) const {         \
            return simd16float32(_mm512_i32gather_ps(                         \
                    (UNPACK_EXPR), this->centroids, sizeof(float)));          \
        }                                                                     \
                                                                              \
        void decode_vector(const uint8_t* code, float* x) const final {       \
            for (size_t i = 0; i < this->d; i += 16) {                        \
                simd16float32 xi =                                            \
                        reconstruct_16_components(code, static_cast<int>(i)); \
                _mm512_storeu_ps(x + i, xi.f);                                \
            }                                                                 \
        }                                                                     \
    }

DEFINE_LLOYD_MAX_AVX512_MULTIBIT(2, unpack_16x2bit_to_u32(code, i));
DEFINE_LLOYD_MAX_AVX512_MULTIBIT(3, unpack_16x3bit_to_u32(code, i));
DEFINE_LLOYD_MAX_AVX512_MULTIBIT(4, unpack_16x4bit_to_u32(code, i));

#undef DEFINE_LLOYD_MAX_AVX512_MULTIBIT

// 8-bit Lloyd-Max AVX512
template <>
struct QuantizerLloydMax<8, THE_LEVEL_TO_DISPATCH>
        : QuantizerLloydMaxBase<8, THE_LEVEL_TO_DISPATCH> {
    using Base = QuantizerLloydMaxBase<8, THE_LEVEL_TO_DISPATCH>;

    QuantizerLloydMax(size_t d_in, const std::vector<float>& trained)
            : Base(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        const __m128i packed = _mm_loadu_si128(
                (const __m128i*)(code + static_cast<size_t>(i)));
        const __m512i indices = _mm512_cvtepu8_epi32(packed);
        return simd16float32(
                _mm512_i32gather_ps(indices, this->centroids, sizeof(float)));
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < this->d; i += 16) {
            simd16float32 xi =
                    reconstruct_16_components(code, static_cast<int>(i));
            _mm512_storeu_ps(x + i, xi.f);
        }
    }
};

/**********************************************************
 * FP16 Quantizer
 **********************************************************/

template <>
struct QuantizerFP16<THE_LEVEL_TO_DISPATCH>
        : QuantizerFP16Base<THE_LEVEL_TO_DISPATCH> {
    using QuantizerFP16Base<THE_LEVEL_TO_DISPATCH>::QuantizerFP16Base;

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m256i codei = _mm256_loadu_si256((const __m256i*)(code + 2 * i));
        return simd16float32(_mm512_cvtph_ps(codei));
    }

    /// Components i .. i + 15 selected by mask, the others 0. Reads no byte
    /// past the selected components.
    FAISS_ALWAYS_INLINE simd16float32 reconstruct_16_components_masked(
            const uint8_t* code,
            int i,
            __mmask16 mask) const {
        __m256i codei = _mm256_maskz_loadu_epi16(mask, code + 2 * i);
        return simd16float32(_mm512_cvtph_ps(codei));
    }
};

/**********************************************************
 * BF16 Quantizer
 **********************************************************/

template <>
struct QuantizerBF16<THE_LEVEL_TO_DISPATCH>
        : QuantizerBF16Base<THE_LEVEL_TO_DISPATCH> {
    using QuantizerBF16Base<THE_LEVEL_TO_DISPATCH>::QuantizerBF16Base;

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m256i code_256i = _mm256_loadu_si256((const __m256i*)(code + 2 * i));
        return widen(code_256i);
    }

    /// Components i .. i + 15 selected by mask, the others 0. Reads no byte
    /// past the selected components.
    FAISS_ALWAYS_INLINE simd16float32 reconstruct_16_components_masked(
            const uint8_t* code,
            int i,
            __mmask16 mask) const {
        return widen(_mm256_maskz_loadu_epi16(mask, code + 2 * i));
    }

    static FAISS_ALWAYS_INLINE simd16float32 widen(__m256i code_256i) {
        __m512i code_512i = _mm512_cvtepu16_epi32(code_256i);
        code_512i = _mm512_slli_epi32(code_512i, 16);
        return simd16float32(_mm512_castsi512_ps(code_512i));
    }
};

/**********************************************************
 * 8bit Direct Quantizer
 **********************************************************/

template <>
struct Quantizer8bitDirect<THE_LEVEL_TO_DISPATCH>
        : Quantizer8bitDirectBase<THE_LEVEL_TO_DISPATCH> {
    Quantizer8bitDirect(size_t d_in, const std::vector<float>& trained)
            : Quantizer8bitDirectBase<THE_LEVEL_TO_DISPATCH>(d_in, trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m128i x16 = _mm_loadu_si128((__m128i*)(code + i)); // 16 * int8
        __m512i y16 = _mm512_cvtepu8_epi32(x16);             // 16 * int32
        return simd16float32(_mm512_cvtepi32_ps(y16));       // 16 * float32
    }
};

/**********************************************************
 * 8bit Direct Signed Quantizer
 **********************************************************/

template <>
struct Quantizer8bitDirectSigned<THE_LEVEL_TO_DISPATCH>
        : Quantizer8bitDirectSignedBase<THE_LEVEL_TO_DISPATCH> {
    Quantizer8bitDirectSigned(size_t d_in, const std::vector<float>& trained)
            : Quantizer8bitDirectSignedBase<THE_LEVEL_TO_DISPATCH>(
                      d_in,
                      trained) {
        assert(d_in % 16 == 0);
    }

    FAISS_ALWAYS_INLINE simd16float32
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m128i x16 = _mm_loadu_si128((__m128i*)(code + i)); // 16 * int8
        __m512i y16 = _mm512_cvtepu8_epi32(x16);             // 16 * int32
        __m512i c16 = _mm512_set1_epi32(128);
        __m512i z16 = _mm512_sub_epi32(y16, c16); // subtract 128 from all lanes
        return simd16float32(_mm512_cvtepi32_ps(z16)); // 16 * float32
    }
};

/**********************************************************
 * Similarities (L2 and IP)
 **********************************************************/

template <>
struct SimilarityL2<THE_LEVEL_TO_DISPATCH> {
    static constexpr int simdwidth = 16;
    static constexpr SIMDLevel simd_level = THE_LEVEL_TO_DISPATCH;
    static constexpr MetricType metric_type = METRIC_L2;

    const float *y, *yi;

    explicit SimilarityL2(const float* y_in) : y(y_in), yi(nullptr) {}

    simd16float32 accu16;

    FAISS_ALWAYS_INLINE void begin_16() {
        accu16.clear();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_16_components(simd16float32 x) {
        simd16float32 yiv(yi);
        yi += 16;
        simd16float32 tmp = yiv - x;
        accu16 = accu16 + tmp * tmp;
    }

    FAISS_ALWAYS_INLINE void add_16_components_2(
            simd16float32 x,
            simd16float32 y_2) {
        simd16float32 tmp = y_2 - x;
        accu16 = accu16 + tmp * tmp;
    }

    FAISS_ALWAYS_INLINE void fmadd_16_components_2(
            simd16float32 x,
            simd16float32 y_2) {
        simd16float32 tmp = y_2 - x;
        accu16 = fmadd(tmp, tmp, accu16);
    }

    FAISS_ALWAYS_INLINE float result_16() {
        return horizontal_add(accu16);
    }

    static void adjust_query_for_raw_decode(
            const float* x,
            float* q_adj,
            size_t d,
            float vmin,
            float vdiff,
            float& scale_factor,
            float& bias) {
        float inv_vdiff = (vdiff != 0) ? 1.0f / vdiff : 0.0f;
        for (size_t i = 0; i < d; i++) {
            q_adj[i] = (x[i] - vmin) * inv_vdiff;
        }
        scale_factor = vdiff * vdiff;
        bias = 0;
    }
};

template <>
struct SimilarityIP<THE_LEVEL_TO_DISPATCH> {
    static constexpr int simdwidth = 16;
    static constexpr SIMDLevel simd_level = THE_LEVEL_TO_DISPATCH;
    static constexpr MetricType metric_type = METRIC_INNER_PRODUCT;

    const float *y, *yi;

    explicit SimilarityIP(const float* y_in) : y(y_in), yi(nullptr) {}

    simd16float32 accu16;

    FAISS_ALWAYS_INLINE void begin_16() {
        accu16.clear();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_16_components(simd16float32 x) {
        simd16float32 yiv(yi);
        yi += 16;
        accu16 = accu16 + yiv * x;
    }

    FAISS_ALWAYS_INLINE void add_16_components_2(
            simd16float32 x1,
            simd16float32 x2) {
        accu16 = accu16 + x1 * x2;
    }

    FAISS_ALWAYS_INLINE void fmadd_16_components_2(
            simd16float32 x1,
            simd16float32 x2) {
        accu16 = fmadd(x1, x2, accu16);
    }

    FAISS_ALWAYS_INLINE float result_16() {
        return horizontal_add(accu16);
    }

    static void adjust_query_for_raw_decode(
            const float* x,
            float* q_adj,
            size_t d,
            float vmin,
            float vdiff,
            float& scale_factor,
            float& bias) {
        float sum_q = 0;
        for (size_t i = 0; i < d; i++) {
            q_adj[i] = x[i];
            sum_q += x[i];
        }
        scale_factor = vdiff;
        bias = vmin * sum_q;
    }
};

/**********************************************************
 * Distance Computers
 **********************************************************/

namespace {

/// 16 lanes to 4: lanes j, j + 4, j + 8 and j + 12 summed into lane j.
FAISS_ALWAYS_INLINE __m128 reduce_16_to_4(__m512 a) {
    const __m256 hi =
            _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1));
    const __m256 s8 = _mm256_add_ps(_mm512_castps512_ps256(a), hi);
    return _mm_add_ps(_mm256_castps256_ps128(s8), _mm256_extractf128_ps(s8, 1));
}

} // namespace

template <class Quantizer, class Similarity, bool four_acc>
struct DCTemplate<Quantizer, Similarity, THE_LEVEL_TO_DISPATCH, four_acc>
        : SQDistanceComputer {
    using Sim = Similarity;

    Quantizer quant;

    // Pre-adjusted query buffer for uniform quantizers
    std::vector<float> q_adj;
    float scale_factor = 0;
    float bias = 0;

    static constexpr bool has_decode_raw() {
        return requires(const Quantizer& q, const uint8_t* c, int i) {
            { q.decode_16_raw(c, i) };
        };
    }

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {
        if constexpr (has_decode_raw()) {
            q_adj.resize(d);
        }
    }

    /// The quantizer can decode a partial block, so d need not be a
    /// multiple of 16.
    static constexpr bool has_masked_tail() {
        return requires(const Quantizer& q, const uint8_t* c) {
            { q.reconstruct_16_components_masked(c, 0, __mmask16(0)) };
        };
    }

    /// Adds the partial last block, from component i, of a d that is not a
    /// multiple of 16.
    FAISS_ALWAYS_INLINE void add_tail(
            Similarity& sim,
            const float* x,
            const uint8_t* code,
            size_t i) const {
        if constexpr (has_masked_tail()) {
            if (i < quant.d) {
                const __mmask16 mask = __mmask16((1u << (quant.d - i)) - 1);
                sim.fmadd_16_components_2(
                        quant.reconstruct_16_components_masked(
                                code, static_cast<int>(i), mask),
                        simd16float32(_mm512_maskz_loadu_ps(mask, x + i)));
            }
        }
    }

    /// Similarity terms of one code with four accumulators.
    FAISS_ALWAYS_INLINE __m512
    accumulate_4(const float* x, const uint8_t* code) const {
        struct Acc : Similarity {
            Acc() : Similarity(nullptr) {}
        };
        Acc s[4];
        for (int j = 0; j < 4; j++) {
            s[j].begin_16();
        }
        const size_t d = quant.d;
        size_t i = 0;
        for (; i + 64 <= d; i += 64) {
            for (int j = 0; j < 4; j++) {
                s[j].fmadd_16_components_2(
                        quant.reconstruct_16_components(
                                code, static_cast<int>(i + 16 * j)),
                        simd16float32(x + i + 16 * j));
            }
        }
        for (; i + 16 <= d; i += 16) {
            s[0].fmadd_16_components_2(
                    quant.reconstruct_16_components(code, static_cast<int>(i)),
                    simd16float32(x + i));
        }
        add_tail(s[0], x, code, i);
        return _mm512_add_ps(
                _mm512_add_ps(s[0].accu16.f, s[1].accu16.f),
                _mm512_add_ps(s[2].accu16.f, s[3].accu16.f));
    }

    float compute_distance(const float* x, const uint8_t* code) const {
        if constexpr (four_acc) {
            return reduce_4(reduce_16_to_4(accumulate_4(x, code)));
        }
        Similarity sim(x);
        sim.begin_16();
        const size_t d16 = quant.d & ~size_t(15);
        for (size_t i = 0; i < d16; i += 16) {
            simd16float32 xi = quant.reconstruct_16_components(code, i);
            sim.add_16_components(xi);
        }
        add_tail(sim, x, code, d16);
        return sim.result_16();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin_16();
        const size_t d16 = quant.d & ~size_t(15);
        for (size_t i = 0; i < d16; i += 16) {
            simd16float32 x1 = quant.reconstruct_16_components(code1, i);
            simd16float32 x2 = quant.reconstruct_16_components(code2, i);
            sim.add_16_components_2(x1, x2);
        }
        if constexpr (has_masked_tail()) {
            if (d16 < quant.d) {
                const __mmask16 mask = __mmask16((1u << (quant.d - d16)) - 1);
                const int i = static_cast<int>(d16);
                sim.add_16_components_2(
                        quant.reconstruct_16_components_masked(code1, i, mask),
                        quant.reconstruct_16_components_masked(code2, i, mask));
            }
        }
        return sim.result_16();
    }

    void set_query(const float* x) final {
        q = x;
        if constexpr (has_decode_raw()) {
            Sim::adjust_query_for_raw_decode(
                    x,
                    q_adj.data(),
                    quant.d,
                    quant.vmin,
                    quant.vdiff,
                    scale_factor,
                    bias);
        }
    }

    float query_to_code_predecoded(const uint8_t* code) const {
        Similarity sim(q_adj.data());
        sim.begin_16();
        for (size_t i = 0; i < quant.d; i += 16) {
            simd16float32 xi = quant.decode_16_raw(code, i);
            sim.add_16_components(xi);
        }
        return bias + scale_factor * sim.result_16();
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        if constexpr (has_decode_raw()) {
            return query_to_code_predecoded(code);
        } else {
            return compute_distance(q, code);
        }
    }

    void query_to_codes_batch_4(
            const uint8_t* code_0,
            const uint8_t* code_1,
            const uint8_t* code_2,
            const uint8_t* code_3,
            float& dis0,
            float& dis1,
            float& dis2,
            float& dis3) const final {
        if constexpr (four_acc) {
            alignas(16) float dis[4];
            _mm_store_ps(
                    dis,
                    reduce_4x4(
                            reduce_16_to_4(accumulate_4(q, code_0)),
                            reduce_16_to_4(accumulate_4(q, code_1)),
                            reduce_16_to_4(accumulate_4(q, code_2)),
                            reduce_16_to_4(accumulate_4(q, code_3))));
            dis0 = dis[0];
            dis1 = dis[1];
            dis2 = dis[2];
            dis3 = dis[3];
            return;
        }
        Similarity sim0(q);
        Similarity sim1(q);
        Similarity sim2(q);
        Similarity sim3(q);

        sim0.begin_16();
        sim1.begin_16();
        sim2.begin_16();
        sim3.begin_16();

        const size_t d16 = quant.d & ~size_t(15);
        for (size_t i = 0; i < d16; i += 16) {
            simd16float32 xi0 = quant.reconstruct_16_components(code_0, i);
            simd16float32 xi1 = quant.reconstruct_16_components(code_1, i);
            simd16float32 xi2 = quant.reconstruct_16_components(code_2, i);
            simd16float32 xi3 = quant.reconstruct_16_components(code_3, i);
            sim0.add_16_components(xi0);
            sim1.add_16_components(xi1);
            sim2.add_16_components(xi2);
            sim3.add_16_components(xi3);
        }
        add_tail(sim0, q, code_0, d16);
        add_tail(sim1, q, code_1, d16);
        add_tail(sim2, q, code_2, d16);
        add_tail(sim3, q, code_3, d16);

        dis0 = sim0.result_16();
        dis1 = sim1.result_16();
        dis2 = sim2.result_16();
        dis3 = sim3.result_16();
    }
};

// QT_8bit + IP: the precomputed form of the AVX2 specialization, 16 dims per
// convert and FMA.
template <bool four_acc>
struct DCTemplate<
        QuantizerTemplate<
                Codec8bit<THE_LEVEL_TO_DISPATCH>,
                QuantizerTemplateScaling::NON_UNIFORM,
                THE_LEVEL_TO_DISPATCH>,
        SimilarityIP<THE_LEVEL_TO_DISPATCH>,
        THE_LEVEL_TO_DISPATCH,
        four_acc> : SQDistanceComputer {
    using Quantizer = QuantizerTemplate<
            Codec8bit<THE_LEVEL_TO_DISPATCH>,
            QuantizerTemplateScaling::NON_UNIFORM,
            THE_LEVEL_TO_DISPATCH>;
    using Sim = SimilarityIP<THE_LEVEL_TO_DISPATCH>;

    Quantizer quant;
    std::vector<float> a, rmin, qa;
    float bias = 0;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained), a(d), rmin(d), qa(d) {
        if (!trained.empty()) {
            sq8::make_coefficients(trained.data(), d, a.data(), rmin.data());
        }
    }

    void set_query(const float* x) final {
        q = x;
        bias = 0;
        for (size_t i = 0; i < quant.d; i++) {
            qa[i] = x[i] * a[i];
            bias += x[i] * rmin[i];
        }
    }

    static FAISS_ALWAYS_INLINE __m512 codes_16(const uint8_t* code) {
        return _mm512_cvtepi32_ps(
                _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i*)code)));
    }

    /// sum_i qa[i] * code[i] of N codes, in 4 lanes each. The N codes share
    /// each qa load. With four_acc, dims i + 16 * j of each 64 go to
    /// accumulator j of the code, so a code sums the same way for any N.
    template <size_t N>
    FAISS_ALWAYS_INLINE void accumulate(
            const uint8_t* const* code_ptrs,
            __m128* sums) const {
        constexpr size_t n_acc = four_acc ? 4 : 1;
        __m512 acc[N][n_acc];
        for (size_t n = 0; n < N; n++) {
            for (size_t j = 0; j < n_acc; j++) {
                acc[n][j] = _mm512_setzero_ps();
            }
        }
        const size_t d = quant.d;
        size_t i = 0;
        if constexpr (four_acc) {
            for (; i + 64 <= d; i += 64) {
                for (size_t j = 0; j < 4; j++) {
                    const __m512 qa16 = _mm512_loadu_ps(qa.data() + i + 16 * j);
                    for (size_t n = 0; n < N; n++) {
                        acc[n][j] = _mm512_fmadd_ps(
                                qa16,
                                codes_16(code_ptrs[n] + i + 16 * j),
                                acc[n][j]);
                    }
                }
            }
        }
        for (; i < d; i += 16) {
            const __m512 qa16 = _mm512_loadu_ps(qa.data() + i);
            for (size_t n = 0; n < N; n++) {
                acc[n][0] = _mm512_fmadd_ps(
                        qa16, codes_16(code_ptrs[n] + i), acc[n][0]);
            }
        }
        for (size_t n = 0; n < N; n++) {
            __m512 sum = acc[n][0];
            if constexpr (four_acc) {
                sum = _mm512_add_ps(
                        _mm512_add_ps(acc[n][0], acc[n][1]),
                        _mm512_add_ps(acc[n][2], acc[n][3]));
            }
            sums[n] = reduce_16_to_4(sum);
        }
    }

    float query_to_code(const uint8_t* code) const final {
        __m128 sum;
        accumulate<1>(&code, &sum);
        return bias + reduce_4(sum);
    }

    void query_to_codes_batch_4(
            const uint8_t* code_0,
            const uint8_t* code_1,
            const uint8_t* code_2,
            const uint8_t* code_3,
            float& dis0,
            float& dis1,
            float& dis2,
            float& dis3) const final {
        const uint8_t* code_ptrs[4] = {code_0, code_1, code_2, code_3};
        __m128 sums[4];
        accumulate<4>(code_ptrs, sums);
        alignas(16) float dis[4];
        _mm_store_ps(dis, reduce_4x4(sums[0], sums[1], sums[2], sums[3]));
        dis0 = bias + dis[0];
        dis1 = bias + dis[1];
        dis2 = bias + dis[2];
        dis3 = bias + dis[3];
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        const uint8_t* c1 = codes + i * code_size;
        const uint8_t* c2 = codes + j * code_size;
        Sim sim(nullptr);
        sim.begin_16();
        for (size_t k = 0; k < quant.d; k += 16) {
            simd16float32 x1 = quant.reconstruct_16_components(c1, k);
            simd16float32 x2 = quant.reconstruct_16_components(c2, k);
            sim.add_16_components_2(x1, x2);
        }
        return sim.result_16();
    }
};

} // namespace scalar_quantizer

} // namespace faiss
