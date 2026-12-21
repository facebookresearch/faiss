/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/impl/ScalarQuantizer.h>

#include <algorithm>
#include <cstdio>

#include <faiss/impl/platform_macros.h>

#ifdef __SSE__
#include <immintrin.h>
#endif

#include <faiss/IndexIVF.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/utils/bf16.h>
#include <faiss/utils/fp16.h>
#include <faiss/utils/utils.h>

namespace faiss {

/*******************************************************************
 * ScalarQuantizer implementation
 *
 * The main source of complexity is to support combinations of 4
 * variants without incurring runtime tests or virtual function calls:
 *
 * - 4 / 8 bits per code component
 * - uniform / non-uniform
 * - IP / L2 distance search
 * - scalar / AVX distance computation
 *
 * The appropriate Quantizer object is returned via select_quantizer
 * that hides the template mess.
 ********************************************************************/

#if defined(__AVX512F__) && defined(__F16C__)
#define USE_AVX512_F16C
#elif defined(__AVX2__)
#ifdef __F16C__
#define USE_F16C
#else
#warning \
        "Cannot enable AVX optimizations in scalar quantizer if -mf16c is not set as well"
#endif
#endif

#if defined(__aarch64__)
#if defined(__GNUC__) && __GNUC__ < 8
#warning \
        "Cannot enable NEON optimizations in scalar quantizer if the compiler is GCC<8"
#else
#define USE_NEON
#endif
#endif

#if defined(__riscv) && defined(__riscv_vector)
#if defined(__GNUC__) && __GNUC__ < 12
#warning \
        "Cannot enable RVV optimizations in scalar quantizer if the compiler is GCC<12"
#else
#define USE_RVV

#include <riscv_vector.h>
#warning "✅Compiling with RVV support"
#endif
#endif

namespace {

typedef ScalarQuantizer::QuantizerType QuantizerType;
typedef ScalarQuantizer::RangeStat RangeStat;
using SQDistanceComputer = ScalarQuantizer::SQDistanceComputer;

/*******************************************************************
 * Codec: converts between values in [0, 1] and an index in a code
 * array. The "i" parameter is the vector component index (not byte
 * index).
 */

struct Codec8bit {
    static FAISS_ALWAYS_INLINE void encode_component(
            float x,
            uint8_t* code,
            int i) {
        code[i] = (int)(255 * x);
    }

    static FAISS_ALWAYS_INLINE float decode_component(
            const uint8_t* code,
            int i) {
        return (code[i] + 0.5f) / 255.0f;
    }

#if defined(__AVX512F__)
    static FAISS_ALWAYS_INLINE __m512
    decode_16_components(const uint8_t* code, int i) {
        const __m128i c16 = _mm_loadu_si128((__m128i*)(code + i));
        const __m512i i32 = _mm512_cvtepu8_epi32(c16);
        const __m512 f16 = _mm512_cvtepi32_ps(i32);
        const __m512 half_one_255 = _mm512_set1_ps(0.5f / 255.f);
        const __m512 one_255 = _mm512_set1_ps(1.f / 255.f);
        return _mm512_fmadd_ps(f16, one_255, half_one_255);
    }
#elif defined(__AVX2__)
    static FAISS_ALWAYS_INLINE __m256
    decode_8_components(const uint8_t* code, int i) {
        const uint64_t c8 = *(uint64_t*)(code + i);

        const __m128i i8 = _mm_set1_epi64x(c8);
        const __m256i i32 = _mm256_cvtepu8_epi32(i8);
        const __m256 f8 = _mm256_cvtepi32_ps(i32);
        const __m256 half_one_255 = _mm256_set1_ps(0.5f / 255.f);
        const __m256 one_255 = _mm256_set1_ps(1.f / 255.f);
        return _mm256_fmadd_ps(f8, one_255, half_one_255);
    }
#endif

#ifdef USE_NEON
    static FAISS_ALWAYS_INLINE float32x4x2_t
    decode_8_components(const uint8_t* code, int i) {
        float32_t result[8] = {};
        for (size_t j = 0; j < 8; j++) {
            result[j] = decode_component(code, i + j);
        }
        float32x4_t res1 = vld1q_f32(result);
        float32x4_t res2 = vld1q_f32(result + 4);
        return {res1, res2};
    }
#endif

#ifdef USE_RVV
    static FAISS_ALWAYS_INLINE vfloat32m1x2_t
    decode_8_components(const uint8_t* code, int i) {
        float result[8] = {};
        for (size_t j = 0; j < 8; j++) {
            result[j] = decode_component(code, i + j);
        }
        vfloat32m1_t res1 = __riscv_vle32_v_f32m1(result, 4);
        vfloat32m1_t res2 = __riscv_vle32_v_f32m1(result + 4, 4);
        return __riscv_vcreate_v_f32m1x2(res1, res2);
    }
#endif
};

struct Codec4bit {
    static FAISS_ALWAYS_INLINE void encode_component(
            float x,
            uint8_t* code,
            int i) {
        code[i / 2] |= (int)(x * 15.0) << ((i & 1) << 2);
    }

    static FAISS_ALWAYS_INLINE float decode_component(
            const uint8_t* code,
            int i) {
        return (((code[i / 2] >> ((i & 1) << 2)) & 0xf) + 0.5f) / 15.0f;
    }

#if defined(__AVX512F__)
    static FAISS_ALWAYS_INLINE __m512
    decode_16_components(const uint8_t* code, int i) {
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
        return _mm512_fmadd_ps(f16, one_255, half_one_255);
    }
#elif defined(__AVX2__)
    static FAISS_ALWAYS_INLINE __m256
    decode_8_components(const uint8_t* code, int i) {
        uint32_t c4 = *(uint32_t*)(code + (i >> 1));
        uint32_t mask = 0x0f0f0f0f;
        uint32_t c4ev = c4 & mask;
        uint32_t c4od = (c4 >> 4) & mask;

        // the 8 lower bytes of c8 contain the values
        __m128i c8 =
                _mm_unpacklo_epi8(_mm_set1_epi32(c4ev), _mm_set1_epi32(c4od));
        __m128i c4lo = _mm_cvtepu8_epi32(c8);
        __m128i c4hi = _mm_cvtepu8_epi32(_mm_srli_si128(c8, 4));
        __m256i i8 = _mm256_castsi128_si256(c4lo);
        i8 = _mm256_insertf128_si256(i8, c4hi, 1);
        __m256 f8 = _mm256_cvtepi32_ps(i8);
        __m256 half = _mm256_set1_ps(0.5f);
        f8 = _mm256_add_ps(f8, half);
        __m256 one_255 = _mm256_set1_ps(1.f / 15.f);
        return _mm256_mul_ps(f8, one_255);
    }
#endif

#ifdef USE_NEON
    static FAISS_ALWAYS_INLINE float32x4x2_t
    decode_8_components(const uint8_t* code, int i) {
        float32_t result[8] = {};
        for (size_t j = 0; j < 8; j++) {
            result[j] = decode_component(code, i + j);
        }
        float32x4_t res1 = vld1q_f32(result);
        float32x4_t res2 = vld1q_f32(result + 4);
        return {res1, res2};
    }
#endif

#ifdef USE_RVV
    static FAISS_ALWAYS_INLINE vfloat32m1x2_t
    decode_8_components(const uint8_t* code, int i) {
        float result[8] = {};
        for (size_t j = 0; j < 8; j++) {
            result[j] = decode_component(code, i + j);
        }
        vfloat32m1_t res1 = __riscv_vle32_v_f32m1(result, 4);
        vfloat32m1_t res2 = __riscv_vle32_v_f32m1(result + 4, 4);
        return __riscv_vcreate_v_f32m1x2(res1, res2);
    }
#endif
};

struct Codec6bit {
    static FAISS_ALWAYS_INLINE void encode_component(
            float x,
            uint8_t* code,
            int i) {
        int bits = (int)(x * 63.0);
        code += (i >> 2) * 3;
        switch (i & 3) {
            case 0:
                code[0] |= bits;
                break;
            case 1:
                code[0] |= bits << 6;
                code[1] |= bits >> 2;
                break;
            case 2:
                code[1] |= bits << 4;
                code[2] |= bits >> 4;
                break;
            case 3:
                code[2] |= bits << 2;
                break;
        }
    }

    static FAISS_ALWAYS_INLINE float decode_component(
            const uint8_t* code,
            int i) {
        uint8_t bits;
        code += (i >> 2) * 3;
        switch (i & 3) {
            case 0:
                bits = code[0] & 0x3f;
                break;
            case 1:
                bits = code[0] >> 6;
                bits |= (code[1] & 0xf) << 2;
                break;
            case 2:
                bits = code[1] >> 4;
                bits |= (code[2] & 3) << 4;
                break;
            case 3:
                bits = code[2] >> 2;
                break;
        }
        return (bits + 0.5f) / 63.0f;
    }

#if defined(__AVX512F__)

    static FAISS_ALWAYS_INLINE __m512
    decode_16_components(const uint8_t* code, int i) {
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
                0xFF00, 0x0100, 0x0201, 0xFF02,
                0xFF03, 0x0403, 0x0504, 0xFF05,
                0xFF06, 0x0706, 0x0807, 0xFF08,
                0xFF09, 0x0A09, 0x0B0A, 0xFF0B);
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
        return _mm512_fmadd_ps(f8, one_255, half_one_255);

        // clang-format on
    }

#elif defined(__AVX2__)

    /* Load 6 bytes that represent 8 6-bit values, return them as a
     * 8*32 bit vector register */
    static FAISS_ALWAYS_INLINE __m256i load6(const uint16_t* code16) {
        const __m128i perm = _mm_set_epi8(
                -1, 5, 5, 4, 4, 3, -1, 3, -1, 2, 2, 1, 1, 0, -1, 0);
        const __m256i shifts = _mm256_set_epi32(2, 4, 6, 0, 2, 4, 6, 0);

        // load 6 bytes
        __m128i c1 =
                _mm_set_epi16(0, 0, 0, 0, 0, code16[2], code16[1], code16[0]);

        // put in 8 * 32 bits
        __m128i c2 = _mm_shuffle_epi8(c1, perm);
        __m256i c3 = _mm256_cvtepi16_epi32(c2);

        // shift and mask out useless bits
        __m256i c4 = _mm256_srlv_epi32(c3, shifts);
        __m256i c5 = _mm256_and_si256(_mm256_set1_epi32(63), c4);
        return c5;
    }

    static FAISS_ALWAYS_INLINE __m256
    decode_8_components(const uint8_t* code, int i) {
        // // Faster code for Intel CPUs or AMD Zen3+, just keeping it here
        // // for the reference, maybe, it becomes used oned day.
        // const uint16_t* data16 = (const uint16_t*)(code + (i >> 2) * 3);
        // const uint32_t* data32 = (const uint32_t*)data16;
        // const uint64_t val = *data32 + ((uint64_t)data16[2] << 32);
        // const uint64_t vext = _pdep_u64(val, 0x3F3F3F3F3F3F3F3FULL);
        // const __m128i i8 = _mm_set1_epi64x(vext);
        // const __m256i i32 = _mm256_cvtepi8_epi32(i8);
        // const __m256 f8 = _mm256_cvtepi32_ps(i32);
        // const __m256 half_one_255 = _mm256_set1_ps(0.5f / 63.f);
        // const __m256 one_255 = _mm256_set1_ps(1.f / 63.f);
        // return _mm256_fmadd_ps(f8, one_255, half_one_255);

        __m256i i8 = load6((const uint16_t*)(code + (i >> 2) * 3));
        __m256 f8 = _mm256_cvtepi32_ps(i8);
        // this could also be done with bit manipulations but it is
        // not obviously faster
        const __m256 half_one_255 = _mm256_set1_ps(0.5f / 63.f);
        const __m256 one_255 = _mm256_set1_ps(1.f / 63.f);
        return _mm256_fmadd_ps(f8, one_255, half_one_255);
    }

#endif

#ifdef USE_NEON
    static FAISS_ALWAYS_INLINE float32x4x2_t
    decode_8_components(const uint8_t* code, int i) {
        float32_t result[8] = {};
        for (size_t j = 0; j < 8; j++) {
            result[j] = decode_component(code, i + j);
        }
        float32x4_t res1 = vld1q_f32(result);
        float32x4_t res2 = vld1q_f32(result + 4);
        return {res1, res2};
    }
#endif

#ifdef USE_RVV
    static FAISS_ALWAYS_INLINE vfloat32m1x2_t
    decode_8_components(const uint8_t* code, int i) {
        float result[8] = {};
        for (size_t j = 0; j < 8; j++) {
            result[j] = decode_component(code, i + j);
        }
        vfloat32m1_t res1 = __riscv_vle32_v_f32m1(result, 4);
        vfloat32m1_t res2 = __riscv_vle32_v_f32m1(result + 4, 4);
        return __riscv_vcreate_v_f32m1x2(res1, res2);
    }
#endif
};

/*******************************************************************
 * Quantizer: normalizes scalar vector components, then passes them
 * through a codec
 *******************************************************************/

enum class QuantizerTemplateScaling { UNIFORM = 0, NON_UNIFORM = 1 };

template <class Codec, QuantizerTemplateScaling SCALING, int SIMD>
struct QuantizerTemplate {};

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1>
        : ScalarQuantizer::SQuantizer {
    const size_t d;
    const float vmin, vdiff;

    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : d(d), vmin(trained[0]), vdiff(trained[1]) {}

    void encode_vector(const float* x, uint8_t* code) const final {
        for (size_t i = 0; i < d; i++) {
            float xi = 0;
            if (vdiff != 0) {
                xi = (x[i] - vmin) / vdiff;
                if (xi < 0) {
                    xi = 0;
                }
                if (xi > 1.0) {
                    xi = 1.0;
                }
            }
            Codec::encode_component(xi, code, i);
        }
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < d; i++) {
            float xi = Codec::decode_component(code, i);
            x[i] = vmin + xi * vdiff;
        }
    }

    FAISS_ALWAYS_INLINE float reconstruct_component(const uint8_t* code, int i)
            const {
        float xi = Codec::decode_component(code, i);
        return vmin + xi * vdiff;
    }
};

#if defined(__AVX512F__)

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 16>
        : QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1> {
    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1>(
                      d,
                      trained) {}

    FAISS_ALWAYS_INLINE __m512
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m512 xi = Codec::decode_16_components(code, i);
        return _mm512_fmadd_ps(
                xi, _mm512_set1_ps(this->vdiff), _mm512_set1_ps(this->vmin));
    }
};

#elif defined(__AVX2__)

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 8>
        : QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1> {
    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1>(
                      d,
                      trained) {}

    FAISS_ALWAYS_INLINE __m256
    reconstruct_8_components(const uint8_t* code, int i) const {
        __m256 xi = Codec::decode_8_components(code, i);
        return _mm256_fmadd_ps(
                xi, _mm256_set1_ps(this->vdiff), _mm256_set1_ps(this->vmin));
    }
};

#endif

#ifdef USE_NEON

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 8>
        : QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1> {
    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1>(
                      d,
                      trained) {}

    FAISS_ALWAYS_INLINE float32x4x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        float32x4x2_t xi = Codec::decode_8_components(code, i);
        return {vfmaq_f32(
                        vdupq_n_f32(this->vmin),
                        xi.val[0],
                        vdupq_n_f32(this->vdiff)),
                vfmaq_f32(
                        vdupq_n_f32(this->vmin),
                        xi.val[1],
                        vdupq_n_f32(this->vdiff))};
    }
};

#endif

#ifdef USE_RVV

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 8>
        : QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1> {
    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : QuantizerTemplate<Codec, QuantizerTemplateScaling::UNIFORM, 1>(
                      d,
                      trained) {}

    FAISS_ALWAYS_INLINE vfloat32m1x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        vfloat32m1x2_t xi = Codec::decode_8_components(code, i);
        return __riscv_vcreate_v_f32m1x2(
                __riscv_vfmacc_vv_f32m1(
                        __riscv_vfmv_v_f_f32m1(this->vmin, 4),
                        __riscv_vget_v_f32m1x2_f32m1(xi, 0),
                        __riscv_vfmv_v_f_f32m1(this->vdiff, 4),
                        4),
                __riscv_vfmacc_vv_f32m1(
                        __riscv_vfmv_v_f_f32m1(this->vmin, 4),
                        __riscv_vget_v_f32m1x2_f32m1(xi, 1),
                        __riscv_vfmv_v_f_f32m1(this->vdiff, 4),
                        4));
    }
};

#endif

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 1>
        : ScalarQuantizer::SQuantizer {
    const size_t d;
    const float *vmin, *vdiff;

    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : d(d), vmin(trained.data()), vdiff(trained.data() + d) {}

    void encode_vector(const float* x, uint8_t* code) const final {
        for (size_t i = 0; i < d; i++) {
            float xi = 0;
            if (vdiff[i] != 0) {
                xi = (x[i] - vmin[i]) / vdiff[i];
                if (xi < 0) {
                    xi = 0;
                }
                if (xi > 1.0) {
                    xi = 1.0;
                }
            }
            Codec::encode_component(xi, code, i);
        }
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < d; i++) {
            float xi = Codec::decode_component(code, i);
            x[i] = vmin[i] + xi * vdiff[i];
        }
    }

    FAISS_ALWAYS_INLINE float reconstruct_component(const uint8_t* code, int i)
            const {
        float xi = Codec::decode_component(code, i);
        return vmin[i] + xi * vdiff[i];
    }
};

#if defined(__AVX512F__)

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 16>
        : QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 1> {
    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      QuantizerTemplateScaling::NON_UNIFORM,
                      1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m512
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m512 xi = Codec::decode_16_components(code, i);
        return _mm512_fmadd_ps(
                xi,
                _mm512_loadu_ps(this->vdiff + i),
                _mm512_loadu_ps(this->vmin + i));
    }
};

#elif defined(__AVX2__)

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 8>
        : QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 1> {
    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      QuantizerTemplateScaling::NON_UNIFORM,
                      1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m256
    reconstruct_8_components(const uint8_t* code, int i) const {
        __m256 xi = Codec::decode_8_components(code, i);
        return _mm256_fmadd_ps(
                xi,
                _mm256_loadu_ps(this->vdiff + i),
                _mm256_loadu_ps(this->vmin + i));
    }
};

#endif

#ifdef USE_NEON

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 8>
        : QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 1> {
    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      QuantizerTemplateScaling::NON_UNIFORM,
                      1>(d, trained) {}

    FAISS_ALWAYS_INLINE float32x4x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        float32x4x2_t xi = Codec::decode_8_components(code, i);

        float32x4x2_t vmin_8 = vld1q_f32_x2(this->vmin + i);
        float32x4x2_t vdiff_8 = vld1q_f32_x2(this->vdiff + i);

        return {vfmaq_f32(vmin_8.val[0], xi.val[0], vdiff_8.val[0]),
                vfmaq_f32(vmin_8.val[1], xi.val[1], vdiff_8.val[1])};
    }
};

#endif

#ifdef USE_RVV

template <class Codec>
struct QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 8>
        : QuantizerTemplate<Codec, QuantizerTemplateScaling::NON_UNIFORM, 1> {
    QuantizerTemplate(size_t d, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      QuantizerTemplateScaling::NON_UNIFORM,
                      1>(d, trained) {}

    FAISS_ALWAYS_INLINE vfloat32m1x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        vfloat32m1x2_t xi = Codec::decode_8_components(code, i);

        vfloat32m1_t vmin_0 = __riscv_vle32_v_f32m1(this->vmin + i, 4);
        vfloat32m1_t vmin_1 = __riscv_vle32_v_f32m1(this->vmin + i + 4, 4);
        vfloat32m1_t vdiff_0 = __riscv_vle32_v_f32m1(this->vdiff + i, 4);
        vfloat32m1_t vdiff_1 = __riscv_vle32_v_f32m1(this->vdiff + i + 4, 4);

        return __riscv_vcreate_v_f32m1x2(
                __riscv_vfmacc_vv_f32m1(
                        vmin_0,
                        __riscv_vget_v_f32m1x2_f32m1(xi, 0),
                        vdiff_0,
                        4),
                __riscv_vfmacc_vv_f32m1(
                        vmin_1,
                        __riscv_vget_v_f32m1x2_f32m1(xi, 1),
                        vdiff_1,
                        4));
    }
};

#endif

/*******************************************************************
 * FP16 quantizer
 *******************************************************************/

template <int SIMDWIDTH>
struct QuantizerFP16 {};

template <>
struct QuantizerFP16<1> : ScalarQuantizer::SQuantizer {
    const size_t d;

    QuantizerFP16(size_t d, const std::vector<float>& /* unused */) : d(d) {}

    void encode_vector(const float* x, uint8_t* code) const final {
        for (size_t i = 0; i < d; i++) {
            ((uint16_t*)code)[i] = encode_fp16(x[i]);
        }
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < d; i++) {
            x[i] = decode_fp16(((uint16_t*)code)[i]);
        }
    }

    FAISS_ALWAYS_INLINE float reconstruct_component(const uint8_t* code, int i)
            const {
        return decode_fp16(((uint16_t*)code)[i]);
    }
};

#if defined(USE_AVX512_F16C)

template <>
struct QuantizerFP16<16> : QuantizerFP16<1> {
    QuantizerFP16(size_t d, const std::vector<float>& trained)
            : QuantizerFP16<1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m512
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m256i codei = _mm256_loadu_si256((const __m256i*)(code + 2 * i));
        return _mm512_cvtph_ps(codei);
    }
};

#endif

#if defined(USE_F16C)

template <>
struct QuantizerFP16<8> : QuantizerFP16<1> {
    QuantizerFP16(size_t d, const std::vector<float>& trained)
            : QuantizerFP16<1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m256
    reconstruct_8_components(const uint8_t* code, int i) const {
        __m128i codei = _mm_loadu_si128((const __m128i*)(code + 2 * i));
        return _mm256_cvtph_ps(codei);
    }
};

#endif

#ifdef USE_NEON

template <>
struct QuantizerFP16<8> : QuantizerFP16<1> {
    QuantizerFP16(size_t d, const std::vector<float>& trained)
            : QuantizerFP16<1>(d, trained) {}

    FAISS_ALWAYS_INLINE float32x4x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint16x4x2_t codei = vld1_u16_x2((const uint16_t*)(code + 2 * i));
        return {vcvt_f32_f16(vreinterpret_f16_u16(codei.val[0])),
                vcvt_f32_f16(vreinterpret_f16_u16(codei.val[1]))};
    }
};
#endif

#ifdef USE_RVV

template <>
struct QuantizerFP16<8> : QuantizerFP16<1> {
    QuantizerFP16(size_t d, const std::vector<float>& trained)
            : QuantizerFP16<1>(d, trained) {}

    FAISS_ALWAYS_INLINE vfloat32m1x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        const uint16_t* base = reinterpret_cast<const uint16_t*>(code);
        vuint16mf2_t u16_val0 = __riscv_vle16_v_u16mf2(base + 4 * i, 4);
        vuint16mf2_t u16_val1 = __riscv_vle16_v_u16mf2(base + 4 * i + 4, 4);

        vfloat32m1_t f32_val0 = __riscv_vfwcvt_f_f_v_f32m1(
                __riscv_vreinterpret_v_u16mf2_f16mf2(u16_val0), 4);
        vfloat32m1_t f32_val1 = __riscv_vfwcvt_f_f_v_f32m1(
                __riscv_vreinterpret_v_u16mf2_f16mf2(u16_val1), 4);

        return __riscv_vcreate_v_f32m1x2(f32_val0, f32_val1);
    }
};
#endif

/*******************************************************************
 * BF16 quantizer
 *******************************************************************/

template <int SIMDWIDTH>
struct QuantizerBF16 {};

template <>
struct QuantizerBF16<1> : ScalarQuantizer::SQuantizer {
    const size_t d;

    QuantizerBF16(size_t d, const std::vector<float>& /* unused */) : d(d) {}

    void encode_vector(const float* x, uint8_t* code) const final {
        for (size_t i = 0; i < d; i++) {
            ((uint16_t*)code)[i] = encode_bf16(x[i]);
        }
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < d; i++) {
            x[i] = decode_bf16(((uint16_t*)code)[i]);
        }
    }

    FAISS_ALWAYS_INLINE float reconstruct_component(const uint8_t* code, int i)
            const {
        return decode_bf16(((uint16_t*)code)[i]);
    }
};

#if defined(__AVX512F__)

template <>
struct QuantizerBF16<16> : QuantizerBF16<1> {
    QuantizerBF16(size_t d, const std::vector<float>& trained)
            : QuantizerBF16<1>(d, trained) {}
    FAISS_ALWAYS_INLINE __m512
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m256i code_256i = _mm256_loadu_si256((const __m256i*)(code + 2 * i));
        __m512i code_512i = _mm512_cvtepu16_epi32(code_256i);
        code_512i = _mm512_slli_epi32(code_512i, 16);
        return _mm512_castsi512_ps(code_512i);
    }
};

#elif defined(__AVX2__)

template <>
struct QuantizerBF16<8> : QuantizerBF16<1> {
    QuantizerBF16(size_t d, const std::vector<float>& trained)
            : QuantizerBF16<1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m256
    reconstruct_8_components(const uint8_t* code, int i) const {
        __m128i code_128i = _mm_loadu_si128((const __m128i*)(code + 2 * i));
        __m256i code_256i = _mm256_cvtepu16_epi32(code_128i);
        code_256i = _mm256_slli_epi32(code_256i, 16);
        return _mm256_castsi256_ps(code_256i);
    }
};

#endif

#ifdef USE_NEON

template <>
struct QuantizerBF16<8> : QuantizerBF16<1> {
    QuantizerBF16(size_t d, const std::vector<float>& trained)
            : QuantizerBF16<1>(d, trained) {}

    FAISS_ALWAYS_INLINE float32x4x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint16x4x2_t codei = vld1_u16_x2((const uint16_t*)(code + 2 * i));
        return {vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(codei.val[0]), 16)),
                vreinterpretq_f32_u32(
                        vshlq_n_u32(vmovl_u16(codei.val[1]), 16))};
    }
};
#endif

#ifdef USE_RVV

template <>
struct QuantizerBF16<8> : QuantizerBF16<1> {
    QuantizerBF16(size_t d, const std::vector<float>& trained)
            : QuantizerBF16<1>(d, trained) {}

    FAISS_ALWAYS_INLINE vfloat32m1x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        const uint16_t* base = reinterpret_cast<const uint16_t*>(code);

        vuint16mf2_t u16_val0 = __riscv_vle16_v_u16mf2(base + 4 * i, 4);
        vuint16mf2_t u16_val1 = __riscv_vle16_v_u16mf2(base + 4 * i + 4, 4);

        vuint32m1_t u32_val0 = __riscv_vzext_vf2_u32m1(u16_val0, 4);
        vuint32m1_t u32_val1 = __riscv_vzext_vf2_u32m1(u16_val1, 4);

        vuint32m1_t shifted0 = __riscv_vsll_vx_u32m1(u32_val0, 16, 4);
        vuint32m1_t shifted1 = __riscv_vsll_vx_u32m1(u32_val1, 16, 4);

        vfloat32m1_t f32_val0 = __riscv_vreinterpret_v_u32m1_f32m1(shifted0);
        vfloat32m1_t f32_val1 = __riscv_vreinterpret_v_u32m1_f32m1(shifted1);

        return __riscv_vcreate_v_f32m1x2(f32_val0, f32_val1);
    }
};
#endif

/*******************************************************************
 * 8bit_direct quantizer
 *******************************************************************/

template <int SIMDWIDTH>
struct Quantizer8bitDirect {};

template <>
struct Quantizer8bitDirect<1> : ScalarQuantizer::SQuantizer {
    const size_t d;

    Quantizer8bitDirect(size_t d, const std::vector<float>& /* unused */)
            : d(d) {}

    void encode_vector(const float* x, uint8_t* code) const final {
        for (size_t i = 0; i < d; i++) {
            code[i] = (uint8_t)x[i];
        }
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < d; i++) {
            x[i] = code[i];
        }
    }

    FAISS_ALWAYS_INLINE float reconstruct_component(const uint8_t* code, int i)
            const {
        return code[i];
    }
};

#if defined(__AVX512F__)

template <>
struct Quantizer8bitDirect<16> : Quantizer8bitDirect<1> {
    Quantizer8bitDirect(size_t d, const std::vector<float>& trained)
            : Quantizer8bitDirect<1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m512
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m128i x16 = _mm_loadu_si128((__m128i*)(code + i)); // 16 * int8
        __m512i y16 = _mm512_cvtepu8_epi32(x16);             // 16 * int32
        return _mm512_cvtepi32_ps(y16);                      // 16 * float32
    }
};

#elif defined(__AVX2__)

template <>
struct Quantizer8bitDirect<8> : Quantizer8bitDirect<1> {
    Quantizer8bitDirect(size_t d, const std::vector<float>& trained)
            : Quantizer8bitDirect<1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m256
    reconstruct_8_components(const uint8_t* code, int i) const {
        __m128i x8 = _mm_loadl_epi64((__m128i*)(code + i)); // 8 * int8
        __m256i y8 = _mm256_cvtepu8_epi32(x8);              // 8 * int32
        return _mm256_cvtepi32_ps(y8);                      // 8 * float32
    }
};

#endif

#ifdef USE_NEON

template <>
struct Quantizer8bitDirect<8> : Quantizer8bitDirect<1> {
    Quantizer8bitDirect(size_t d, const std::vector<float>& trained)
            : Quantizer8bitDirect<1>(d, trained) {}

    FAISS_ALWAYS_INLINE float32x4x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint8x8_t x8 = vld1_u8((const uint8_t*)(code + i));
        uint16x8_t y8 = vmovl_u8(x8);
        uint16x4_t y8_0 = vget_low_u16(y8);
        uint16x4_t y8_1 = vget_high_u16(y8);

        // convert uint16 -> uint32 -> fp32
        return {vcvtq_f32_u32(vmovl_u16(y8_0)), vcvtq_f32_u32(vmovl_u16(y8_1))};
    }
};

#endif

#ifdef USE_RVV

template <>
struct Quantizer8bitDirect<8> : Quantizer8bitDirect<1> {
    Quantizer8bitDirect(size_t d, const std::vector<float>& trained)
            : Quantizer8bitDirect<1>(d, trained) {}

    FAISS_ALWAYS_INLINE vfloat32m1x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        const uint8_t* base = code + i;

        vuint8mf4_t u8_val = __riscv_vle8_v_u8mf4(base, 8);

        vuint16mf2_t u16_val = __riscv_vzext_vf2_u16mf2(u8_val, 8);

        vuint16mf2_t u16_val_0 =
                __riscv_vslideup_vx_u16mf2(u16_val, u16_val, 0, 4);
        vuint16mf2_t u16_val_1 =
                __riscv_vslideup_vx_u16mf2(u16_val, u16_val, 4, 4);

        vuint32m1_t u32_val_0 = __riscv_vzext_vf2_u32m1(u16_val_0, 4);
        vuint32m1_t u32_val_1 = __riscv_vzext_vf2_u32m1(u16_val_1, 4);

        vfloat32m1_t f32_val_0 = __riscv_vreinterpret_v_u32m1_f32m1(u32_val_0);
        vfloat32m1_t f32_val_1 = __riscv_vreinterpret_v_u32m1_f32m1(u32_val_1);

        return __riscv_vcreate_v_f32m1x2(f32_val_0, f32_val_1);
    }
};
#endif

/*******************************************************************
 * 8bit_direct_signed quantizer
 *******************************************************************/

template <int SIMDWIDTH>
struct Quantizer8bitDirectSigned {};

template <>
struct Quantizer8bitDirectSigned<1> : ScalarQuantizer::SQuantizer {
    const size_t d;

    Quantizer8bitDirectSigned(size_t d, const std::vector<float>& /* unused */)
            : d(d) {}

    void encode_vector(const float* x, uint8_t* code) const final {
        for (size_t i = 0; i < d; i++) {
            code[i] = (uint8_t)(x[i] + 128);
        }
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < d; i++) {
            x[i] = code[i] - 128;
        }
    }

    FAISS_ALWAYS_INLINE float reconstruct_component(const uint8_t* code, int i)
            const {
        return code[i] - 128;
    }
};

#if defined(__AVX512F__)

template <>
struct Quantizer8bitDirectSigned<16> : Quantizer8bitDirectSigned<1> {
    Quantizer8bitDirectSigned(size_t d, const std::vector<float>& trained)
            : Quantizer8bitDirectSigned<1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m512
    reconstruct_16_components(const uint8_t* code, int i) const {
        __m128i x16 = _mm_loadu_si128((__m128i*)(code + i)); // 16 * int8
        __m512i y16 = _mm512_cvtepu8_epi32(x16);             // 16 * int32
        __m512i c16 = _mm512_set1_epi32(128);
        __m512i z16 = _mm512_sub_epi32(y16, c16); // subtract 128 from all lanes
        return _mm512_cvtepi32_ps(z16);           // 16 * float32
    }
};

#elif defined(__AVX2__)

template <>
struct Quantizer8bitDirectSigned<8> : Quantizer8bitDirectSigned<1> {
    Quantizer8bitDirectSigned(size_t d, const std::vector<float>& trained)
            : Quantizer8bitDirectSigned<1>(d, trained) {}

    FAISS_ALWAYS_INLINE __m256
    reconstruct_8_components(const uint8_t* code, int i) const {
        __m128i x8 = _mm_loadl_epi64((__m128i*)(code + i)); // 8 * int8
        __m256i y8 = _mm256_cvtepu8_epi32(x8);              // 8 * int32
        __m256i c8 = _mm256_set1_epi32(128);
        __m256i z8 = _mm256_sub_epi32(y8, c8); // subtract 128 from all lanes
        return _mm256_cvtepi32_ps(z8);         // 8 * float32
    }
};

#endif

#ifdef USE_NEON

template <>
struct Quantizer8bitDirectSigned<8> : Quantizer8bitDirectSigned<1> {
    Quantizer8bitDirectSigned(size_t d, const std::vector<float>& trained)
            : Quantizer8bitDirectSigned<1>(d, trained) {}

    FAISS_ALWAYS_INLINE float32x4x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint8x8_t x8 = vld1_u8((const uint8_t*)(code + i));
        uint16x8_t y8 = vmovl_u8(x8); // convert uint8 -> uint16
        uint16x4_t y8_0 = vget_low_u16(y8);
        uint16x4_t y8_1 = vget_high_u16(y8);

        float32x4_t z8_0 = vcvtq_f32_u32(
                vmovl_u16(y8_0)); // convert uint16 -> uint32 -> fp32
        float32x4_t z8_1 = vcvtq_f32_u32(vmovl_u16(y8_1));

        // subtract 128 to convert into signed numbers
        return {vsubq_f32(z8_0, vmovq_n_f32(128.0)),
                vsubq_f32(z8_1, vmovq_n_f32(128.0))};
    }
};

#endif

#ifdef USE_RVV

template <>
struct Quantizer8bitDirectSigned<8> : Quantizer8bitDirectSigned<1> {
    Quantizer8bitDirectSigned(size_t d, const std::vector<float>& trained)
            : Quantizer8bitDirectSigned<1>(d, trained) {}

    FAISS_ALWAYS_INLINE vfloat32m1x2_t
    reconstruct_8_components(const uint8_t* code, int i) const {
        vuint8m1_t x8 = __riscv_vle8_v_u8m1(code + i, 8);

        vuint16m2_t y16_all = __riscv_vzext_vf2_u16m2(x8, 8);

        vuint16m1_t y8_0 = __riscv_vget_v_u16m2_u16m1(y16_all, 0);
        vuint16m1_t y8_1 = __riscv_vget_v_u16m2_u16m1(y16_all, 1);

        vuint32m2_t u32_0 = __riscv_vzext_vf2_u32m2(y8_0, 4);
        vuint32m2_t u32_1 = __riscv_vzext_vf2_u32m2(y8_1, 4);

        vuint32m1_t u32_trunc0 = __riscv_vget_v_u32m2_u32m1(u32_0, 0);
        vuint32m1_t u32_trunc1 = __riscv_vget_v_u32m2_u32m1(u32_1, 0);

        vfloat32m1_t f32_0 = __riscv_vfcvt_f_xu_v_f32m1(u32_trunc0, 4);
        vfloat32m1_t f32_1 = __riscv_vfcvt_f_xu_v_f32m1(u32_trunc1, 4);

        vfloat32m1_t bias = __riscv_vfmv_v_f_f32m1(128.0f, 4);
        f32_0 = __riscv_vfsub_vv_f32m1(f32_0, bias, 4);
        f32_1 = __riscv_vfsub_vv_f32m1(f32_1, bias, 4);

        return __riscv_vcreate_v_f32m1x2(f32_0, f32_1);
    }
};
#endif

template <int SIMDWIDTH>
ScalarQuantizer::SQuantizer* select_quantizer_1(
        QuantizerType qtype,
        size_t d,
        const std::vector<float>& trained) {
    switch (qtype) {
        case ScalarQuantizer::QT_8bit:
            return new QuantizerTemplate<
                    Codec8bit,
                    QuantizerTemplateScaling::NON_UNIFORM,
                    SIMDWIDTH>(d, trained);
        case ScalarQuantizer::QT_6bit:
            return new QuantizerTemplate<
                    Codec6bit,
                    QuantizerTemplateScaling::NON_UNIFORM,
                    SIMDWIDTH>(d, trained);
        case ScalarQuantizer::QT_4bit:
            return new QuantizerTemplate<
                    Codec4bit,
                    QuantizerTemplateScaling::NON_UNIFORM,
                    SIMDWIDTH>(d, trained);
        case ScalarQuantizer::QT_8bit_uniform:
            return new QuantizerTemplate<
                    Codec8bit,
                    QuantizerTemplateScaling::UNIFORM,
                    SIMDWIDTH>(d, trained);
        case ScalarQuantizer::QT_4bit_uniform:
            return new QuantizerTemplate<
                    Codec4bit,
                    QuantizerTemplateScaling::UNIFORM,
                    SIMDWIDTH>(d, trained);
        case ScalarQuantizer::QT_fp16:
            return new QuantizerFP16<SIMDWIDTH>(d, trained);
        case ScalarQuantizer::QT_bf16:
            return new QuantizerBF16<SIMDWIDTH>(d, trained);
        case ScalarQuantizer::QT_8bit_direct:
            return new Quantizer8bitDirect<SIMDWIDTH>(d, trained);
        case ScalarQuantizer::QT_8bit_direct_signed:
            return new Quantizer8bitDirectSigned<SIMDWIDTH>(d, trained);
    }
    FAISS_THROW_MSG("unknown qtype");
}

/*******************************************************************
 * Quantizer range training
 */

static float sqr(float x) {
    return x * x;
}

void train_Uniform(
        RangeStat rs,
        float rs_arg,
        idx_t n,
        int k,
        const float* x,
        std::vector<float>& trained) {
    trained.resize(2);
    float& vmin = trained[0];
    float& vmax = trained[1];

    if (rs == ScalarQuantizer::RS_minmax) {
        vmin = HUGE_VAL;
        vmax = -HUGE_VAL;
        for (size_t i = 0; i < n; i++) {
            if (x[i] < vmin)
                vmin = x[i];
            if (x[i] > vmax)
                vmax = x[i];
        }
        float vexp = (vmax - vmin) * rs_arg;
        vmin -= vexp;
        vmax += vexp;
    } else if (rs == ScalarQuantizer::RS_meanstd) {
        double sum = 0, sum2 = 0;
        for (size_t i = 0; i < n; i++) {
            sum += x[i];
            sum2 += x[i] * x[i];
        }
        float mean = sum / n;
        float var = sum2 / n - mean * mean;
        float std = var <= 0 ? 1.0 : sqrt(var);

        vmin = mean - std * rs_arg;
        vmax = mean + std * rs_arg;
    } else if (rs == ScalarQuantizer::RS_quantiles) {
        std::vector<float> x_copy(n);
        memcpy(x_copy.data(), x, n * sizeof(*x));
        // TODO just do a quickselect
        std::sort(x_copy.begin(), x_copy.end());
        int o = int(rs_arg * n);
        if (o < 0)
            o = 0;
        if (o > n - o)
            o = n / 2;
        vmin = x_copy[o];
        vmax = x_copy[n - 1 - o];

    } else if (rs == ScalarQuantizer::RS_optim) {
        float a, b;
        float sx = 0;
        {
            vmin = HUGE_VAL, vmax = -HUGE_VAL;
            for (size_t i = 0; i < n; i++) {
                if (x[i] < vmin)
                    vmin = x[i];
                if (x[i] > vmax)
                    vmax = x[i];
                sx += x[i];
            }
            b = vmin;
            a = (vmax - vmin) / (k - 1);
        }
        int verbose = false;
        int niter = 2000;
        float last_err = -1;
        int iter_last_err = 0;
        for (int it = 0; it < niter; it++) {
            float sn = 0, sn2 = 0, sxn = 0, err1 = 0;

            for (idx_t i = 0; i < n; i++) {
                float xi = x[i];
                float ni = floor((xi - b) / a + 0.5);
                if (ni < 0)
                    ni = 0;
                if (ni >= k)
                    ni = k - 1;
                err1 += sqr(xi - (ni * a + b));
                sn += ni;
                sn2 += ni * ni;
                sxn += ni * xi;
            }

            if (err1 == last_err) {
                iter_last_err++;
                if (iter_last_err == 16)
                    break;
            } else {
                last_err = err1;
                iter_last_err = 0;
            }

            float det = sqr(sn) - sn2 * n;

            b = (sn * sxn - sn2 * sx) / det;
            a = (sn * sx - n * sxn) / det;
            if (verbose) {
                printf("it %d, err1=%g            \r", it, err1);
                fflush(stdout);
            }
        }
        if (verbose)
            printf("\n");

        vmin = b;
        vmax = b + a * (k - 1);

    } else {
        FAISS_THROW_MSG("Invalid qtype");
    }
    vmax -= vmin;
}

void train_NonUniform(
        RangeStat rs,
        float rs_arg,
        idx_t n,
        int d,
        int k,
        const float* x,
        std::vector<float>& trained) {
    trained.resize(2 * d);
    float* vmin = trained.data();
    float* vmax = trained.data() + d;
    if (rs == ScalarQuantizer::RS_minmax) {
        memcpy(vmin, x, sizeof(*x) * d);
        memcpy(vmax, x, sizeof(*x) * d);
        for (size_t i = 1; i < n; i++) {
            const float* xi = x + i * d;
            for (size_t j = 0; j < d; j++) {
                if (xi[j] < vmin[j])
                    vmin[j] = xi[j];
                if (xi[j] > vmax[j])
                    vmax[j] = xi[j];
            }
        }
        float* vdiff = vmax;
        for (size_t j = 0; j < d; j++) {
            float vexp = (vmax[j] - vmin[j]) * rs_arg;
            vmin[j] -= vexp;
            vmax[j] += vexp;
            vdiff[j] = vmax[j] - vmin[j];
        }
    } else {
        // transpose
        std::vector<float> xt(n * d);
        for (size_t i = 1; i < n; i++) {
            const float* xi = x + i * d;
            for (size_t j = 0; j < d; j++) {
                xt[j * n + i] = xi[j];
            }
        }
        std::vector<float> trained_d(2);
#pragma omp parallel for
        for (int j = 0; j < d; j++) {
            train_Uniform(rs, rs_arg, n, k, xt.data() + j * n, trained_d);
            vmin[j] = trained_d[0];
            vmax[j] = trained_d[1];
        }
    }
}

/*******************************************************************
 * Similarity: gets vector components and computes a similarity wrt. a
 * query vector stored in the object. The data fields just encapsulate
 * an accumulator.
 */

template <int SIMDWIDTH>
struct SimilarityL2 {};

template <>
struct SimilarityL2<1> {
    static constexpr int simdwidth = 1;
    static constexpr MetricType metric_type = METRIC_L2;

    const float *y, *yi;

    explicit SimilarityL2(const float* y) : y(y) {}

    /******* scalar accumulator *******/

    float accu;

    FAISS_ALWAYS_INLINE void begin() {
        accu = 0;
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_component(float x) {
        float tmp = *yi++ - x;
        accu += tmp * tmp;
    }

    FAISS_ALWAYS_INLINE void add_component_2(float x1, float x2) {
        float tmp = x1 - x2;
        accu += tmp * tmp;
    }

    FAISS_ALWAYS_INLINE float result() {
        return accu;
    }
};

#if defined(__AVX512F__)

template <>
struct SimilarityL2<16> {
    static constexpr int simdwidth = 16;
    static constexpr MetricType metric_type = METRIC_L2;

    const float *y, *yi;

    explicit SimilarityL2(const float* y) : y(y) {}
    __m512 accu16;

    FAISS_ALWAYS_INLINE void begin_16() {
        accu16 = _mm512_setzero_ps();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_16_components(__m512 x) {
        __m512 yiv = _mm512_loadu_ps(yi);
        yi += 16;
        __m512 tmp = _mm512_sub_ps(yiv, x);
        accu16 = _mm512_fmadd_ps(tmp, tmp, accu16);
    }

    FAISS_ALWAYS_INLINE void add_16_components_2(__m512 x, __m512 y_2) {
        __m512 tmp = _mm512_sub_ps(y_2, x);
        accu16 = _mm512_fmadd_ps(tmp, tmp, accu16);
    }

    FAISS_ALWAYS_INLINE float result_16() {
        // performs better than dividing into _mm256 and adding
        return _mm512_reduce_add_ps(accu16);
    }
};

#elif defined(__AVX2__)

template <>
struct SimilarityL2<8> {
    static constexpr int simdwidth = 8;
    static constexpr MetricType metric_type = METRIC_L2;

    const float *y, *yi;

    explicit SimilarityL2(const float* y) : y(y) {}
    __m256 accu8;

    FAISS_ALWAYS_INLINE void begin_8() {
        accu8 = _mm256_setzero_ps();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_8_components(__m256 x) {
        __m256 yiv = _mm256_loadu_ps(yi);
        yi += 8;
        __m256 tmp = _mm256_sub_ps(yiv, x);
        accu8 = _mm256_fmadd_ps(tmp, tmp, accu8);
    }

    FAISS_ALWAYS_INLINE void add_8_components_2(__m256 x, __m256 y_2) {
        __m256 tmp = _mm256_sub_ps(y_2, x);
        accu8 = _mm256_fmadd_ps(tmp, tmp, accu8);
    }

    FAISS_ALWAYS_INLINE float result_8() {
        const __m128 sum = _mm_add_ps(
                _mm256_castps256_ps128(accu8), _mm256_extractf128_ps(accu8, 1));
        const __m128 v0 = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(0, 0, 3, 2));
        const __m128 v1 = _mm_add_ps(sum, v0);
        __m128 v2 = _mm_shuffle_ps(v1, v1, _MM_SHUFFLE(0, 0, 0, 1));
        const __m128 v3 = _mm_add_ps(v1, v2);
        return _mm_cvtss_f32(v3);
    }
};

#endif

#ifdef USE_NEON
template <>
struct SimilarityL2<8> {
    static constexpr int simdwidth = 8;
    static constexpr MetricType metric_type = METRIC_L2;

    const float *y, *yi;
    explicit SimilarityL2(const float* y) : y(y) {}
    float32x4x2_t accu8;

    FAISS_ALWAYS_INLINE void begin_8() {
        accu8 = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_8_components(float32x4x2_t x) {
        float32x4x2_t yiv = vld1q_f32_x2(yi);
        yi += 8;

        float32x4_t sub0 = vsubq_f32(yiv.val[0], x.val[0]);
        float32x4_t sub1 = vsubq_f32(yiv.val[1], x.val[1]);

        float32x4_t accu8_0 = vfmaq_f32(accu8.val[0], sub0, sub0);
        float32x4_t accu8_1 = vfmaq_f32(accu8.val[1], sub1, sub1);

        accu8 = {accu8_0, accu8_1};
    }

    FAISS_ALWAYS_INLINE void add_8_components_2(
            float32x4x2_t x,
            float32x4x2_t y) {
        float32x4_t sub0 = vsubq_f32(y.val[0], x.val[0]);
        float32x4_t sub1 = vsubq_f32(y.val[1], x.val[1]);

        float32x4_t accu8_0 = vfmaq_f32(accu8.val[0], sub0, sub0);
        float32x4_t accu8_1 = vfmaq_f32(accu8.val[1], sub1, sub1);

        accu8 = {accu8_0, accu8_1};
    }

    FAISS_ALWAYS_INLINE float result_8() {
        float32x4_t sum_0 = vpaddq_f32(accu8.val[0], accu8.val[0]);
        float32x4_t sum_1 = vpaddq_f32(accu8.val[1], accu8.val[1]);

        float32x4_t sum2_0 = vpaddq_f32(sum_0, sum_0);
        float32x4_t sum2_1 = vpaddq_f32(sum_1, sum_1);
        return vgetq_lane_f32(sum2_0, 0) + vgetq_lane_f32(sum2_1, 0);
    }
};
#endif

#ifdef USE_RVV

template <>
struct SimilarityL2<8> {
    static constexpr int simdwidth = 8;
    static constexpr MetricType metric_type = METRIC_L2;

    const float* y;
    const float* yi;

    float accu8[8];

    explicit SimilarityL2(const float* y) : y(y) {}

    FAISS_ALWAYS_INLINE void begin_8() {
        std::fill(accu8, accu8 + 8, 0.0f);
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_8_components(const vfloat32m1x2_t& x) {
        const vfloat32m1x2_t* src = reinterpret_cast<const vfloat32m1x2_t*>(yi);
        vfloat32m1x2_t yv = *src;

        vfloat32m1_t x0 = __riscv_vget_v_f32m1x2_f32m1(x, 0);
        vfloat32m1_t x1 = __riscv_vget_v_f32m1x2_f32m1(x, 1);
        vfloat32m1_t y0 = __riscv_vget_v_f32m1x2_f32m1(yv, 0);
        vfloat32m1_t y1 = __riscv_vget_v_f32m1x2_f32m1(yv, 1);

        // Load the accumulator
        vfloat32m1_t acc0 = __riscv_vle32_v_f32m1(accu8 + 0, 4);
        vfloat32m1_t acc1 = __riscv_vle32_v_f32m1(accu8 + 4, 4);

        // Compute (y - x)^2
        vfloat32m1_t sub0 = __riscv_vfsub_vv_f32m1(y0, x0, 4);
        vfloat32m1_t sub1 = __riscv_vfsub_vv_f32m1(y1, x1, 4);
        acc0 = __riscv_vfmacc_vv_f32m1(acc0, sub0, sub0, 4);
        acc1 = __riscv_vfmacc_vv_f32m1(acc1, sub1, sub1, 4);

        // Store the results back to the accumulator
        __riscv_vse32_v_f32m1(accu8 + 0, acc0, 4);
        __riscv_vse32_v_f32m1(accu8 + 4, acc1, 4);

        yi += 8;
    }

    FAISS_ALWAYS_INLINE void add_8_components_2(
            const vfloat32m1x2_t& x,
            const vfloat32m1x2_t& y) {
        vfloat32m1_t x0 = __riscv_vget_v_f32m1x2_f32m1(x, 0);
        vfloat32m1_t x1 = __riscv_vget_v_f32m1x2_f32m1(x, 1);
        vfloat32m1_t y0 = __riscv_vget_v_f32m1x2_f32m1(y, 0);
        vfloat32m1_t y1 = __riscv_vget_v_f32m1x2_f32m1(y, 1);

        vfloat32m1_t acc0 = __riscv_vle32_v_f32m1(accu8 + 0, 4);
        vfloat32m1_t acc1 = __riscv_vle32_v_f32m1(accu8 + 4, 4);

        vfloat32m1_t sub0 = __riscv_vfsub_vv_f32m1(y0, x0, 4);
        vfloat32m1_t sub1 = __riscv_vfsub_vv_f32m1(y1, x1, 4);
        acc0 = __riscv_vfmacc_vv_f32m1(acc0, sub0, sub0, 4);
        acc1 = __riscv_vfmacc_vv_f32m1(acc1, sub1, sub1, 4);

        __riscv_vse32_v_f32m1(accu8 + 0, acc0, 4);
        __riscv_vse32_v_f32m1(accu8 + 4, acc1, 4);
    }

    FAISS_ALWAYS_INLINE float result_8() {
        vfloat32m1_t acc0 = __riscv_vle32_v_f32m1(accu8 + 0, 4);
        vfloat32m1_t acc1 = __riscv_vle32_v_f32m1(accu8 + 4, 4);

        vfloat32m1_t sum0 = __riscv_vfredusum_vs_f32m1_f32m1(acc0, acc0, 4);
        vfloat32m1_t sum1 = __riscv_vfredusum_vs_f32m1_f32m1(acc1, acc1, 4);

        float res0 = __riscv_vfmv_f_s_f32m1_f32(sum0);
        float res1 = __riscv_vfmv_f_s_f32m1_f32(sum1);
        return res0 + res1;
    }
};
#endif

template <int SIMDWIDTH>
struct SimilarityIP {};

template <>
struct SimilarityIP<1> {
    static constexpr int simdwidth = 1;
    static constexpr MetricType metric_type = METRIC_INNER_PRODUCT;
    const float *y, *yi;

    float accu;

    explicit SimilarityIP(const float* y) : y(y) {}

    FAISS_ALWAYS_INLINE void begin() {
        accu = 0;
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_component(float x) {
        accu += *yi++ * x;
    }

    FAISS_ALWAYS_INLINE void add_component_2(float x1, float x2) {
        accu += x1 * x2;
    }

    FAISS_ALWAYS_INLINE float result() {
        return accu;
    }
};

#if defined(__AVX512F__)

template <>
struct SimilarityIP<16> {
    static constexpr int simdwidth = 16;
    static constexpr MetricType metric_type = METRIC_INNER_PRODUCT;

    const float *y, *yi;

    float accu;

    explicit SimilarityIP(const float* y) : y(y) {}

    __m512 accu16;

    FAISS_ALWAYS_INLINE void begin_16() {
        accu16 = _mm512_setzero_ps();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_16_components(__m512 x) {
        __m512 yiv = _mm512_loadu_ps(yi);
        yi += 16;
        accu16 = _mm512_fmadd_ps(yiv, x, accu16);
    }

    FAISS_ALWAYS_INLINE void add_16_components_2(__m512 x1, __m512 x2) {
        accu16 = _mm512_fmadd_ps(x1, x2, accu16);
    }

    FAISS_ALWAYS_INLINE float result_16() {
        // performs better than dividing into _mm256 and adding
        return _mm512_reduce_add_ps(accu16);
    }
};

#elif defined(__AVX2__)

template <>
struct SimilarityIP<8> {
    static constexpr int simdwidth = 8;
    static constexpr MetricType metric_type = METRIC_INNER_PRODUCT;

    const float *y, *yi;

    float accu;

    explicit SimilarityIP(const float* y) : y(y) {}

    __m256 accu8;

    FAISS_ALWAYS_INLINE void begin_8() {
        accu8 = _mm256_setzero_ps();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_8_components(__m256 x) {
        __m256 yiv = _mm256_loadu_ps(yi);
        yi += 8;
        accu8 = _mm256_fmadd_ps(yiv, x, accu8);
    }

    FAISS_ALWAYS_INLINE void add_8_components_2(__m256 x1, __m256 x2) {
        accu8 = _mm256_fmadd_ps(x1, x2, accu8);
    }

    FAISS_ALWAYS_INLINE float result_8() {
        const __m128 sum = _mm_add_ps(
                _mm256_castps256_ps128(accu8), _mm256_extractf128_ps(accu8, 1));
        const __m128 v0 = _mm_shuffle_ps(sum, sum, _MM_SHUFFLE(0, 0, 3, 2));
        const __m128 v1 = _mm_add_ps(sum, v0);
        __m128 v2 = _mm_shuffle_ps(v1, v1, _MM_SHUFFLE(0, 0, 0, 1));
        const __m128 v3 = _mm_add_ps(v1, v2);
        return _mm_cvtss_f32(v3);
    }
};
#endif

#ifdef USE_NEON

template <>
struct SimilarityIP<8> {
    static constexpr int simdwidth = 8;
    static constexpr MetricType metric_type = METRIC_INNER_PRODUCT;

    const float *y, *yi;

    explicit SimilarityIP(const float* y) : y(y) {}
    float32x4x2_t accu8;

    FAISS_ALWAYS_INLINE void begin_8() {
        accu8 = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_8_components(float32x4x2_t x) {
        float32x4x2_t yiv = vld1q_f32_x2(yi);
        yi += 8;

        float32x4_t accu8_0 = vfmaq_f32(accu8.val[0], yiv.val[0], x.val[0]);
        float32x4_t accu8_1 = vfmaq_f32(accu8.val[1], yiv.val[1], x.val[1]);
        accu8 = {accu8_0, accu8_1};
    }

    FAISS_ALWAYS_INLINE void add_8_components_2(
            float32x4x2_t x1,
            float32x4x2_t x2) {
        float32x4_t accu8_0 = vfmaq_f32(accu8.val[0], x1.val[0], x2.val[0]);
        float32x4_t accu8_1 = vfmaq_f32(accu8.val[1], x1.val[1], x2.val[1]);
        accu8 = {accu8_0, accu8_1};
    }

    FAISS_ALWAYS_INLINE float result_8() {
        float32x4x2_t sum = {
                vpaddq_f32(accu8.val[0], accu8.val[0]),
                vpaddq_f32(accu8.val[1], accu8.val[1])};

        float32x4x2_t sum2 = {
                vpaddq_f32(sum.val[0], sum.val[0]),
                vpaddq_f32(sum.val[1], sum.val[1])};
        return vgetq_lane_f32(sum2.val[0], 0) + vgetq_lane_f32(sum2.val[1], 0);
    }
};
#endif

#ifdef USE_RVV

template <>
struct SimilarityIP<8> {
    static constexpr int simdwidth = 8;
    static constexpr MetricType metric_type = METRIC_INNER_PRODUCT;

    const float* y;
    const float* yi;

    float accu8[8]; // simulate a float array accumulator

    explicit SimilarityIP(const float* y) : y(y) {}

    FAISS_ALWAYS_INLINE void begin_8() {
        std::fill(accu8, accu8 + 8, 0.0f);
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_8_components(const vfloat32m1x2_t& x) {
        const vfloat32m1x2_t* src = reinterpret_cast<const vfloat32m1x2_t*>(yi);
        vfloat32m1x2_t yv = *src;

        vfloat32m1_t x0 = __riscv_vget_v_f32m1x2_f32m1(x, 0);
        vfloat32m1_t x1 = __riscv_vget_v_f32m1x2_f32m1(x, 1);
        vfloat32m1_t y0 = __riscv_vget_v_f32m1x2_f32m1(yv, 0);
        vfloat32m1_t y1 = __riscv_vget_v_f32m1x2_f32m1(yv, 1);

        vfloat32m1_t acc0 = __riscv_vle32_v_f32m1(accu8 + 0, 4);
        vfloat32m1_t acc1 = __riscv_vle32_v_f32m1(accu8 + 4, 4);

        acc0 = __riscv_vfmacc_vv_f32m1(acc0, y0, x0, 4); // acc += y * x
        acc1 = __riscv_vfmacc_vv_f32m1(acc1, y1, x1, 4);

        __riscv_vse32_v_f32m1(accu8 + 0, acc0, 4);
        __riscv_vse32_v_f32m1(accu8 + 4, acc1, 4);

        yi += 8;
    }

    FAISS_ALWAYS_INLINE void add_8_components_2(
            const vfloat32m1x2_t& x,
            const vfloat32m1x2_t& y) {
        vfloat32m1_t x0 = __riscv_vget_v_f32m1x2_f32m1(x, 0);
        vfloat32m1_t x1 = __riscv_vget_v_f32m1x2_f32m1(x, 1);
        vfloat32m1_t y0 = __riscv_vget_v_f32m1x2_f32m1(y, 0);
        vfloat32m1_t y1 = __riscv_vget_v_f32m1x2_f32m1(y, 1);

        vfloat32m1_t acc0 = __riscv_vle32_v_f32m1(accu8 + 0, 4);
        vfloat32m1_t acc1 = __riscv_vle32_v_f32m1(accu8 + 4, 4);

        acc0 = __riscv_vfmacc_vv_f32m1(acc0, y0, x0, 4);
        acc1 = __riscv_vfmacc_vv_f32m1(acc1, y1, x1, 4);

        __riscv_vse32_v_f32m1(accu8 + 0, acc0, 4);
        __riscv_vse32_v_f32m1(accu8 + 4, acc1, 4);
    }

    FAISS_ALWAYS_INLINE float result_8() {
        vfloat32m1_t acc0 = __riscv_vle32_v_f32m1(accu8 + 0, 4);
        vfloat32m1_t acc1 = __riscv_vle32_v_f32m1(accu8 + 4, 4);

        vfloat32m1_t sum0 = __riscv_vfredusum_vs_f32m1_f32m1(acc0, acc0, 4);
        vfloat32m1_t sum1 = __riscv_vfredusum_vs_f32m1_f32m1(acc1, acc1, 4);

        float res0 = __riscv_vfmv_f_s_f32m1_f32(sum0);
        float res1 = __riscv_vfmv_f_s_f32m1_f32(sum1);
        return res0 + res1;
    }
};

#endif

/*******************************************************************
 * DistanceComputer: combines a similarity and a quantizer to do
 * code-to-vector or code-to-code comparisons
 *******************************************************************/

template <class Quantizer, class Similarity, int SIMDWIDTH>
struct DCTemplate : SQDistanceComputer {};

template <class Quantizer, class Similarity>
struct DCTemplate<Quantizer, Similarity, 1> : SQDistanceComputer {
    using Sim = Similarity;

    Quantizer quant;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {}

    float compute_distance(const float* x, const uint8_t* code) const {
        Similarity sim(x);
        sim.begin();
        for (size_t i = 0; i < quant.d; i++) {
            float xi = quant.reconstruct_component(code, i);
            sim.add_component(xi);
        }
        return sim.result();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin();
        for (size_t i = 0; i < quant.d; i++) {
            float x1 = quant.reconstruct_component(code1, i);
            float x2 = quant.reconstruct_component(code2, i);
            sim.add_component_2(x1, x2);
        }
        return sim.result();
    }

    void set_query(const float* x) final {
        q = x;
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_distance(q, code);
    }
};

#if defined(USE_AVX512_F16C)

template <class Quantizer, class Similarity>
struct DCTemplate<Quantizer, Similarity, 16>
        : SQDistanceComputer { // Update to handle 16 lanes
    using Sim = Similarity;

    Quantizer quant;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {}

    float compute_distance(const float* x, const uint8_t* code) const {
        Similarity sim(x);
        sim.begin_16();
        for (size_t i = 0; i < quant.d; i += 16) {
            __m512 xi = quant.reconstruct_16_components(code, i);
            sim.add_16_components(xi);
        }
        return sim.result_16();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin_16();
        for (size_t i = 0; i < quant.d; i += 16) {
            __m512 x1 = quant.reconstruct_16_components(code1, i);
            __m512 x2 = quant.reconstruct_16_components(code2, i);
            sim.add_16_components_2(x1, x2);
        }
        return sim.result_16();
    }

    void set_query(const float* x) final {
        q = x;
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_distance(q, code);
    }
};

#elif defined(USE_F16C)

template <class Quantizer, class Similarity>
struct DCTemplate<Quantizer, Similarity, 8> : SQDistanceComputer {
    using Sim = Similarity;

    Quantizer quant;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {}

    float compute_distance(const float* x, const uint8_t* code) const {
        Similarity sim(x);
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            __m256 xi = quant.reconstruct_8_components(code, i);
            sim.add_8_components(xi);
        }
        return sim.result_8();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            __m256 x1 = quant.reconstruct_8_components(code1, i);
            __m256 x2 = quant.reconstruct_8_components(code2, i);
            sim.add_8_components_2(x1, x2);
        }
        return sim.result_8();
    }

    void set_query(const float* x) final {
        q = x;
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_distance(q, code);
    }
};

#endif

#ifdef USE_NEON

template <class Quantizer, class Similarity>
struct DCTemplate<Quantizer, Similarity, 8> : SQDistanceComputer {
    using Sim = Similarity;

    Quantizer quant;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {}
    float compute_distance(const float* x, const uint8_t* code) const {
        Similarity sim(x);
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            float32x4x2_t xi = quant.reconstruct_8_components(code, i);
            sim.add_8_components(xi);
        }
        return sim.result_8();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            float32x4x2_t x1 = quant.reconstruct_8_components(code1, i);
            float32x4x2_t x2 = quant.reconstruct_8_components(code2, i);
            sim.add_8_components_2(x1, x2);
        }
        return sim.result_8();
    }

    void set_query(const float* x) final {
        q = x;
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_distance(q, code);
    }
};
#endif

#ifdef USE_RVV

template <class Quantizer, class Similarity>
struct DCTemplate<Quantizer, Similarity, 8> : SQDistanceComputer {
    using Sim = Similarity;

    Quantizer quant;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {}

    float compute_distance(const float* x, const uint8_t* code) const {
        Similarity sim(x);
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            vfloat32m1x2_t xi = quant.reconstruct_8_components(code, i);
            sim.add_8_components(xi);
        }
        return sim.result_8();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            vfloat32m1x2_t x1 = quant.reconstruct_8_components(code1, i);
            vfloat32m1x2_t x2 = quant.reconstruct_8_components(code2, i);
            sim.add_8_components_2(x1, x2);
        }
        return sim.result_8();
    }

    void set_query(const float* x) final {
        q = x;
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_distance(q, code);
    }
};
#endif

/*******************************************************************
 * DistanceComputerByte: computes distances in the integer domain
 *******************************************************************/

template <class Similarity, int SIMDWIDTH>
struct DistanceComputerByte : SQDistanceComputer {};

template <class Similarity>
struct DistanceComputerByte<Similarity, 1> : SQDistanceComputer {
    using Sim = Similarity;

    int d;
    std::vector<uint8_t> tmp;

    DistanceComputerByte(int d, const std::vector<float>&) : d(d), tmp(d) {}

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        int accu = 0;
        for (int i = 0; i < d; i++) {
            if (Sim::metric_type == METRIC_INNER_PRODUCT) {
                accu += int(code1[i]) * code2[i];
            } else {
                int diff = int(code1[i]) - code2[i];
                accu += diff * diff;
            }
        }
        return accu;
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

#if defined(__AVX512F__)

template <class Similarity>
struct DistanceComputerByte<Similarity, 16> : SQDistanceComputer {
    using Sim = Similarity;

    int d;
    std::vector<uint8_t> tmp;

    DistanceComputerByte(int d, const std::vector<float>&) : d(d), tmp(d) {}

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        __m512i accu = _mm512_setzero_si512();
        for (int i = 0; i < d; i += 32) { // Process 32 bytes at a time
            __m512i c1 = _mm512_cvtepu8_epi16(
                    _mm256_loadu_si256((__m256i*)(code1 + i)));
            __m512i c2 = _mm512_cvtepu8_epi16(
                    _mm256_loadu_si256((__m256i*)(code2 + i)));
            __m512i prod32;
            if (Sim::metric_type == METRIC_INNER_PRODUCT) {
                prod32 = _mm512_madd_epi16(c1, c2);
            } else {
                __m512i diff = _mm512_sub_epi16(c1, c2);
                prod32 = _mm512_madd_epi16(diff, diff);
            }
            accu = _mm512_add_epi32(accu, prod32);
        }
        // Horizontally add elements of accu
        return _mm512_reduce_add_epi32(accu);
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

#include <faiss/impl/ScalarQuantizer.h>
#include <faiss/utils/simd_levels.h>

#include <faiss/impl/scalar_quantizer/training.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/simd_dispatch.h>

#include <faiss/impl/scalar_quantizer/scanners.h>

#define THE_LEVEL_TO_DISPATCH SIMDLevel::NONE
#include <faiss/impl/scalar_quantizer/sq-dispatch.h>

namespace faiss {

namespace {

// Gaussian Lloyd-Max optimal quantizer centroids and boundaries for N(0,1).
// clang-format off
const float kLloydMaxCentroids1[] = {
    -0.797884560802865f, 0.797884560802865f
};
const float kLloydMaxBoundaries1[] = {
    0.000000000000000f
};
const float kLloydMaxCentroids2[] = {
    -1.510417608499078f, -0.452780034636484f,
     0.452780034636483f,  1.510417608499078f
};
const float kLloydMaxBoundaries2[] = {
    -0.981598821567781f, 0.000000000000000f, 0.981598821567781f
};
const float kLloydMaxCentroids3[] = {
    -2.151945704536914f, -1.343909278504930f,
    -0.756005281205826f, -0.245094178944203f,
     0.245094178944203f,  0.756005281205825f,
     1.343909278504930f,  2.151945704536914f
};
const float kLloydMaxBoundaries3[] = {
    -1.747927491520922f, -1.049957279855378f,
    -0.500549730075014f,  0.000000000000000f,
     0.500549730075014f,  1.049957279855378f,
     1.747927491520922f
};
const float kLloydMaxCentroids4[] = {
    -2.732589570994957f, -2.069017226531159f,
    -1.618046386021649f, -1.256231197346957f,
    -0.942340456486774f, -0.656759118532318f,
    -0.388048299490198f, -0.128395029851116f,
     0.128395029851116f,  0.388048299490198f,
     0.656759118532318f,  0.942340456486773f,
     1.256231197346959f,  1.618046386021649f,
     2.069017226531160f,  2.732589570994943f
};
const float kLloydMaxBoundaries4[] = {
    -2.400803398763058f, -1.843531806276404f,
    -1.437138791684303f, -1.099285826916865f,
    -0.799549787509546f, -0.522403709011258f,
    -0.258221664670657f,  0.000000000000000f,
     0.258221664670657f,  0.522403709011258f,
     0.799549787509546f,  1.099285826916866f,
     1.437138791684304f,  1.843531806276404f,
     2.400803398763051f
};
const float kLloydMaxCentroids8[] = {
    -4.2734901319f, -3.8270895246f, -3.5457169520f, -3.3354593381f,
    -3.1655721017f, -3.0219515320f, -2.8969009924f, -2.7857394515f,
    -2.6853990170f, -2.5937556343f, -2.5092755166f, -2.4308135619f,
    -2.3574913691f, -2.2886197969f, -2.2236478246f, -2.1621276457f,
    -2.1036901632f, -2.0480273642f, -1.9948793740f, -1.9440247677f,
    -1.8952732015f, -1.8484597247f, -1.8034403315f, -1.7600884415f,
    -1.7182920846f, -1.6779516274f, -1.6389779215f, -1.6012907825f,
    -1.5648177311f, -1.5294929453f, -1.4952563823f, -1.4620530375f,
    -1.4298323186f, -1.3985475108f, -1.3681553217f, -1.3386154890f,
    -1.3098904444f, -1.2819450217f, -1.2547462051f, -1.2282629097f,
    -1.2024657910f, -1.1773270781f, -1.1528204287f, -1.1289208010f,
    -1.1056043421f, -1.0828482901f, -1.0606308873f, -1.0389313043f,
    -1.0177295729f, -0.9970065268f, -0.9767437492f, -0.9569235264f,
    -0.9375288069f, -0.9185431646f, -0.8999507663f, -0.8817363426f,
    -0.8638851621f, -0.8463830081f, -0.8292161569f, -0.8123713596f,
    -0.7958358242f, -0.7795971999f, -0.7636435625f, -0.7479634007f,
    -0.7325456038f, -0.7173794494f, -0.7024545929f, -0.6877610560f,
    -0.6732892172f, -0.6590298016f, -0.6449738716f, -0.6311128174f,
    -0.6174383481f, -0.6039424829f, -0.5906175419f, -0.5774561379f,
    -0.5644511676f, -0.5515958029f, -0.5388834832f, -0.5263079060f,
    -0.5138630194f, -0.5015430136f, -0.4893423125f, -0.4772555660f,
    -0.4652776416f, -0.4534036165f, -0.4416287701f, -0.4299485757f,
    -0.4183586932f, -0.4068549615f, -0.3954333909f, -0.3840901561f,
    -0.3728215889f, -0.3616241712f, -0.3504945283f, -0.3394294221f,
    -0.3284257446f, -0.3174805116f, -0.3065908567f, -0.2957540250f,
    -0.2849673675f, -0.2742283355f, -0.2635344752f, -0.2528834222f,
    -0.2422728967f, -0.2317006985f, -0.2211647022f, -0.2106628526f,
    -0.2001931607f, -0.1897536989f, -0.1793425974f, -0.1689580400f,
    -0.1585982605f, -0.1482615390f, -0.1379461985f, -0.1276506012f,
    -0.1173731457f, -0.1071122637f, -0.0968664166f, -0.0866340933f,
    -0.0764138065f, -0.0662040909f, -0.0560034994f, -0.0458106014f,
    -0.0356239797f, -0.0254422284f, -0.0152639496f, -0.0050877521f,
     0.0050877521f,  0.0152639496f,  0.0254422284f,  0.0356239797f,
     0.0458106014f,  0.0560034994f,  0.0662040909f,  0.0764138065f,
     0.0866340933f,  0.0968664166f,  0.1071122637f,  0.1173731457f,
     0.1276506012f,  0.1379461985f,  0.1482615390f,  0.1585982605f,
     0.1689580400f,  0.1793425974f,  0.1897536989f,  0.2001931607f,
     0.2106628526f,  0.2211647022f,  0.2317006985f,  0.2422728967f,
     0.2528834222f,  0.2635344752f,  0.2742283355f,  0.2849673675f,
     0.2957540250f,  0.3065908567f,  0.3174805116f,  0.3284257446f,
     0.3394294221f,  0.3504945283f,  0.3616241712f,  0.3728215889f,
     0.3840901561f,  0.3954333909f,  0.4068549615f,  0.4183586932f,
     0.4299485757f,  0.4416287701f,  0.4534036165f,  0.4652776416f,
     0.4772555660f,  0.4893423125f,  0.5015430136f,  0.5138630194f,
     0.5263079060f,  0.5388834832f,  0.5515958029f,  0.5644511676f,
     0.5774561379f,  0.5906175419f,  0.6039424829f,  0.6174383481f,
     0.6311128174f,  0.6449738716f,  0.6590298016f,  0.6732892172f,
     0.6877610560f,  0.7024545929f,  0.7173794494f,  0.7325456038f,
     0.7479634007f,  0.7636435625f,  0.7795971999f,  0.7958358242f,
     0.8123713596f,  0.8292161569f,  0.8463830081f,  0.8638851621f,
     0.8817363426f,  0.8999507663f,  0.9185431646f,  0.9375288069f,
     0.9569235264f,  0.9767437492f,  0.9970065268f,  1.0177295729f,
     1.0389313043f,  1.0606308873f,  1.0828482901f,  1.1056043421f,
     1.1289208010f,  1.1528204287f,  1.1773270781f,  1.2024657910f,
     1.2282629097f,  1.2547462051f,  1.2819450217f,  1.3098904444f,
     1.3386154890f,  1.3681553217f,  1.3985475108f,  1.4298323186f,
     1.4620530375f,  1.4952563823f,  1.5294929453f,  1.5648177311f,
     1.6012907825f,  1.6389779215f,  1.6779516274f,  1.7182920846f,
     1.7600884415f,  1.8034403315f,  1.8484597247f,  1.8952732015f,
     1.9440247677f,  1.9948793740f,  2.0480273642f,  2.1036901632f,
     2.1621276457f,  2.2236478246f,  2.2886197969f,  2.3574913691f,
     2.4308135619f,  2.5092755166f,  2.5937556343f,  2.6853990170f,
     2.7857394515f,  2.8969009924f,  3.0219515320f,  3.1655721017f,
     3.3354593381f,  3.5457169520f,  3.8270895246f,  4.2734901319f
};
const float kLloydMaxBoundaries8[] = {
    -4.0502898282f, -3.6864032383f, -3.4405881450f, -3.2505157199f,
    -3.0937618168f, -2.9594262622f, -2.8413202220f, -2.7355692343f,
    -2.6395773257f, -2.5515155755f, -2.4700445392f, -2.3941524655f,
    -2.3230555830f, -2.2561338107f, -2.1928877352f, -2.1329089044f,
    -2.0758587637f, -2.0214533691f, -1.9694520708f, -1.9196489846f,
    -1.8718664631f, -1.8259500281f, -1.7817643865f, -1.7391902630f,
    -1.6981218560f, -1.6584647744f, -1.6201343520f, -1.5830542568f,
    -1.5471553382f, -1.5123746638f, -1.4786547099f, -1.4459426781f,
    -1.4141899147f, -1.3833514163f, -1.3533854053f, -1.3242529667f,
    -1.2959177331f, -1.2683456134f, -1.2415045574f, -1.2153643503f,
    -1.1898964346f, -1.1650737534f, -1.1408706148f, -1.1172625715f,
    -1.0942263161f, -1.0717395887f, -1.0497810958f, -1.0283304386f,
    -1.0073680499f, -0.9868751380f, -0.9668336378f, -0.9472261667f,
    -0.9280359858f, -0.9092469654f, -0.8908435544f, -0.8728107524f,
    -0.8551340851f, -0.8377995825f, -0.8207937582f, -0.8041035919f,
    -0.7877165121f, -0.7716203812f, -0.7558034816f, -0.7402545023f,
    -0.7249625266f, -0.7099170212f, -0.6951078244f, -0.6805251366f,
    -0.6661595094f, -0.6520018366f, -0.6380433445f, -0.6242755828f,
    -0.6106904155f, -0.5972800124f, -0.5840368399f, -0.5709536527f,
    -0.5580234853f, -0.5452396431f, -0.5325956946f, -0.5200854627f,
    -0.5077030165f, -0.4954426631f, -0.4832989393f, -0.4712666038f,
    -0.4593406291f, -0.4475161933f, -0.4357886729f, -0.4241536345f,
    -0.4126068274f, -0.4011441762f, -0.3897617735f, -0.3784558725f,
    -0.3672228800f, -0.3560593498f, -0.3449619752f, -0.3339275834f,
    -0.3229531281f, -0.3120356842f, -0.3011724408f, -0.2903606962f,
    -0.2795978515f, -0.2688814053f, -0.2582089487f, -0.2475781595f,
    -0.2369867976f, -0.2264327004f, -0.2159137774f, -0.2054280067f,
    -0.1949734298f, -0.1845481481f, -0.1741503187f, -0.1637781502f,
    -0.1534298998f, -0.1431038688f, -0.1327983999f, -0.1225118735f,
    -0.1122427047f, -0.1019893401f, -0.0917502549f, -0.0815239499f,
    -0.0713089487f, -0.0611037951f, -0.0509070504f, -0.0407172906f,
    -0.0305331041f, -0.0203530890f, -0.0101758509f,  0.0000000000f,
     0.0101758509f,  0.0203530890f,  0.0305331041f,  0.0407172906f,
     0.0509070504f,  0.0611037951f,  0.0713089487f,  0.0815239499f,
     0.0917502549f,  0.1019893401f,  0.1122427047f,  0.1225118735f,
     0.1327983999f,  0.1431038688f,  0.1534298998f,  0.1637781502f,
     0.1741503187f,  0.1845481481f,  0.1949734298f,  0.2054280067f,
     0.2159137774f,  0.2264327004f,  0.2369867976f,  0.2475781595f,
     0.2582089487f,  0.2688814053f,  0.2795978515f,  0.2903606962f,
     0.3011724408f,  0.3120356842f,  0.3229531281f,  0.3339275834f,
     0.3449619752f,  0.3560593498f,  0.3672228800f,  0.3784558725f,
     0.3897617735f,  0.4011441762f,  0.4126068274f,  0.4241536345f,
     0.4357886729f,  0.4475161933f,  0.4593406291f,  0.4712666038f,
     0.4832989393f,  0.4954426631f,  0.5077030165f,  0.5200854627f,
     0.5325956946f,  0.5452396431f,  0.5580234853f,  0.5709536527f,
     0.5840368399f,  0.5972800124f,  0.6106904155f,  0.6242755828f,
     0.6380433445f,  0.6520018366f,  0.6661595094f,  0.6805251366f,
     0.6951078244f,  0.7099170212f,  0.7249625266f,  0.7402545023f,
     0.7558034816f,  0.7716203812f,  0.7877165121f,  0.8041035919f,
     0.8207937582f,  0.8377995825f,  0.8551340851f,  0.8728107524f,
     0.8908435544f,  0.9092469654f,  0.9280359858f,  0.9472261667f,
     0.9668336378f,  0.9868751380f,  1.0073680499f,  1.0283304386f,
     1.0497810958f,  1.0717395887f,  1.0942263161f,  1.1172625715f,
     1.1408706148f,  1.1650737534f,  1.1898964346f,  1.2153643503f,
     1.2415045574f,  1.2683456134f,  1.2959177331f,  1.3242529667f,
     1.3533854053f,  1.3833514163f,  1.4141899147f,  1.4459426781f,
     1.4786547099f,  1.5123746638f,  1.5471553382f,  1.5830542568f,
     1.6201343520f,  1.6584647744f,  1.6981218560f,  1.7391902630f,
     1.7817643865f,  1.8259500281f,  1.8718664631f,  1.9196489846f,
     1.9694520708f,  2.0214533691f,  2.0758587637f,  2.1329089044f,
     2.1928877352f,  2.2561338107f,  2.3230555830f,  2.3941524655f,
     2.4700445392f,  2.5515155755f,  2.6395773257f,  2.7355692343f,
     2.8413202220f,  2.9594262622f,  3.0937618168f,  3.2505157199f,
     3.4405881450f,  3.6864032383f,  4.0502898282f
};
const float kLloydMaxCentroids5[] = {
    -3.260726295605043f, -2.691115579554310f, -2.317736402126149f,
    -2.028725991363304f, -1.787231211885846f, -1.576226389073775f,
    -1.386338935362625f, -1.211803212032400f, -1.048782381365585f,
    -0.894564395854440f, -0.747135131789057f, -0.604933168939543f,
    -0.466699175119721f, -0.331378051429876f, -0.198051689203879f,
    -0.065889622349093f,  0.065889622349093f,  0.198051689203879f,
     0.331378051429876f,  0.466699175119721f,  0.604933168939543f,
     0.747135131789057f,  0.894564395854440f,  1.048782381365585f,
     1.211803212032400f,  1.386338935362625f,  1.576226389073775f,
     1.787231211885846f,  2.028725991363304f,  2.317736402126149f,
     2.691115579554310f,  3.260726295605043f
};
const float kLloydMaxBoundaries5[] = {
    -2.975920937579676f, -2.504425990840229f,
    -2.173231196744727f, -1.907978601624575f,
    -1.681728800479811f, -1.481282662218200f,
    -1.299071073697513f, -1.130292796698992f,
    -0.971673388610013f, -0.820849763821748f,
    -0.676034150364300f, -0.535816172029632f,
    -0.399038613274799f, -0.264714870316877f,
    -0.131970655776486f,  0.000000000000000f,
     0.131970655776486f,  0.264714870316877f,
     0.399038613274799f,  0.535816172029632f,
     0.676034150364300f,  0.820849763821748f,
     0.971673388610013f,  1.130292796698992f,
     1.299071073697513f,  1.481282662218200f,
     1.681728800479811f,  1.907978601624575f,
     2.173231196744727f,  2.504425990840229f,
     2.975920937579676f
};
const float kLloydMaxCentroids6[] = {
    -3.744069023696475f, -3.240416640324168f, -2.917391465309850f,
    -2.672261701410258f, -2.471294740528467f, -2.298972741297400f,
    -2.146803022259123f, -2.009604894545278f, -1.883971899229356f,
    -1.767537148129260f, -1.658584711429843f, -1.555827465952835f,
    -1.458272959944728f, -1.365137897182360f, -1.275791622351997f,
    -1.189717571132746f, -1.106485959691858f, -1.025734313393752f,
    -0.947153093015629f, -0.870474868055092f, -0.795466052902551f,
    -0.721920472069418f, -0.649654245231535f, -0.578501846064579f,
    -0.508312758753803f, -0.438948800917774f, -0.370281933281155f,
    -0.302192289440361f, -0.234566569768735f, -0.167296609901720f,
    -0.100278121713920f, -0.033409455880258f,  0.033409455880258f,
     0.100278121713920f,  0.167296609901720f,  0.234566569768735f,
     0.302192289440361f,  0.370281933281155f,  0.438948800917774f,
     0.508312758753803f,  0.578501846064579f,  0.649654245231535f,
     0.721920472069418f,  0.795466052902551f,  0.870474868055092f,
     0.947153093015629f,  1.025734313393752f,  1.106485959691858f,
     1.189717571132746f,  1.275791622351997f,  1.365137897182360f,
     1.458272959944728f,  1.555827465952835f,  1.658584711429843f,
     1.767537148129260f,  1.883971899229356f,  2.009604894545278f,
     2.146803022259123f,  2.298972741297400f,  2.471294740528467f,
     2.672261701410258f,  2.917391465309850f,  3.240416640324168f,
     3.744069023696475f
};
const float kLloydMaxBoundaries6[] = {
    -3.492242832010322f, -3.078904052817009f,
    -2.794826583360054f, -2.571778220969362f,
    -2.385133740912933f, -2.222887881778261f,
    -2.078203958402201f, -1.946788396887317f,
    -1.825754523679308f, -1.713060929779552f,
    -1.607206088691339f, -1.507050212948781f,
    -1.411705428563544f, -1.320464759767178f,
    -1.232754596742371f, -1.148101765412302f,
    -1.066110136542805f, -0.986443703204690f,
    -0.908813980535361f, -0.832970460478822f,
    -0.758693262485985f, -0.685787358650477f,
    -0.614078045648057f, -0.543407302409191f,
    -0.473630779835788f, -0.404615367099464f,
    -0.336237111360758f, -0.268379429604548f,
    -0.200931589835227f, -0.133787365807820f,
    -0.066843788797089f,  0.000000000000000f,
     0.066843788797089f,  0.133787365807820f,
     0.200931589835227f,  0.268379429604548f,
     0.336237111360758f,  0.404615367099464f,
     0.473630779835788f,  0.543407302409191f,
     0.614078045648057f,  0.685787358650477f,
     0.758693262485985f,  0.832970460478822f,
     0.908813980535361f,  0.986443703204690f,
     1.066110136542805f,  1.148101765412302f,
     1.232754596742371f,  1.320464759767178f,
     1.411705428563544f,  1.507050212948781f,
     1.607206088691339f,  1.713060929779552f,
     1.825754523679308f,  1.946788396887317f,
     2.078203958402201f,  2.222887881778261f,
     2.385133740912933f,  2.571778220969362f,
     2.794826583360054f,  3.078904052817009f,
     3.492242832010322f
};
const float kLloydMaxCentroids7[] = {
    -4.189521933023523f, -3.734857105369156f, -3.447381010593710f,
    -3.231896182843021f, -3.057216102842374f, -2.909021527386642f,
    -2.779491911054078f, -2.663867022558051f, -2.559023499137449f,
    -2.462795908452321f, -2.373620316421171f, -2.290326870492530f,
    -2.212016460501213f, -2.137983242734970f, -2.067662153838450f,
    -2.000593243383757f, -1.936396720412283f, -1.874755326807296f,
    -1.815400993379865f, -1.758105160675647f, -1.702671162415673f,
    -1.648928306223807f, -1.596727786313424f, -1.545938700893484f,
    -1.496445137501057f, -1.448144252238147f, -1.400944106526214f,
    -1.354762105115604f, -1.309523700469555f, -1.265161378699170f,
    -1.221613876387012f, -1.178825265520504f, -1.136744262343403f,
    -1.095323771921318f, -1.054520418037026f, -1.014294067830043f,
    -0.974607484216044f, -0.935426075762634f, -0.896717615963322f,
    -0.858451939611374f, -0.820600783245502f, -0.783137537563140f,
    -0.746037126679468f, -0.709275946093977f, -0.672831567493634f,
    -0.636682661398141f, -0.600808970989236f, -0.565191195643323f,
    -0.529810843625619f, -0.494650181610316f, -0.459692230045422f,
    -0.424920552397901f, -0.390319263305967f, -0.355873075050329f,
    -0.321567103923158f, -0.287386806226095f, -0.253318071908346f,
    -0.219347083403316f, -0.185460257086808f, -0.151644263013162f,
    -0.117885968250325f, -0.084172419896719f, -0.050490753968962f,
    -0.016828143177728f,  0.016828143177728f,  0.050490753968962f,
     0.084172419896719f,  0.117885968250325f,  0.151644263013162f,
     0.185460257086808f,  0.219347083403316f,  0.253318071908346f,
     0.287386806226095f,  0.321567103923158f,  0.355873075050329f,
     0.390319263305967f,  0.424920552397901f,  0.459692230045422f,
     0.494650181610316f,  0.529810843625619f,  0.565191195643323f,
     0.600808970989236f,  0.636682661398141f,  0.672831567493634f,
     0.709275946093977f,  0.746037126679468f,  0.783137537563140f,
     0.820600783245502f,  0.858451939611374f,  0.896717615963322f,
     0.935426075762634f,  0.974607484216044f,  1.014294067830043f,
     1.054520418037026f,  1.095323771921318f,  1.136744262343403f,
     1.178825265520504f,  1.221613876387012f,  1.265161378699170f,
     1.309523700469555f,  1.354762105115604f,  1.400944106526214f,
     1.448144252238147f,  1.496445137501057f,  1.545938700893484f,
     1.596727786313424f,  1.648928306223807f,  1.702671162415673f,
     1.758105160675647f,  1.815400993379865f,  1.874755326807296f,
     1.936396720412283f,  2.000593243383757f,  2.067662153838450f,
     2.137983242734970f,  2.212016460501213f,  2.290326870492530f,
     2.373620316421171f,  2.462795908452321f,  2.559023499137449f,
     2.663867022558051f,  2.779491911054078f,  2.909021527386642f,
     3.057216102842374f,  3.231896182843021f,  3.447381010593710f,
     3.734857105369156f,  4.189521933023523f
};
const float kLloydMaxBoundaries7[] = {
    -3.962189519196340f, -3.591119057981433f,
    -3.339638596718365f, -3.144556142842697f,
    -2.983118815114508f, -2.844256719220360f,
    -2.721679466806065f, -2.611445260847750f,
    -2.510909703794885f, -2.418208112436746f,
    -2.331973593456850f, -2.251171665496871f,
    -2.174999851618091f, -2.102822698286710f,
    -2.034127698611103f, -1.968494981898020f,
    -1.905576023609790f, -1.845078160093581f,
    -1.786753077027756f, -1.730388161545660f,
    -1.675799734319740f, -1.622828046268615f,
    -1.571333243603454f, -1.521191919197270f,
    -1.472294694869602f, -1.424544179382180f,
    -1.377853105820909f, -1.332142902792580f,
    -1.287342539584363f, -1.243387627543091f,
    -1.200219570953758f, -1.157784763931954f,
    -1.116034017132360f, -1.074922094979172f,
    -1.034407242933534f, -0.994450776023043f,
    -0.955016779989339f, -0.916071845862978f,
    -0.877584777787348f, -0.839526361428438f,
    -0.801869160404321f, -0.764587332121304f,
    -0.727656536386722f, -0.691053756793806f,
    -0.654757114445887f, -0.618745816193689f,
    -0.583000083316280f, -0.547501019634471f,
    -0.512230512617967f, -0.477171205827869f,
    -0.442306391221661f, -0.407619907851934f,
    -0.373096169178148f, -0.338720089486743f,
    -0.304476955074627f, -0.270352439067221f,
    -0.236332577655831f, -0.202403670245062f,
    -0.168552260049985f, -0.134765115631744f,
    -0.101029194073522f, -0.067331586932840f,
    -0.033659448573345f,  0.000000000000000f,
     0.033659448573345f,  0.067331586932840f,
     0.101029194073522f,  0.134765115631744f,
     0.168552260049985f,  0.202403670245062f,
     0.236332577655831f,  0.270352439067221f,
     0.304476955074627f,  0.338720089486743f,
     0.373096169178148f,  0.407619907851934f,
     0.442306391221661f,  0.477171205827869f,
     0.512230512617967f,  0.547501019634471f,
     0.583000083316280f,  0.618745816193689f,
     0.654757114445887f,  0.691053756793806f,
     0.727656536386722f,  0.764587332121304f,
     0.801869160404321f,  0.839526361428438f,
     0.877584777787348f,  0.916071845862978f,
     0.955016779989339f,  0.994450776023043f,
     1.034407242933534f,  1.074922094979172f,
     1.116034017132360f,  1.157784763931954f,
     1.200219570953758f,  1.243387627543091f,
     1.287342539584363f,  1.332142902792580f,
     1.377853105820909f,  1.424544179382180f,
     1.472294694869602f,  1.521191919197270f,
     1.571333243603454f,  1.622828046268615f,
     1.675799734319740f,  1.730388161545660f,
     1.786753077027756f,  1.845078160093581f,
     1.905576023609790f,  1.968494981898020f,
     2.034127698611103f,  2.102822698286710f,
     2.174999851618091f,  2.251171665496871f,
     2.331973593456850f,  2.418208112436746f,
     2.510909703794885f,  2.611445260847750f,
     2.721679466806065f,  2.844256719220360f,
     2.983118815114508f,  3.144556142842697f,
     3.339638596718365f,  3.591119057981433f,
     3.962189519196340f
};
// clang-format on

struct LloydMaxTable {
    const float* centroids;
    const float* boundaries;
};

const LloydMaxTable kLloydMaxTables[] = {
        {nullptr, nullptr},                          // 0
        {kLloydMaxCentroids1, kLloydMaxBoundaries1}, // 1
        {kLloydMaxCentroids2, kLloydMaxBoundaries2}, // 2
        {kLloydMaxCentroids3, kLloydMaxBoundaries3}, // 3
        {kLloydMaxCentroids4, kLloydMaxBoundaries4}, // 4
        {kLloydMaxCentroids5, kLloydMaxBoundaries5}, // 5
        {kLloydMaxCentroids6, kLloydMaxBoundaries6}, // 6
        {kLloydMaxCentroids7, kLloydMaxBoundaries7}, // 7
        {kLloydMaxCentroids8, kLloydMaxBoundaries8}, // 8
};

// The tables are Lloyd-Max optimal for N(0, 1) input. Callers whose input has
// a different standard deviation pass it as `scale` to stretch the table.
void populate_lloyd_max_trained(
        size_t mse_bits,
        std::vector<float>& trained,
        float scale = 1.0f) {
    FAISS_THROW_IF_NOT(mse_bits >= 1 && mse_bits <= 8);
    FAISS_THROW_IF_NOT(kLloydMaxTables[mse_bits].centroids);
    size_t k = size_t(1) << mse_bits;
    const auto& t = kLloydMaxTables[mse_bits];
    trained.resize(k + (k - 1));
    for (size_t i = 0; i < k; i++) {
        trained[i] = t.centroids[i] * scale;
    }
    for (size_t i = 0; i + 1 < k; i++) {
        trained[k + i] = t.boundaries[i] * scale;
    }
};

#endif

#ifdef USE_RVV

template <class Similarity>
struct DistanceComputerByte<Similarity, 8> : SQDistanceComputer {
    using Sim = Similarity;

    int d;
    std::vector<uint8_t> tmp;

    DistanceComputerByte(int d, const std::vector<float>&) : d(d), tmp(d) {}

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        int accu = 0;
        for (int i = 0; i < d; i++) {
            if (Sim::metric_type == METRIC_INNER_PRODUCT) {
                accu += int(code1[i]) * code2[i];
            } else {
                int diff = int(code1[i]) - code2[i];
                accu += diff * diff;
            }
        }
        return accu;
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
#endif

/*******************************************************************
 * select_distance_computer: runtime selection of template
 * specialization
 *******************************************************************/

template <class Sim>
SQDistanceComputer* select_distance_computer(
        QuantizerType qtype,
        size_t d,
        const std::vector<float>& trained) {
    constexpr int SIMDWIDTH = Sim::simdwidth;
    switch (qtype) {
        case ScalarQuantizer::QT_8bit_uniform:
            return new DCTemplate<
                    QuantizerTemplate<
                            Codec8bit,
                            QuantizerTemplateScaling::UNIFORM,
                            SIMDWIDTH>,
                    Sim,
                    SIMDWIDTH>(d, trained);

        case ScalarQuantizer::QT_4bit_uniform:
            return new DCTemplate<
                    QuantizerTemplate<
                            Codec4bit,
                            QuantizerTemplateScaling::UNIFORM,
                            SIMDWIDTH>,
                    Sim,
                    SIMDWIDTH>(d, trained);

        case ScalarQuantizer::QT_8bit:
            return new DCTemplate<
                    QuantizerTemplate<
                            Codec8bit,
                            QuantizerTemplateScaling::NON_UNIFORM,
                            SIMDWIDTH>,
                    Sim,
                    SIMDWIDTH>(d, trained);

// Component scale of a unit-norm vector in R^d.
float unit_norm_component_scale(size_t d) {
    FAISS_THROW_IF_NOT(d > 0);
    return 1.0f / std::sqrt(static_cast<float>(d));
}

} // namespace

void ScalarQuantizer::SQDistanceComputer::query_to_codes_batch_4(
        const uint8_t* code_0,
        const uint8_t* code_1,
        const uint8_t* code_2,
        const uint8_t* code_3,
        float& dis0,
        float& dis1,
        float& dis2,
        float& dis3) const {
    dis0 = query_to_code(code_0);
    dis1 = query_to_code(code_1);
    dis2 = query_to_code(code_2);
    dis3 = query_to_code(code_3);
}

namespace scalar_quantizer {

void IVFCoarseDistanceScanner::set_list(idx_t list_no_in, float coarse_dis_in) {
    this->list_no = list_no_in;
    this->coarse_dis = coarse_dis_in;
}

float IVFCoarseDistanceScanner::distance_to_code(
        const uint8_t* /*code*/) const {
    return coarse_dis;
}

} // namespace scalar_quantizer

/*******************************************************************
 * ScalarQuantizer implementation
 ********************************************************************/

ScalarQuantizer::ScalarQuantizer(size_t d_in, QuantizerType qtype_in)
        : Quantizer(d_in), qtype(qtype_in) {
    set_derived_sizes();
}

ScalarQuantizer::ScalarQuantizer() {}

void ScalarQuantizer::set_derived_sizes() {
    switch (qtype) {
        case QT_1bit_tqmse:
        case QT_1bit_eden:
            code_size = (d + 7) / 8;
            bits = 1;
            break;
        case QT_2bit_tqmse:
        case QT_2bit_eden:
            code_size = (d * 2 + 7) / 8;
            bits = 2;
            break;
        case QT_3bit_tqmse:
        case QT_3bit_eden:
            code_size = (d * 3 + 7) / 8;
            bits = 3;
            break;
        case QT_8bit:
        case QT_8bit_uniform:
        case QT_8bit_direct:
        case QT_8bit_direct_signed:
        case QT_8bit_tqmse:
        case QT_8bit_eden:
            code_size = d;
            bits = 8;
            break;
        case QT_4bit:
        case QT_4bit_uniform:
        case QT_4bit_tqmse:
        case QT_4bit_eden:
            code_size = (d + 1) / 2;
            bits = 4;
            break;
        case QT_5bit_eden:
            code_size = (d * 5 + 7) / 8;
            bits = 5;
            break;
        case QT_6bit:
        case QT_6bit_eden:
            code_size = (d * 6 + 7) / 8;
            bits = 6;
            break;
        case QT_7bit_eden:
            code_size = (d * 7 + 7) / 8;
            bits = 7;
            break;
        case QT_fp16:
            code_size = d * 2;
            bits = 16;
            break;
        case QT_bf16:
            code_size = d * 2;
            bits = 16;
            break;
        case QT_0bit:
            code_size = 0;
            bits = 0;
            break;
        case QT_2bit_tq:
        case QT_3bit_tq:
        case QT_4bit_tq:
        case QT_5bit_tq: {
            size_t nb_bits = (qtype == QT_2bit_tq) ? 2
                    : (qtype == QT_3bit_tq)        ? 3
                    : (qtype == QT_4bit_tq)        ? 4
                    : (qtype == QT_5bit_tq)        ? 5
                                                   : 0;
            FAISS_THROW_IF_NOT_MSG(nb_bits > 0, "unexpected TurboQ qtype");
            size_t mse_bits = nb_bits - 1;
            size_t mse_bytes = mse_bits * ((d + 7) / 8);
            size_t qjl_bytes = (d + 7) / 8;
            code_size = mse_bytes + qjl_bytes +
                    sizeof(scalar_quantizer::SQTurboQFactors);
            bits = nb_bits;
            break;
        }
        default:
            break;
    }
}

void ScalarQuantizer::train(size_t n, const float* x) {
    using scalar_quantizer::train_NonUniform;
    using scalar_quantizer::train_Uniform;

    if (qtype == QT_0bit) {
        return; // nothing to train for centroid-only mode
    }

    int bit_per_dim = qtype == QT_4bit_uniform ? 4
            : qtype == QT_4bit                 ? 4
            : qtype == QT_6bit                 ? 6
            : qtype == QT_8bit_uniform         ? 8
            : qtype == QT_8bit                 ? 8
                                               : -1;

    switch (qtype) {
        case QT_4bit_uniform:
        case QT_8bit_uniform:
            FAISS_THROW_IF_NOT(n > 0);
            FAISS_THROW_IF_NOT(x);
            train_Uniform(
                    rangestat,
                    rangestat_arg,
                    n * d,
                    1 << bit_per_dim,
                    x,
                    trained);
            break;
        case QT_4bit:
        case QT_8bit:
        case QT_6bit:
            FAISS_THROW_IF_NOT(n > 0);
            FAISS_THROW_IF_NOT(x);
            train_NonUniform(
                    rangestat,
                    rangestat_arg,
                    n,
                    int(d),
                    1 << bit_per_dim,
                    x,
                    trained);
            break;
        case QT_fp16:
        case QT_8bit_direct:
        case QT_bf16:
        case QT_8bit_direct_signed:
            // no training necessary
            break;
        case QT_1bit_eden:
        case QT_2bit_eden:
        case QT_3bit_eden:
        case QT_4bit_eden:
        case QT_5bit_eden:
        case QT_6bit_eden:
        case QT_7bit_eden:
        case QT_8bit_eden:
            populate_lloyd_max_trained(bits, trained);
            break;
        case QT_1bit_tqmse:
            populate_lloyd_max_trained(
                    1, trained, unit_norm_component_scale(d));
            break;
        case QT_2bit_tqmse:
            populate_lloyd_max_trained(
                    2, trained, unit_norm_component_scale(d));
            break;
        case QT_3bit_tqmse:
            populate_lloyd_max_trained(
                    3, trained, unit_norm_component_scale(d));
            break;
        case QT_4bit_tqmse:
            populate_lloyd_max_trained(
                    4, trained, unit_norm_component_scale(d));
            break;
        case QT_8bit_tqmse:
            populate_lloyd_max_trained(
                    8, trained, unit_norm_component_scale(d));
            break;
        case QT_2bit_tq:
        case QT_3bit_tq:
        case QT_4bit_tq:
        case QT_5bit_tq: {
            size_t mse_bits = bits - 1;
            populate_lloyd_max_trained(mse_bits, trained);
            // Pack seed and qjl_type at end of trained for dispatch
            float seed_f[2];
            TurboQuantRefine::pack_seed(turboq_refine.seed, seed_f);
            trained.push_back(seed_f[0]);
            trained.push_back(seed_f[1]);
            trained.push_back(static_cast<float>(turboq_refine.qjl_type));
            break;
        }
        default:
            break;
    }
}

ScalarQuantizer::SQuantizer* ScalarQuantizer::select_quantizer() const {
#if defined(USE_AVX512_F16C)
    if (d % 16 == 0) {
        return select_quantizer_1<16>(qtype, d, trained);
    } else
#elif defined(USE_F16C) || defined(USE_NEON) || defined(USE_RVV)
    if (d % 8 == 0) {
        return select_quantizer_1<8>(qtype, d, trained);
    } else
#endif
    {
        return select_quantizer_1<1>(qtype, d, trained);
    }
}

void ScalarQuantizer::compute_codes(const float* x, uint8_t* codes, size_t n)
        const {
    if (code_size == 0) {
        return; // QT_0bit: nothing to encode
    }
    std::unique_ptr<SQuantizer> squant(select_quantizer());

    memset(codes, 0, code_size * n);
#pragma omp parallel for if (n > 100)
    for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
        squant->encode_vector(x + i * d, codes + i * code_size);
    }
}

void ScalarQuantizer::decode(const uint8_t* codes, float* x, size_t n) const {
    if (code_size == 0) {
        memset(x, 0, sizeof(float) * d * n);
        return; // QT_0bit: no per-vector data, zero-fill
    }
    std::unique_ptr<SQuantizer> squant(select_quantizer());

#pragma omp parallel for if (n > 100)
    for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
        squant->decode_vector(codes + i * code_size, x + i * d);
    }
}

ScalarQuantizer::SQDistanceComputer* ScalarQuantizer::get_distance_computer(
        MetricType metric) const {
    FAISS_THROW_IF_NOT(metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT);
#if defined(USE_AVX512_F16C)
    if (d % 16 == 0) {
        if (metric == METRIC_L2) {
            return select_distance_computer<SimilarityL2<16>>(
                    qtype, d, trained);
        } else {
            return select_distance_computer<SimilarityIP<16>>(
                    qtype, d, trained);
        }
    } else
#elif defined(USE_F16C) || defined(USE_NEON) || defined(USE_RVV)
    if (d % 8 == 0) {
        if (metric == METRIC_L2) {
            return select_distance_computer<SimilarityL2<8>>(qtype, d, trained);
        } else {
            return select_distance_computer<SimilarityIP<8>>(qtype, d, trained);
        }
    } else
#endif
    {
        if (metric == METRIC_L2) {
            return select_distance_computer<SimilarityL2<1>>(qtype, d, trained);
        } else {
            return select_distance_computer<SimilarityIP<1>>(qtype, d, trained);
        }
    }
}

/*******************************************************************
 * IndexScalarQuantizer/IndexIVFScalarQuantizer scanner object
 *
 * It is an InvertedListScanner, but is designed to work with
 * IndexScalarQuantizer as well.
 ********************************************************************/

namespace {

template <class DCClass, int use_sel>
struct IVFSQScannerIP : InvertedListScanner {
    DCClass dc;
    bool by_residual;

    float accu0; /// added to all distances

    IVFSQScannerIP(
            int d,
            const std::vector<float>& trained,
            size_t code_size,
            bool store_pairs,
            const IDSelector* sel,
            bool by_residual)
            : dc(d, trained), by_residual(by_residual), accu0(0) {
        this->store_pairs = store_pairs;
        this->sel = sel;
        this->code_size = code_size;
        this->keep_max = true;
    }

    void set_query(const float* query) override {
        dc.set_query(query);
    }

    void set_list(idx_t list_no, float coarse_dis) override {
        this->list_no = list_no;
        accu0 = by_residual ? coarse_dis : 0;
    }

    float distance_to_code(const uint8_t* code) const final {
        return accu0 + dc.query_to_code(code);
    }

    size_t scan_codes(
            size_t list_size,
            const uint8_t* codes,
            const idx_t* ids,
            float* simi,
            idx_t* idxi,
            size_t k) const override {
        size_t nup = 0;

        for (size_t j = 0; j < list_size; j++, codes += code_size) {
            if (use_sel && !sel->is_member(use_sel == 1 ? ids[j] : j)) {
                continue;
            }

            float accu = accu0 + dc.query_to_code(codes);

            if (accu > simi[0]) {
                int64_t id = store_pairs ? (list_no << 32 | j) : ids[j];
                minheap_replace_top(k, simi, idxi, accu, id);
                nup++;
            }
        }
        return nup;
    }

    void scan_codes_range(
            size_t list_size,
            const uint8_t* codes,
            const idx_t* ids,
            float radius,
            RangeQueryResult& res) const override {
        for (size_t j = 0; j < list_size; j++, codes += code_size) {
            if (use_sel && !sel->is_member(use_sel == 1 ? ids[j] : j)) {
                continue;
            }

            float accu = accu0 + dc.query_to_code(codes);
            if (accu > radius) {
                int64_t id = store_pairs ? (list_no << 32 | j) : ids[j];
                res.add(accu, id);
            }
        }
    }
};

/* use_sel = 0: don't check selector
 * = 1: check on ids[j]
 * = 2: check in j directly (normally ids is nullptr and store_pairs)
 */
template <class DCClass, int use_sel>
struct IVFSQScannerL2 : InvertedListScanner {
    DCClass dc;

    bool by_residual;
    const Index* quantizer;
    const float* x; /// current query

    std::vector<float> tmp;

    IVFSQScannerL2(
            int d,
            const std::vector<float>& trained,
            size_t code_size,
            const Index* quantizer,
            bool store_pairs,
            const IDSelector* sel,
            bool by_residual)
            : dc(d, trained),
              by_residual(by_residual),
              quantizer(quantizer),
              x(nullptr),
              tmp(d) {
        this->store_pairs = store_pairs;
        this->sel = sel;
        this->code_size = code_size;
    }

    void set_query(const float* query) override {
        x = query;
        if (!quantizer) {
            dc.set_query(query);
        }
    }

    void set_list(idx_t list_no, float /*coarse_dis*/) override {
        this->list_no = list_no;
        if (by_residual) {
            // shift of x_in wrt centroid
            quantizer->compute_residual(x, tmp.data(), list_no);
            dc.set_query(tmp.data());
        } else {
            dc.set_query(x);
        }
    }

    float distance_to_code(const uint8_t* code) const final {
        return dc.query_to_code(code);
    }

    size_t scan_codes(
            size_t list_size,
            const uint8_t* codes,
            const idx_t* ids,
            float* simi,
            idx_t* idxi,
            size_t k) const override {
        size_t nup = 0;
        for (size_t j = 0; j < list_size; j++, codes += code_size) {
            if (use_sel && !sel->is_member(use_sel == 1 ? ids[j] : j)) {
                continue;
            }

            float dis = dc.query_to_code(codes);

            if (dis < simi[0]) {
                int64_t id = store_pairs ? (list_no << 32 | j) : ids[j];
                maxheap_replace_top(k, simi, idxi, dis, id);
                nup++;
            }
        }
        return nup;
    }

    void scan_codes_range(
            size_t list_size,
            const uint8_t* codes,
            const idx_t* ids,
            float radius,
            RangeQueryResult& res) const override {
        for (size_t j = 0; j < list_size; j++, codes += code_size) {
            if (use_sel && !sel->is_member(use_sel == 1 ? ids[j] : j)) {
                continue;
            }

            float dis = dc.query_to_code(codes);
            if (dis < radius) {
                int64_t id = store_pairs ? (list_no << 32 | j) : ids[j];
                res.add(dis, id);
            }
        }
    }
};

template <class DCClass, int use_sel>
InvertedListScanner* sel3_InvertedListScanner(
        const ScalarQuantizer* sq,
        const Index* quantizer,
        bool store_pairs,
        const IDSelector* sel,
        bool r) {
    if (DCClass::Sim::metric_type == METRIC_L2) {
        return new IVFSQScannerL2<DCClass, use_sel>(
                sq->d,
                sq->trained,
                sq->code_size,
                quantizer,
                store_pairs,
                sel,
                r);
    } else if (DCClass::Sim::metric_type == METRIC_INNER_PRODUCT) {
        return new IVFSQScannerIP<DCClass, use_sel>(
                sq->d, sq->trained, sq->code_size, store_pairs, sel, r);
    } else {
        FAISS_THROW_MSG("unsupported metric type");
    }
}

template <class DCClass>
InvertedListScanner* sel2_InvertedListScanner(
        const ScalarQuantizer* sq,
        const Index* quantizer,
        bool store_pairs,
        const IDSelector* sel,
        bool r) {
    if (sel) {
        if (store_pairs) {
            return sel3_InvertedListScanner<DCClass, 2>(
                    sq, quantizer, store_pairs, sel, r);
        } else {
            return sel3_InvertedListScanner<DCClass, 1>(
                    sq, quantizer, store_pairs, sel, r);
        }
    } else {
        return sel3_InvertedListScanner<DCClass, 0>(
                sq, quantizer, store_pairs, sel, r);
    }
}

template <class Similarity, class Codec, QuantizerTemplateScaling SCALING>
InvertedListScanner* sel12_InvertedListScanner(
        const ScalarQuantizer* sq,
        const Index* quantizer,
        bool store_pairs,
        const IDSelector* sel,
        bool r) {
    constexpr int SIMDWIDTH = Similarity::simdwidth;
    using QuantizerClass = QuantizerTemplate<Codec, SCALING, SIMDWIDTH>;
    using DCClass = DCTemplate<QuantizerClass, Similarity, SIMDWIDTH>;
    return sel2_InvertedListScanner<DCClass>(
            sq, quantizer, store_pairs, sel, r);
}

InvertedListScanner* ScalarQuantizer::select_InvertedListScanner(
        MetricType mt,
        const Index* quantizer,
        bool store_pairs,
        const IDSelector* sel,
        bool by_residual) const {
#if defined(USE_AVX512_F16C)
    if (d % 16 == 0) {
        return sel0_InvertedListScanner<16>(
                mt, this, quantizer, store_pairs, sel, by_residual);
    } else
#elif defined(USE_F16C) || defined(USE_NEON) || defined(USE_RVV)
    if (d % 8 == 0) {
        return sel0_InvertedListScanner<8>(
                mt, this, quantizer, store_pairs, sel, by_residual);
    } else
#endif
    {
        return sel0_InvertedListScanner<1>(
                mt, this, quantizer, store_pairs, sel, by_residual);
    }
}

} // namespace faiss