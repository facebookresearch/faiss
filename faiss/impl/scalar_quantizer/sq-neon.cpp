/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/simdlib/simdlib_neon.h>

#include <cstring>
#include <type_traits>

#if defined(__linux__)
#include <sys/auxv.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif

#include <faiss/impl/scalar_quantizer/codecs.h>
#include <faiss/impl/scalar_quantizer/distance_computers.h>
#include <faiss/impl/scalar_quantizer/quantizers.h>
#include <faiss/impl/scalar_quantizer/scanners.h>
#include <faiss/impl/scalar_quantizer/similarities.h>
#include <faiss/impl/scalar_quantizer/sq8_coefficients.h>

namespace faiss {

namespace scalar_quantizer {

using simd8float32 = faiss::simd8float32_tpl<SIMDLevel::ARM_NEON>;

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

FAISS_ALWAYS_INLINE uint32_t load_u24(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0]) |
            (static_cast<uint32_t>(ptr[1]) << 8) |
            (static_cast<uint32_t>(ptr[2]) << 16);
}

FAISS_ALWAYS_INLINE void unpack_8x1bit_to_u8(
        const uint8_t* code,
        int i,
        uint8_t out[8]) {
    const uint8_t packed = code[static_cast<size_t>(i) >> 3];
    for (size_t j = 0; j < 8; ++j) {
        out[j] = (packed >> j) & 0x1;
    }
}

FAISS_ALWAYS_INLINE void unpack_8x2bit_to_u8(
        const uint8_t* code,
        int i,
        uint8_t out[8]) {
    const uint16_t packed = load_u16(code + (static_cast<size_t>(i) >> 2));
    for (size_t j = 0; j < 8; ++j) {
        out[j] = (packed >> (2 * j)) & 0x3;
    }
}

FAISS_ALWAYS_INLINE void unpack_8x3bit_to_u8(
        const uint8_t* code,
        int i,
        uint8_t out[8]) {
    const uint32_t packed =
            load_u24(code + ((static_cast<size_t>(i) >> 3) * 3));
    for (size_t j = 0; j < 8; ++j) {
        out[j] = (packed >> (3 * j)) & 0x7;
    }
}

FAISS_ALWAYS_INLINE void unpack_8x4bit_to_u8(
        const uint8_t* code,
        int i,
        uint8_t out[8]) {
    const uint32_t packed = load_u32(code + (static_cast<size_t>(i) >> 1));
    for (size_t j = 0; j < 8; ++j) {
        out[j] = (packed >> (4 * j)) & 0xf;
    }
}

FAISS_ALWAYS_INLINE simd8float32
gather_8_components(const float* codebook, const uint8_t indices[8]) {
    float result[8];
    for (size_t j = 0; j < 8; ++j) {
        result[j] = codebook[indices[j]];
    }
    return simd8float32(
            float32x4x2_t{vld1q_f32(result), vld1q_f32(result + 4)});
}

} // namespace

/**********************************************************
 * Codecs
 **********************************************************/

template <>
struct Codec8bit<SIMDLevel::ARM_NEON> : Codec8bit<SIMDLevel::NONE> {
    static FAISS_ALWAYS_INLINE simd8float32
    decode_8_components(const uint8_t* code, size_t i) {
        const uint16x8_t c16 = vmovl_u8(vld1_u8(code + i));
        const float32x4_t lo = vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16)));
        const float32x4_t hi = vcvtq_f32_u32(vmovl_u16(vget_high_u16(c16)));
        const float32x4_t one_255 = vdupq_n_f32(1.f / 255.f);
        const float32x4_t half_one_255 = vdupq_n_f32(0.5f / 255.f);
        return simd8float32(
                float32x4x2_t{
                        vfmaq_f32(half_one_255, lo, one_255),
                        vfmaq_f32(half_one_255, hi, one_255)});
    }
};

namespace {

// (c + 0.5) / levels for the 8 integer codes c in c8.
FAISS_ALWAYS_INLINE simd8float32
codes_to_unit_interval(uint16x8_t c8, float levels) {
    const float32x4_t scale = vdupq_n_f32(1.f / levels);
    const float32x4_t offset = vdupq_n_f32(0.5f / levels);
    return simd8float32(
            float32x4x2_t{
                    vfmaq_f32(
                            offset,
                            vcvtq_f32_u32(vmovl_u16(vget_low_u16(c8))),
                            scale),
                    vfmaq_f32(
                            offset, vcvtq_f32_u32(vmovl_high_u16(c8)), scale)});
}

} // namespace

template <>
struct Codec4bit<SIMDLevel::ARM_NEON> : Codec4bit<SIMDLevel::NONE> {
    // Component 2k is the low nibble of byte k, component 2k + 1 the high
    // nibble.
    static FAISS_ALWAYS_INLINE simd8float32
    decode_8_components(const uint8_t* code, size_t i) {
        const uint8x8_t bytes =
                vreinterpret_u8_u32(vdup_n_u32(load_u32(code + (i >> 1))));
        const uint8x8_t nibbles =
                vzip1_u8(vand_u8(bytes, vdup_n_u8(0xf)), vshr_n_u8(bytes, 4));
        return codes_to_unit_interval(vmovl_u8(nibbles), 15.f);
    }
};

template <>
struct Codec6bit<SIMDLevel::ARM_NEON> : Codec6bit<SIMDLevel::NONE> {
    // Component k is bits [6k, 6k + 6) of the 6 bytes read as a little-endian
    // integer. Each 16-bit lane gets the 2 bytes that hold its bits, then a
    // per-lane right shift and a mask extract them. Only 6 bytes are read:
    // the last code of an array can end there.
    static FAISS_ALWAYS_INLINE simd8float32
    decode_8_components(const uint8_t* code, size_t i) {
        const uint8_t* c = code + (i >> 2) * 3;
        const uint64_t packed = static_cast<uint64_t>(load_u32(c)) |
                (static_cast<uint64_t>(load_u16(c + 4)) << 32);
        static constexpr uint8_t kLaneBytes[16] = {
                0, 1, 0, 1, 1, 2, 2, 3, 3, 4, 3, 4, 4, 5, 5, 6};
        static constexpr int16_t kRightShifts[8] = {
                0, -6, -4, -2, 0, -6, -4, -2};
        const uint16x8_t windows = vreinterpretq_u16_u8(vqtbl1q_u8(
                vcombine_u8(vcreate_u8(packed), vdup_n_u8(0)),
                vld1q_u8(kLaneBytes)));
        const uint16x8_t c6 = vandq_u16(
                vshlq_u16(windows, vld1q_s16(kRightShifts)), vdupq_n_u16(63));
        return codes_to_unit_interval(c6, 63.f);
    }
};

/**********************************************************
 * Quantizers (uniform and non-uniform)
 **********************************************************/

template <class Codec>
struct QuantizerTemplate<
        Codec,
        scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
        SIMDLevel::ARM_NEON>
        : QuantizerTemplate<
                  Codec,
                  scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
                  SIMDLevel::NONE> {
    QuantizerTemplate(size_t d_in, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      scalar_quantizer::QuantizerTemplateScaling::UNIFORM,
                      SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 8 == 0);
    }

    FAISS_ALWAYS_INLINE simd8float32
    reconstruct_8_components(const uint8_t* code, int i) const {
        simd8float32 xi = Codec::decode_8_components(code, i);
        return simd8float32(
                float32x4x2_t{
                        vfmaq_n_f32(
                                vdupq_n_f32(this->vmin),
                                xi.data.val[0],
                                this->vdiff),
                        vfmaq_n_f32(
                                vdupq_n_f32(this->vmin),
                                xi.data.val[1],
                                this->vdiff)});
    }

    /// Raw codec decode without denormalization (for pre-decode opt)
    FAISS_ALWAYS_INLINE simd8float32
    decode_8_raw(const uint8_t* code, int i) const {
        return Codec::decode_8_components(code, i);
    }
};

template <class Codec>
struct QuantizerTemplate<
        Codec,
        scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
        SIMDLevel::ARM_NEON>
        : QuantizerTemplate<
                  Codec,
                  scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
                  SIMDLevel::NONE> {
    QuantizerTemplate(size_t d_in, const std::vector<float>& trained)
            : QuantizerTemplate<
                      Codec,
                      scalar_quantizer::QuantizerTemplateScaling::NON_UNIFORM,
                      SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 8 == 0);
    }

    FAISS_ALWAYS_INLINE simd8float32
    reconstruct_8_components(const uint8_t* code, int i) const {
        simd8float32 xi = Codec::decode_8_components(code, i);
        return simd8float32(
                float32x4x2_t{
                        vfmaq_f32(
                                vld1q_f32(this->vmin + i),
                                xi.data.val[0],
                                vld1q_f32(this->vdiff + i)),
                        vfmaq_f32(
                                vld1q_f32(this->vmin + i + 4),
                                xi.data.val[1],
                                vld1q_f32(this->vdiff + i + 4))});
    }
};

/**********************************************************
 * Lloyd-Max scalar quantizer
 **********************************************************/

// NEON Lloyd-Max: decode via gather, encode stays scalar.
// NEON doesn't have movemask so 1-bit encode is also scalar.
#define DEFINE_LLOYD_MAX_NEON_SPECIALIZATION(NBITS, UNPACK_FN)               \
    template <>                                                              \
    struct QuantizerLloydMax<NBITS, SIMDLevel::ARM_NEON>                     \
            : QuantizerLloydMax<NBITS, SIMDLevel::NONE> {                    \
        using Base = QuantizerLloydMax<NBITS, SIMDLevel::NONE>;              \
                                                                             \
        QuantizerLloydMax(size_t d_in, const std::vector<float>& trained)    \
                : Base(d_in, trained) {                                      \
            assert(d_in % 8 == 0);                                           \
        }                                                                    \
                                                                             \
        FAISS_ALWAYS_INLINE simd8float32                                     \
        reconstruct_8_components(const uint8_t* code, int i) const {         \
            uint8_t indices[8];                                              \
            UNPACK_FN(code, i, indices);                                     \
            return gather_8_components(this->centroids, indices);            \
        }                                                                    \
                                                                             \
        void decode_vector(const uint8_t* code, float* x) const final {      \
            for (size_t i = 0; i < this->d; i += 8) {                        \
                simd8float32 xi =                                            \
                        reconstruct_8_components(code, static_cast<int>(i)); \
                vst1q_f32(x + i, xi.data.val[0]);                            \
                vst1q_f32(x + i + 4, xi.data.val[1]);                        \
            }                                                                \
        }                                                                    \
    }

DEFINE_LLOYD_MAX_NEON_SPECIALIZATION(1, unpack_8x1bit_to_u8);
DEFINE_LLOYD_MAX_NEON_SPECIALIZATION(2, unpack_8x2bit_to_u8);
DEFINE_LLOYD_MAX_NEON_SPECIALIZATION(3, unpack_8x3bit_to_u8);
DEFINE_LLOYD_MAX_NEON_SPECIALIZATION(4, unpack_8x4bit_to_u8);

#undef DEFINE_LLOYD_MAX_NEON_SPECIALIZATION

template <>
struct QuantizerLloydMax<8, SIMDLevel::ARM_NEON>
        : QuantizerLloydMax<8, SIMDLevel::NONE> {
    using Base = QuantizerLloydMax<8, SIMDLevel::NONE>;

    QuantizerLloydMax(size_t d_in, const std::vector<float>& trained)
            : Base(d_in, trained) {
        assert(d_in % 8 == 0);
    }

    FAISS_ALWAYS_INLINE simd8float32
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint8_t indices[8];
        std::memcpy(indices, code + static_cast<size_t>(i), sizeof(indices));
        return gather_8_components(this->centroids, indices);
    }

    void decode_vector(const uint8_t* code, float* x) const final {
        for (size_t i = 0; i < this->d; i += 8) {
            simd8float32 xi =
                    reconstruct_8_components(code, static_cast<int>(i));
            vst1q_f32(x + i, xi.data.val[0]);
            vst1q_f32(x + i + 4, xi.data.val[1]);
        }
    }
};

/**********************************************************
 * FP16 Quantizer
 **********************************************************/

template <>
struct QuantizerFP16<SIMDLevel::ARM_NEON> : QuantizerFP16<SIMDLevel::NONE> {
    QuantizerFP16(size_t d_in, const std::vector<float>& trained)
            : QuantizerFP16<SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 8 == 0);
    }

    FAISS_ALWAYS_INLINE simd8float32
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint16x4x2_t codei = vld1_u16_x2((const uint16_t*)(code + 2 * i));
        return simd8float32(
                float32x4x2_t{
                        vcvt_f32_f16(vreinterpret_f16_u16(codei.val[0])),
                        vcvt_f32_f16(vreinterpret_f16_u16(codei.val[1]))});
    }
};

/**********************************************************
 * BF16 Quantizer
 **********************************************************/

template <>
struct QuantizerBF16<SIMDLevel::ARM_NEON> : QuantizerBF16<SIMDLevel::NONE> {
    QuantizerBF16(size_t d_in, const std::vector<float>& trained)
            : QuantizerBF16<SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 8 == 0);
    }

    FAISS_ALWAYS_INLINE simd8float32
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint16x4x2_t codei = vld1_u16_x2((const uint16_t*)(code + 2 * i));
        return simd8float32(
                float32x4x2_t{
                        vreinterpretq_f32_u32(
                                vshlq_n_u32(vmovl_u16(codei.val[0]), 16)),
                        vreinterpretq_f32_u32(
                                vshlq_n_u32(vmovl_u16(codei.val[1]), 16))});
    }
};

/**********************************************************
 * 8bit Direct Quantizer
 **********************************************************/

template <>
struct Quantizer8bitDirect<SIMDLevel::ARM_NEON>
        : Quantizer8bitDirect<SIMDLevel::NONE> {
    Quantizer8bitDirect(size_t d_in, const std::vector<float>& trained)
            : Quantizer8bitDirect<SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 8 == 0);
    }

    FAISS_ALWAYS_INLINE simd8float32
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint8x8_t x8 = vld1_u8((const uint8_t*)(code + i));
        uint16x8_t y8 = vmovl_u8(x8);
        uint16x4_t y8_0 = vget_low_u16(y8);
        uint16x4_t y8_1 = vget_high_u16(y8);
        return simd8float32(
                float32x4x2_t{
                        vcvtq_f32_u32(vmovl_u16(y8_0)),
                        vcvtq_f32_u32(vmovl_u16(y8_1))});
    }
};

/**********************************************************
 * 8bit Direct Signed Quantizer
 **********************************************************/

template <>
struct Quantizer8bitDirectSigned<SIMDLevel::ARM_NEON>
        : Quantizer8bitDirectSigned<SIMDLevel::NONE> {
    Quantizer8bitDirectSigned(size_t d_in, const std::vector<float>& trained)
            : Quantizer8bitDirectSigned<SIMDLevel::NONE>(d_in, trained) {
        assert(d_in % 8 == 0);
    }

    FAISS_ALWAYS_INLINE simd8float32
    reconstruct_8_components(const uint8_t* code, int i) const {
        uint8x8_t x8 = vld1_u8((const uint8_t*)(code + i));
        uint16x8_t y8 = vmovl_u8(x8);
        int16x8_t z8 = vreinterpretq_s16_u16(
                vsubq_u16(y8, vdupq_n_u16(128))); // subtract 128 from all lanes
        int16x4_t z8_0 = vget_low_s16(z8);
        int16x4_t z8_1 = vget_high_s16(z8);
        return simd8float32(
                float32x4x2_t{
                        vcvtq_f32_s32(vmovl_s16(z8_0)),
                        vcvtq_f32_s32(vmovl_s16(z8_1))});
    }
};

/**********************************************************
 * Similarities (L2 and IP)
 **********************************************************/

template <>
struct SimilarityL2<SIMDLevel::ARM_NEON> {
    static constexpr int simdwidth = 8;
    static constexpr SIMDLevel simd_level = SIMDLevel::ARM_NEON;
    static constexpr MetricType metric_type = METRIC_L2;

    const float *y, *yi;

    explicit SimilarityL2(const float* y_in) : y(y_in), yi(nullptr) {}

    simd8float32 accu8;

    FAISS_ALWAYS_INLINE void begin_8() {
        accu8.clear();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_8_components(simd8float32 x) {
        simd8float32 yiv(yi);
        yi += 8;
        simd8float32 tmp = yiv - x;
        accu8 = fmadd(tmp, tmp, accu8);
    }

    FAISS_ALWAYS_INLINE void add_8_components_2(
            simd8float32 x,
            simd8float32 y_2) {
        simd8float32 tmp = y_2 - x;
        accu8 = fmadd(tmp, tmp, accu8);
    }

    FAISS_ALWAYS_INLINE float result_8() {
        return horizontal_add(accu8);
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
struct SimilarityIP<SIMDLevel::ARM_NEON> {
    static constexpr int simdwidth = 8;
    static constexpr SIMDLevel simd_level = SIMDLevel::ARM_NEON;
    static constexpr MetricType metric_type = METRIC_INNER_PRODUCT;

    const float *y, *yi;

    explicit SimilarityIP(const float* y_in) : y(y_in), yi(nullptr) {}

    simd8float32 accu8;

    FAISS_ALWAYS_INLINE void begin_8() {
        accu8.clear();
        yi = y;
    }

    FAISS_ALWAYS_INLINE void add_8_components(simd8float32 x) {
        simd8float32 yiv(yi);
        yi += 8;
        accu8 = fmadd(yiv, x, accu8);
    }

    FAISS_ALWAYS_INLINE void add_8_components_2(
            simd8float32 x1,
            simd8float32 x2) {
        accu8 = fmadd(x1, x2, accu8);
    }

    FAISS_ALWAYS_INLINE float result_8() {
        return horizontal_add(accu8);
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

template <class Quantizer, class Similarity>
struct DCTemplate<Quantizer, Similarity, SIMDLevel::ARM_NEON>
        : SQDistanceComputer {
    using Sim = Similarity;

    Quantizer quant;

    // Pre-adjusted query buffer for uniform quantizers
    std::vector<float> q_adj;
    float scale_factor = 0;
    float bias = 0;

    static constexpr bool has_decode_raw() {
        return requires(const Quantizer& q, const uint8_t* c, int i) {
            { q.decode_8_raw(c, i) };
        };
    }

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {
        if constexpr (has_decode_raw()) {
            q_adj.resize(d);
        }
    }

    float compute_distance(const float* x, const uint8_t* code) const {
        Similarity sim(x);
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            simd8float32 xi = quant.reconstruct_8_components(code, i);
            sim.add_8_components(xi);
        }
        return sim.result_8();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            simd8float32 x1 = quant.reconstruct_8_components(code1, i);
            simd8float32 x2 = quant.reconstruct_8_components(code2, i);
            sim.add_8_components_2(x1, x2);
        }
        return sim.result_8();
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
        sim.begin_8();
        for (size_t i = 0; i < quant.d; i += 8) {
            simd8float32 xi = quant.decode_8_raw(code, i);
            sim.add_8_components(xi);
        }
        return bias + scale_factor * sim.result_8();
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
        Similarity sim0(q);
        Similarity sim1(q);
        Similarity sim2(q);
        Similarity sim3(q);

        sim0.begin_8();
        sim1.begin_8();
        sim2.begin_8();
        sim3.begin_8();

        for (size_t i = 0; i < quant.d; i += 8) {
            simd8float32 xi0 = quant.reconstruct_8_components(code_0, i);
            simd8float32 xi1 = quant.reconstruct_8_components(code_1, i);
            simd8float32 xi2 = quant.reconstruct_8_components(code_2, i);
            simd8float32 xi3 = quant.reconstruct_8_components(code_3, i);
            sim0.add_8_components(xi0);
            sim1.add_8_components(xi1);
            sim2.add_8_components(xi2);
            sim3.add_8_components(xi3);
        }

        dis0 = sim0.result_8();
        dis1 = sim1.result_8();
        dis2 = sim2.result_8();
        dis3 = sim3.result_8();
    }
};

// QT_8bit + L2. With a, rmin from sq8_coefficients.h and e = q - rmin, each
// term is (e_i - a_i * c_i)^2: one fmls and one fmla per 4 dims, instead of
// separate codec, vmin/vdiff, sub, mul and add steps.
template <>
struct DCTemplate<
        QuantizerTemplate<
                Codec8bit<SIMDLevel::ARM_NEON>,
                QuantizerTemplateScaling::NON_UNIFORM,
                SIMDLevel::ARM_NEON>,
        SimilarityL2<SIMDLevel::ARM_NEON>,
        SIMDLevel::ARM_NEON> : SQDistanceComputer {
    using Sim = SimilarityL2<SIMDLevel::ARM_NEON>;

    size_t d;
    std::vector<float> a, rmin, e;

    DCTemplate(size_t d_in, const std::vector<float>& trained)
            : d(d_in), a(d_in), rmin(d_in), e(d_in) {
        assert(d % 8 == 0);
        sq8::make_coefficients(trained.data(), d, a.data(), rmin.data());
    }

    void set_query(const float* x) final {
        q = x;
        for (size_t i = 0; i < d; i++) {
            e[i] = x[i] - rmin[i];
        }
    }

    // Each code has its own accumulators, so the batched results equal the
    // single-code ones bit for bit.
    template <size_t N>
    FAISS_ALWAYS_INLINE void l2(
            const uint8_t* const (&code_ptrs)[N],
            float (&dis)[N]) const {
        float32x4_t acc[N][2] = {};
        for (size_t i = 0; i < d; i += 8) {
            const float32x4_t a0 = vld1q_f32(a.data() + i);
            const float32x4_t a1 = vld1q_f32(a.data() + i + 4);
            const float32x4_t e0 = vld1q_f32(e.data() + i);
            const float32x4_t e1 = vld1q_f32(e.data() + i + 4);
            for (size_t n = 0; n < N; n++) {
                const uint16x8_t c16 = vmovl_u8(vld1_u8(code_ptrs[n] + i));
                const float32x4_t t0 = vfmsq_f32(
                        e0, a0, vcvtq_f32_u32(vmovl_u16(vget_low_u16(c16))));
                const float32x4_t t1 =
                        vfmsq_f32(e1, a1, vcvtq_f32_u32(vmovl_high_u16(c16)));
                acc[n][0] = vfmaq_f32(acc[n][0], t0, t0);
                acc[n][1] = vfmaq_f32(acc[n][1], t1, t1);
            }
        }
        for (size_t n = 0; n < N; n++) {
            dis[n] = vaddvq_f32(vaddq_f32(acc[n][0], acc[n][1]));
        }
    }

    float query_to_code(const uint8_t* code) const final {
        float dis[1];
        l2<1>({code}, dis);
        return dis[0];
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
        float dis[4];
        l2<4>({code_0, code_1, code_2, code_3}, dis);
        dis0 = dis[0];
        dis1 = dis[1];
        dis2 = dis[2];
        dis3 = dis[3];
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        const uint8_t* c1 = codes + i * code_size;
        const uint8_t* c2 = codes + j * code_size;
        float accu = 0;
        for (size_t k = 0; k < d; k++) {
            const float diff = a[k] * float(int(c1[k]) - int(c2[k]));
            accu += diff * diff;
        }
        return accu;
    }
};

// Byte-domain kernels for QT_8bit_direct{,_signed}. The dispatch only
// selects them when d % 16 == 0, so no loop needs a tail.

namespace {

// The accumulator stays unsigned: a vmull_u8 square reaches 255*255 = 65025,
// which an int16 lane would read as negative.
FAISS_ALWAYS_INLINE int neon_byte_l2sqr(
        const uint8_t* code1,
        const uint8_t* code2,
        int d) {
    uint32x4_t accu = vdupq_n_u32(0);
    for (int i = 0; i < d; i += 16) {
        const uint8x16_t diff =
                vabdq_u8(vld1q_u8(code1 + i), vld1q_u8(code2 + i));
        accu = vpadalq_u16(
                accu, vmull_u8(vget_low_u8(diff), vget_low_u8(diff)));
        accu = vpadalq_u16(
                accu, vmull_u8(vget_high_u8(diff), vget_high_u8(diff)));
    }
    return static_cast<int>(vaddvq_u32(accu));
}

FAISS_ALWAYS_INLINE int neon_byte_ip(
        const uint8_t* code1,
        const uint8_t* code2,
        int d) {
    uint32x4_t accu = vdupq_n_u32(0);
    for (int i = 0; i < d; i += 16) {
        const uint8x16_t c1 = vld1q_u8(code1 + i);
        const uint8x16_t c2 = vld1q_u8(code2 + i);
        accu = vpadalq_u16(accu, vmull_u8(vget_low_u8(c1), vget_low_u8(c2)));
        accu = vpadalq_u16(accu, vmull_u8(vget_high_u8(c1), vget_high_u8(c2)));
    }
    return static_cast<int>(vaddvq_u32(accu));
}

// The codes store value + 128. For x in 0 to 255, x ^ 0x80 read as int8 is
// exactly x - 128, which is how the bias comes off before vmull_s8.
FAISS_ALWAYS_INLINE int neon_byte_ip_unbias(
        const uint8_t* code1,
        const uint8_t* code2,
        int d) {
    const uint8x16_t bias = vdupq_n_u8(0x80);
    int32x4_t accu = vdupq_n_s32(0);
    for (int i = 0; i < d; i += 16) {
        const int8x16_t c1 =
                vreinterpretq_s8_u8(veorq_u8(vld1q_u8(code1 + i), bias));
        const int8x16_t c2 =
                vreinterpretq_s8_u8(veorq_u8(vld1q_u8(code2 + i), bias));
        accu = vpadalq_s16(accu, vmull_s8(vget_low_s8(c1), vget_low_s8(c2)));
        accu = vpadalq_s16(accu, vmull_s8(vget_high_s8(c1), vget_high_s8(c2)));
    }
    return static_cast<int>(vaddvq_s32(accu));
}

// The Armv8.2 dot product instructions (FEAT_DotProd: UDOT, SDOT) are
// optional before Armv8.4, so this file is compiled for baseline NEON, only
// the functions below get the feature through a target attribute, and the
// distance computers call them only when the CPU reports it.
#define FAISS_TARGET_DOTPROD __attribute__((target("+dotprod")))

#if defined(__linux__) && !defined(HWCAP_ASIMDDP)
#define HWCAP_ASIMDDP (1 << 20)
#endif

bool cpu_has_dotprod() {
    static const bool has_dotprod = [] {
#if defined(__linux__)
        return (getauxval(AT_HWCAP) & HWCAP_ASIMDDP) != 0;
#elif defined(__APPLE__)
        int value = 0;
        size_t size = sizeof(value);
        return sysctlbyname(
                       "hw.optional.arm.FEAT_DotProd",
                       &value,
                       &size,
                       nullptr,
                       0) == 0 &&
                value != 0;
#else
        return false;
#endif
    }();
    return has_dotprod;
}

// One 16-byte step of each byte distance. A UDOT or SDOT lane sums four
// byte products, so the integer results equal the vmull/vpadal kernels above.
struct DotprodIP {
    using Accu = uint32x4_t;
    static Accu zero() {
        return vdupq_n_u32(0);
    }
    FAISS_TARGET_DOTPROD static Accu step(
            Accu accu,
            uint8x16_t c1,
            uint8x16_t c2) {
        return vdotq_u32(accu, c1, c2);
    }
    static int reduce(Accu a0, Accu a1) {
        return static_cast<int>(vaddvq_u32(vaddq_u32(a0, a1)));
    }
};

struct DotprodL2 : DotprodIP {
    FAISS_TARGET_DOTPROD static Accu step(
            Accu accu,
            uint8x16_t c1,
            uint8x16_t c2) {
        const uint8x16_t diff = vabdq_u8(c1, c2);
        return vdotq_u32(accu, diff, diff);
    }
};

// Same bias removal as neon_byte_ip_unbias.
struct DotprodIPUnbias {
    using Accu = int32x4_t;
    static Accu zero() {
        return vdupq_n_s32(0);
    }
    FAISS_TARGET_DOTPROD static Accu step(
            Accu accu,
            uint8x16_t c1,
            uint8x16_t c2) {
        const uint8x16_t bias = vdupq_n_u8(0x80);
        return vdotq_s32(
                accu,
                vreinterpretq_s8_u8(veorq_u8(c1, bias)),
                vreinterpretq_s8_u8(veorq_u8(c2, bias)));
    }
    static int reduce(Accu a0, Accu a1) {
        return static_cast<int>(vaddvq_s32(vaddq_s32(a0, a1)));
    }
};

// Two accumulators hide the dot product latency; d % 16 == 0.
template <class Op>
FAISS_TARGET_DOTPROD int dotprod_byte_distance(
        const uint8_t* code1,
        const uint8_t* code2,
        int d) {
    typename Op::Accu a0 = Op::zero();
    typename Op::Accu a1 = Op::zero();
    int i = 0;
    for (; i + 32 <= d; i += 32) {
        a0 = Op::step(a0, vld1q_u8(code1 + i), vld1q_u8(code2 + i));
        a1 = Op::step(a1, vld1q_u8(code1 + i + 16), vld1q_u8(code2 + i + 16));
    }
    if (i < d) {
        a0 = Op::step(a0, vld1q_u8(code1 + i), vld1q_u8(code2 + i));
    }
    return Op::reduce(a0, a1);
}

// Four codes against one query: each query block is loaded once.
template <class Op>
FAISS_TARGET_DOTPROD void dotprod_byte_distance_batch_4(
        const uint8_t* query,
        const uint8_t* const (&codes)[4],
        int d,
        int (&dis)[4]) {
    typename Op::Accu accu[4] = {
            Op::zero(), Op::zero(), Op::zero(), Op::zero()};
    for (int i = 0; i < d; i += 16) {
        const uint8x16_t q = vld1q_u8(query + i);
        for (int k = 0; k < 4; k++) {
            accu[k] = Op::step(accu[k], q, vld1q_u8(codes[k] + i));
        }
    }
    for (int k = 0; k < 4; k++) {
        dis[k] = Op::reduce(accu[k], Op::zero());
    }
}

#undef FAISS_TARGET_DOTPROD

} // namespace

template <class Similarity>
struct DistanceComputerByte<Similarity, SIMDLevel::ARM_NEON>
        : SQDistanceComputer {
    using Sim = Similarity;

    using DotprodOp = std::conditional_t<
            Sim::metric_type == METRIC_INNER_PRODUCT,
            DotprodIP,
            DotprodL2>;

    int d;
    std::vector<uint8_t> tmp;
    bool use_dotprod;

    DistanceComputerByte(int d_in, const std::vector<float>&)
            : d(d_in), tmp(d_in), use_dotprod(cpu_has_dotprod()) {
        FAISS_THROW_IF_NOT(d_in % 16 == 0);
    }

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        if (use_dotprod) {
            return dotprod_byte_distance<DotprodOp>(code1, code2, d);
        }
        if constexpr (Sim::metric_type == METRIC_INNER_PRODUCT) {
            return neon_byte_ip(code1, code2, d);
        } else {
            return neon_byte_l2sqr(code1, code2, d);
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

    void query_to_codes_batch_4(
            const uint8_t* code_0,
            const uint8_t* code_1,
            const uint8_t* code_2,
            const uint8_t* code_3,
            float& dis0,
            float& dis1,
            float& dis2,
            float& dis3) const final {
        const uint8_t* const codes[4] = {code_0, code_1, code_2, code_3};
        int dis[4];
        if (use_dotprod) {
            dotprod_byte_distance_batch_4<DotprodOp>(tmp.data(), codes, d, dis);
        } else {
            for (int k = 0; k < 4; k++) {
                dis[k] = compute_code_distance(tmp.data(), codes[k]);
            }
        }
        dis0 = dis[0];
        dis1 = dis[1];
        dis2 = dis[2];
        dis3 = dis[3];
    }
};

template <class Similarity>
struct DistanceComputerByteSigned<Similarity, SIMDLevel::ARM_NEON>
        : SQDistanceComputer {
    using Sim = Similarity;

    // The bias cancels in the L2 difference.
    using DotprodOp = std::conditional_t<
            Sim::metric_type == METRIC_INNER_PRODUCT,
            DotprodIPUnbias,
            DotprodL2>;

    int d;
    std::vector<uint8_t> tmp;
    bool use_dotprod;

    DistanceComputerByteSigned(int d_in, const std::vector<float>&)
            : d(d_in), tmp(d_in), use_dotprod(cpu_has_dotprod()) {
        FAISS_THROW_IF_NOT(d_in % 16 == 0);
    }

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        if (use_dotprod) {
            return dotprod_byte_distance<DotprodOp>(code1, code2, d);
        }
        if constexpr (Sim::metric_type == METRIC_INNER_PRODUCT) {
            return neon_byte_ip_unbias(code1, code2, d);
        } else {
            // The bias cancels in the difference.
            return neon_byte_l2sqr(code1, code2, d);
        }
    }

    void set_query(const float* x) final {
        for (int i = 0; i < d; i++) {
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

    void query_to_codes_batch_4(
            const uint8_t* code_0,
            const uint8_t* code_1,
            const uint8_t* code_2,
            const uint8_t* code_3,
            float& dis0,
            float& dis1,
            float& dis2,
            float& dis3) const final {
        const uint8_t* const codes[4] = {code_0, code_1, code_2, code_3};
        int dis[4];
        if (use_dotprod) {
            dotprod_byte_distance_batch_4<DotprodOp>(tmp.data(), codes, d, dis);
        } else {
            for (int k = 0; k < 4; k++) {
                dis[k] = compute_code_distance(tmp.data(), codes[k]);
            }
        }
        dis0 = dis[0];
        dis1 = dis[1];
        dis2 = dis[2];
        dis3 = dis[3];
    }
};

} // namespace scalar_quantizer
} // namespace faiss

#define THE_LEVEL_TO_DISPATCH SIMDLevel::ARM_NEON
#include <faiss/impl/scalar_quantizer/sq-dispatch.h>
