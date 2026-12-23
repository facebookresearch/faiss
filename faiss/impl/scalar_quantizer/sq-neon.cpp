/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Portions Copyright 2026 Arm Limited and/or its affiliates
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/simdlib/simdlib_neon.h>

#include <algorithm>
#include <cmath>
#include <cstring>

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
                      SIMDLevel::NONE>(d_in, trained) {}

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

    FAISS_ALWAYS_INLINE float decode_raw_component(
            const uint8_t* code,
            size_t i) const {
        return Codec::decode_component(code, i);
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
                      SIMDLevel::NONE>(d_in, trained) {}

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
                : Base(d_in, trained) {}                                     \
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
            : Base(d_in, trained) {}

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
            : QuantizerFP16<SIMDLevel::NONE>(d_in, trained) {}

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
            : QuantizerBF16<SIMDLevel::NONE>(d_in, trained) {}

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
            : Quantizer8bitDirect<SIMDLevel::NONE>(d_in, trained) {}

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
            : Quantizer8bitDirectSigned<SIMDLevel::NONE>(d_in, trained) {}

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

    /// The loops process the components before d8 = d & ~7 in blocks of 8.
    /// The tail functions return the components from d8 on, padded with zeros.
    size_t d8() const {
        return quant.d & ~size_t(7);
    }

    simd8float32 vector_tail(const float* x) const {
        return load_partial<simd8float32>(
                d8(), quant.d, [&](size_t j) { return x[j]; });
    }

    simd8float32 code_tail(const uint8_t* code) const {
        return load_partial<simd8float32>(d8(), quant.d, [&](size_t j) {
            return quant.reconstruct_component(code, j);
        });
    }

    void add_tail(Similarity& sim, const float* x, const uint8_t* code) const {
        if (d8() < quant.d) {
            sim.add_8_components_2(code_tail(code), vector_tail(x));
        }
    }

    float compute_distance(const float* x, const uint8_t* code) const {
        Similarity sim(x);
        sim.begin_8();
        for (size_t i = 0; i < d8(); i += 8) {
            simd8float32 xi = quant.reconstruct_8_components(code, i);
            sim.add_8_components(xi);
        }
        add_tail(sim, x, code);
        return sim.result_8();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin_8();
        for (size_t i = 0; i < d8(); i += 8) {
            simd8float32 x1 = quant.reconstruct_8_components(code1, i);
            simd8float32 x2 = quant.reconstruct_8_components(code2, i);
            sim.add_8_components_2(x1, x2);
        }
        if (d8() < quant.d) {
            sim.add_8_components_2(code_tail(code1), code_tail(code2));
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
        for (size_t i = 0; i < d8(); i += 8) {
            simd8float32 xi = quant.decode_8_raw(code, i);
            sim.add_8_components(xi);
        }
        if (d8() < quant.d) {
            sim.add_8_components_2(
                    load_partial<simd8float32>(
                            d8(),
                            quant.d,
                            [&](size_t j) {
                                return quant.decode_raw_component(code, j);
                            }),
                    vector_tail(q_adj.data()));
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

        for (size_t i = 0; i < d8(); i += 8) {
            simd8float32 xi0 = quant.reconstruct_8_components(code_0, i);
            simd8float32 xi1 = quant.reconstruct_8_components(code_1, i);
            simd8float32 xi2 = quant.reconstruct_8_components(code_2, i);
            simd8float32 xi3 = quant.reconstruct_8_components(code_3, i);
            sim0.add_8_components(xi0);
            sim1.add_8_components(xi1);
            sim2.add_8_components(xi2);
            sim3.add_8_components(xi3);
        }
        add_tail(sim0, q, code_0);
        add_tail(sim1, q, code_1);
        add_tail(sim2, q, code_2);
        add_tail(sim3, q, code_3);

        dis0 = sim0.result_8();
        dis1 = sim1.result_8();
        dis2 = sim2.result_8();
        dis3 = sim3.result_8();
    }
};

// QT_8bit + inner product. Each decoded value is rmin[i] + a[i] * code[i].
// Compute qa = q * a and bias = dot(q, rmin) once per query.
// Each candidate then needs only bias + dot(qa, code).
template <>
struct DCTemplate<
        QuantizerTemplate<
                Codec8bit<SIMDLevel::ARM_NEON>,
                QuantizerTemplateScaling::NON_UNIFORM,
                SIMDLevel::ARM_NEON>,
        SimilarityIP<SIMDLevel::ARM_NEON>,
        SIMDLevel::ARM_NEON> : SQDistanceComputer {
    using Sim = SimilarityIP<SIMDLevel::ARM_NEON>;
    using Quantizer = QuantizerTemplate<
            Codec8bit<SIMDLevel::ARM_NEON>,
            QuantizerTemplateScaling::NON_UNIFORM,
            SIMDLevel::ARM_NEON>;

    Quantizer quant;
    std::vector<float> a, rmin;
    // Padded with zeros to a multiple of 8, so the tail block can load it.
    std::vector<float> qa;
    float bias = 0;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained), a(d), rmin(d), qa((d + 7) & ~size_t(7)) {
        if (!trained.empty()) {
            sq8::make_coefficients(trained.data(), d, a.data(), rmin.data());
        }
    }

    size_t d8() const {
        return quant.d & ~size_t(7);
    }

    simd8float32 code_tail(const uint8_t* code) const {
        return load_partial<simd8float32>(d8(), quant.d, [&](size_t j) {
            return quant.reconstruct_component(code, j);
        });
    }

    void set_query(const float* x) final {
        q = x;
        bias = 0;
        for (size_t i = 0; i < quant.d; i++) {
            qa[i] = x[i] * a[i];
            bias += x[i] * rmin[i];
        }
    }

    FAISS_NOINLINE float ip_decode_first(const uint8_t* code) const {
        Sim sim(q);
        sim.begin_8();
        for (size_t i = 0; i < d8(); i += 8) {
            sim.add_8_components(quant.reconstruct_8_components(code, i));
        }
        if (d8() < quant.d) {
            sim.add_8_components_2(
                    code_tail(code),
                    load_partial<simd8float32>(
                            d8(), quant.d, [&](size_t j) { return q[j]; }));
        }
        return sim.result_8();
    }

    // Share the query loads across N codes. Each code has two accumulators
    // for the low and high halves of eight bytes, with the same reduction
    // order for N = 1 and N = 4.
    template <size_t N>
    FAISS_ALWAYS_INLINE void ip(
            const uint8_t* const (&code_ptrs)[N],
            float (&dis)[N]) const {
        float32x4_t acc[N][2] = {};
        const auto accumulate =
                [&](size_t n, float32x4_t q0, float32x4_t q1, uint8x8_t bytes) {
                    const uint16x8_t c = vmovl_u8(bytes);
                    const float32x4_t lo =
                            vcvtq_f32_u32(vmovl_u16(vget_low_u16(c)));
                    const float32x4_t hi = vcvtq_f32_u32(vmovl_high_u16(c));
                    acc[n][0] = vfmaq_f32(acc[n][0], q0, lo);
                    acc[n][1] = vfmaq_f32(acc[n][1], q1, hi);
                };
        const size_t d8 = this->d8();
        for (size_t i = 0; i < d8; i += 8) {
            const float32x4_t q0 = vld1q_f32(qa.data() + i);
            const float32x4_t q1 = vld1q_f32(qa.data() + i + 4);
            for (size_t n = 0; n < N; n++) {
                accumulate(n, q0, q1, vld1_u8(code_ptrs[n] + i));
            }
        }
        if (d8 < quant.d) {
            // qa is zero past d, so the padded code bytes do not contribute.
            const float32x4_t q0 = vld1q_f32(qa.data() + d8);
            const float32x4_t q1 = vld1q_f32(qa.data() + d8 + 4);
            for (size_t n = 0; n < N; n++) {
                uint8_t tail[8] = {};
                std::memcpy(tail, code_ptrs[n] + d8, quant.d - d8);
                accumulate(n, q0, q1, vld1_u8(tail));
            }
        }
        unsigned bad = 0;
        for (size_t n = 0; n < N; n++) {
            dis[n] = bias + vaddvq_f32(vaddq_f32(acc[n][0], acc[n][1]));
            bad |= static_cast<unsigned>(!std::isfinite(dis[n])) << n;
        }
        if (bad != 0) [[unlikely]] {
            for (size_t n = 0; n < N; n++) {
                if (bad & (1u << n)) {
                    dis[n] = ip_decode_first(code_ptrs[n]);
                }
            }
        }
    }

    float query_to_code(const uint8_t* code) const final {
        float dis[1];
        ip<1>({code}, dis);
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
        ip<4>({code_0, code_1, code_2, code_3}, dis);
        dis0 = dis[0];
        dis1 = dis[1];
        dis2 = dis[2];
        dis3 = dis[3];
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        const uint8_t* c1 = codes + i * code_size;
        const uint8_t* c2 = codes + j * code_size;
        Sim sim(nullptr);
        sim.begin_8();
        for (size_t k = 0; k < d8(); k += 8) {
            sim.add_8_components_2(
                    quant.reconstruct_8_components(c1, k),
                    quant.reconstruct_8_components(c2, k));
        }
        if (d8() < quant.d) {
            sim.add_8_components_2(code_tail(c1), code_tail(c2));
        }
        return sim.result_8();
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
        const size_t d8 = d & ~size_t(7);
        for (size_t i = 0; i < d8; i += 8) {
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
            float tail = 0;
            for (size_t i = d8; i < d; i++) {
                const float t = e[i] - a[i] * code_ptrs[n][i];
                tail += t * t;
            }
            dis[n] = vaddvq_f32(vaddq_f32(acc[n][0], acc[n][1])) + tail;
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

#ifdef __ARM_FEATURE_DOTPROD

// UDOT and SDOT add 4 byte products to each 32-bit lane. The two accumulators
// let consecutive dot products issue without waiting for each other.

FAISS_ALWAYS_INLINE int neon_byte_l2sqr(
        const uint8_t* code1,
        const uint8_t* code2,
        int d) {
    uint32x4_t accu0 = vdupq_n_u32(0);
    uint32x4_t accu1 = vdupq_n_u32(0);
    int i = 0;
    for (; d - i >= 32; i += 32) {
        const uint8x16_t diff0 =
                vabdq_u8(vld1q_u8(code1 + i), vld1q_u8(code2 + i));
        const uint8x16_t diff1 =
                vabdq_u8(vld1q_u8(code1 + i + 16), vld1q_u8(code2 + i + 16));
        accu0 = vdotq_u32(accu0, diff0, diff0);
        accu1 = vdotq_u32(accu1, diff1, diff1);
    }
    if (i < d) {
        const uint8x16_t diff =
                vabdq_u8(vld1q_u8(code1 + i), vld1q_u8(code2 + i));
        accu0 = vdotq_u32(accu0, diff, diff);
    }
    return static_cast<int>(vaddvq_u32(vaddq_u32(accu0, accu1)));
}

FAISS_ALWAYS_INLINE int neon_byte_ip(
        const uint8_t* code1,
        const uint8_t* code2,
        int d) {
    uint32x4_t accu0 = vdupq_n_u32(0);
    uint32x4_t accu1 = vdupq_n_u32(0);
    int i = 0;
    for (; d - i >= 32; i += 32) {
        accu0 = vdotq_u32(accu0, vld1q_u8(code1 + i), vld1q_u8(code2 + i));
        accu1 = vdotq_u32(
                accu1, vld1q_u8(code1 + i + 16), vld1q_u8(code2 + i + 16));
    }
    if (i < d) {
        accu0 = vdotq_u32(accu0, vld1q_u8(code1 + i), vld1q_u8(code2 + i));
    }
    return static_cast<int>(vaddvq_u32(vaddq_u32(accu0, accu1)));
}

// The codes store value + 128. For x in 0 to 255, x ^ 0x80 read as int8 is
// exactly x - 128, which is how the bias comes off before vdotq_s32.
FAISS_ALWAYS_INLINE int8x16_t load_unbiased(const uint8_t* code) {
    return vreinterpretq_s8_u8(veorq_u8(vld1q_u8(code), vdupq_n_u8(0x80)));
}

FAISS_ALWAYS_INLINE int neon_byte_ip_unbias(
        const uint8_t* code1,
        const uint8_t* code2,
        int d) {
    int32x4_t accu0 = vdupq_n_s32(0);
    int32x4_t accu1 = vdupq_n_s32(0);
    int i = 0;
    for (; d - i >= 32; i += 32) {
        accu0 = vdotq_s32(
                accu0, load_unbiased(code1 + i), load_unbiased(code2 + i));
        accu1 = vdotq_s32(
                accu1,
                load_unbiased(code1 + i + 16),
                load_unbiased(code2 + i + 16));
    }
    if (i < d) {
        accu0 = vdotq_s32(
                accu0, load_unbiased(code1 + i), load_unbiased(code2 + i));
    }
    return static_cast<int>(vaddvq_s32(vaddq_s32(accu0, accu1)));
}

#else // __ARM_FEATURE_DOTPROD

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

#endif // __ARM_FEATURE_DOTPROD

} // namespace

template <class Similarity>
struct DistanceComputerByte<Similarity, SIMDLevel::ARM_NEON>
        : SQDistanceComputer {
    using Sim = Similarity;

    int d;
    std::vector<uint8_t> tmp;

    DistanceComputerByte(int d_in, const std::vector<float>&)
            : d(d_in), tmp(d_in) {
        FAISS_THROW_IF_NOT(d_in % 16 == 0);
    }

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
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
};

template <class Similarity>
struct DistanceComputerByteSigned<Similarity, SIMDLevel::ARM_NEON>
        : SQDistanceComputer {
    using Sim = Similarity;

    int d;
    std::vector<uint8_t> tmp;

    DistanceComputerByteSigned(int d_in, const std::vector<float>&)
            : d(d_in), tmp(d_in) {
        FAISS_THROW_IF_NOT(d_in % 16 == 0);
    }

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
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
};

#ifdef __ARM_FEATURE_BF16_VECTOR_ARITHMETIC

/**********************************************************
 * QT_bf16 with BFDOT. The kernels score N = 1 or 4 codes against one query.
 * Every code gets the same accumulators, block order and reduction for both
 * N, so query_to_codes_batch_4 returns exactly what query_to_code returns.
 **********************************************************/

namespace {

constexpr size_t kBF16Lanes = 8;

// Loads the 8 values at p + i, or the d - i < 8 last values padded with 0.
FAISS_ALWAYS_INLINE bfloat16x8_t
load_bf16(const uint16_t* p, size_t i, size_t d) {
    if (i + kBF16Lanes <= d) {
        return vreinterpretq_bf16_u16(vld1q_u16(p + i));
    }
    uint16_t tail[kBF16Lanes] = {};
    std::memcpy(tail, p + i, (d - i) * sizeof(uint16_t));
    return vreinterpretq_bf16_u16(vld1q_u16(tail));
}

FAISS_ALWAYS_INLINE float sum4(
        float32x4_t a,
        float32x4_t b,
        float32x4_t c,
        float32x4_t d) {
    return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
}

// Adds block i of <q, c[n]> to xn.
template <size_t N>
FAISS_ALWAYS_INLINE void bf16_ip_block(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        size_t i,
        size_t d,
        float32x4_t& x0,
        float32x4_t& x1,
        float32x4_t& x2,
        float32x4_t& x3) {
    const bfloat16x8_t vq = load_bf16(q, i, d);
    x0 = vbfdotq_f32(x0, vq, load_bf16(c[0], i, d));
    if constexpr (N == 4) {
        x1 = vbfdotq_f32(x1, vq, load_bf16(c[1], i, d));
        x2 = vbfdotq_f32(x2, vq, load_bf16(c[2], i, d));
        x3 = vbfdotq_f32(x3, vq, load_bf16(c[3], i, d));
    }
}

// <q, c[n]>. Block b of a code goes to accumulator b % 4 of the code, and the
// blocks after the last group of four go to accumulator 0.
template <size_t N>
FAISS_ALWAYS_INLINE void bf16_ip(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        size_t d,
        float (&dis)[N]) {
    static_assert(N == 1 || N == 4);
    constexpr size_t step = kBF16Lanes;
    // aBn is accumulator B of code n.
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00 = z, a01 = z, a02 = z, a03 = z;
    float32x4_t a10 = z, a11 = z, a12 = z, a13 = z;
    float32x4_t a20 = z, a21 = z, a22 = z, a23 = z;
    float32x4_t a30 = z, a31 = z, a32 = z, a33 = z;
    size_t i = 0;
    for (; i + 4 * step <= d; i += 4 * step) {
        bf16_ip_block<N>(q, c, i, d, a00, a01, a02, a03);
        bf16_ip_block<N>(q, c, i + step, d, a10, a11, a12, a13);
        bf16_ip_block<N>(q, c, i + 2 * step, d, a20, a21, a22, a23);
        bf16_ip_block<N>(q, c, i + 3 * step, d, a30, a31, a32, a33);
    }
    for (; i < d; i += step) {
        bf16_ip_block<N>(q, c, i, d, a00, a01, a02, a03);
    }
    dis[0] = sum4(a00, a10, a20, a30);
    if constexpr (N == 4) {
        dis[1] = sum4(a01, a11, a21, a31);
        dis[2] = sum4(a02, a12, a22, a32);
        dis[3] = sum4(a03, a13, a23, a33);
    }
}

// Adds block i of <q, c[n]> to qcn and of ||c[n]||^2 to ccn.
template <size_t N>
FAISS_ALWAYS_INLINE void bf16_l2_block(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        size_t i,
        size_t d,
        float32x4_t (&qc)[4],
        float32x4_t (&cc)[4]) {
    const bfloat16x8_t vq = load_bf16(q, i, d);
    for (size_t n = 0; n < N; n++) {
        const bfloat16x8_t v = load_bf16(c[n], i, d);
        qc[n] = vbfdotq_f32(qc[n], vq, v);
        cc[n] = vbfdotq_f32(cc[n], v, v);
    }
}

// <q, c[n]> and ||c[n]||^2 as vectors. Block b of a code goes to accumulator
// b % 2 of each sum, and the block after the last pair goes to accumulator 0.
template <size_t N>
FAISS_ALWAYS_INLINE void bf16_l2_sums(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        size_t d,
        float32x4_t (&qc)[4],
        float32x4_t (&cc)[4]) {
    static_assert(N == 1 || N == 4);
    constexpr size_t step = kBF16Lanes;
    float32x4_t qc0[4], cc0[4], qc1[4], cc1[4];
    for (size_t n = 0; n < 4; n++) {
        qc0[n] = cc0[n] = qc1[n] = cc1[n] = vdupq_n_f32(0.0f);
    }
    size_t i = 0;
    for (; i + 2 * step <= d; i += 2 * step) {
        bf16_l2_block<N>(q, c, i, d, qc0, cc0);
        bf16_l2_block<N>(q, c, i + step, d, qc1, cc1);
    }
    for (; i < d; i += step) {
        bf16_l2_block<N>(q, c, i, d, qc0, cc0);
    }
    for (size_t n = 0; n < N; n++) {
        qc[n] = vaddq_f32(qc0[n], qc1[n]);
        cc[n] = vaddq_f32(cc0[n], cc1[n]);
    }
}

// ||x||^2, summed like ||c||^2 in bf16_l2_sums, so that the L2 distance
// between a query and a code with the same bf16 values is exactly 0.
FAISS_ALWAYS_INLINE float bf16_norm_sq(const uint16_t* x, size_t d) {
    float32x4_t qc[4], cc[4];
    bf16_l2_sums<1>(x, {x}, d, qc, cc);
    return vaddvq_f32(cc[0]);
}

// Adds the squared differences between the 8 bf16 values at q and at c to
// acc_lo and acc_hi.
FAISS_ALWAYS_INLINE void bf16_squared_differences_block(
        const uint16_t* q,
        const uint16_t* c,
        float32x4_t& acc_lo,
        float32x4_t& acc_hi) {
    const uint16x8_t vq = vld1q_u16(q);
    const uint16x8_t vc = vld1q_u16(c);
    const float32x4_t diff_lo = vsubq_f32(
            vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vq), 16)),
            vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vc), 16)));
    const float32x4_t diff_hi = vsubq_f32(
            vreinterpretq_f32_u32(vshll_high_n_u16(vq, 16)),
            vreinterpretq_f32_u32(vshll_high_n_u16(vc, 16)));
    acc_lo = vfmaq_f32(acc_lo, diff_lo, diff_lo);
    acc_hi = vfmaq_f32(acc_hi, diff_hi, diff_hi);
}

// ||q - c||^2 as the sum of the squared differences, in fp32. The 8
// accumulators let consecutive FMAs run in parallel. Few codes come here, so
// the function is not inlined into the loops over the codes.
FAISS_NOINLINE float bf16_l2_from_differences(
        const uint16_t* q,
        const uint16_t* c,
        size_t d) {
    constexpr size_t kBlocks = 4;
    float32x4_t acc[2 * kBlocks];
    for (float32x4_t& a : acc) {
        a = vdupq_n_f32(0.0f);
    }
    size_t i = 0;
    for (; i + kBlocks * kBF16Lanes <= d; i += kBlocks * kBF16Lanes) {
        for (size_t b = 0; b < kBlocks; b++) {
            const size_t j = i + b * kBF16Lanes;
            bf16_squared_differences_block(
                    q + j, c + j, acc[2 * b], acc[2 * b + 1]);
        }
    }
    for (; i + kBF16Lanes <= d; i += kBF16Lanes) {
        bf16_squared_differences_block(q + i, c + i, acc[0], acc[1]);
    }
    float sum = vaddvq_f32(vaddq_f32(
            vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])),
            vaddq_f32(vaddq_f32(acc[4], acc[5]), vaddq_f32(acc[6], acc[7]))));
    for (; i < d; i++) {
        const float diff = decode_bf16(q[i]) - decode_bf16(c[i]);
        sum += diff * diff;
    }
    return sum;
}

// ||q - c||^2 = ||q||^2 + ||c||^2 - 2 <q, c>, or the sum of the squared
// differences if the expansion is not accurate (kBF16L2ExpansionMinRatio).
template <size_t N>
FAISS_ALWAYS_INLINE void bf16_l2(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        float q_norm_sq,
        size_t d,
        float (&dis)[N]) {
    float32x4_t qc[4], cc[4];
    bf16_l2_sums<N>(q, c, d, qc, cc);
    // The vector sums are reduced before the first call, so that the call
    // does not need to save them.
    float c_norm_sq[N];
    for (size_t n = 0; n < N; n++) {
        c_norm_sq[n] = vaddvq_f32(cc[n]);
        dis[n] = q_norm_sq + c_norm_sq[n] - 2.0f * vaddvq_f32(qc[n]);
    }
    for (size_t n = 0; n < N; n++) {
        if (!(dis[n] > kBF16L2ExpansionMinRatio * (q_norm_sq + c_norm_sq[n]))) {
            dis[n] = bf16_l2_from_differences(q, c[n], d);
        }
    }
}

// The distance between two codes, in fp32. A bf16 value shifted left by 16
// bits is its exact fp32 value.
template <bool is_l2>
FAISS_ALWAYS_INLINE float bf16_code_distance(
        const uint16_t* a,
        const uint16_t* b,
        size_t d) {
    float32x4_t accu0 = vdupq_n_f32(0.0f);
    float32x4_t accu1 = vdupq_n_f32(0.0f);
    size_t i = 0;
    for (; i + kBF16Lanes <= d; i += kBF16Lanes) {
        const uint16x8_t va = vld1q_u16(a + i);
        const uint16x8_t vb = vld1q_u16(b + i);
        const float32x4_t a0 =
                vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(va), 16));
        const float32x4_t a1 = vreinterpretq_f32_u32(vshll_high_n_u16(va, 16));
        const float32x4_t b0 =
                vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(vb), 16));
        const float32x4_t b1 = vreinterpretq_f32_u32(vshll_high_n_u16(vb, 16));
        if constexpr (is_l2) {
            const float32x4_t d0 = vsubq_f32(a0, b0);
            const float32x4_t d1 = vsubq_f32(a1, b1);
            accu0 = vfmaq_f32(accu0, d0, d0);
            accu1 = vfmaq_f32(accu1, d1, d1);
        } else {
            accu0 = vfmaq_f32(accu0, a0, b0);
            accu1 = vfmaq_f32(accu1, a1, b1);
        }
    }
    float accu = vaddvq_f32(vaddq_f32(accu0, accu1));
    for (; i < d; i++) {
        const float x = decode_bf16(a[i]);
        const float y = decode_bf16(b[i]);
        accu += is_l2 ? (x - y) * (x - y) : x * y;
    }
    return accu;
}

} // namespace

// Like the AVX512_SPR and ARM_SVE_BF16 ones, this distance computer encodes
// the query to bf16, with the rounding of the stored codes.
template <class Similarity>
struct DistanceComputerBF16Dot<Similarity, SIMDLevel::ARM_NEON>
        : SQDistanceComputer {
    using Sim = Similarity;
    static constexpr bool available = true;
    static constexpr bool is_l2 = Sim::metric_type == METRIC_L2;

    size_t d;
    std::vector<uint16_t> query_bf16;
    float query_norm_sq = 0;

    DistanceComputerBF16Dot(int d_in, const std::vector<float>&)
            : d(d_in), query_bf16(d_in) {}

    template <size_t N>
    void distances(
            const uint16_t* x,
            float x_norm_sq,
            const uint16_t* const (&c)[N],
            float (&dis)[N]) const {
        if constexpr (is_l2) {
            bf16_l2<N>(x, c, x_norm_sq, d, dis);
        } else {
            bf16_ip<N>(x, c, d, dis);
        }
    }

    void set_query(const float* x) final {
        q = x;
        encode_bf16_simd(x, query_bf16.data(), d);
        if constexpr (is_l2) {
            query_norm_sq = bf16_norm_sq(query_bf16.data(), d);
        }
    }

    float query_to_code(const uint8_t* code) const final {
        float dis[1];
        distances<1>(
                query_bf16.data(),
                query_norm_sq,
                {reinterpret_cast<const uint16_t*>(code)},
                dis);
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
        distances<4>(
                query_bf16.data(),
                query_norm_sq,
                {reinterpret_cast<const uint16_t*>(code_0),
                 reinterpret_cast<const uint16_t*>(code_1),
                 reinterpret_cast<const uint16_t*>(code_2),
                 reinterpret_cast<const uint16_t*>(code_3)},
                dis);
        dis0 = dis[0];
        dis1 = dis[1];
        dis2 = dis[2];
        dis3 = dis[3];
    }

    // Graph construction calls this for many pairs of codes. One pass in fp32
    // is faster than a pass for ||c_i||^2 and a pass for the dot products.
    float symmetric_dis(idx_t i, idx_t j) override {
        return bf16_code_distance<is_l2>(
                reinterpret_cast<const uint16_t*>(codes + i * code_size),
                reinterpret_cast<const uint16_t*>(codes + j * code_size),
                d);
    }
};

#endif // __ARM_FEATURE_BF16_VECTOR_ARITHMETIC

} // namespace scalar_quantizer
} // namespace faiss

#define THE_LEVEL_TO_DISPATCH SIMDLevel::ARM_NEON
#include <faiss/impl/scalar_quantizer/sq-dispatch.h>
