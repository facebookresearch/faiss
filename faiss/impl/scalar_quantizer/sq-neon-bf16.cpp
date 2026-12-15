/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// QT_bf16 distance computers and scanners for SIMDLevel::ARM_NEON_BF16, using
// the Advanced SIMD BFDOT instruction, for CPUs with FEAT_BF16 but no SVE (for
// example AmpereOne). The other quantizer types return nullptr here, so they
// fall back to ARM_NEON.

#include <faiss/impl/scalar_quantizer/scanners.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include <arm_neon.h>

namespace faiss {
namespace scalar_quantizer {

namespace {

/**********************************************************
 * The kernels score N = 1 or 4 codes against one query, 8 components per
 * block. Every code gets the same accumulators, block order and reduction for
 * both N, so query_to_codes_batch_4 returns exactly what query_to_code
 * returns. The last d % 8 components are copied to a zero-padded block, so any
 * d works.
 **********************************************************/

constexpr size_t kStep = 8;

FAISS_ALWAYS_INLINE bfloat16x8_t load_bf16(const uint16_t* p) {
    return vreinterpretq_bf16_u16(vld1q_u16(p));
}

// Components [i, d) of x, with zeros after them. 0 < d - i < kStep.
struct TailBlock {
    uint16_t v[kStep] = {};

    TailBlock(const uint16_t* x, size_t i, size_t d) {
        std::memcpy(v, x + i, (d - i) * sizeof(uint16_t));
    }
};

FAISS_ALWAYS_INLINE float sum4(
        float32x4_t a,
        float32x4_t b,
        float32x4_t c,
        float32x4_t d) {
    return vaddvq_f32(vaddq_f32(vaddq_f32(a, b), vaddq_f32(c, d)));
}

// Adds the block of <q, c[n]> at q and c[n] to xn.
template <size_t N>
FAISS_ALWAYS_INLINE void ip_block(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        float32x4_t& x0,
        float32x4_t& x1,
        float32x4_t& x2,
        float32x4_t& x3) {
    const bfloat16x8_t vq = load_bf16(q);
    x0 = vbfdotq_f32(x0, vq, load_bf16(c[0]));
    if constexpr (N == 4) {
        x1 = vbfdotq_f32(x1, vq, load_bf16(c[1]));
        x2 = vbfdotq_f32(x2, vq, load_bf16(c[2]));
        x3 = vbfdotq_f32(x3, vq, load_bf16(c[3]));
    }
}

template <size_t N>
FAISS_ALWAYS_INLINE void offset(
        const uint16_t* const (&c)[N],
        size_t i,
        const uint16_t* (&ci)[N]) {
    for (size_t n = 0; n < N; n++) {
        ci[n] = c[n] + i;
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
    // aBn is accumulator B of code n.
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00 = z, a01 = z, a02 = z, a03 = z;
    float32x4_t a10 = z, a11 = z, a12 = z, a13 = z;
    float32x4_t a20 = z, a21 = z, a22 = z, a23 = z;
    float32x4_t a30 = z, a31 = z, a32 = z, a33 = z;
    const uint16_t* ci[N];
    size_t i = 0;
    for (; i + 4 * kStep <= d; i += 4 * kStep) {
        offset<N>(c, i, ci);
        ip_block<N>(q + i, ci, a00, a01, a02, a03);
        offset<N>(c, i + kStep, ci);
        ip_block<N>(q + i + kStep, ci, a10, a11, a12, a13);
        offset<N>(c, i + 2 * kStep, ci);
        ip_block<N>(q + i + 2 * kStep, ci, a20, a21, a22, a23);
        offset<N>(c, i + 3 * kStep, ci);
        ip_block<N>(q + i + 3 * kStep, ci, a30, a31, a32, a33);
    }
    for (; i + kStep <= d; i += kStep) {
        offset<N>(c, i, ci);
        ip_block<N>(q + i, ci, a00, a01, a02, a03);
    }
    if (i < d) {
        const TailBlock tq(q, i, d);
        const TailBlock t0(c[0], i, d);
        if constexpr (N == 4) {
            const TailBlock t1(c[1], i, d), t2(c[2], i, d), t3(c[3], i, d);
            const uint16_t* const tp[4] = {t0.v, t1.v, t2.v, t3.v};
            ip_block<N>(tq.v, tp, a00, a01, a02, a03);
        } else {
            const uint16_t* const tp[1] = {t0.v};
            ip_block<N>(tq.v, tp, a00, a01, a02, a03);
        }
    }
    dis[0] = sum4(a00, a10, a20, a30);
    if constexpr (N == 4) {
        dis[1] = sum4(a01, a11, a21, a31);
        dis[2] = sum4(a02, a12, a22, a32);
        dis[3] = sum4(a03, a13, a23, a33);
    }
}

// Adds the block of <q, c[n]> at q and c[n] to qcn and of ||c[n]||^2 to ccn.
template <size_t N>
FAISS_ALWAYS_INLINE void l2_block(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        float32x4_t& qc0,
        float32x4_t& cc0,
        float32x4_t& qc1,
        float32x4_t& cc1,
        float32x4_t& qc2,
        float32x4_t& cc2,
        float32x4_t& qc3,
        float32x4_t& cc3) {
    const bfloat16x8_t vq = load_bf16(q);
    const bfloat16x8_t v0 = load_bf16(c[0]);
    qc0 = vbfdotq_f32(qc0, vq, v0);
    cc0 = vbfdotq_f32(cc0, v0, v0);
    if constexpr (N == 4) {
        const bfloat16x8_t v1 = load_bf16(c[1]);
        qc1 = vbfdotq_f32(qc1, vq, v1);
        cc1 = vbfdotq_f32(cc1, v1, v1);
        const bfloat16x8_t v2 = load_bf16(c[2]);
        qc2 = vbfdotq_f32(qc2, vq, v2);
        cc2 = vbfdotq_f32(cc2, v2, v2);
        const bfloat16x8_t v3 = load_bf16(c[3]);
        qc3 = vbfdotq_f32(qc3, vq, v3);
        cc3 = vbfdotq_f32(cc3, v3, v3);
    }
}

// <q, c[n]> and ||c[n]||^2 as vectors, for vaddvq_f32 to finish. Block b of a
// code goes to accumulator b % 2 of each sum, and the blocks after the last
// pair go to accumulator 0.
template <size_t N>
FAISS_ALWAYS_INLINE void bf16_l2_sums(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        size_t d,
        float32x4_t& qc0,
        float32x4_t& cc0,
        float32x4_t& qc1,
        float32x4_t& cc1,
        float32x4_t& qc2,
        float32x4_t& cc2,
        float32x4_t& qc3,
        float32x4_t& cc3) {
    static_assert(N == 1 || N == 4);
    // aBn and bBn are accumulators B of <q, c[n]> and of ||c[n]||^2.
    const float32x4_t z = vdupq_n_f32(0.0f);
    float32x4_t a00 = z, a01 = z, a02 = z, a03 = z;
    float32x4_t b00 = z, b01 = z, b02 = z, b03 = z;
    float32x4_t a10 = z, a11 = z, a12 = z, a13 = z;
    float32x4_t b10 = z, b11 = z, b12 = z, b13 = z;
    const uint16_t* ci[N];
    size_t i = 0;
    for (; i + 2 * kStep <= d; i += 2 * kStep) {
        offset<N>(c, i, ci);
        l2_block<N>(q + i, ci, a00, b00, a01, b01, a02, b02, a03, b03);
        offset<N>(c, i + kStep, ci);
        l2_block<N>(q + i + kStep, ci, a10, b10, a11, b11, a12, b12, a13, b13);
    }
    for (; i + kStep <= d; i += kStep) {
        offset<N>(c, i, ci);
        l2_block<N>(q + i, ci, a00, b00, a01, b01, a02, b02, a03, b03);
    }
    if (i < d) {
        const TailBlock tq(q, i, d);
        const TailBlock t0(c[0], i, d);
        if constexpr (N == 4) {
            const TailBlock t1(c[1], i, d), t2(c[2], i, d), t3(c[3], i, d);
            const uint16_t* const tp[4] = {t0.v, t1.v, t2.v, t3.v};
            l2_block<N>(tq.v, tp, a00, b00, a01, b01, a02, b02, a03, b03);
        } else {
            const uint16_t* const tp[1] = {t0.v};
            l2_block<N>(tq.v, tp, a00, b00, a01, b01, a02, b02, a03, b03);
        }
    }
    qc0 = vaddq_f32(a00, a10);
    cc0 = vaddq_f32(b00, b10);
    if constexpr (N == 4) {
        qc1 = vaddq_f32(a01, a11);
        cc1 = vaddq_f32(b01, b11);
        qc2 = vaddq_f32(a02, a12);
        cc2 = vaddq_f32(b02, b12);
        qc3 = vaddq_f32(a03, a13);
        cc3 = vaddq_f32(b03, b13);
    }
}

// ||x||^2, summed like ||c||^2 in bf16_l2_sums, so that the L2 distance
// between a query and a code with the same bf16 values is exactly 0.
FAISS_ALWAYS_INLINE float bf16_norm_sq(const uint16_t* x, size_t d) {
    float32x4_t qc0, cc0, qc1, cc1, qc2, cc2, qc3, cc3;
    bf16_l2_sums<1>(x, {x}, d, qc0, cc0, qc1, cc1, qc2, cc2, qc3, cc3);
    return vaddvq_f32(cc0);
}

// ||q - c||^2 = ||q||^2 + ||c||^2 - 2 <q, c>, clamped at 0, because the
// expansion can round below 0 for near-duplicates.
FAISS_ALWAYS_INLINE float l2_finish(float q_norm_sq, float cc, float qc) {
    return std::max(q_norm_sq + cc - 2.0f * qc, 0.0f);
}

template <size_t N>
FAISS_ALWAYS_INLINE void bf16_l2(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        float q_norm_sq,
        size_t d,
        float (&dis)[N]) {
    float32x4_t qc0, cc0, qc1, cc1, qc2, cc2, qc3, cc3;
    bf16_l2_sums<N>(q, c, d, qc0, cc0, qc1, cc1, qc2, cc2, qc3, cc3);
    dis[0] = l2_finish(q_norm_sq, vaddvq_f32(cc0), vaddvq_f32(qc0));
    if constexpr (N == 4) {
        dis[1] = l2_finish(q_norm_sq, vaddvq_f32(cc1), vaddvq_f32(qc1));
        dis[2] = l2_finish(q_norm_sq, vaddvq_f32(cc2), vaddvq_f32(qc2));
        dis[3] = l2_finish(q_norm_sq, vaddvq_f32(cc3), vaddvq_f32(qc3));
    }
}

// Like the AVX512_SPR and ARM_SVE_BF16 ones, these distance computers encode
// the query to bf16, with the rounding of the stored codes.
template <MetricType metric>
struct DCBF16 : SQDistanceComputer {
    size_t d;
    std::vector<uint16_t> query_bf16;
    float query_norm_sq = 0;

    DCBF16(size_t d_in, const std::vector<float>&)
            : d(d_in), query_bf16(d_in) {}

    template <size_t N>
    void distances(
            const uint16_t* x,
            float x_norm_sq,
            const uint16_t* const (&c)[N],
            float (&dis)[N]) const {
        if constexpr (metric == METRIC_L2) {
            bf16_l2<N>(x, c, x_norm_sq, d, dis);
        } else {
            bf16_ip<N>(x, c, d, dis);
        }
    }

    void set_query(const float* x) final {
        q = x;
        encode_bf16_simd(x, query_bf16.data(), d);
        if constexpr (metric == METRIC_L2) {
            query_norm_sq = bf16_norm_sq(query_bf16.data(), d);
        }
    }

    float query_to_code(const uint8_t* code) const final {
        float dis[1];
        distances<1>(
                query_bf16.data(), query_norm_sq, {(const uint16_t*)code}, dis);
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
                {(const uint16_t*)code_0,
                 (const uint16_t*)code_1,
                 (const uint16_t*)code_2,
                 (const uint16_t*)code_3},
                dis);
        dis0 = dis[0];
        dis1 = dis[1];
        dis2 = dis[2];
        dis3 = dis[3];
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        const uint16_t* ci = (const uint16_t*)(codes + i * code_size);
        const uint16_t* cj = (const uint16_t*)(codes + j * code_size);
        float dis[1];
        distances<1>(
                ci,
                metric == METRIC_L2 ? bf16_norm_sq(ci, d) : 0.0f,
                {cj},
                dis);
        return dis[0];
    }
};

} // namespace

template <>
SQDistanceComputer* sq_select_distance_computer<SIMDLevel::ARM_NEON_BF16>(
        MetricType metric,
        ScalarQuantizer::QuantizerType qtype,
        size_t d,
        const std::vector<float>& trained) {
    if (qtype != ScalarQuantizer::QT_bf16) {
        return nullptr;
    }
    if (metric == METRIC_L2) {
        return new DCBF16<METRIC_L2>(d, trained);
    }
    return new DCBF16<METRIC_INNER_PRODUCT>(d, trained);
}

template <>
InvertedListScanner* sq_select_InvertedListScanner<SIMDLevel::ARM_NEON_BF16>(
        QuantizerType qtype,
        MetricType mt,
        size_t d,
        size_t code_size,
        const std::vector<float>& trained,
        const Index* quantizer,
        bool store_pairs,
        const IDSelector* sel,
        bool by_residual) {
    if (qtype != ScalarQuantizer::QT_bf16) {
        return nullptr;
    }
    if (mt == METRIC_L2) {
        return new IVFSQScannerL2<DCBF16<METRIC_L2>>(
                int(d),
                trained,
                code_size,
                quantizer,
                store_pairs,
                sel,
                by_residual);
    }
    if (mt == METRIC_INNER_PRODUCT) {
        return new IVFSQScannerIP<DCBF16<METRIC_INNER_PRODUCT>>(
                int(d), trained, code_size, store_pairs, sel, by_residual);
    }
    return nullptr;
}

} // namespace scalar_quantizer
} // namespace faiss
