/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// QT_bf16 distance computers and scanners for SIMDLevel::ARM_SVE_BF16, using
// BFDOT. The other quantizer types return nullptr here, so they fall back to
// ARM_NEON.

#include <faiss/impl/scalar_quantizer/scanners.h>
#include <faiss/utils/bf16.h>

#include <vector>

#include <arm_sve.h>

namespace faiss {
namespace scalar_quantizer {

namespace {

/**********************************************************
 * The kernels score N = 1 or 4 codes against one query. Every code gets the
 * same accumulators, block order and reduction for both N, so
 * query_to_codes_batch_4 returns exactly what query_to_code returns. The last
 * block is predicated, so any d works.
 **********************************************************/

FAISS_ALWAYS_INLINE svbfloat16_t load_bf16(svbool_t pg, const uint16_t* p) {
    return svreinterpret_bf16_u16(svld1_u16(pg, p));
}

FAISS_ALWAYS_INLINE float sum4(
        svfloat32_t a,
        svfloat32_t b,
        svfloat32_t c,
        svfloat32_t d) {
    const svbool_t pg = svptrue_b32();
    return svaddv_f32(
            pg, svadd_f32_x(pg, svadd_f32_x(pg, a, b), svadd_f32_x(pg, c, d)));
}

// Adds block i of <q, c[n]> to xn.
template <size_t N>
FAISS_ALWAYS_INLINE void ip_block(
        svbool_t pg,
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        size_t i,
        svfloat32_t& x0,
        svfloat32_t& x1,
        svfloat32_t& x2,
        svfloat32_t& x3) {
    const svbfloat16_t vq = load_bf16(pg, q + i);
    x0 = svbfdot_f32(x0, vq, load_bf16(pg, c[0] + i));
    if constexpr (N == 4) {
        x1 = svbfdot_f32(x1, vq, load_bf16(pg, c[1] + i));
        x2 = svbfdot_f32(x2, vq, load_bf16(pg, c[2] + i));
        x3 = svbfdot_f32(x3, vq, load_bf16(pg, c[3] + i));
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
    const size_t step = svcnth();
    const svbool_t pt = svptrue_b16();
    // aBn is accumulator B of code n.
    const svfloat32_t z = svdup_f32(0.0f);
    svfloat32_t a00 = z, a01 = z, a02 = z, a03 = z;
    svfloat32_t a10 = z, a11 = z, a12 = z, a13 = z;
    svfloat32_t a20 = z, a21 = z, a22 = z, a23 = z;
    svfloat32_t a30 = z, a31 = z, a32 = z, a33 = z;
    size_t i = 0;
    for (; i + 4 * step <= d; i += 4 * step) {
        ip_block<N>(pt, q, c, i, a00, a01, a02, a03);
        ip_block<N>(pt, q, c, i + step, a10, a11, a12, a13);
        ip_block<N>(pt, q, c, i + 2 * step, a20, a21, a22, a23);
        ip_block<N>(pt, q, c, i + 3 * step, a30, a31, a32, a33);
    }
    for (; i < d; i += step) {
        ip_block<N>(svwhilelt_b16_u64(i, d), q, c, i, a00, a01, a02, a03);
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
FAISS_ALWAYS_INLINE void l2_block(
        svbool_t pg,
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        size_t i,
        svfloat32_t& qc0,
        svfloat32_t& cc0,
        svfloat32_t& qc1,
        svfloat32_t& cc1,
        svfloat32_t& qc2,
        svfloat32_t& cc2,
        svfloat32_t& qc3,
        svfloat32_t& cc3) {
    const svbfloat16_t vq = load_bf16(pg, q + i);
    const svbfloat16_t v0 = load_bf16(pg, c[0] + i);
    qc0 = svbfdot_f32(qc0, vq, v0);
    cc0 = svbfdot_f32(cc0, v0, v0);
    if constexpr (N == 4) {
        const svbfloat16_t v1 = load_bf16(pg, c[1] + i);
        qc1 = svbfdot_f32(qc1, vq, v1);
        cc1 = svbfdot_f32(cc1, v1, v1);
        const svbfloat16_t v2 = load_bf16(pg, c[2] + i);
        qc2 = svbfdot_f32(qc2, vq, v2);
        cc2 = svbfdot_f32(cc2, v2, v2);
        const svbfloat16_t v3 = load_bf16(pg, c[3] + i);
        qc3 = svbfdot_f32(qc3, vq, v3);
        cc3 = svbfdot_f32(cc3, v3, v3);
    }
}

// <q, c[n]> and ||c[n]||^2 as vectors, for svaddv_f32 to finish. Block b of a
// code goes to accumulator b % 2 of each sum, and the blocks after the last
// pair go to accumulator 0.
template <size_t N>
FAISS_ALWAYS_INLINE void bf16_l2_sums(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        size_t d,
        svfloat32_t& qc0,
        svfloat32_t& cc0,
        svfloat32_t& qc1,
        svfloat32_t& cc1,
        svfloat32_t& qc2,
        svfloat32_t& cc2,
        svfloat32_t& qc3,
        svfloat32_t& cc3) {
    static_assert(N == 1 || N == 4);
    const size_t step = svcnth();
    const svbool_t pt = svptrue_b16();
    // aBn and bBn are accumulators B of <q, c[n]> and of ||c[n]||^2.
    const svfloat32_t z = svdup_f32(0.0f);
    svfloat32_t a00 = z, a01 = z, a02 = z, a03 = z;
    svfloat32_t b00 = z, b01 = z, b02 = z, b03 = z;
    svfloat32_t a10 = z, a11 = z, a12 = z, a13 = z;
    svfloat32_t b10 = z, b11 = z, b12 = z, b13 = z;
    size_t i = 0;
    for (; i + 2 * step <= d; i += 2 * step) {
        l2_block<N>(pt, q, c, i, a00, b00, a01, b01, a02, b02, a03, b03);
        l2_block<N>(pt, q, c, i + step, a10, b10, a11, b11, a12, b12, a13, b13);
    }
    for (; i < d; i += step) {
        const svbool_t pg = svwhilelt_b16_u64(i, d);
        l2_block<N>(pg, q, c, i, a00, b00, a01, b01, a02, b02, a03, b03);
    }
    const svbool_t pa = svptrue_b32();
    qc0 = svadd_f32_x(pa, a00, a10);
    cc0 = svadd_f32_x(pa, b00, b10);
    if constexpr (N == 4) {
        qc1 = svadd_f32_x(pa, a01, a11);
        cc1 = svadd_f32_x(pa, b01, b11);
        qc2 = svadd_f32_x(pa, a02, a12);
        cc2 = svadd_f32_x(pa, b02, b12);
        qc3 = svadd_f32_x(pa, a03, a13);
        cc3 = svadd_f32_x(pa, b03, b13);
    }
}

FAISS_ALWAYS_INLINE float sum(svfloat32_t s) {
    return svaddv_f32(svptrue_b32(), s);
}

// ||x||^2, summed like ||c||^2 in bf16_l2_sums, so that the L2 distance
// between a query and a code with the same bf16 values is exactly 0.
FAISS_ALWAYS_INLINE float bf16_norm_sq(const uint16_t* x, size_t d) {
    svfloat32_t qc0, cc0, qc1, cc1, qc2, cc2, qc3, cc3;
    bf16_l2_sums<1>(x, {x}, d, qc0, cc0, qc1, cc1, qc2, cc2, qc3, cc3);
    return sum(cc0);
}

// The bf16 value of the 32-bit lanes of pg at p, in fp32. A bf16 value shifted
// left by 16 bits is its exact fp32 value.
FAISS_ALWAYS_INLINE svfloat32_t
load_bf16_as_f32(svbool_t pg, const uint16_t* p) {
    return svreinterpret_f32_u32(svlsl_n_u32_x(pg, svld1uh_u32(pg, p), 16));
}

// Adds block i of the squared differences between q and c to acc.
FAISS_ALWAYS_INLINE void squared_differences_block(
        svbool_t pg,
        const uint16_t* q,
        const uint16_t* c,
        size_t i,
        svfloat32_t& acc) {
    const svfloat32_t diff = svsub_f32_x(
            pg, load_bf16_as_f32(pg, q + i), load_bf16_as_f32(pg, c + i));
    acc = svmla_f32_m(pg, acc, diff, diff);
}

// ||q - c||^2 as the sum of the squared differences, in fp32. The 4
// accumulators let consecutive FMAs run in parallel. Few codes come here, so
// the function is not inlined into the loops over the codes.
FAISS_NOINLINE float bf16_l2_from_differences(
        const uint16_t* q,
        const uint16_t* c,
        size_t d) {
    const size_t step = svcntw();
    const svbool_t pt = svptrue_b32();
    svfloat32_t acc0 = svdup_f32(0.0f), acc1 = acc0, acc2 = acc0, acc3 = acc0;
    size_t i = 0;
    for (; i + 4 * step <= d; i += 4 * step) {
        squared_differences_block(pt, q, c, i, acc0);
        squared_differences_block(pt, q, c, i + step, acc1);
        squared_differences_block(pt, q, c, i + 2 * step, acc2);
        squared_differences_block(pt, q, c, i + 3 * step, acc3);
    }
    for (; i < d; i += step) {
        squared_differences_block(svwhilelt_b32_u64(i, d), q, c, i, acc0);
    }
    return svaddv_f32(
            pt,
            svadd_f32_x(
                    pt,
                    svadd_f32_x(pt, acc0, acc1),
                    svadd_f32_x(pt, acc2, acc3)));
}

// dis if the expansion ||q||^2 + ||c||^2 - 2 <q, c> = dis is accurate
// (kBF16L2ExpansionMinRatio), else the sum of the squared differences.
FAISS_ALWAYS_INLINE float l2_check(
        const uint16_t* q,
        const uint16_t* c,
        size_t d,
        float q_norm_sq,
        float c_norm_sq,
        float dis) {
    if (dis > kBF16L2ExpansionMinRatio * (q_norm_sq + c_norm_sq)) {
        return dis;
    }
    return bf16_l2_from_differences(q, c, d);
}

// ||q - c||^2 = ||q||^2 + ||c||^2 - 2 <q, c>, or the sum of the squared
// differences if the expansion is not accurate. All the vector sums are
// reduced before the first check, so that a call to
// bf16_l2_from_differences does not need to save them. The reduced values
// are in scalars, not in local arrays: GCC 11 moves small local arrays
// through general registers.
template <size_t N>
FAISS_ALWAYS_INLINE void bf16_l2(
        const uint16_t* q,
        const uint16_t* const (&c)[N],
        float q_norm_sq,
        size_t d,
        float (&dis)[N]) {
    svfloat32_t qc0, cc0, qc1, cc1, qc2, cc2, qc3, cc3;
    bf16_l2_sums<N>(q, c, d, qc0, cc0, qc1, cc1, qc2, cc2, qc3, cc3);
    const float c_norm_sq0 = sum(cc0);
    const float dis0 = q_norm_sq + c_norm_sq0 - 2.0f * sum(qc0);
    if constexpr (N == 1) {
        dis[0] = l2_check(q, c[0], d, q_norm_sq, c_norm_sq0, dis0);
    } else {
        const float c_norm_sq1 = sum(cc1);
        const float c_norm_sq2 = sum(cc2);
        const float c_norm_sq3 = sum(cc3);
        const float dis1 = q_norm_sq + c_norm_sq1 - 2.0f * sum(qc1);
        const float dis2 = q_norm_sq + c_norm_sq2 - 2.0f * sum(qc2);
        const float dis3 = q_norm_sq + c_norm_sq3 - 2.0f * sum(qc3);
        dis[0] = l2_check(q, c[0], d, q_norm_sq, c_norm_sq0, dis0);
        dis[1] = l2_check(q, c[1], d, q_norm_sq, c_norm_sq1, dis1);
        dis[2] = l2_check(q, c[2], d, q_norm_sq, c_norm_sq2, dis2);
        dis[3] = l2_check(q, c[3], d, q_norm_sq, c_norm_sq3, dis3);
    }
}

// Like the AVX512_SPR ones, these distance computers encode the query to
// bf16, with the rounding of the stored codes.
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
SQDistanceComputer* sq_select_distance_computer<SIMDLevel::ARM_SVE_BF16>(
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
InvertedListScanner* sq_select_InvertedListScanner<SIMDLevel::ARM_SVE_BF16>(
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
