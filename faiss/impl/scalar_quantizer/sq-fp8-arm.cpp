/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// QT_fp8_e4m3 distances on the Arm FP8 extension (FDOT). This file is
// compiled with the FP8 and FAMINMAX flags when the compiler supports them (see
// faiss/CMakeLists.txt); the kernels only run after the hwcap check in
// fp8_dot_available(). The results match the scalar code in sq-fp8.h.

#include <faiss/impl/scalar_quantizer/sq-fp8-arm.h>

#if defined(FAISS_ARM_FP8_KERNEL)

#include <arm_neon.h>
#include <sys/auxv.h>

#include <algorithm>
#include <cmath>

#include <faiss/impl/scalar_quantizer/scanners.h>
#include <faiss/impl/scalar_quantizer/sq-fp8.h>
#include <faiss/utils/fp8.h>

#ifndef HWCAP2_FPMR
#define HWCAP2_FPMR (1UL << 48)
#endif
#ifndef HWCAP2_FAMINMAX
#define HWCAP2_FAMINMAX (1UL << 50)
#endif
#ifndef HWCAP2_F8CVT
#define HWCAP2_F8CVT (1UL << 51)
#endif
#ifndef HWCAP2_F8DP4
#define HWCAP2_F8DP4 (1UL << 53)
#endif
#ifndef HWCAP2_F8E4M3
#define HWCAP2_F8E4M3 (1UL << 55)
#endif

namespace faiss {
namespace scalar_quantizer {

namespace {

bool fp8_dot_available(size_t d) {
    static const bool available = [] {
        const unsigned long need = HWCAP2_FPMR | HWCAP2_FAMINMAX |
                HWCAP2_F8CVT | HWCAP2_F8DP4 | HWCAP2_F8E4M3;
        return (getauxval(AT_HWCAP2) & need) == need;
    }();
    return d >= 16 && available;
}

// E4M3 for both sources and the destination; conversions saturate.
FAISS_ALWAYS_INLINE fpm_t fpm_e4m3() {
    fpm_t f = __arm_fpm_init();
    f = __arm_set_fpm_src1_format(f, __ARM_FPM_E4M3);
    f = __arm_set_fpm_src2_format(f, __ARM_FPM_E4M3);
    f = __arm_set_fpm_dst_format(f, __ARM_FPM_E4M3);
    f = __arm_set_fpm_overflow_cvt(f, __ARM_FPM_SATURATE);
    return f;
}

FAISS_ALWAYS_INLINE mfloat8x16_t load_mf8(const uint8_t* p) {
    return vreinterpretq_mf8_u8(vld1q_u8(p));
}

template <MetricType MT>
struct FP8Sim {
    static constexpr MetricType metric_type = MT;
};

// Shared state for FP8 distance computers: dimension, database scale,
// and training mean.
template <MetricType MT>
struct DCFP8Base : ScalarQuantizer::SQDistanceComputer {
    using Sim = FP8Sim<MT>;

    const size_t d;
    const float scale;
    FP8Centering<MT> centering;

    DCFP8Base(size_t d_in, const std::vector<float>& trained)
            : d(d_in),
              scale(trained.empty() ? 1.0f : trained[0]),
              centering(d_in, trained) {}

    // L2: acc += (a - b)^2 on the codes (the mean cancels, scaled at the
    // end); IP: acc += (mu + s a) (mu + s b) on the decoded values.
    FAISS_ALWAYS_INLINE float32x4_t accumulate(
            float32x4_t acc,
            float32x4_t a,
            float32x4_t b,
            const float* mu) const {
        if constexpr (MT == METRIC_L2) {
            const float32x4_t diff = vsubq_f32(a, b);
            return vfmaq_f32(acc, diff, diff);
        } else {
            const float32x4_t m = vld1q_f32(mu);
            return vfmaq_f32(
                    acc, vfmaq_n_f32(m, a, scale), vfmaq_n_f32(m, b, scale));
        }
    }

    // Compute distances between stored codes for HNSW graph construction.
    // Widen FP8 values exactly to FP32 via FP16, then perform the distance
    // arithmetic in FP32.
    //
    // For L2, accumulate (a - b)^2 directly instead of using FDOT to evaluate
    // <a, a> + <b, b> - 2<a, b>. For nearby vectors, these dot products are
    // large relative to the distance, so their rounding errors can dominate
    // the result after subtraction. The shared mean cancels; apply the
    // database scale squared at the end.
    //
    // For inner product, reconstruct each component as mu + scale * code
    // before multiplying and accumulating.
    float symmetric_dis(idx_t i, idx_t j) override {
        const uint8_t* c1 = codes + i * code_size;
        const uint8_t* c2 = codes + j * code_size;
        const float* mu = centering.mu.data();
        const fpm_t fpm = fpm_e4m3();
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);
        size_t k = 0;
        for (; k + 16 <= d; k += 16) {
            const mfloat8x16_t a = load_mf8(c1 + k);
            const mfloat8x16_t b = load_mf8(c2 + k);
            const float16x8_t alo = vcvt1_low_f16_mf8_fpm(a, fpm);
            const float16x8_t ahi = vcvt1_high_f16_mf8_fpm(a, fpm);
            const float16x8_t blo = vcvt1_low_f16_mf8_fpm(b, fpm);
            const float16x8_t bhi = vcvt1_high_f16_mf8_fpm(b, fpm);
            acc0 = accumulate(
                    acc0,
                    vcvt_f32_f16(vget_low_f16(alo)),
                    vcvt_f32_f16(vget_low_f16(blo)),
                    mu + k);
            acc1 = accumulate(
                    acc1,
                    vcvt_high_f32_f16(alo),
                    vcvt_high_f32_f16(blo),
                    mu + k + 4);
            acc2 = accumulate(
                    acc2,
                    vcvt_f32_f16(vget_low_f16(ahi)),
                    vcvt_f32_f16(vget_low_f16(bhi)),
                    mu + k + 8);
            acc3 = accumulate(
                    acc3,
                    vcvt_high_f32_f16(ahi),
                    vcvt_high_f32_f16(bhi),
                    mu + k + 12);
        }
        float sum = vaddvq_f32(
                vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3)));
        for (; k < d; ++k) {
            const float a = decode_fp8_e4m3(c1[k]);
            const float b = decode_fp8_e4m3(c2[k]);
            if constexpr (MT == METRIC_L2) {
                const float diff = a - b;
                sum = std::fma(diff, diff, sum);
            } else {
                sum = std::fma(
                        std::fma(a, scale, mu[k]),
                        std::fma(b, scale, mu[k]),
                        sum);
            }
        }
        return MT == METRIC_L2 ? scale * scale * sum : sum;
    }
};

/*******************************************************************
 * FDOT kernel. The query is prepared and quantized exactly as in the
 * scalar code (sq-fp8.h): centred for L2, then scale max|q'| / 448
 * with a normal lower bound,
 * values multiplied by 1 / scale and converted with round to nearest even
 * and saturation (FCVTN).
 *   IP: s sq <c, cq> + <q, mu>
 *   L2: s^2 <c, c> - 2 s sq <c, cq> + sq^2 <cq, cq>
 *******************************************************************/

// Select tail handling at construction so aligned scans keep their hot path.
template <MetricType MT, bool WithTail = false>
struct DCFP8Dot : DCFP8Base<MT> {
    std::vector<uint8_t> qc;
    float q_scale = 1;
    float q_norm2 = 0;

    DCFP8Dot(size_t d_in, const std::vector<float>& trained)
            : DCFP8Base<MT>(d_in, trained), qc(d_in) {}

    static FAISS_ALWAYS_INLINE mfloat8x16_t
    encode_query_block(const float* x, float32x4_t inv, fpm_t fpm) {
        const mfloat8x8_t lo = vcvt_mf8_f32_fpm(
                vmulq_f32(vld1q_f32(x), inv),
                vmulq_f32(vld1q_f32(x + 4), inv),
                fpm);
        return vcvt_high_mf8_f32_fpm(
                lo,
                vmulq_f32(vld1q_f32(x + 8), inv),
                vmulq_f32(vld1q_f32(x + 12), inv),
                fpm);
    }

    void set_query(const float* x0) final {
        const size_t d = this->d;
        const float* x = this->centering.prepare(x0, d);
        float32x4_t vmax = vdupq_n_f32(0);
        size_t i = 0;
        for (; i + 4 <= d; i += 4) {
            const float32x4_t v = vld1q_f32(x + i);
            vmax = vamaxq_f32(vmax, v);
        }
        float m = vmaxvq_f32(vmax);
        if constexpr (WithTail) {
            for (; i < d; ++i) {
                m = std::max(m, std::fabs(x[i]));
            }
        }
        q_scale = fp8_scale_for_max(m);
        const float inv_scale = 1.0f / q_scale;
        const float32x4_t inv = vdupq_n_f32(inv_scale);
        const fpm_t fpm = fpm_e4m3();
        float32x4_t norm_acc = vdupq_n_f32(0);
        for (i = 0; i + 16 <= d; i += 16) {
            const mfloat8x16_t q = encode_query_block(x + i, inv, fpm);
            vst1q_u8(qc.data() + i, vreinterpretq_u8_mf8(q));
            if constexpr (MT == METRIC_L2) {
                norm_acc = vdotq_f32_mf8_fpm(norm_acc, q, q, fpm);
            }
        }
        float dot_qq = 0;
        if constexpr (MT == METRIC_L2) {
            dot_qq = vaddvq_f32(norm_acc);
        }
        if constexpr (WithTail) {
            for (; i < d; ++i) {
                qc[i] = encode_fp8_e4m3(x[i] * inv_scale);
                if constexpr (MT == METRIC_L2) {
                    const float q = decode_fp8_e4m3(qc[i]);
                    dot_qq = std::fma(q, q, dot_qq);
                }
            }
        }
        if constexpr (MT == METRIC_L2) {
            q_norm2 = dot_qq * q_scale * q_scale;
        }
    }

    // Accumulators of one code: <c, cq> and, for L2, <c, c>. Each has two
    // halves (even and odd 16-byte blocks) so that back-to-back FDOTs do not
    // wait on each other. They are plain locals rather than arrays: with
    // arrays GCC 15 kept the accumulators in memory across the FP8
    // intrinsics and stored them to the stack on every iteration.
    struct Acc {
        float32x4_t q0, q1, x0, x1;
    };

    static FAISS_ALWAYS_INLINE Acc acc_zero() {
        const float32x4_t z = vdupq_n_f32(0);
        return Acc{z, z, z, z};
    }

    static FAISS_ALWAYS_INLINE void acc_lo(
            Acc& a,
            const uint8_t* c,
            mfloat8x16_t q,
            fpm_t fpm) {
        const mfloat8x16_t v = load_mf8(c);
        a.q0 = vdotq_f32_mf8_fpm(a.q0, v, q, fpm);
        if constexpr (MT == METRIC_L2) {
            a.x0 = vdotq_f32_mf8_fpm(a.x0, v, v, fpm);
        }
    }

    static FAISS_ALWAYS_INLINE void acc_hi(
            Acc& a,
            const uint8_t* c,
            mfloat8x16_t q,
            fpm_t fpm) {
        const mfloat8x16_t v = load_mf8(c);
        a.q1 = vdotq_f32_mf8_fpm(a.q1, v, q, fpm);
        if constexpr (MT == METRIC_L2) {
            a.x1 = vdotq_f32_mf8_fpm(a.x1, v, v, fpm);
        }
    }

    FAISS_ALWAYS_INLINE float acc_result(
            const Acc& a,
            const uint8_t* code,
            size_t i) const {
        const float s = this->scale;
        float dot_cq = vaddvq_f32(vaddq_f32(a.q0, a.q1));
        float dot_cc = 0;
        if constexpr (MT == METRIC_L2) {
            dot_cc = vaddvq_f32(vaddq_f32(a.x0, a.x1));
        }
        if constexpr (WithTail) {
            for (; i < this->d; ++i) {
                const float c = decode_fp8_e4m3(code[i]);
                dot_cq = std::fma(c, decode_fp8_e4m3(qc[i]), dot_cq);
                if constexpr (MT == METRIC_L2) {
                    dot_cc = std::fma(c, c, dot_cc);
                }
            }
        }
        if constexpr (MT == METRIC_L2) {
            // Match the two fused operations in acc_result_batch_4.
            const float norm = std::fma(dot_cc, s * s, q_norm2);
            return std::max(std::fma(dot_cq, -2 * s * q_scale, norm), 0.0f);
        } else {
            return std::fma(dot_cq, s * q_scale, this->centering.q_mu);
        }
    }

    FAISS_ALWAYS_INLINE float32x4_t acc_result_batch_4(
            const Acc& a0,
            const Acc& a1,
            const Acc& a2,
            const Acc& a3) const {
        // pairwise adds give the 4 horizontal sums in one vector
        const float s = this->scale;
        const float32x4_t dot_cq = vpaddq_f32(
                vpaddq_f32(vaddq_f32(a0.q0, a0.q1), vaddq_f32(a1.q0, a1.q1)),
                vpaddq_f32(vaddq_f32(a2.q0, a2.q1), vaddq_f32(a3.q0, a3.q1)));
        float32x4_t r;
        if constexpr (MT == METRIC_L2) {
            const float32x4_t dot_cc = vpaddq_f32(
                    vpaddq_f32(
                            vaddq_f32(a0.x0, a0.x1), vaddq_f32(a1.x0, a1.x1)),
                    vpaddq_f32(
                            vaddq_f32(a2.x0, a2.x1), vaddq_f32(a3.x0, a3.x1)));
            r = vfmaq_n_f32(vdupq_n_f32(q_norm2), dot_cc, s * s);
            r = vfmaq_n_f32(r, dot_cq, -2 * s * q_scale);
            r = vmaxq_f32(r, vdupq_n_f32(0));
        } else {
            r = vfmaq_n_f32(
                    vdupq_n_f32(this->centering.q_mu), dot_cq, s * q_scale);
        }
        return r;
    }

    // Compute distances from the current query to N database codes (1 or 4).
    // For N = 4, reuse each query block across four independent Acc objects.
    // Each iteration processes 32 dimensions per code as two 16-byte FP8
    // blocks, accumulating into separate partial sums. A final full block
    // uses FDOT, and any remaining dimensions are accumulated in scalar code.
    template <int N>
    FAISS_ALWAYS_INLINE void distances(const uint8_t* const* code, float* dis)
            const {
        static_assert(N == 1 || N == 4);
        const fpm_t fpm = fpm_e4m3();
        const size_t d = this->d;
        const uint8_t* q = qc.data();
        const uint8_t* c0 = code[0];
        const uint8_t* c1 = N == 4 ? code[1] : nullptr;
        const uint8_t* c2 = N == 4 ? code[2] : nullptr;
        const uint8_t* c3 = N == 4 ? code[3] : nullptr;
        Acc a0 = acc_zero(), a1 = acc_zero(), a2 = acc_zero(), a3 = acc_zero();
        size_t i = 0;
        for (; i + 32 <= d; i += 32) {
            const mfloat8x16_t q0 = load_mf8(q + i);
            const mfloat8x16_t q1 = load_mf8(q + i + 16);
            acc_lo(a0, c0 + i, q0, fpm);
            if constexpr (N == 4) {
                acc_lo(a1, c1 + i, q0, fpm);
                acc_lo(a2, c2 + i, q0, fpm);
                acc_lo(a3, c3 + i, q0, fpm);
            }
            acc_hi(a0, c0 + i + 16, q1, fpm);
            if constexpr (N == 4) {
                acc_hi(a1, c1 + i + 16, q1, fpm);
                acc_hi(a2, c2 + i + 16, q1, fpm);
                acc_hi(a3, c3 + i + 16, q1, fpm);
            }
        }
        if (WithTail ? i + 16 <= d : i < d) {
            const mfloat8x16_t q0 = load_mf8(q + i);
            acc_lo(a0, c0 + i, q0, fpm);
            if constexpr (N == 4) {
                acc_lo(a1, c1 + i, q0, fpm);
                acc_lo(a2, c2 + i, q0, fpm);
                acc_lo(a3, c3 + i, q0, fpm);
            }
            i += 16;
        }
        if constexpr (N == 1) {
            dis[0] = acc_result(a0, c0, i);
        } else if constexpr (WithTail) {
            dis[0] = acc_result(a0, c0, i);
            dis[1] = acc_result(a1, c1, i);
            dis[2] = acc_result(a2, c2, i);
            dis[3] = acc_result(a3, c3, i);
        } else {
            vst1q_f32(dis, acc_result_batch_4(a0, a1, a2, a3));
        }
    }

    float query_to_code(const uint8_t* code) const final {
        float dis;
        distances<1>(&code, &dis);
        return dis;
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
        const uint8_t* code[4] = {code_0, code_1, code_2, code_3};
        float dis[4];
        distances<4>(code, dis);
        dis0 = dis[0];
        dis1 = dis[1];
        dis2 = dis[2];
        dis3 = dis[3];
    }
};

template <template <MetricType> class DC>
InvertedListScanner* make_scanner(
        MetricType metric,
        size_t d,
        size_t code_size,
        const std::vector<float>& trained,
        const Index* quantizer,
        bool store_pairs,
        const IDSelector* sel,
        bool by_residual) {
    if (metric == METRIC_L2) {
        return new IVFSQScannerL2<DC<METRIC_L2>>(
                int(d),
                trained,
                code_size,
                quantizer,
                store_pairs,
                sel,
                by_residual);
    }
    return new IVFSQScannerIP<DC<METRIC_INNER_PRODUCT>>(
            int(d), trained, code_size, store_pairs, sel, by_residual);
}

template <MetricType MT>
using DCFP8DotWithTail = DCFP8Dot<MT, true>;

} // namespace

ScalarQuantizer::SQDistanceComputer* sq_fp8_arm_distance_computer(
        MetricType metric,
        size_t d,
        const std::vector<float>& trained) {
    if (!fp8_dot_available(d)) {
        return nullptr;
    }
    if (d % 16 != 0) {
        if (metric == METRIC_L2) {
            return new DCFP8DotWithTail<METRIC_L2>(d, trained);
        }
        return new DCFP8DotWithTail<METRIC_INNER_PRODUCT>(d, trained);
    }
    if (metric == METRIC_L2) {
        return new DCFP8Dot<METRIC_L2>(d, trained);
    }
    return new DCFP8Dot<METRIC_INNER_PRODUCT>(d, trained);
}

InvertedListScanner* sq_fp8_arm_InvertedListScanner(
        MetricType metric,
        size_t d,
        size_t code_size,
        const std::vector<float>& trained,
        const Index* quantizer,
        bool store_pairs,
        const IDSelector* sel,
        bool by_residual) {
    if (!fp8_dot_available(d)) {
        return nullptr;
    }
    if (d % 16 != 0) {
        return make_scanner<DCFP8DotWithTail>(
                metric,
                d,
                code_size,
                trained,
                quantizer,
                store_pairs,
                sel,
                by_residual);
    }
    return make_scanner<DCFP8Dot>(
            metric,
            d,
            code_size,
            trained,
            quantizer,
            store_pairs,
            sel,
            by_residual);
}

} // namespace scalar_quantizer
} // namespace faiss

#else // QT_fp8_e4m3 runs the scalar code without the required intrinsics

namespace faiss {
namespace scalar_quantizer {

ScalarQuantizer::SQDistanceComputer* sq_fp8_arm_distance_computer(
        MetricType,
        size_t,
        const std::vector<float>&) {
    return nullptr;
}

InvertedListScanner* sq_fp8_arm_InvertedListScanner(
        MetricType,
        size_t,
        size_t,
        const std::vector<float>&,
        const Index*,
        bool,
        const IDSelector*,
        bool) {
    return nullptr;
}

} // namespace scalar_quantizer
} // namespace faiss

#endif
