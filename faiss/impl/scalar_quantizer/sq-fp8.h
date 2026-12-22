/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Private implementation header for the scalar quantizer TUs.
// Do not include in public APIs.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include <faiss/impl/ScalarQuantizer.h>
#include <faiss/utils/fp8.h>
#include <faiss/utils/simd_levels.h>

namespace faiss {

namespace scalar_quantizer {

// For finite magnitudes, keep the scale normal and its reciprocal finite.
inline float fp8_scale_for_max(float vmax) {
    return vmax > 0
            ? std::max(vmax / fp8_e4m3_max, std::numeric_limits<float>::min())
            : 1.0f;
}

template <SIMDLevel SL>
float fp8_query_max_abs(const float* x, size_t d);

template <>
inline float fp8_query_max_abs<SIMDLevel::NONE>(const float* x, size_t d) {
    float max_abs = 0;
    for (size_t i = 0; i < d; ++i) {
        max_abs = std::max(max_abs, std::fabs(x[i]));
    }
    return max_abs;
}

template <>
float fp8_query_max_abs<SIMDLevel::ARM_NEON>(const float* x, size_t d);

/*******************************************************************
 * QT_fp8_e4m3 distances
 *
 * Training stores trained = [s, mu_0, ..., mu_{d-1}]: the per-dimension
 * mean mu of the training vectors and one scale s = max_i |x_i - mu_i| /
 * 448, bounded below by the smallest normal float (1 for all-zero
 * centred data). A database vector is stored as the E4M3 codes c = E4M3((x -
 * mu) / s) and decodes to mu + s * c.
 *
 * Why the mean is subtracted: embedding models commonly give all vectors
 * a large shared component in a few dimensions (two CLIP/LAION dimensions
 * sit near +-0.4 in every vector while the median magnitude is 0.02).
 * The error of a floating-point code grows with the value, so without
 * centring those dimensions carry most of the coding error. For L2 the
 * error is weighted by q_i - x_i and largely cancels between near
 * neighbours, but for inner product it is weighted by q_i and turns into
 * ranking noise (flat inner-product recall@10 on OpenAI ada-002
 * embeddings: 0.72 without centring, 0.98 with it). Centring removes the
 * shared component and lets s be finer. It costs d floats per index and
 * O(d) work per query.
 *
 * Use q' = q - mu for L2 and q' = q for inner product. Encode q' in
 * E4M3 using its own scale sq, derived from max_i |q'_i| / 448.
 * The scalar code and the Arm FP8 dot-product kernel (sq-fp8-arm.cpp)
 * use the same formulas, where c and cq are the decoded E4M3 values:
 *   inner product: s * sq * <c, cq> + <q, mu>
 *   L2:            s^2 * <c, c> - 2 * s * sq * <c, cq> + sq^2 * <cq, cq>
 * Both L2 terms involving the query use the same decoded query codes.
 *******************************************************************/

/// Per-dimension mean of a QT_fp8_e4m3 quantizer (zeros if untrained) and
/// the query preparation that goes with it: L2 centres the query, inner
/// product keeps it and adds <q, mu> to the result.
template <MetricType MT>
struct FP8Centering {
    std::vector<float> mu;
    std::vector<float> centred;
    float q_mu = 0; // <q, mu>, inner product only

    FP8Centering(size_t d, const std::vector<float>& trained)
            : mu(trained.size() == d + 1 ? std::vector<float>(
                                                   trained.begin() + 1,
                                                   trained.end())
                                         : std::vector<float>(d, 0.0f)),
              centred(MT == METRIC_L2 ? d : 0) {}

    /// Returns the vector to quantize as the query.
    const float* prepare(const float* x, size_t d) {
        if constexpr (MT == METRIC_L2) {
            for (size_t i = 0; i < d; i++) {
                centred[i] = x[i] - mu[i];
            }
            return centred.data();
        } else {
            float acc = 0;
            for (size_t i = 0; i < d; i++) {
                acc += x[i] * mu[i];
            }
            q_mu = acc;
            return x;
        }
    }
};

template <class Similarity>
struct DCFP8 : SQDistanceComputer {
    using Sim = Similarity;

    const size_t d;
    const float scale;
    std::vector<uint8_t> qc;
    float q_scale = 1;
    float q_norm2 = 0;
    FP8Centering<Sim::metric_type> centering;

    DCFP8(size_t d_in, const std::vector<float>& trained)
            : d(d_in),
              scale(trained.empty() ? 1.0f : trained[0]),
              qc(d_in),
              centering(d_in, trained) {}

    /// Quantizes the prepared query q': qc[i] = E4M3(q'[i] * (1 / q_scale))
    /// with q_scale = max(max |q'| / 448, FLT_MIN) (1 for an all-zero
    /// query), and stores the squared norm of the quantized query for L2.
    void set_query(const float* x0) final {
        const float* x = centering.prepare(x0, d);
        q_scale = fp8_scale_for_max(fp8_query_max_abs<Sim::simd_level>(x, d));
        const float inv = 1.0f / q_scale;
        float dot_qq = 0;
        for (size_t i = 0; i < d; i++) {
            qc[i] = encode_fp8_e4m3(x[i] * inv);
            if constexpr (Sim::metric_type == METRIC_L2) {
                const float query_component = decode_fp8_e4m3(qc[i]);
                dot_qq += query_component * query_component;
            }
        }
        if constexpr (Sim::metric_type == METRIC_L2) {
            q_norm2 = dot_qq * q_scale * q_scale;
        }
    }

    float query_to_code(const uint8_t* code) const final {
        float dot_cq = 0; // <c, cq>
        float dot_cc = 0; // <c, c>, L2 only
        for (size_t i = 0; i < d; i++) {
            const float c = decode_fp8_e4m3(code[i]);
            dot_cq += c * decode_fp8_e4m3(qc[i]);
            if constexpr (Sim::metric_type == METRIC_L2) {
                dot_cc += c * c;
            }
        }
        if constexpr (Sim::metric_type == METRIC_L2) {
            const float distance = scale * scale * dot_cc -
                    2 * scale * q_scale * dot_cq + q_norm2;
            // The expanded squared distance can round below zero.
            return std::max(distance, 0.0f);
        } else {
            return scale * q_scale * dot_cq + centering.q_mu;
        }
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        const uint8_t* c1 = codes + i * code_size;
        const uint8_t* c2 = codes + j * code_size;
        float accu = 0;
        for (size_t k = 0; k < d; k++) {
            const float m = centering.mu[k];
            const float x1 = decode_fp8_e4m3(c1[k]) * scale + m;
            const float x2 = decode_fp8_e4m3(c2[k]) * scale + m;
            if constexpr (Sim::metric_type == METRIC_L2) {
                accu += (x1 - x2) * (x1 - x2);
            } else {
                accu += x1 * x2;
            }
        }
        return accu;
    }
};

} // namespace scalar_quantizer

} // namespace faiss
