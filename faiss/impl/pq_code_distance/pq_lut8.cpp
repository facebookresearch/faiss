/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/pq_code_distance/pq_lut8.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/simd_dispatch.h>

namespace faiss {
namespace pq_code_distance {

namespace {
constexpr size_t kKsub = 256;
} // namespace

void PQLut8::build(size_t M_in, const float* sim_table) {
    M = M_in;
    table.resize(M * kKsub);
    std::vector<float> mins(M);
    float range = 0;
    double bias_sum = 0;
    double abs_total = 0;
    bool finite = true;
    for (size_t m = 0; m < M; m++) {
        const float* t = sim_table + m * kKsub;
        float lo = t[0];
        float hi = t[0];
        for (size_t i = 0; i < kKsub; i++) {
            finite &= std::isfinite(t[i]);
            lo = std::min(lo, t[i]);
            hi = std::max(hi, t[i]);
        }
        mins[m] = lo;
        range = std::max(range, hi - lo);
        bias_sum += lo;
        abs_total += std::max(std::abs(lo), std::abs(hi));
    }
    scale = range > 0 ? range / 255.0f : 1.0f;
    bias = static_cast<float>(bias_sum);
    abs_sum = static_cast<float>(abs_total);
    // With a scale below FLT_MIN, 1 / scale can overflow and the products
    // lose their relative precision, so bound() does not hold.
    usable = finite && scale >= std::numeric_limits<float>::min() &&
            std::isfinite(scale) && std::isfinite(abs_sum * (M + 8));
    if (!usable) {
        return;
    }
    const float inv = 1.0f / scale;
    for (size_t m = 0; m < M; m++) {
        const float* t = sim_table + m * kKsub;
        uint8_t* q = table.data() + m * kKsub;
        for (size_t i = 0; i < kKsub; i++) {
            const float v = std::nearbyint((t[i] - mins[m]) * inv);
            q[i] = static_cast<uint8_t>(std::clamp(v, 0.0f, 255.0f));
        }
    }
}

float PQLut8::bound(float dis0) const {
    // Each entry is off by at most scale / 2 (the clamp only removes float
    // excess beyond 255). Both sums run in float over about M terms of at
    // most abs_sum in total, plus dis0; 2^-21 per term is several times
    // the float32 unit roundoff.
    constexpr float kEps = 1.0f / (1 << 21);
    return 0.5f * scale * M * (1 + kEps) +
            kEps * ((M + 8) * abs_sum + 4 * std::abs(dis0));
}

bool pq_lut8_supported(size_t M) {
    if (!SIMDConfig::scalar_gather || M == 0 || M % 16 != 0 || M > 256) {
        return false;
    }
    return with_simd_level_with_vpopcnt(
            []<SIMDLevel SL>() { return SL == SIMDLevel::AVX512_VPOPCNT; });
}

void pq_lut8_distances(
        const PQLut8& lut,
        float dis0,
        size_t n,
        const uint8_t* codes,
        float* distances) {
    with_simd_level_with_vpopcnt([&]<SIMDLevel SL>() {
        if constexpr (SL == SIMDLevel::AVX512_VPOPCNT) {
            pq_lut8_distances_impl<SL>(lut, dis0, n, codes, distances);
        } else {
            FAISS_THROW_MSG("pq_lut8_distances needs AVX512_VPOPCNT");
        }
    });
}

} // namespace pq_code_distance
} // namespace faiss
