/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <arm_neon.h>

#include <faiss/utils/simd_impl/masked_sum.h>

namespace faiss {
namespace {

// Lane l of the two loads of a byte covers elements 8 * byte_idx + l and
// 8 * byte_idx + 4 + l, i.e. bits l and l + 4 of the byte.
template <>
inline float masked_sum<SIMDLevel::ARM_NEON>(
        const float* x,
        const uint8_t* bits,
        size_t d) {
    const uint32x4_t lane_bits = {1u, 2u, 4u, 8u};
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t acc0 = zero, acc1 = zero;
    const size_t full_bytes = d / 8;
    for (size_t byte_idx = 0; byte_idx < full_bytes; byte_idx++) {
        const uint32x4_t byte = vdupq_n_u32(bits[byte_idx]);
        const uint32x4_t hi = vtstq_u32(vshrq_n_u32(byte, 4), lane_bits);
        const uint32x4_t lo = vtstq_u32(byte, lane_bits);
        const float32x4_t x0 = vld1q_f32(x + byte_idx * 8);
        const float32x4_t x1 = vld1q_f32(x + byte_idx * 8 + 4);
        acc0 = vaddq_f32(acc0, vbslq_f32(lo, x0, zero));
        acc1 = vaddq_f32(acc1, vbslq_f32(hi, x1, zero));
    }
    return vaddvq_f32(vaddq_f32(acc0, acc1)) +
            masked_sum_scalar(x + full_bytes * 8, bits + full_bytes, d % 8);
}

} // namespace
} // namespace faiss
