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

// NEON registers hold 4 floats, so one byte of bits drives two loads: lane l
// of the first load takes bit l of the byte, lane l of the second one bit
// l + 4. Two accumulators keep the additions off a single dependency chain.
template <>
inline float masked_sum<SIMDLevel::ARM_NEON>(
        const float* x,
        const uint8_t* bits,
        size_t d) {
    const uint32x4_t lane_bits = {1u, 2u, 4u, 8u};
    const float32x4_t zero = vdupq_n_f32(0.0f);
    float32x4_t acc0 = zero;
    float32x4_t acc1 = zero;
    const size_t full_bytes = d / 8;
    for (size_t byte_idx = 0; byte_idx < full_bytes; byte_idx++) {
        const uint32x4_t byte = vdupq_n_u32(bits[byte_idx]);
        const uint32x4_t lo_mask = vtstq_u32(byte, lane_bits);
        const uint32x4_t hi_mask = vtstq_u32(vshrq_n_u32(byte, 4), lane_bits);
        const float32x4_t lo = vld1q_f32(x + byte_idx * 8);
        const float32x4_t hi = vld1q_f32(x + byte_idx * 8 + 4);
        acc0 = vaddq_f32(acc0, vbslq_f32(lo_mask, lo, zero));
        acc1 = vaddq_f32(acc1, vbslq_f32(hi_mask, hi, zero));
    }
    const float head = vaddvq_f32(vaddq_f32(acc0, acc1));
    return head +
            masked_sum_scalar(x + full_bytes * 8, bits + full_bytes, d % 8);
}

} // namespace
} // namespace faiss
