/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <array>
#include <bit>
#include <cstdint>
#include <limits>

namespace faiss {

// 8-bit floating point in the OCP OFP8 E4M3 format: 1 sign bit, 4 exponent
// bits (bias 7), 3 mantissa bits. There are no infinities; 0x7f and 0xff
// are NaN, the largest finite magnitude is 448 and the smallest normal is
// 2^-6. This matches the E4M3 format of the Arm FP8 extension (FEAT_FP8).

constexpr float fp8_e4m3_max = 448.0f;

namespace detail {

constexpr float fp8_e4m3_decode_slow(uint8_t v) {
    const int exp = (v >> 3) & 0xf;
    const int man = v & 0x7;
    float mag;
    if (exp == 0) {
        // subnormal: man * 2^-9
        mag = man / 512.0f;
    } else if (exp == 0xf && man == 0x7) {
        mag = std::numeric_limits<float>::quiet_NaN();
    } else {
        mag = (8 + man) / 8.0f;
        for (int e = exp; e > 7; e--) {
            mag *= 2.0f;
        }
        for (int e = exp; e < 7; e++) {
            mag /= 2.0f;
        }
    }
    return (v & 0x80) ? -mag : mag;
}

constexpr std::array<float, 256> make_fp8_e4m3_decode_table() {
    std::array<float, 256> t{};
    for (int i = 0; i < 256; i++) {
        t[i] = fp8_e4m3_decode_slow(static_cast<uint8_t>(i));
    }
    return t;
}

inline constexpr std::array<float, 256> fp8_e4m3_decode_table =
        make_fp8_e4m3_decode_table();

} // namespace detail

inline float decode_fp8_e4m3(uint8_t v) {
    return detail::fp8_e4m3_decode_table[v];
}

/// Round to nearest even, saturating to +-448 (the Arm FPMR.OSC=1
/// behaviour). NaN encodes to 0x7f.
/// Adapted from NVIDIA CUTLASS float8_base<E4M3>::convert_float_to_fp8.
/// Copyright (c) 2017 - 2026 NVIDIA CORPORATION & AFFILIATES.
/// BSD-3-Clause. See THIRD_PARTY_NOTICES for the full license.
inline uint8_t encode_fp8_e4m3(float f) {
    static_assert(
            std::numeric_limits<float>::is_iec559 &&
            std::numeric_limits<float>::digits == 24);
    const uint32_t bits = std::bit_cast<uint32_t>(f);
    const uint32_t magnitude = bits & 0x7fffffff;
    const uint8_t sign = (bits >> 24) & 0x80;
    if (magnitude > 0x7f800000) {
        return 0x7f;
    }
    if (magnitude >= std::bit_cast<uint32_t>(fp8_e4m3_max)) {
        return sign | 0x7e;
    }

    constexpr int fp32_fraction_bits = 23;
    constexpr int fp8_fraction_bits = 3;
    constexpr int fp8_min_normal_exp = -6;
    constexpr int fraction_shift = fp32_fraction_bits - fp8_fraction_bits;
    const int exp = static_cast<int>(magnitude >> fp32_fraction_bits) - 127;
    // Values below half of the minimum subnormal (2^-9) round to zero.
    if (exp < -10) {
        return sign;
    }

    uint32_t fraction = magnitude & 0x007fffff;
    uint32_t code = 0;
    bool sticky = false;
    if (exp < fp8_min_normal_exp) {
        // Restore the implicit leading bit, then align to the subnormal step.
        const int shift = fp8_min_normal_exp - exp;
        fraction |= 1u << fp32_fraction_bits;
        sticky = (fraction & ((1u << shift) - 1)) != 0;
        fraction >>= shift;
    } else {
        code = static_cast<uint32_t>(exp + 7) << fp8_fraction_bits;
    }
    code |= fraction >> fraction_shift;
    constexpr uint32_t round_bit = 1u << (fraction_shift - 1);
    sticky |= (fraction & (round_bit - 1)) != 0;
    if ((fraction & round_bit) && (sticky || (code & 1))) {
        ++code;
    }
    return static_cast<uint8_t>(sign | code);
}

} // namespace faiss
