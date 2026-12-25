/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/rabitq_simd.h>

#include <arm_neon.h>

// A build for a CPU with SVE2 BitPerm (-march=armv9-a+sve2-bitperm or later)
// unpacks the multi-bit codes with BDEP.
#if defined(__ARM_FEATURE_SVE2_BITPERM) && __has_include(<arm_neon_sve_bridge.h>)
#include <arm_neon_sve_bridge.h>
#include <arm_sve.h>
#define FAISS_RABITQ_USE_BDEP 1
#else
#define FAISS_RABITQ_USE_BDEP 0
#endif

#include <array>

#include <faiss/impl/FaissAssert.h>

namespace faiss::rabitq {

namespace {

// One accumulator per query bit plane. RaBitQuantizer caps qb at 8, so the
// accumulator arrays below are fixed size rather than heap allocated.
constexpr size_t kMaxQueryBits = 8;

inline uint32x4_t accumulate_popcount(uint32x4_t acc, uint8x16_t value) {
#ifdef __ARM_FEATURE_DOTPROD
    // A dot product with a vector of ones adds 4 byte counts to each lane.
    return vdotq_u32(acc, vcntq_u8(value), vdupq_n_u8(1));
#else
    const uint16x8_t pair_counts = vpaddlq_u8(vcntq_u8(value));
    return vpadalq_u16(acc, pair_counts);
#endif
}

inline uint64_t reduce_popcount(uint32x4_t acc) {
    return vaddlvq_u32(acc);
}

} // namespace

template <>
uint64_t bitwise_and_dot_product<SIMDLevel::ARM_NEON>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    FAISS_THROW_IF_NOT(qb <= kMaxQueryBits);
    std::array<uint32x4_t, kMaxQueryBits> accumulators;
    for (size_t j = 0; j < qb; j++) {
        accumulators[j] = vdupq_n_u32(0);
    }

    size_t offset = 0;
    for (; offset + 16 <= size; offset += 16) {
        const uint8x16_t value = vld1q_u8(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const uint8x16_t query_value = vld1q_u8(query + j * size + offset);
            accumulators[j] = accumulate_popcount(
                    accumulators[j], vandq_u8(query_value, value));
        }
    }

    uint64_t result = 0;
    for (size_t j = 0; j < qb; j++) {
        result += reduce_popcount(accumulators[j]) << j;
    }
    for (; offset + 8 <= size; offset += 8) {
        uint64_t value;
        memcpy(&value, data + offset, sizeof(value));
        for (size_t j = 0; j < qb; j++) {
            uint64_t query_value;
            memcpy(&query_value,
                   query + j * size + offset,
                   sizeof(query_value));
            result += static_cast<uint64_t>(popcount64(query_value & value))
                    << j;
        }
    }
    for (; offset < size; offset++) {
        const uint8_t value = data[offset];
        for (size_t j = 0; j < qb; j++) {
            result += static_cast<uint64_t>(
                              popcount32(query[j * size + offset] & value))
                    << j;
        }
    }
    return result;
}

template <>
BitwiseAndDotProductResult bitwise_and_dot_product_with_popcount<
        SIMDLevel::ARM_NEON>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    FAISS_THROW_IF_NOT(qb <= kMaxQueryBits);
    std::array<uint32x4_t, kMaxQueryBits> dot_accumulators;
    for (size_t j = 0; j < qb; j++) {
        dot_accumulators[j] = vdupq_n_u32(0);
    }
    uint32x4_t popcount_accumulator = vdupq_n_u32(0);

    size_t offset = 0;
    for (; offset + 16 <= size; offset += 16) {
        const uint8x16_t value = vld1q_u8(data + offset);
        popcount_accumulator = accumulate_popcount(popcount_accumulator, value);
        for (size_t j = 0; j < qb; j++) {
            const uint8x16_t query_value = vld1q_u8(query + j * size + offset);
            dot_accumulators[j] = accumulate_popcount(
                    dot_accumulators[j], vandq_u8(query_value, value));
        }
    }

    uint64_t dot_product = 0;
    for (size_t j = 0; j < qb; j++) {
        dot_product += reduce_popcount(dot_accumulators[j]) << j;
    }
    uint64_t popcount_sum = reduce_popcount(popcount_accumulator);
    for (; offset + 8 <= size; offset += 8) {
        uint64_t value;
        memcpy(&value, data + offset, sizeof(value));
        popcount_sum += popcount64(value);
        for (size_t j = 0; j < qb; j++) {
            uint64_t query_value;
            memcpy(&query_value,
                   query + j * size + offset,
                   sizeof(query_value));
            dot_product +=
                    static_cast<uint64_t>(popcount64(query_value & value)) << j;
        }
    }
    for (; offset < size; offset++) {
        const uint8_t value = data[offset];
        popcount_sum += popcount32(value);
        for (size_t j = 0; j < qb; j++) {
            dot_product += static_cast<uint64_t>(
                                   popcount32(query[j * size + offset] & value))
                    << j;
        }
    }
    return {dot_product, popcount_sum};
}

template <>
uint64_t bitwise_xor_dot_product<SIMDLevel::ARM_NEON>(
        const uint8_t* query,
        const uint8_t* data,
        size_t size,
        size_t qb) {
    FAISS_THROW_IF_NOT(qb <= kMaxQueryBits);
    std::array<uint32x4_t, kMaxQueryBits> accumulators;
    for (size_t j = 0; j < qb; j++) {
        accumulators[j] = vdupq_n_u32(0);
    }

    size_t offset = 0;
    for (; offset + 16 <= size; offset += 16) {
        const uint8x16_t value = vld1q_u8(data + offset);
        for (size_t j = 0; j < qb; j++) {
            const uint8x16_t query_value = vld1q_u8(query + j * size + offset);
            accumulators[j] = accumulate_popcount(
                    accumulators[j], veorq_u8(query_value, value));
        }
    }

    uint64_t result = 0;
    for (size_t j = 0; j < qb; j++) {
        result += reduce_popcount(accumulators[j]) << j;
    }
    for (; offset + 8 <= size; offset += 8) {
        uint64_t value;
        memcpy(&value, data + offset, sizeof(value));
        for (size_t j = 0; j < qb; j++) {
            uint64_t query_value;
            memcpy(&query_value,
                   query + j * size + offset,
                   sizeof(query_value));
            result += static_cast<uint64_t>(popcount64(query_value ^ value))
                    << j;
        }
    }
    for (; offset < size; offset++) {
        const uint8_t value = data[offset];
        for (size_t j = 0; j < qb; j++) {
            result += static_cast<uint64_t>(
                              popcount32(query[j * size + offset] ^ value))
                    << j;
        }
    }
    return result;
}

template <>
uint64_t popcount<SIMDLevel::ARM_NEON>(const uint8_t* data, size_t size) {
    uint32x4_t accumulator = vdupq_n_u32(0);
    size_t offset = 0;
    for (; offset + 16 <= size; offset += 16) {
        accumulator = accumulate_popcount(accumulator, vld1q_u8(data + offset));
    }

    uint64_t result = reduce_popcount(accumulator);
    for (; offset + 8 <= size; offset += 8) {
        uint64_t value;
        memcpy(&value, data + offset, sizeof(value));
        result += popcount64(value);
    }
    for (; offset < size; offset++) {
        result += popcount32(data[offset]);
    }
    return result;
}

} // namespace faiss::rabitq

namespace faiss::rabitq::multibit {

namespace {

inline float horizontal_sum(float32x4_t low, float32x4_t high) {
    return vaddvq_f32(vaddq_f32(low, high));
}

inline float ip_1exbit_neon(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        float cb) {
    const uint32x4_t low_bit_positions = {1, 2, 4, 8};
    const uint32x4_t high_bit_positions = {16, 32, 64, 128};
    const uint32x4_t sign_weight = vdupq_n_u32(2);
    const uint32x4_t ex_weight = vdupq_n_u32(1);
    const float32x4_t bias = vdupq_n_f32(cb);
    float32x4_t low_accumulator = vdupq_n_f32(0.0f);
    float32x4_t high_accumulator = vdupq_n_f32(0.0f);

    size_t i = 0;
    for (; i + 8 <= d; i += 8) {
        const uint32x4_t sign = vdupq_n_u32(sign_bits[i / 8]);
        const uint32x4_t extra = vdupq_n_u32(ex_code[i / 8]);

        const uint32x4_t low_values = vaddq_u32(
                vandq_u32(vtstq_u32(sign, low_bit_positions), sign_weight),
                vandq_u32(vtstq_u32(extra, low_bit_positions), ex_weight));
        const uint32x4_t high_values = vaddq_u32(
                vandq_u32(vtstq_u32(sign, high_bit_positions), sign_weight),
                vandq_u32(vtstq_u32(extra, high_bit_positions), ex_weight));

        const float32x4_t low_reconstruction =
                vaddq_f32(vcvtq_f32_u32(low_values), bias);
        const float32x4_t high_reconstruction =
                vaddq_f32(vcvtq_f32_u32(high_values), bias);
        low_accumulator = vfmaq_f32(
                low_accumulator, vld1q_f32(rotated_q + i), low_reconstruction);
        high_accumulator = vfmaq_f32(
                high_accumulator,
                vld1q_f32(rotated_q + i + 4),
                high_reconstruction);
    }

    float result = horizontal_sum(low_accumulator, high_accumulator);
    result += ip_scalar(sign_bits, ex_code, rotated_q, i, d, 1, cb);
    return result;
}

#if FAISS_RABITQ_USE_BDEP

// Adds dimensions [0, 16 * floor(d / 16)) to the accumulators in the order of
// the 8-dimension loop of ip_multibit_neon, so the sum is the same. Returns
// the first dimension that it did not add. BDEP moves the ExBits-bit codes of
// one 8-dimension group into the 8 bytes of a 64-bit lane, so one instruction
// unpacks 16 codes.
template <size_t ExBits>
inline size_t ip_multibit_bdep(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        float cb,
        float32x4_t& low_accumulator,
        float32x4_t& high_accumulator) {
    constexpr uint64_t byte_mask =
            0x0101010101010101ULL * ((uint64_t{1} << ExBits) - 1);
    const uint8x16_t bit_positions = {
            1, 2, 4, 8, 16, 32, 64, 128, 1, 2, 4, 8, 16, 32, 64, 128};
    const uint8x16_t sign_weight =
            vdupq_n_u8(static_cast<uint8_t>(1u << ExBits));
    const float32x4_t bias = vdupq_n_f32(cb);

    size_t i = 0;
    for (; i + 16 <= d; i += 16) {
        uint64_t packed_0 = 0;
        uint64_t packed_1 = 0;
        memcpy(&packed_0, ex_code + (i / 8) * ExBits, ExBits);
        memcpy(&packed_1, ex_code + (i / 8 + 1) * ExBits, ExBits);
        const uint64x2_t packed = {packed_0, packed_1};
        const uint8x16_t codes =
                vreinterpretq_u8_u64(svget_neonq_u64(svbdep_n_u64(
                        svset_neonq_u64(svundef_u64(), packed), byte_mask)));

        const uint8x16_t sign = vcombine_u8(
                vdup_n_u8(sign_bits[i / 8]), vdup_n_u8(sign_bits[i / 8 + 1]));
        // codes < 2^ExBits, so OR adds the sign weight.
        const uint8x16_t values = vorrq_u8(
                codes, vandq_u8(vtstq_u8(sign, bit_positions), sign_weight));

        const uint16x8_t values_0 = vmovl_u8(vget_low_u8(values));
        const uint16x8_t values_1 = vmovl_high_u8(values);
        const float32x4_t reconstruction_0 = vaddq_f32(
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(values_0))), bias);
        const float32x4_t reconstruction_1 =
                vaddq_f32(vcvtq_f32_u32(vmovl_high_u16(values_0)), bias);
        const float32x4_t reconstruction_2 = vaddq_f32(
                vcvtq_f32_u32(vmovl_u16(vget_low_u16(values_1))), bias);
        const float32x4_t reconstruction_3 =
                vaddq_f32(vcvtq_f32_u32(vmovl_high_u16(values_1)), bias);

        low_accumulator = vfmaq_f32(
                low_accumulator, vld1q_f32(rotated_q + i), reconstruction_0);
        high_accumulator = vfmaq_f32(
                high_accumulator,
                vld1q_f32(rotated_q + i + 4),
                reconstruction_1);
        low_accumulator = vfmaq_f32(
                low_accumulator,
                vld1q_f32(rotated_q + i + 8),
                reconstruction_2);
        high_accumulator = vfmaq_f32(
                high_accumulator,
                vld1q_f32(rotated_q + i + 12),
                reconstruction_3);
    }
    return i;
}

#endif // FAISS_RABITQ_USE_BDEP

template <size_t ExBits>
inline float ip_multibit_neon(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        float cb) {
    static_assert(ExBits >= 2 && ExBits <= 7);
    const uint32x4_t low_bit_positions = {1, 2, 4, 8};
    const uint32x4_t high_bit_positions = {16, 32, 64, 128};
    const uint32x4_t sign_weight =
            vdupq_n_u32(static_cast<uint32_t>(1u << ExBits));
    const uint64x2_t code_mask =
            vdupq_n_u64(static_cast<uint64_t>((1u << ExBits) - 1));
    constexpr int64_t bit_width = static_cast<int64_t>(ExBits);
    const int64x2_t shifts_01 = {0, -bit_width};
    const int64x2_t shifts_23 = {-2 * bit_width, -3 * bit_width};
    const int64x2_t shifts_45 = {-4 * bit_width, -5 * bit_width};
    const int64x2_t shifts_67 = {-6 * bit_width, -7 * bit_width};
    const float32x4_t bias = vdupq_n_f32(cb);
    float32x4_t low_accumulator = vdupq_n_f32(0.0f);
    float32x4_t high_accumulator = vdupq_n_f32(0.0f);

    size_t i = 0;
#if FAISS_RABITQ_USE_BDEP
    i = ip_multibit_bdep<ExBits>(
            sign_bits,
            ex_code,
            rotated_q,
            d,
            cb,
            low_accumulator,
            high_accumulator);
#endif
    for (; i + 8 <= d; i += 8) {
        uint64_t packed_codes = 0;
        memcpy(&packed_codes, ex_code + (i / 8) * ExBits, ExBits);
        const uint64x2_t packed = vdupq_n_u64(packed_codes);

        const uint32x4_t low_codes = vcombine_u32(
                vmovn_u64(vandq_u64(vshlq_u64(packed, shifts_01), code_mask)),
                vmovn_u64(vandq_u64(vshlq_u64(packed, shifts_23), code_mask)));
        const uint32x4_t high_codes = vcombine_u32(
                vmovn_u64(vandq_u64(vshlq_u64(packed, shifts_45), code_mask)),
                vmovn_u64(vandq_u64(vshlq_u64(packed, shifts_67), code_mask)));

        const uint32x4_t sign = vdupq_n_u32(sign_bits[i / 8]);
        const uint32x4_t low_values = vaddq_u32(
                low_codes,
                vandq_u32(vtstq_u32(sign, low_bit_positions), sign_weight));
        const uint32x4_t high_values = vaddq_u32(
                high_codes,
                vandq_u32(vtstq_u32(sign, high_bit_positions), sign_weight));

        const float32x4_t low_reconstruction =
                vaddq_f32(vcvtq_f32_u32(low_values), bias);
        const float32x4_t high_reconstruction =
                vaddq_f32(vcvtq_f32_u32(high_values), bias);
        low_accumulator = vfmaq_f32(
                low_accumulator, vld1q_f32(rotated_q + i), low_reconstruction);
        high_accumulator = vfmaq_f32(
                high_accumulator,
                vld1q_f32(rotated_q + i + 4),
                high_reconstruction);
    }

    float result = horizontal_sum(low_accumulator, high_accumulator);
    result += ip_scalar(sign_bits, ex_code, rotated_q, i, d, ExBits, cb);
    return result;
}

} // namespace

template <>
float compute_inner_product<SIMDLevel::ARM_NEON>(
        const uint8_t* __restrict sign_bits,
        const uint8_t* __restrict ex_code,
        const float* __restrict rotated_q,
        size_t d,
        size_t ex_bits,
        float cb) {
    if (ex_bits == 1) {
        return ip_1exbit_neon(sign_bits, ex_code, rotated_q, d, cb);
    }
    switch (ex_bits) {
        case 2:
            return ip_multibit_neon<2>(sign_bits, ex_code, rotated_q, d, cb);
        case 3:
            return ip_multibit_neon<3>(sign_bits, ex_code, rotated_q, d, cb);
        case 4:
            return ip_multibit_neon<4>(sign_bits, ex_code, rotated_q, d, cb);
        case 5:
            return ip_multibit_neon<5>(sign_bits, ex_code, rotated_q, d, cb);
        case 6:
            return ip_multibit_neon<6>(sign_bits, ex_code, rotated_q, d, cb);
        case 7:
            return ip_multibit_neon<7>(sign_bits, ex_code, rotated_q, d, cb);
        default:
            return ip_scalar(sign_bits, ex_code, rotated_q, 0, d, ex_bits, cb);
    }
}

} // namespace faiss::rabitq::multibit
