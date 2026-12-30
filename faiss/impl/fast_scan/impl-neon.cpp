/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#define THE_LEVEL_TO_DISPATCH SIMDLevel::ARM_NEON
#include <faiss/impl/fast_scan/dispatching.h>        // IWYU pragma: keep
#include <faiss/impl/fast_scan/rabitq_dispatching.h> // IWYU pragma: keep

#include <faiss/impl/fast_scan/decompose_qbs.h>
#include <faiss/impl/fast_scan/kernels_simd256.h>

#include <arm_neon.h>
#include <cstdint>

namespace faiss {

using namespace simd_result_handlers;

namespace {

/* Transpose the 16x16 byte matrix r[0..15]: after the call, byte i of r[j] is
 * byte j of r[i] on input. */
inline void transpose_16x16_u8(uint8x16_t* r) {
    uint8x16_t t[16];
    for (int i = 0; i < 8; i++) {
        t[2 * i] = vzip1q_u8(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = vzip2q_u8(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 2; j++) {
            const uint16x8_t a = vreinterpretq_u16_u8(t[4 * i + j]);
            const uint16x8_t b = vreinterpretq_u16_u8(t[4 * i + j + 2]);
            r[4 * i + 2 * j] = vreinterpretq_u8_u16(vzip1q_u16(a, b));
            r[4 * i + 2 * j + 1] = vreinterpretq_u8_u16(vzip2q_u16(a, b));
        }
    }
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 4; j++) {
            const uint32x4_t a = vreinterpretq_u32_u8(r[8 * i + j]);
            const uint32x4_t b = vreinterpretq_u32_u8(r[8 * i + j + 4]);
            t[8 * i + 2 * j] = vreinterpretq_u8_u32(vzip1q_u32(a, b));
            t[8 * i + 2 * j + 1] = vreinterpretq_u8_u32(vzip2q_u32(a, b));
        }
    }
    for (int j = 0; j < 8; j++) {
        const uint64x2_t a = vreinterpretq_u64_u8(t[j]);
        const uint64x2_t b = vreinterpretq_u64_u8(t[j + 8]);
        r[2 * j] = vreinterpretq_u8_u64(vzip1q_u64(a, b));
        r[2 * j + 1] = vreinterpretq_u8_u64(vzip2q_u64(a, b));
    }
}

} // namespace

/* Same layout as the AVX2 version, with 16 columns at once. */
template <>
size_t pq4_pack_codes_columns<SIMDLevel::ARM_NEON>(
        const uint8_t* codes,
        size_t ntotal,
        size_t nb,
        size_t bbs,
        size_t ncol,
        size_t code_stride,
        uint8_t* blocks) {
    constexpr int perm0[16] = {
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
    const size_t ncol32 = ncol / 32 * 32;
    const uint8x16_t lo = vdupq_n_u8(0x0f);
    for (size_t row0 = 0; row0 < nb; row0 += 32) {
        uint8_t* block = blocks + row0 / bbs * bbs * ncol + row0 % bbs;
        for (size_t col = 0; col < ncol32; col += 16) {
            // rows from ntotal on are 0
            auto load_row = [&](size_t r) {
                return r < ntotal ? vld1q_u8(codes + r * code_stride + col)
                                  : vdupq_n_u8(0);
            };
            uint8x16_t L[16], H[16];
            for (int p = 0; p < 16; p++) {
                const uint8x16_t x = load_row(row0 + perm0[p]);
                const uint8x16_t y = load_row(row0 + perm0[p] + 16);
                L[p] = vbslq_u8(lo, x, vshlq_n_u8(y, 4));
                H[p] = vbslq_u8(lo, vshrq_n_u8(x, 4), y);
            }
            transpose_16x16_u8(L);
            transpose_16x16_u8(H);
            for (int c = 0; c < 16; c++) {
                vst1q_u8(block + (col + c) * bbs, L[c]);
                vst1q_u8(block + (col + c) * bbs + 16, H[c]);
            }
        }
    }
    return ncol32;
}

template <>
void accumulate_to_mem_impl<SIMDLevel::ARM_NEON>(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        uint16_t* accu) {
    StoreResultHandler<SIMDLevel::ARM_NEON> handler(accu, ntotal2);
    DummyScaler<SIMDLevel::ARM_NEON> scaler;
    accumulate<SIMDLevel::ARM_NEON>(
            nq, ntotal2, nsq, codes, LUT, handler, scaler, 32 * nsq / 2);
}

template <>
void accumulate_hacc_impl<SIMDLevel::ARM_NEON>(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        int32_t* accu) {
    accumulate_hacc_simdlib<SIMDLevel::ARM_NEON>(
            nq, ntotal2, nsq, codes, LUT, accu);
}

} // namespace faiss

// RaBitQ needs no SVE forwarding stubs here: the runtime dispatcher
// resolves through with_simd_level (BASE mask, no SVE bit), so SVE hosts
// fall through to the ARM_NEON factory.
