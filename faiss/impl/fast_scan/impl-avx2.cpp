/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#define THE_LEVEL_TO_DISPATCH SIMDLevel::AVX2
#include <faiss/impl/fast_scan/dispatching.h>        // IWYU pragma: keep
#include <faiss/impl/fast_scan/rabitq_dispatching.h> // IWYU pragma: keep

#include <faiss/impl/fast_scan/decompose_qbs.h>
#include <faiss/impl/fast_scan/kernels_simd256.h>

#include <immintrin.h>
#include <algorithm>
#include <cstdint>

namespace faiss {

using namespace simd_result_handlers;

namespace {

/* Transpose the 16x16 byte matrix in each 128-bit lane of r[0..15]: after the
 * call, byte i of lane l of r[j] is byte j of lane l of r[i] on input. */
inline void transpose_16x16_epi8(__m256i* r) {
    __m256i t[16];
    for (int i = 0; i < 8; i++) {
        t[2 * i] = _mm256_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm256_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 2; j++) {
            r[4 * i + 2 * j] =
                    _mm256_unpacklo_epi16(t[4 * i + j], t[4 * i + j + 2]);
            r[4 * i + 2 * j + 1] =
                    _mm256_unpackhi_epi16(t[4 * i + j], t[4 * i + j + 2]);
        }
    }
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 4; j++) {
            t[8 * i + 2 * j] =
                    _mm256_unpacklo_epi32(r[8 * i + j], r[8 * i + j + 4]);
            t[8 * i + 2 * j + 1] =
                    _mm256_unpackhi_epi32(r[8 * i + j], r[8 * i + j + 4]);
        }
    }
    for (int j = 0; j < 8; j++) {
        r[2 * j] = _mm256_unpacklo_epi64(t[j], t[j + 8]);
        r[2 * j + 1] = _mm256_unpackhi_epi64(t[j], t[j + 8]);
    }
}

} // namespace

/* Byte p < 16 of the 32 output bytes for a column holds the low nibbles of
 * rows perm0[p] and perm0[p] + 16 of a group of 32 codes, and byte 16 + p
 * their high nibbles. The rows are combined first, then 16 rows of 32
 * columns are transposed at once. */
template <>
size_t pq4_pack_codes_columns<SIMDLevel::AVX2>(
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
    const __m256i lo = _mm256_set1_epi8(0x0f);
    const __m256i hi = _mm256_set1_epi8(char(0xf0));
    // The transposition reads 32 rows at once. The rows of the next four
    // groups are loaded ahead into L2.
    auto prefetch_rows = [&](size_t row0) {
        const size_t row1 = std::min(row0 + 32, ntotal);
        for (size_t r = row0; r < row1; r++) {
            const char* row = (const char*)(codes + r * code_stride);
            for (size_t b = 0; b < ncol32; b += 64) {
                _mm_prefetch(row + b, _MM_HINT_T1);
            }
        }
    };
    constexpr size_t kAhead = 128;
    for (size_t r = 0; r < kAhead; r += 32) {
        prefetch_rows(r);
    }
    for (size_t row0 = 0; row0 < nb; row0 += 32) {
        prefetch_rows(row0 + kAhead);
        uint8_t* block = blocks + row0 / bbs * bbs * ncol + row0 % bbs;
        for (size_t col = 0; col < ncol32; col += 32) {
            // rows from ntotal on are 0
            auto load_row = [&](size_t r) {
                return r < ntotal
                        ? _mm256_loadu_si256((const __m256i*)(codes +
                                                              r * code_stride +
                                                              col))
                        : _mm256_setzero_si256();
            };
            __m256i L[16], H[16];
            for (int p = 0; p < 16; p++) {
                const __m256i x = load_row(row0 + perm0[p]);
                const __m256i y = load_row(row0 + perm0[p] + 16);
                L[p] = _mm256_or_si256(
                        _mm256_and_si256(x, lo),
                        _mm256_slli_epi16(_mm256_and_si256(y, lo), 4));
                H[p] = _mm256_or_si256(
                        _mm256_and_si256(_mm256_srli_epi16(x, 4), lo),
                        _mm256_and_si256(y, hi));
            }
            transpose_16x16_epi8(L);
            transpose_16x16_epi8(H);
            // lane 0 of L[c] and H[c] is column col + c, lane 1 is column
            // col + 16 + c
            for (int c = 0; c < 16; c++) {
                _mm256_storeu_si256(
                        (__m256i*)(block + (col + c) * bbs),
                        _mm256_permute2x128_si256(L[c], H[c], 0x20));
                _mm256_storeu_si256(
                        (__m256i*)(block + (col + 16 + c) * bbs),
                        _mm256_permute2x128_si256(L[c], H[c], 0x31));
            }
        }
    }
    return ncol32;
}

template <>
void accumulate_to_mem_impl<SIMDLevel::AVX2>(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        uint16_t* accu) {
    StoreResultHandler<SIMDLevel::AVX2> handler(accu, ntotal2);
    DummyScaler<SIMDLevel::AVX2> scaler;
    accumulate<SIMDLevel::AVX2>(
            nq, ntotal2, nsq, codes, LUT, handler, scaler, 32 * nsq / 2);
}

template <>
void accumulate_hacc_impl<SIMDLevel::AVX2>(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        int32_t* accu) {
    accumulate_hacc_simdlib<SIMDLevel::AVX2>(
            nq, ntotal2, nsq, codes, LUT, accu);
}

} // namespace faiss
