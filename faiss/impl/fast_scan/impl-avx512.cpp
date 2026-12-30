/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#define THE_LEVEL_TO_DISPATCH SIMDLevel::AVX512
#include <faiss/impl/fast_scan/dispatching.h>        // IWYU pragma: keep
#include <faiss/impl/fast_scan/rabitq_dispatching.h> // IWYU pragma: keep

#include <faiss/impl/fast_scan/decompose_qbs.h>
#include <faiss/impl/fast_scan/kernels_simd512.h>

#include <immintrin.h>
#include <algorithm>
#include <cstdint>

namespace faiss {

using namespace simd_result_handlers;

namespace {

/* Transpose the 16x16 byte matrix in each 128-bit lane of r[0..15]: after the
 * call, byte i of lane l of r[j] is byte j of lane l of r[i] on input. */
inline void transpose_16x16_epi8(__m512i* r) {
    __m512i t[16];
    for (int i = 0; i < 8; i++) {
        t[2 * i] = _mm512_unpacklo_epi8(r[2 * i], r[2 * i + 1]);
        t[2 * i + 1] = _mm512_unpackhi_epi8(r[2 * i], r[2 * i + 1]);
    }
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 2; j++) {
            r[4 * i + 2 * j] =
                    _mm512_unpacklo_epi16(t[4 * i + j], t[4 * i + j + 2]);
            r[4 * i + 2 * j + 1] =
                    _mm512_unpackhi_epi16(t[4 * i + j], t[4 * i + j + 2]);
        }
    }
    for (int i = 0; i < 2; i++) {
        for (int j = 0; j < 4; j++) {
            t[8 * i + 2 * j] =
                    _mm512_unpacklo_epi32(r[8 * i + j], r[8 * i + j + 4]);
            t[8 * i + 2 * j + 1] =
                    _mm512_unpackhi_epi32(r[8 * i + j], r[8 * i + j + 4]);
        }
    }
    for (int j = 0; j < 8; j++) {
        r[2 * j] = _mm512_unpacklo_epi64(t[j], t[j + 8]);
        r[2 * j + 1] = _mm512_unpackhi_epi64(t[j], t[j + 8]);
    }
}

} // namespace

/* Same layout as the AVX2 version. A step reads 64 bytes of 32 rows: 64
 * columns of one group of 32 rows, or the last 32 columns of two groups. */
template <>
size_t pq4_pack_codes_columns<SIMDLevel::AVX512>(
        const uint8_t* codes,
        size_t ntotal,
        size_t nb,
        size_t bbs,
        size_t ncol,
        size_t code_stride,
        uint8_t* blocks) {
    constexpr int perm0[16] = {
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
    // bitwise select: a ? b : c
    constexpr int kSelect = 0xca;
    const size_t ncol32 = ncol / 32 * 32;
    const size_t ncol64 = ncol / 64 * 64;
    const __m512i lo = _mm512_set1_epi8(0x0f);
    // 128-bit lanes (L0, H0, L1, H1) and (L2, H2, L3, H3) of L and H
    const __m512i lanes01 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i lanes23 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    // row r of the codes, from column col; rows from ntotal on are 0
    auto row = [&](size_t r, size_t col) {
        return codes + r * code_stride + col;
    };
    auto load_256 = [&](size_t r, size_t col) {
        return r < ntotal ? _mm256_loadu_si256((const __m256i*)row(r, col))
                          : _mm256_setzero_si256();
    };
    // load_row(p) gives the 64 bytes of row p of the step. The step stores
    // lanes k of column c with store(k / 2, c, 32 bytes of lanes L_k, H_k)
    auto step = [&](auto load_row, auto store) {
        __m512i L[16], H[16];
        for (int p = 0; p < 16; p++) {
            const __m512i x = load_row(perm0[p]);
            const __m512i y = load_row(perm0[p] + 16);
            L[p] = _mm512_ternarylogic_epi32(
                    lo, x, _mm512_slli_epi16(y, 4), kSelect);
            H[p] = _mm512_ternarylogic_epi32(
                    lo, _mm512_srli_epi16(x, 4), y, kSelect);
        }
        transpose_16x16_epi8(L);
        transpose_16x16_epi8(H);
        for (int c = 0; c < 16; c++) {
            store(0, c, _mm512_permutex2var_epi64(L[c], lanes01, H[c]));
            store(1, c, _mm512_permutex2var_epi64(L[c], lanes23, H[c]));
        }
    };
    auto store_lanes = [](uint8_t* d0, uint8_t* d1, __m512i v) {
        _mm256_storeu_si256((__m256i*)d0, _mm512_castsi512_si256(v));
        _mm256_storeu_si256((__m256i*)d1, _mm512_extracti64x4_epi64(v, 1));
    };
    // The transposition reads 32 rows at once. The rows of the next four
    // groups are loaded ahead into L2.
    auto prefetch_rows = [&](size_t row0) {
        const size_t row1 = std::min(row0 + 32, ntotal);
        for (size_t r = row0; r < row1; r++) {
            for (size_t b = 0; b < ncol32; b += 64) {
                _mm_prefetch((const char*)row(r, b), _MM_HINT_T1);
            }
        }
    };
    constexpr size_t kAhead = 128;
    for (size_t r = 0; r < kAhead; r += 32) {
        prefetch_rows(r);
    }
    for (size_t row0 = 0; row0 < nb; row0 += 64) {
        prefetch_rows(row0 + kAhead);
        prefetch_rows(row0 + kAhead + 32);
        const size_t ngroup = row0 + 32 < nb ? 2 : 1;
        uint8_t* block[2];
        for (size_t g = 0; g < ngroup; g++) {
            const size_t r0 = row0 + 32 * g;
            block[g] = blocks + r0 / bbs * bbs * ncol + r0 % bbs;
            for (size_t col = 0; col < ncol64; col += 64) {
                step(
                        [&](int p) {
                            return r0 + p < ntotal
                                    ? _mm512_loadu_si512(row(r0 + p, col))
                                    : _mm512_setzero_si512();
                        },
                        [&](int k, int c, __m512i v) {
                            uint8_t* d = block[g] + (col + 32 * k + c) * bbs;
                            store_lanes(d, d + 16 * bbs, v);
                        });
            }
        }
        if (ncol32 > ncol64) {
            const size_t col = ncol64;
            step(
                    [&](int p) {
                        return _mm512_inserti64x4(
                                _mm512_castsi256_si512(load_256(row0 + p, col)),
                                load_256(row0 + 32 + p, col),
                                1);
                    },
                    [&](int g, int c, __m512i v) {
                        if (size_t(g) < ngroup) {
                            uint8_t* d = block[g] + (col + c) * bbs;
                            store_lanes(d, d + 16 * bbs, v);
                        }
                    });
        }
    }
    return ncol32;
}

template <>
void accumulate_to_mem_impl<SIMDLevel::AVX512>(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        uint16_t* accu) {
    // Use AVX2-level handler (256-bit StoreResultHandler) since the 512-bit
    // kernels reduce to AVX2-level simd16uint16 via FixedStorage512.
    // Scaler as LinkageTag: see FixedStorageHandler and accumulate_loops.h.
    using Scaler = DummyScaler<SIMDLevel::AVX512>;
    StoreResultHandler<SIMDLevel::AVX2, Scaler> handler(accu, ntotal2);
    Scaler scaler;
    // kernel_accumulate_block in decompose_qbs.h selects pq4_kernel_qbs_512
    // via #ifdef __AVX512F__ (which is set for this TU).
    accumulate<SIMDLevel::AVX512>(
            nq, ntotal2, nsq, codes, LUT, handler, scaler, 32 * nsq / 2);
}

// Not with MSVC: see FastScanHaccSIMDLevel.
#ifndef _MSC_VER

/* accumulate_hacc over one block of 32 codes. One 512-bit register holds 4
 * sub-quantizers, one per 128-bit lane. The sums of two lanes are added in
 * 16 bits before widening, so segments of 512 sub-quantizers keep them below
 * 255 * 512 / 2 < 2^16. */
static inline void accumulate_hacc_block_avx512(
        int nsq,
        const uint8_t* codes,
        const uint8_t* lut_lo,
        const uint8_t* lut_hi,
        int32_t* accu) {
    constexpr int kSegmentSq = 512;
    const __m512i low_mask = _mm512_set1_epi8(0xf);
    __m512i res[2] = {_mm512_setzero_si512(), _mm512_setzero_si512()};

    for (int seg = 0; seg < nsq; seg += kSegmentSq) {
        const int seg_end = std::min(nsq, seg + kSegmentSq);
        // 4 sub-quantizers from sq on; when only 2 are left, the upper
        // lanes are zero: zero codes look up zero table entries
        auto load4 = [seg_end](const uint8_t* p, int sq) {
            if (sq + 4 <= seg_end) {
                return _mm512_loadu_si512(p);
            }
            return _mm512_inserti64x4(
                    _mm512_setzero_si512(),
                    _mm256_loadu_si256((const __m256i*)p),
                    0);
        };
        // [low or high byte table][elements 0-15 even / odd bytes,
        // elements 16-31 even / odd bytes]
        __m512i acc[2][4];
        for (auto& a : acc) {
            for (auto& reg : a) {
                reg = _mm512_setzero_si512();
            }
        }
        for (int sq = seg; sq < seg_end; sq += 4) {
            const __m512i c = load4(codes + 16 * sq, sq);
            const __m512i clo = _mm512_and_si512(c, low_mask);
            const __m512i chi =
                    _mm512_and_si512(_mm512_srli_epi16(c, 4), low_mask);
            const uint8_t* luts[2] = {lut_lo + 16 * sq, lut_hi + 16 * sq};
            for (int t = 0; t < 2; t++) {
                const __m512i lut = load4(luts[t], sq);
                const __m512i res_lo = _mm512_shuffle_epi8(lut, clo);
                const __m512i res_hi = _mm512_shuffle_epi8(lut, chi);
                acc[t][0] = _mm512_add_epi16(acc[t][0], res_lo);
                acc[t][1] = _mm512_add_epi16(
                        acc[t][1], _mm512_srli_epi16(res_lo, 8));
                acc[t][2] = _mm512_add_epi16(acc[t][2], res_hi);
                acc[t][3] = _mm512_add_epi16(
                        acc[t][3], _mm512_srli_epi16(res_hi, 8));
            }
        }

        // add the two 256-bit halves, then the lanes holding the same
        // elements, widening to 32 bits
        auto combine = [](__m512i even, __m512i odd) {
            __m256i e = _mm256_add_epi16(
                    _mm512_castsi512_si256(even),
                    _mm512_extracti64x4_epi64(even, 1));
            __m256i o = _mm256_add_epi16(
                    _mm512_castsi512_si256(odd),
                    _mm512_extracti64x4_epi64(odd, 1));
            e = _mm256_sub_epi16(e, _mm256_slli_epi16(o, 8));
            return _mm512_add_epi32(
                    _mm512_cvtepu16_epi32(
                            _mm256_permute2f128_si256(e, o, 0x21)),
                    _mm512_cvtepu16_epi32(_mm256_blend_epi32(e, o, 0xF0)));
        };
        __m512i dis0[2], dis1[2];
        for (int t = 0; t < 2; t++) {
            dis0[t] = combine(acc[t][0], acc[t][1]);
            dis1[t] = combine(acc[t][2], acc[t][3]);
        }
        // low + (high << 8)
        res[0] = _mm512_add_epi32(
                res[0],
                _mm512_add_epi32(dis0[0], _mm512_slli_epi32(dis0[1], 8)));
        res[1] = _mm512_add_epi32(
                res[1],
                _mm512_add_epi32(dis1[0], _mm512_slli_epi32(dis1[1], 8)));
    }

    _mm512_storeu_si512(accu, res[0]);      // elements 0 to 15
    _mm512_storeu_si512(accu + 16, res[1]); // elements 16 to 31
}

template <>
void accumulate_hacc_impl<SIMDLevel::AVX512>(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        int32_t* accu) {
    const size_t block_stride = 32 * size_t(nsq) / 2;
    for (int q = 0; q < nq; q++) {
        const uint8_t* lut_lo = LUT + size_t(q) * 2 * 16 * nsq;
        const uint8_t* lut_hi = lut_lo + 16 * size_t(nsq);
        for (size_t b = 0; b < ntotal2 / 32; b++) {
            accumulate_hacc_block_avx512(
                    nsq,
                    codes + b * block_stride,
                    lut_lo,
                    lut_hi,
                    accu + q * ntotal2 + b * 32);
        }
    }
}

#endif // _MSC_VER

} // namespace faiss
