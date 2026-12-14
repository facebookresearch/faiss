/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// AVX512_VBMI kernel of pq_lut8_distances. The AVX512_VPOPCNT level includes
// AVX512_VBMI. The 256 uint8 entries of one sub-quantizer fit in 4 zmm
// registers, and two vpermi2b + one blend look up 64 codes at once.

#include <faiss/impl/pq_code_distance/pq_lut8.h>

#include <immintrin.h>

#include <algorithm>
#include <cstring>

namespace faiss {
namespace pq_code_distance {

namespace {

constexpr size_t kKsub = 256;
constexpr size_t kBlock = 64; // codes per zmm

// Index bits 0-6 select one of 128 entries, bit 7 selects the half.
inline __m512i lookup(
        __m512i idx,
        __m512i t0,
        __m512i t1,
        __m512i t2,
        __m512i t3) {
    const __m512i lo = _mm512_permutex2var_epi8(t0, idx, t1);
    const __m512i hi = _mm512_permutex2var_epi8(t2, idx, t3);
    return _mm512_mask_blend_epi8(_mm512_movepi8_mask(idx), lo, hi);
}

// 4x4 transpose of the 128-bit lanes of g0..g3.
inline void transpose_lanes(
        __m512i g0,
        __m512i g1,
        __m512i g2,
        __m512i g3,
        __m512i* o) {
    const __m512i a = _mm512_shuffle_i64x2(g0, g1, 0x44);
    const __m512i b = _mm512_shuffle_i64x2(g0, g1, 0xEE);
    const __m512i c = _mm512_shuffle_i64x2(g2, g3, 0x44);
    const __m512i d = _mm512_shuffle_i64x2(g2, g3, 0xEE);
    o[0] = _mm512_shuffle_i64x2(a, c, 0x88);
    o[1] = _mm512_shuffle_i64x2(a, c, 0xDD);
    o[2] = _mm512_shuffle_i64x2(b, d, 0x88);
    o[3] = _mm512_shuffle_i64x2(b, d, 0xDD);
}

/* 64 codes of M bytes -> out[m * 64 + j] = byte m of code j. M % 16 == 0.
 * For each group of 16 codes, a 16x16 dword transpose gives, per dword
 * position, the 16 codes side by side; vpermb then gathers byte k of the 16
 * dwords, and a lane transpose over the 4 groups gives 64 codes per row. */
void transpose_block(size_t M, const uint8_t* codes, uint8_t* out) {
    alignas(64) uint8_t tmp[16][4][64];
    alignas(64) uint8_t perm[64];
    for (int k = 0; k < 4; k++) {
        for (int c = 0; c < 16; c++) {
            perm[k * 16 + c] = static_cast<uint8_t>(c * 4 + k);
        }
    }
    const __m512i perm_bytes = _mm512_load_si512(perm);
    for (size_t o = 0; o < M; o += 64) {
        const size_t len = std::min<size_t>(64, M - o);
        const __mmask64 lmask = len == 64 ? ~0ULL : ((1ULL << len) - 1);
        const size_t ndw = len / 4;
        for (int g = 0; g < 4; g++) {
            __m512i r[16], t[16], u[16];
            for (int i = 0; i < 16; i++) {
                r[i] = _mm512_maskz_loadu_epi8(
                        lmask, codes + (g * 16 + i) * M + o);
            }
            for (int i = 0; i < 8; i++) {
                t[2 * i] = _mm512_unpacklo_epi32(r[2 * i], r[2 * i + 1]);
                t[2 * i + 1] = _mm512_unpackhi_epi32(r[2 * i], r[2 * i + 1]);
            }
            for (int i = 0; i < 4; i++) {
                u[4 * i] = _mm512_unpacklo_epi64(t[4 * i], t[4 * i + 2]);
                u[4 * i + 1] = _mm512_unpackhi_epi64(t[4 * i], t[4 * i + 2]);
                u[4 * i + 2] =
                        _mm512_unpacklo_epi64(t[4 * i + 1], t[4 * i + 3]);
                u[4 * i + 3] =
                        _mm512_unpackhi_epi64(t[4 * i + 1], t[4 * i + 3]);
            }
            for (int q = 0; q < 4; q++) {
                __m512i dw[4]; // dword 4L+q of the 16 codes, L = 0..3
                transpose_lanes(u[q], u[4 + q], u[8 + q], u[12 + q], dw);
                for (int L = 0; L < 4; L++) {
                    const size_t j = 4 * L + q;
                    if (j < ndw) {
                        _mm512_store_si512(
                                tmp[j][g],
                                _mm512_permutexvar_epi8(perm_bytes, dw[L]));
                    }
                }
            }
        }
        for (size_t j = 0; j < ndw; j++) {
            __m512i x[4];
            transpose_lanes(
                    _mm512_load_si512(tmp[j][0]),
                    _mm512_load_si512(tmp[j][1]),
                    _mm512_load_si512(tmp[j][2]),
                    _mm512_load_si512(tmp[j][3]),
                    x);
            for (int k = 0; k < 4; k++) {
                _mm512_store_si512(out + (o + 4 * j + k) * kBlock, x[k]);
            }
        }
    }
}

/* Distances of the 64 codes of a transposed block. Pairs of sub-quantizers
 * are summed by vpmaddubsw into uint16 lanes, which hold M <= 256 entries
 * of at most 255. */
void scan_block(
        const PQLut8& lut,
        float bias,
        const uint8_t* block,
        float* out) {
    const uint8_t* tab = lut.table.data();
    const __m512i ones = _mm512_set1_epi8(1);
    __m512i acc_lo = _mm512_setzero_si512();
    __m512i acc_hi = _mm512_setzero_si512();
    for (size_t m = 0; m < lut.M; m += 2) {
        const uint8_t* ta = tab + m * kKsub;
        const __m512i ra =
                lookup(_mm512_load_si512(block + m * kBlock),
                       _mm512_loadu_si512(ta),
                       _mm512_loadu_si512(ta + 64),
                       _mm512_loadu_si512(ta + 128),
                       _mm512_loadu_si512(ta + 192));
        const __m512i rb =
                lookup(_mm512_load_si512(block + (m + 1) * kBlock),
                       _mm512_loadu_si512(ta + 256),
                       _mm512_loadu_si512(ta + 320),
                       _mm512_loadu_si512(ta + 384),
                       _mm512_loadu_si512(ta + 448));
        acc_lo = _mm512_add_epi16(
                acc_lo,
                _mm512_maddubs_epi16(_mm512_unpacklo_epi8(ra, rb), ones));
        acc_hi = _mm512_add_epi16(
                acc_hi,
                _mm512_maddubs_epi16(_mm512_unpackhi_epi8(ra, rb), ones));
    }
    // In 128-bit lane l, the words of acc_lo are codes 16l..16l+7 and the
    // words of acc_hi are codes 16l+8..16l+15.
    const __m512i i0 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
    const __m512i i1 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
    const __m512i a = _mm512_permutex2var_epi64(acc_lo, i0, acc_hi);
    const __m512i b = _mm512_permutex2var_epi64(acc_lo, i1, acc_hi);
    const __m512 vs = _mm512_set1_ps(lut.scale);
    const __m512 vb = _mm512_set1_ps(bias);
    const __m256i h[4] = {
            _mm512_castsi512_si256(a),
            _mm512_extracti64x4_epi64(a, 1),
            _mm512_castsi512_si256(b),
            _mm512_extracti64x4_epi64(b, 1)};
    for (int i = 0; i < 4; i++) {
        const __m512 f = _mm512_cvtepi32_ps(_mm512_cvtepu16_epi32(h[i]));
        _mm512_storeu_ps(out + 16 * i, _mm512_fmadd_ps(vs, f, vb));
    }
}

} // namespace

template <>
void pq_lut8_distances_impl<SIMDLevel::AVX512_VPOPCNT>(
        const PQLut8& lut,
        float dis0,
        size_t n,
        const uint8_t* codes,
        float* distances) {
    const size_t M = lut.M;
    const float bias = lut.bias + dis0;
    alignas(64) uint8_t block[256 * kBlock];
    size_t j0 = 0;
    for (; j0 + kBlock <= n; j0 += kBlock) {
        transpose_block(M, codes + j0 * M, block);
        scan_block(lut, bias, block, distances + j0);
    }
    if (j0 < n) {
        const size_t rest = n - j0;
        alignas(64) uint8_t padded[256 * kBlock];
        memcpy(padded, codes + j0 * M, rest * M);
        memset(padded + rest * M, 0, (kBlock - rest) * M);
        alignas(64) float out[kBlock];
        transpose_block(M, padded, block);
        scan_block(lut, bias, block, out);
        memcpy(distances + j0, out, rest * sizeof(float));
    }
}

} // namespace pq_code_distance
} // namespace faiss
