/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#if defined(__x86_64__) && defined(__AVX512F__)

#include <immintrin.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace faiss {
namespace pq_code_distance {
namespace detail {

// In-place 16x16 transpose of 32-bit lanes across 16 ZMM registers.
// Used both to pack 16 query vectors into VNNI layout (two 16-bit elements per
// 32-bit lane) and to transpose 16x16 FP32 output tiles back to per-query
// contiguous candidate score arrays.
inline void transpose_16x16_u32(__m512i r[16]) {
    __m512i t0[16];
    for (int k = 0; k < 8; ++k) {
        t0[2 * k] = _mm512_unpacklo_epi32(r[2 * k], r[2 * k + 1]);
        t0[2 * k + 1] = _mm512_unpackhi_epi32(r[2 * k], r[2 * k + 1]);
    }
    __m512i t1[16];
    for (int g = 0; g < 16; g += 4) {
        t1[g + 0] = _mm512_unpacklo_epi64(t0[g + 0], t0[g + 2]);
        t1[g + 1] = _mm512_unpackhi_epi64(t0[g + 0], t0[g + 2]);
        t1[g + 2] = _mm512_unpacklo_epi64(t0[g + 1], t0[g + 3]);
        t1[g + 3] = _mm512_unpackhi_epi64(t0[g + 1], t0[g + 3]);
    }
    __m512i t2[16];
    for (int c = 0; c < 4; ++c) {
        t2[0 + c] = _mm512_shuffle_i32x4(t1[0 + c], t1[4 + c], 0x88);
        t2[4 + c] = _mm512_shuffle_i32x4(t1[0 + c], t1[4 + c], 0xDD);
        t2[8 + c] = _mm512_shuffle_i32x4(t1[8 + c], t1[12 + c], 0x88);
        t2[12 + c] = _mm512_shuffle_i32x4(t1[8 + c], t1[12 + c], 0xDD);
    }
    for (int c = 0; c < 4; ++c) {
        r[0 + c] = _mm512_shuffle_i32x4(t2[0 + c], t2[8 + c], 0x88);
        r[4 + c] = _mm512_shuffle_i32x4(t2[4 + c], t2[12 + c], 0x88);
        r[8 + c] = _mm512_shuffle_i32x4(t2[0 + c], t2[8 + c], 0xDD);
        r[12 + c] = _mm512_shuffle_i32x4(t2[4 + c], t2[12 + c], 0xDD);
    }
}

// Pack the b_l queries probing an inverted list into AMX B-tile VNNI layout:
// [n_nt][n_kt][16 rows x 32 uint16_t], where each row holds 16 queries x 2
// adjacent dimensions.
inline void pack_queries_to_vnni(
        int b_l,
        int n_kt,
        const uint16_t* const* q_ptrs,
        uint16_t* b_vnni) {
    const int n_nt = (b_l + 15) / 16;
    for (int nt = 0; nt < n_nt; ++nt) {
        const int col0 = nt * 16;
        const int cols = std::min(16, b_l - col0);
        uint16_t* dst_nt = b_vnni + static_cast<size_t>(nt) * n_kt * 512;
        for (int kt = 0; kt < n_kt; ++kt) {
            __m512i reg[16];
            for (int c = 0; c < cols; ++c) {
                reg[c] = _mm512_loadu_si512(
                        q_ptrs[col0 + c] + static_cast<size_t>(kt) * 32);
            }
            for (int c = cols; c < 16; ++c) {
                reg[c] = _mm512_setzero_si512();
            }
            transpose_16x16_u32(reg);
            uint16_t* dst_tile = dst_nt + static_cast<size_t>(kt) * 512;
            for (int kp = 0; kp < 16; ++kp) {
                _mm512_storeu_si512(dst_tile + kp * 32, reg[kp]);
            }
        }
    }
}

inline uint64_t load_u64(const void* p) {
    uint64_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint32_t load_u32(const void* p) {
    uint32_t v;
    std::memcpy(&v, p, sizeof(v));
    return v;
}

inline uint64_t pack4_u16(uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    return static_cast<uint64_t>(a) | (static_cast<uint64_t>(b) << 16) |
            (static_cast<uint64_t>(c) << 32) | (static_cast<uint64_t>(d) << 48);
}

// Decode a 32-dimension slice [kt * 32, kt * 32 + 32) for m_rows (<= 32)
// 8-bit PQ codes into row-major a_kt [32 x 32 uint16_t] (64-byte row stride).
// Includes division-free vectorized fast paths for dsub in {32, 16, 8, 4, 3,
// 2, 1} and a generic fallback for arbitrary dsub or padded tail slices.
inline void decode_kt_slice(
        const uint8_t* __restrict__ codes_base,
        int m_rows,
        int m,
        int dsub,
        int kt,
        const uint16_t* __restrict__ cb_lowp,
        uint16_t* __restrict__ a_kt) {
    if (dsub == 32) {
        const int j0 = kt;
        if (j0 < m) {
            const uint16_t* cb0 = cb_lowp + static_cast<size_t>(j0) * 256 * 32;
            for (int r = 0; r < m_rows; ++r) {
                const uint8_t c0 = codes_base[static_cast<size_t>(r) * m + j0];
                __m512i v0 =
                        _mm512_loadu_si512(cb0 + static_cast<size_t>(c0) * 32);
                _mm512_storeu_si512(a_kt + r * 32, v0);
            }
            return;
        }
    } else if (dsub == 16) {
        const int j0 = kt * 2;
        if (j0 + 1 < m) {
            const uint16_t* cb0 = cb_lowp + static_cast<size_t>(j0) * 256 * 16;
            const uint16_t* cb1 = cb0 + 256 * 16;
            for (int r = 0; r < m_rows; ++r) {
                const uint8_t* cr =
                        codes_base + static_cast<size_t>(r) * m + j0;
                uint16_t* dst = a_kt + r * 32;
                __m256i v0 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                cb0 + static_cast<size_t>(cr[0]) * 16));
                __m256i v1 =
                        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(
                                cb1 + static_cast<size_t>(cr[1]) * 16));
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst), v0);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + 16), v1);
            }
            return;
        }
    } else if (dsub == 8) {
        const int j0 = kt * 4;
        if (j0 + 3 < m) {
            const uint16_t* cb0 =
                    cb_lowp + static_cast<size_t>(j0 + 0) * 256 * 8;
            const uint16_t* cb1 = cb0 + 256 * 8;
            const uint16_t* cb2 = cb1 + 256 * 8;
            const uint16_t* cb3 = cb2 + 256 * 8;
            for (int r = 0; r < m_rows; ++r) {
                const uint8_t* cr =
                        codes_base + static_cast<size_t>(r) * m + j0;
                uint16_t* dst = a_kt + r * 32;
                __m128i v0 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        cb0 + static_cast<size_t>(cr[0]) * 8));
                __m128i v1 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        cb1 + static_cast<size_t>(cr[1]) * 8));
                __m128i v2 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        cb2 + static_cast<size_t>(cr[2]) * 8));
                __m128i v3 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(
                        cb3 + static_cast<size_t>(cr[3]) * 8));
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 0), v0);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), v1);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), v2);
                _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 24), v3);
            }
            return;
        }
    } else if (dsub == 4) {
        const int j0 = kt * 8;
        if (j0 + 7 < m) {
            const uint16_t* cb = cb_lowp + static_cast<size_t>(j0) * 256 * 4;
            for (int r = 0; r < m_rows; ++r) {
                const uint8_t* cr =
                        codes_base + static_cast<size_t>(r) * m + j0;
                uint64_t w0 = load_u64(
                        cb + (static_cast<size_t>(0) * 256 + cr[0]) * 4);
                uint64_t w1 = load_u64(
                        cb + (static_cast<size_t>(1) * 256 + cr[1]) * 4);
                uint64_t w2 = load_u64(
                        cb + (static_cast<size_t>(2) * 256 + cr[2]) * 4);
                uint64_t w3 = load_u64(
                        cb + (static_cast<size_t>(3) * 256 + cr[3]) * 4);
                uint64_t w4 = load_u64(
                        cb + (static_cast<size_t>(4) * 256 + cr[4]) * 4);
                uint64_t w5 = load_u64(
                        cb + (static_cast<size_t>(5) * 256 + cr[5]) * 4);
                uint64_t w6 = load_u64(
                        cb + (static_cast<size_t>(6) * 256 + cr[6]) * 4);
                uint64_t w7 = load_u64(
                        cb + (static_cast<size_t>(7) * 256 + cr[7]) * 4);
                __m512i v = _mm512_set_epi64(
                        static_cast<long long>(w7),
                        static_cast<long long>(w6),
                        static_cast<long long>(w5),
                        static_cast<long long>(w4),
                        static_cast<long long>(w3),
                        static_cast<long long>(w2),
                        static_cast<long long>(w1),
                        static_cast<long long>(w0));
                _mm512_storeu_si512(a_kt + r * 32, v);
            }
            return;
        }
    } else if (dsub == 3) {
        const int dim0 = kt * 32;
        if (dim0 + 32 <= m * 3) {
            const int j0 = dim0 / 3;
            const int off = dim0 % 3;
            const uint16_t* cb = cb_lowp + static_cast<size_t>(j0) * 256 * 3;
            if (off == 0) {
                for (int r = 0; r < m_rows; ++r) {
                    const uint8_t* cr =
                            codes_base + static_cast<size_t>(r) * m + j0;
                    const uint16_t* p0 =
                            cb + (static_cast<size_t>(0) * 256 + cr[0]) * 3;
                    const uint16_t* p1 =
                            cb + (static_cast<size_t>(1) * 256 + cr[1]) * 3;
                    const uint16_t* p2 =
                            cb + (static_cast<size_t>(2) * 256 + cr[2]) * 3;
                    const uint16_t* p3 =
                            cb + (static_cast<size_t>(3) * 256 + cr[3]) * 3;
                    const uint16_t* p4 =
                            cb + (static_cast<size_t>(4) * 256 + cr[4]) * 3;
                    const uint16_t* p5 =
                            cb + (static_cast<size_t>(5) * 256 + cr[5]) * 3;
                    const uint16_t* p6 =
                            cb + (static_cast<size_t>(6) * 256 + cr[6]) * 3;
                    const uint16_t* p7 =
                            cb + (static_cast<size_t>(7) * 256 + cr[7]) * 3;
                    const uint16_t* p8 =
                            cb + (static_cast<size_t>(8) * 256 + cr[8]) * 3;
                    const uint16_t* p9 =
                            cb + (static_cast<size_t>(9) * 256 + cr[9]) * 3;
                    const uint16_t* p10 =
                            cb + (static_cast<size_t>(10) * 256 + cr[10]) * 3;
                    __m512i v = _mm512_set_epi64(
                            static_cast<long long>(
                                    pack4_u16(p9[1], p9[2], p10[0], p10[1])),
                            static_cast<long long>(
                                    pack4_u16(p8[0], p8[1], p8[2], p9[0])),
                            static_cast<long long>(
                                    pack4_u16(p6[2], p7[0], p7[1], p7[2])),
                            static_cast<long long>(
                                    pack4_u16(p5[1], p5[2], p6[0], p6[1])),
                            static_cast<long long>(
                                    pack4_u16(p4[0], p4[1], p4[2], p5[0])),
                            static_cast<long long>(
                                    pack4_u16(p2[2], p3[0], p3[1], p3[2])),
                            static_cast<long long>(
                                    pack4_u16(p1[1], p1[2], p2[0], p2[1])),
                            static_cast<long long>(
                                    pack4_u16(p0[0], p0[1], p0[2], p1[0])));
                    _mm512_storeu_si512(a_kt + r * 32, v);
                }
            } else if (off == 1) {
                for (int r = 0; r < m_rows; ++r) {
                    const uint8_t* cr =
                            codes_base + static_cast<size_t>(r) * m + j0;
                    const uint16_t* p0 =
                            cb + (static_cast<size_t>(0) * 256 + cr[0]) * 3;
                    const uint16_t* p1 =
                            cb + (static_cast<size_t>(1) * 256 + cr[1]) * 3;
                    const uint16_t* p2 =
                            cb + (static_cast<size_t>(2) * 256 + cr[2]) * 3;
                    const uint16_t* p3 =
                            cb + (static_cast<size_t>(3) * 256 + cr[3]) * 3;
                    const uint16_t* p4 =
                            cb + (static_cast<size_t>(4) * 256 + cr[4]) * 3;
                    const uint16_t* p5 =
                            cb + (static_cast<size_t>(5) * 256 + cr[5]) * 3;
                    const uint16_t* p6 =
                            cb + (static_cast<size_t>(6) * 256 + cr[6]) * 3;
                    const uint16_t* p7 =
                            cb + (static_cast<size_t>(7) * 256 + cr[7]) * 3;
                    const uint16_t* p8 =
                            cb + (static_cast<size_t>(8) * 256 + cr[8]) * 3;
                    const uint16_t* p9 =
                            cb + (static_cast<size_t>(9) * 256 + cr[9]) * 3;
                    const uint16_t* p10 =
                            cb + (static_cast<size_t>(10) * 256 + cr[10]) * 3;
                    __m512i v = _mm512_set_epi64(
                            static_cast<long long>(
                                    pack4_u16(p9[2], p10[0], p10[1], p10[2])),
                            static_cast<long long>(
                                    pack4_u16(p8[1], p8[2], p9[0], p9[1])),
                            static_cast<long long>(
                                    pack4_u16(p7[0], p7[1], p7[2], p8[0])),
                            static_cast<long long>(
                                    pack4_u16(p5[2], p6[0], p6[1], p6[2])),
                            static_cast<long long>(
                                    pack4_u16(p4[1], p4[2], p5[0], p5[1])),
                            static_cast<long long>(
                                    pack4_u16(p3[0], p3[1], p3[2], p4[0])),
                            static_cast<long long>(
                                    pack4_u16(p1[2], p2[0], p2[1], p2[2])),
                            static_cast<long long>(
                                    pack4_u16(p0[1], p0[2], p1[0], p1[1])));
                    _mm512_storeu_si512(a_kt + r * 32, v);
                }
            } else {
                for (int r = 0; r < m_rows; ++r) {
                    const uint8_t* cr =
                            codes_base + static_cast<size_t>(r) * m + j0;
                    const uint16_t* p0 =
                            cb + (static_cast<size_t>(0) * 256 + cr[0]) * 3;
                    const uint16_t* p1 =
                            cb + (static_cast<size_t>(1) * 256 + cr[1]) * 3;
                    const uint16_t* p2 =
                            cb + (static_cast<size_t>(2) * 256 + cr[2]) * 3;
                    const uint16_t* p3 =
                            cb + (static_cast<size_t>(3) * 256 + cr[3]) * 3;
                    const uint16_t* p4 =
                            cb + (static_cast<size_t>(4) * 256 + cr[4]) * 3;
                    const uint16_t* p5 =
                            cb + (static_cast<size_t>(5) * 256 + cr[5]) * 3;
                    const uint16_t* p6 =
                            cb + (static_cast<size_t>(6) * 256 + cr[6]) * 3;
                    const uint16_t* p7 =
                            cb + (static_cast<size_t>(7) * 256 + cr[7]) * 3;
                    const uint16_t* p8 =
                            cb + (static_cast<size_t>(8) * 256 + cr[8]) * 3;
                    const uint16_t* p9 =
                            cb + (static_cast<size_t>(9) * 256 + cr[9]) * 3;
                    const uint16_t* p10 =
                            cb + (static_cast<size_t>(10) * 256 + cr[10]) * 3;
                    const uint16_t* p11 =
                            cb + (static_cast<size_t>(11) * 256 + cr[11]) * 3;
                    __m512i v = _mm512_set_epi64(
                            static_cast<long long>(
                                    pack4_u16(p10[0], p10[1], p10[2], p11[0])),
                            static_cast<long long>(
                                    pack4_u16(p8[2], p9[0], p9[1], p9[2])),
                            static_cast<long long>(
                                    pack4_u16(p7[1], p7[2], p8[0], p8[1])),
                            static_cast<long long>(
                                    pack4_u16(p6[0], p6[1], p6[2], p7[0])),
                            static_cast<long long>(
                                    pack4_u16(p4[2], p5[0], p5[1], p5[2])),
                            static_cast<long long>(
                                    pack4_u16(p3[1], p3[2], p4[0], p4[1])),
                            static_cast<long long>(
                                    pack4_u16(p2[0], p2[1], p2[2], p3[0])),
                            static_cast<long long>(
                                    pack4_u16(p0[2], p1[0], p1[1], p1[2])));
                    _mm512_storeu_si512(a_kt + r * 32, v);
                }
            }
            return;
        }
    } else if (dsub == 2) {
        const int j0 = kt * 16;
        if (j0 + 15 < m) {
            const uint16_t* cb = cb_lowp + static_cast<size_t>(j0) * 256 * 2;
            for (int r = 0; r < m_rows; ++r) {
                const uint8_t* cr =
                        codes_base + static_cast<size_t>(r) * m + j0;
                uint64_t w[8];
                for (int k = 0; k < 8; ++k) {
                    uint64_t lo = load_u32(
                            cb +
                            (static_cast<size_t>(2 * k + 0) * 256 +
                             cr[2 * k + 0]) *
                                    2);
                    uint64_t hi = load_u32(
                            cb +
                            (static_cast<size_t>(2 * k + 1) * 256 +
                             cr[2 * k + 1]) *
                                    2);
                    w[k] = lo | (hi << 32);
                }
                __m512i v = _mm512_set_epi64(
                        static_cast<long long>(w[7]),
                        static_cast<long long>(w[6]),
                        static_cast<long long>(w[5]),
                        static_cast<long long>(w[4]),
                        static_cast<long long>(w[3]),
                        static_cast<long long>(w[2]),
                        static_cast<long long>(w[1]),
                        static_cast<long long>(w[0]));
                _mm512_storeu_si512(a_kt + r * 32, v);
            }
            return;
        }
    } else if (dsub == 1) {
        const int j0 = kt * 32;
        if (j0 + 31 < m) {
            const uint16_t* cb = cb_lowp + static_cast<size_t>(j0) * 256;
            for (int r = 0; r < m_rows; ++r) {
                const uint8_t* cr =
                        codes_base + static_cast<size_t>(r) * m + j0;
                uint64_t w[8];
                for (int k = 0; k < 8; ++k) {
                    w[k] = pack4_u16(
                            cb[static_cast<size_t>(4 * k + 0) * 256 +
                               cr[4 * k + 0]],
                            cb[static_cast<size_t>(4 * k + 1) * 256 +
                               cr[4 * k + 1]],
                            cb[static_cast<size_t>(4 * k + 2) * 256 +
                               cr[4 * k + 2]],
                            cb[static_cast<size_t>(4 * k + 3) * 256 +
                               cr[4 * k + 3]]);
                }
                __m512i v = _mm512_set_epi64(
                        static_cast<long long>(w[7]),
                        static_cast<long long>(w[6]),
                        static_cast<long long>(w[5]),
                        static_cast<long long>(w[4]),
                        static_cast<long long>(w[3]),
                        static_cast<long long>(w[2]),
                        static_cast<long long>(w[1]),
                        static_cast<long long>(w[0]));
                _mm512_storeu_si512(a_kt + r * 32, v);
            }
            return;
        }
    }

    // Generic fallback for arbitrary dsub or final < 32-dim tail slice
    // (zero-padded beyond m * dsub).
    const int dim0 = kt * 32;
    const int d = m * dsub;
    for (int r = 0; r < m_rows; ++r) {
        const uint8_t* cr = codes_base + static_cast<size_t>(r) * m;
        uint16_t* dst = a_kt + r * 32;
        std::memset(dst, 0, 64);
        int local = 0;
        while (local < 32 && dim0 + local < d) {
            int gdim = dim0 + local;
            int j = gdim / dsub;
            int off = gdim % dsub;
            int copy_n = std::min(32 - local, dsub - off);
            const uint16_t* src = cb_lowp +
                    (static_cast<size_t>(j) * 256 + cr[j]) * dsub + off;
            std::memcpy(
                    dst + local,
                    src,
                    static_cast<size_t>(copy_n) * sizeof(uint16_t));
            local += copy_n;
        }
    }
}

// Transpose a 16x16 FP32 output tile (rows = candidates, cols = queries),
// add per-query coarse offset, and store contiguously into each query's
// candidate score slice.
inline void store_c_tile_transposed(
        const float* c_tile,
        int rows,
        int cols,
        size_t i_offset,
        const float* offs,
        float* const* out_ptrs) {
    __m512i reg[16];
    for (int r = 0; r < 16; ++r) {
        reg[r] = _mm512_loadu_si512(c_tile + r * 16);
    }
    transpose_16x16_u32(reg);

    if (rows == 16) {
        for (int c = 0; c < cols; ++c) {
            __m512 v = _mm512_add_ps(
                    _mm512_castsi512_ps(reg[c]), _mm512_set1_ps(offs[c]));
            _mm512_storeu_ps(out_ptrs[c] + i_offset, v);
        }
    } else {
        const __mmask16 mask = static_cast<__mmask16>((1u << rows) - 1u);
        for (int c = 0; c < cols; ++c) {
            __m512 v = _mm512_add_ps(
                    _mm512_castsi512_ps(reg[c]), _mm512_set1_ps(offs[c]));
            _mm512_mask_storeu_ps(out_ptrs[c] + i_offset, mask, v);
        }
    }
}

#if defined(__AMX_TILE__)
struct alignas(64) AmxTileCfg {
    uint8_t palette_id;
    uint8_t start_row;
    uint8_t reserved_0[14];
    uint16_t colsb[16];
    uint8_t rows[16];
};
static_assert(sizeof(AmxTileCfg) == 64);

inline void load_16x64_tile_cfg() {
    AmxTileCfg tc{};
    tc.palette_id = 1;
    for (int t = 0; t < 8; ++t) {
        tc.rows[t] = 16;
        tc.colsb[t] = 64;
    }
    // Prevent dead-store elimination before _tile_loadconfig(const void*).
    asm volatile("" : : "m"(tc) : "memory");
    _tile_loadconfig(&tc);
}
#endif

} // namespace detail
} // namespace pq_code_distance
} // namespace faiss

#endif // defined(__x86_64__) && defined(__AVX512F__)
