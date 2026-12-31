/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// AVX-512 query conversion and online-decode GEMM fallback kernels for
// IndexIVFPQ::decode_gemm_mode (BF16 via vdpbf16ps or AVX-512 FMA, and FP16 via
// F16C + AVX-512 FMA). Compiled with its own per-file AVX-512 flags in
// CMakeLists.txt.

#include <faiss/impl/pq_code_distance/pq8_decode_common.h>
#include <faiss/impl/pq_code_distance/pq8_decode_gemm.h>

#include <immintrin.h>
#include <omp.h>

#include <algorithm>
#include <cstring>

#ifndef FAISS_PQ8_AVX512_BF16_COMPILED
#define FAISS_PQ8_AVX512_BF16_COMPILED 0
#endif

namespace faiss {
namespace pq_code_distance {

namespace {

using detail::decode_kt_slice;
using detail::pack_queries_to_vnni;
using detail::store_c_tile_transposed;
using detail::transpose_16x16_u32;

#if FAISS_PQ8_AVX512_BF16_COMPILED

template <int MR, int NC>
inline void bf16_dp_block_kernel(
        const uint16_t* a_blk,
        int r0,
        const uint16_t* b0,
        const uint16_t* b1,
        int kt0,
        int kcnt,
        bool first_k,
        float* c0,
        float* c1) {
    __m512 acc[MR][NC];
    if (first_k) {
        for (int i = 0; i < MR; ++i) {
            for (int j = 0; j < NC; ++j) {
                acc[i][j] = _mm512_setzero_ps();
            }
        }
    } else {
        for (int i = 0; i < MR; ++i) {
            acc[i][0] = _mm512_loadu_ps(c0 + i * 16);
            if constexpr (NC == 2) {
                acc[i][1] = _mm512_loadu_ps(c1 + i * 16);
            }
        }
    }

    for (int kk = 0; kk < kcnt; ++kk) {
        const uint16_t* a_kt = a_blk + static_cast<size_t>(kk) * 1024 + r0 * 32;
        const size_t b_off = static_cast<size_t>(kt0 + kk) * 512;
        const uint16_t* bk0 = b0 + b_off;
        const uint16_t* bk1 = (NC == 2) ? (b1 + b_off) : nullptr;
        for (int p = 0; p < 16; ++p) {
            __m512bh vb0 = (__m512bh)_mm512_loadu_si512(bk0 + p * 32);
            __m512bh vb1;
            if constexpr (NC == 2) {
                vb1 = (__m512bh)_mm512_loadu_si512(bk1 + p * 32);
            }
            for (int i = 0; i < MR; ++i) {
                int32_t pair = 0;
                std::memcpy(&pair, a_kt + i * 32 + 2 * p, sizeof(pair));
                __m512bh va = (__m512bh)_mm512_set1_epi32(pair);
                acc[i][0] = _mm512_dpbf16_ps(acc[i][0], va, vb0);
                if constexpr (NC == 2) {
                    acc[i][1] = _mm512_dpbf16_ps(acc[i][1], va, vb1);
                }
            }
        }
    }

    for (int i = 0; i < MR; ++i) {
        _mm512_storeu_ps(c0 + i * 16, acc[i][0]);
        if constexpr (NC == 2) {
            _mm512_storeu_ps(c1 + i * 16, acc[i][1]);
        }
    }
}

template <int NC>
inline void bf16_dp_run_rows(
        int m_rows,
        const uint16_t* a_blk,
        const uint16_t* b0,
        const uint16_t* b1,
        int kt0,
        int kcnt,
        bool first_k,
        float* c0,
        float* c1) {
    constexpr int kMr = (NC == 2) ? 8 : 16;
    int r = 0;
    for (; r + kMr <= m_rows; r += kMr) {
        bf16_dp_block_kernel<kMr, NC>(
                a_blk,
                r,
                b0,
                b1,
                kt0,
                kcnt,
                first_k,
                c0 + r * 16,
                (NC == 2) ? (c1 + r * 16) : nullptr);
    }
    const int rem = m_rows - r;
    if (rem == 0) {
        return;
    }
    float* cr0 = c0 + r * 16;
    float* cr1 = (NC == 2) ? (c1 + r * 16) : nullptr;
    if constexpr (NC == 1) {
        if (rem >= 8) {
            bf16_dp_block_kernel<8, 1>(
                    a_blk, r, b0, nullptr, kt0, kcnt, first_k, cr0, nullptr);
            r += 8;
            cr0 += 8 * 16;
        }
    }
    switch (m_rows - r) {
        case 0:
            break;
        case 1:
            bf16_dp_block_kernel<1, NC>(
                    a_blk, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 2:
            bf16_dp_block_kernel<2, NC>(
                    a_blk, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 3:
            bf16_dp_block_kernel<3, NC>(
                    a_blk, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 4:
            bf16_dp_block_kernel<4, NC>(
                    a_blk, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 5:
            bf16_dp_block_kernel<5, NC>(
                    a_blk, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 6:
            bf16_dp_block_kernel<6, NC>(
                    a_blk, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        default:
            bf16_dp_block_kernel<7, NC>(
                    a_blk, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
    }
}

void scan_list_pq8_avx512_bf16_dp(
        const uint8_t* codes,
        size_t list_len,
        int m,
        int dsub,
        int d_pad,
        const uint16_t* cb_bf16,
        int b_l,
        const uint16_t* const* q_ptrs,
        const float* offs,
        float* const* out_ptrs,
        Pq8DecodeGemmScratch& scratch) {
    const int n_kt = d_pad / 32;
    const int n_nt = (b_l + 15) / 16;
    const size_t b_nt_elems = static_cast<size_t>(n_kt) * 512;

    scratch.b_vnni.resize(static_cast<size_t>(n_nt) * b_nt_elems);
    uint16_t* b_vnni = scratch.b_vnni.data();
    pack_queries_to_vnni(b_l, n_kt, q_ptrs, b_vnni);

    constexpr int kKBlk = 8;
    alignas(64) uint16_t a_blk[kKBlk * 32 * 32];
    scratch.c_acc.resize(static_cast<size_t>(n_nt) * 512);
    float* c_acc = scratch.c_acc.data();

    for (size_t i0 = 0; i0 < list_len; i0 += 32) {
        const int m_rows =
                static_cast<int>(std::min<size_t>(32, list_len - i0));
        const bool two_m = (m_rows > 16);
        const uint8_t* codes_base = codes + i0 * m;

        if (m_rows < 32) {
            for (int nt = 0; nt < n_nt; ++nt) {
                float* ct = c_acc + static_cast<size_t>(nt) * 512;
                std::memset(
                        ct + m_rows * 16,
                        0,
                        static_cast<size_t>(32 - m_rows) * 16 * sizeof(float));
            }
        }

        for (int kt0 = 0; kt0 < n_kt; kt0 += kKBlk) {
            const int kcnt = std::min(kKBlk, n_kt - kt0);
            for (int kk = 0; kk < kcnt; ++kk) {
                uint16_t* a_kt = a_blk + static_cast<size_t>(kk) * 1024;
                decode_kt_slice(
                        codes_base, m_rows, m, dsub, kt0 + kk, cb_bf16, a_kt);
            }

            const bool first_k = (kt0 == 0);
            for (int nt = 0; nt < n_nt; nt += 2) {
                const bool has_nt1 = (nt + 1 < n_nt);
                const uint16_t* b0 =
                        b_vnni + static_cast<size_t>(nt) * b_nt_elems;
                float* c0 = c_acc + static_cast<size_t>(nt) * 512;
                if (has_nt1) {
                    const uint16_t* b1 = b0 + b_nt_elems;
                    float* c1 = c0 + 512;
                    bf16_dp_run_rows<2>(
                            m_rows, a_blk, b0, b1, kt0, kcnt, first_k, c0, c1);
                } else {
                    bf16_dp_run_rows<1>(
                            m_rows,
                            a_blk,
                            b0,
                            nullptr,
                            kt0,
                            kcnt,
                            first_k,
                            c0,
                            nullptr);
                }
            }
        }

        const int rows0 = std::min(16, m_rows);
        const int rows1 = m_rows - 16;
        for (int nt = 0; nt < n_nt; ++nt) {
            const int col0 = nt * 16;
            const int cols = std::min(16, b_l - col0);
            const float* c_top = c_acc + static_cast<size_t>(nt) * 512;
            store_c_tile_transposed(
                    c_top, rows0, cols, i0, offs + col0, out_ptrs + col0);
            if (two_m) {
                store_c_tile_transposed(
                        c_top + 256,
                        rows1,
                        cols,
                        i0 + 16,
                        offs + col0,
                        out_ptrs + col0);
            }
        }
    }
}

#endif // FAISS_PQ8_AVX512_BF16_COMPILED

inline __m512 upcast_16_lowp_to_f32(bool is_fp16, __m256i h) {
    if (is_fp16) {
        return _mm512_cvtph_ps(h);
    }
    return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
}

inline void pack_lowp_queries_to_fp32_panel(
        bool is_fp16,
        int b_l,
        int n_kt,
        const uint16_t* const* q_ptrs,
        float* b_fp32) {
    const int n_nt = (b_l + 15) / 16;
    for (int nt = 0; nt < n_nt; ++nt) {
        const int col0 = nt * 16;
        const int cols = std::min(16, b_l - col0);
        float* dst_nt = b_fp32 + static_cast<size_t>(nt) * n_kt * 512;
        for (int kt = 0; kt < n_kt; ++kt) {
            __m512i lo[16];
            __m512i hi[16];
            for (int c = 0; c < cols; ++c) {
                const uint16_t* src =
                        q_ptrs[col0 + c] + static_cast<size_t>(kt) * 32;
                __m256i h0 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(src));
                __m256i h1 = _mm256_loadu_si256(
                        reinterpret_cast<const __m256i*>(src + 16));
                lo[c] = _mm512_castps_si512(upcast_16_lowp_to_f32(is_fp16, h0));
                hi[c] = _mm512_castps_si512(upcast_16_lowp_to_f32(is_fp16, h1));
            }
            for (int c = cols; c < 16; ++c) {
                lo[c] = _mm512_setzero_si512();
                hi[c] = _mm512_setzero_si512();
            }
            transpose_16x16_u32(lo);
            transpose_16x16_u32(hi);
            float* dst_tile = dst_nt + static_cast<size_t>(kt) * 512;
            for (int k = 0; k < 16; ++k) {
                _mm512_storeu_ps(dst_tile + k * 16, _mm512_castsi512_ps(lo[k]));
                _mm512_storeu_ps(
                        dst_tile + (k + 16) * 16, _mm512_castsi512_ps(hi[k]));
            }
        }
    }
}

template <int MR, int NC>
inline void fp32_block_kernel(
        const float* a_blk_f32,
        int r0,
        const float* b0,
        const float* b1,
        int kt0,
        int kcnt,
        bool first_k,
        float* c0,
        float* c1) {
    __m512 acc[MR][NC];
    if (first_k) {
        for (int i = 0; i < MR; ++i) {
            for (int j = 0; j < NC; ++j) {
                acc[i][j] = _mm512_setzero_ps();
            }
        }
    } else {
        for (int i = 0; i < MR; ++i) {
            acc[i][0] = _mm512_loadu_ps(c0 + i * 16);
            if constexpr (NC == 2) {
                acc[i][1] = _mm512_loadu_ps(c1 + i * 16);
            }
        }
    }

    for (int kk = 0; kk < kcnt; ++kk) {
        const float* a_kt =
                a_blk_f32 + static_cast<size_t>(kk) * 1024 + r0 * 32;
        const size_t b_off = static_cast<size_t>(kt0 + kk) * 512;
        const float* bk0 = b0 + b_off;
        const float* bk1 = (NC == 2) ? (b1 + b_off) : nullptr;
        for (int k = 0; k < 32; ++k) {
            __m512 vb0 = _mm512_loadu_ps(bk0 + k * 16);
            __m512 vb1;
            if constexpr (NC == 2) {
                vb1 = _mm512_loadu_ps(bk1 + k * 16);
            }
            for (int i = 0; i < MR; ++i) {
                __m512 va = _mm512_set1_ps(a_kt[i * 32 + k]);
                acc[i][0] = _mm512_fmadd_ps(va, vb0, acc[i][0]);
                if constexpr (NC == 2) {
                    acc[i][1] = _mm512_fmadd_ps(va, vb1, acc[i][1]);
                }
            }
        }
    }

    for (int i = 0; i < MR; ++i) {
        _mm512_storeu_ps(c0 + i * 16, acc[i][0]);
        if constexpr (NC == 2) {
            _mm512_storeu_ps(c1 + i * 16, acc[i][1]);
        }
    }
}

template <int NC>
inline void fp32_run_rows(
        int m_rows,
        const float* a_blk_f32,
        const float* b0,
        const float* b1,
        int kt0,
        int kcnt,
        bool first_k,
        float* c0,
        float* c1) {
    constexpr int kMr = (NC == 2) ? 8 : 16;
    int r = 0;
    for (; r + kMr <= m_rows; r += kMr) {
        fp32_block_kernel<kMr, NC>(
                a_blk_f32,
                r,
                b0,
                b1,
                kt0,
                kcnt,
                first_k,
                c0 + r * 16,
                (NC == 2) ? (c1 + r * 16) : nullptr);
    }
    const int rem = m_rows - r;
    if (rem == 0) {
        return;
    }
    float* cr0 = c0 + r * 16;
    float* cr1 = (NC == 2) ? (c1 + r * 16) : nullptr;
    if constexpr (NC == 1) {
        if (rem >= 8) {
            fp32_block_kernel<8, 1>(
                    a_blk_f32,
                    r,
                    b0,
                    nullptr,
                    kt0,
                    kcnt,
                    first_k,
                    cr0,
                    nullptr);
            r += 8;
            cr0 += 8 * 16;
        }
    }
    switch (m_rows - r) {
        case 0:
            break;
        case 1:
            fp32_block_kernel<1, NC>(
                    a_blk_f32, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 2:
            fp32_block_kernel<2, NC>(
                    a_blk_f32, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 3:
            fp32_block_kernel<3, NC>(
                    a_blk_f32, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 4:
            fp32_block_kernel<4, NC>(
                    a_blk_f32, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 5:
            fp32_block_kernel<5, NC>(
                    a_blk_f32, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        case 6:
            fp32_block_kernel<6, NC>(
                    a_blk_f32, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
        default:
            fp32_block_kernel<7, NC>(
                    a_blk_f32, r, b0, b1, kt0, kcnt, first_k, cr0, cr1);
            break;
    }
}

void scan_list_pq8_avx512_upcast_fma(
        bool is_fp16,
        const uint8_t* codes,
        size_t list_len,
        int m,
        int dsub,
        int d_pad,
        const uint16_t* cb_lowp,
        int b_l,
        const uint16_t* const* q_ptrs,
        const float* offs,
        float* const* out_ptrs,
        Pq8DecodeGemmScratch& scratch) {
    const int n_kt = d_pad / 32;
    const int n_nt = (b_l + 15) / 16;
    const size_t b_nt_elems = static_cast<size_t>(n_kt) * 512;

    scratch.b_fp32.resize(static_cast<size_t>(n_nt) * b_nt_elems);
    float* b_fp32 = scratch.b_fp32.data();
    pack_lowp_queries_to_fp32_panel(is_fp16, b_l, n_kt, q_ptrs, b_fp32);

    constexpr int kKBlk = 4;
    alignas(64) uint16_t a_tmp[32 * 32];
    alignas(64) float a_blk_f32[kKBlk * 32 * 32];
    scratch.c_acc.resize(static_cast<size_t>(n_nt) * 512);
    float* c_acc = scratch.c_acc.data();

    for (size_t i0 = 0; i0 < list_len; i0 += 32) {
        const int m_rows =
                static_cast<int>(std::min<size_t>(32, list_len - i0));
        const bool two_m = (m_rows > 16);
        const uint8_t* codes_base = codes + i0 * m;

        if (m_rows < 32) {
            for (int nt = 0; nt < n_nt; ++nt) {
                float* ct = c_acc + static_cast<size_t>(nt) * 512;
                std::memset(
                        ct + m_rows * 16,
                        0,
                        static_cast<size_t>(32 - m_rows) * 16 * sizeof(float));
            }
        }

        for (int kt0 = 0; kt0 < n_kt; kt0 += kKBlk) {
            const int kcnt = std::min(kKBlk, n_kt - kt0);
            for (int kk = 0; kk < kcnt; ++kk) {
                decode_kt_slice(
                        codes_base, m_rows, m, dsub, kt0 + kk, cb_lowp, a_tmp);
                float* dst_f = a_blk_f32 + static_cast<size_t>(kk) * 1024;
                for (int r = 0; r < m_rows; ++r) {
                    const uint16_t* src = a_tmp + r * 32;
                    float* dst = dst_f + r * 32;
                    __m256i h0 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(src));
                    __m256i h1 = _mm256_loadu_si256(
                            reinterpret_cast<const __m256i*>(src + 16));
                    _mm512_storeu_ps(dst, upcast_16_lowp_to_f32(is_fp16, h0));
                    _mm512_storeu_ps(
                            dst + 16, upcast_16_lowp_to_f32(is_fp16, h1));
                }
            }

            const bool first_k = (kt0 == 0);
            for (int nt = 0; nt < n_nt; nt += 2) {
                const bool has_nt1 = (nt + 1 < n_nt);
                const float* b0 = b_fp32 + static_cast<size_t>(nt) * b_nt_elems;
                float* c0 = c_acc + static_cast<size_t>(nt) * 512;
                if (has_nt1) {
                    const float* b1 = b0 + b_nt_elems;
                    float* c1 = c0 + 512;
                    fp32_run_rows<2>(
                            m_rows,
                            a_blk_f32,
                            b0,
                            b1,
                            kt0,
                            kcnt,
                            first_k,
                            c0,
                            c1);
                } else {
                    fp32_run_rows<1>(
                            m_rows,
                            a_blk_f32,
                            b0,
                            nullptr,
                            kt0,
                            kcnt,
                            first_k,
                            c0,
                            nullptr);
                }
            }
        }

        const int rows0 = std::min(16, m_rows);
        const int rows1 = m_rows - 16;
        for (int nt = 0; nt < n_nt; ++nt) {
            const int col0 = nt * 16;
            const int cols = std::min(16, b_l - col0);
            const float* c_top = c_acc + static_cast<size_t>(nt) * 512;
            store_c_tile_transposed(
                    c_top, rows0, cols, i0, offs + col0, out_ptrs + col0);
            if (two_m) {
                store_c_tile_transposed(
                        c_top + 256,
                        rows1,
                        cols,
                        i0 + 16,
                        offs + col0,
                        out_ptrs + col0);
            }
        }
    }
}

} // namespace

void convert_queries_to_lowp_avx512(
        bool is_fp16,
        size_t n,
        size_t d,
        size_t d_pad,
        const float* queries_fp32,
        uint16_t* q_lowp) {
    const __m512i one = _mm512_set1_epi32(1);
    const __m512i bias_base = _mm512_set1_epi32(0x7FFF);
    const __m512i qnan_bit = _mm512_set1_epi32(0x0040);

#pragma omp parallel for schedule(static) if (n >= 4)
    for (int64_t q = 0; q < static_cast<int64_t>(n); ++q) {
        const float* src = queries_fp32 + static_cast<size_t>(q) * d;
        uint16_t* dst = q_lowp + static_cast<size_t>(q) * d_pad;
        size_t j = 0;
        if (is_fp16) {
            for (; j + 16 <= d; j += 16) {
                __m512 vf = _mm512_loadu_ps(src + j);
                __m256i vh = _mm512_cvtps_ph(
                        vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j), vh);
            }
            for (; j < d; ++j) {
                __m128 vf = _mm_set_ss(src[j]);
                __m128i vh = _mm_cvtps_ph(
                        vf, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                dst[j] = static_cast<uint16_t>(_mm_extract_epi16(vh, 0));
            }
        } else {
            for (; j + 16 <= d; j += 16) {
                __m512 vf = _mm512_loadu_ps(src + j);
                __m512i u = _mm512_castps_si512(vf);
                __mmask16 is_nan = _mm512_cmp_ps_mask(vf, vf, _CMP_UNORD_Q);
                __m512i lsb = _mm512_and_si512(_mm512_srli_epi32(u, 16), one);
                __m512i bias = _mm512_add_epi32(bias_base, lsb);
                __m512i rounded =
                        _mm512_srli_epi32(_mm512_add_epi32(u, bias), 16);
                __m512i nan_bf16 =
                        _mm512_or_si512(_mm512_srli_epi32(u, 16), qnan_bit);
                __m512i res32 =
                        _mm512_mask_blend_epi32(is_nan, rounded, nan_bf16);
                __m256i res16 = _mm512_cvtepi32_epi16(res32);
                _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst + j), res16);
            }
            for (; j < d; ++j) {
                dst[j] = pq8_f32_to_bf16_rne(src[j]);
            }
        }
        for (size_t p = d; p < d_pad; ++p) {
            dst[p] = 0;
        }
    }
}

void scan_list_pq8_avx512(
        bool is_fp16,
        bool use_avx512_bf16_dp,
        const uint8_t* codes,
        size_t list_len,
        int m,
        int dsub,
        int d_pad,
        const uint16_t* cb_lowp,
        int b_l,
        const uint16_t* const* q_ptrs,
        const float* offs,
        float* const* out_ptrs,
        Pq8DecodeGemmScratch& scratch) {
    if (list_len == 0 || b_l == 0) {
        return;
    }
#if FAISS_PQ8_AVX512_BF16_COMPILED
    if (!is_fp16 && use_avx512_bf16_dp) {
        scan_list_pq8_avx512_bf16_dp(
                codes,
                list_len,
                m,
                dsub,
                d_pad,
                cb_lowp,
                b_l,
                q_ptrs,
                offs,
                out_ptrs,
                scratch);
        return;
    }
#else
    (void)use_avx512_bf16_dp;
#endif
    scan_list_pq8_avx512_upcast_fma(
            is_fp16,
            codes,
            list_len,
            m,
            dsub,
            d_pad,
            cb_lowp,
            b_l,
            q_ptrs,
            offs,
            out_ptrs,
            scratch);
}

} // namespace pq_code_distance
} // namespace faiss
