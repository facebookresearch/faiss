/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Intel AMX-BF16 online-decode GEMM scan kernel for
// IndexIVFPQ::decode_gemm_mode. Compiled with its own -mavx512f -mavx512bw
// -mavx512vl -mamx-tile -mamx-bf16 flags in CMakeLists.txt; runtime CPUID and
// Linux XTILEDATA permission are checked in pq8_decode_gemm.cpp before calling
// into this TU.

#include <faiss/impl/pq_code_distance/pq8_decode_common.h>
#include <faiss/impl/pq_code_distance/pq8_decode_gemm.h>

#include <immintrin.h>

#include <algorithm>
#include <cstring>

namespace faiss {
namespace pq_code_distance {

void scan_list_pq8_amx_bf16(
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
    using detail::decode_kt_slice;
    using detail::load_16x64_tile_cfg;
    using detail::pack_queries_to_vnni;
    using detail::store_c_tile_transposed;

    if (list_len == 0 || b_l == 0) {
        return;
    }

    const int n_kt = d_pad / 32;
    const int n_nt = (b_l + 15) / 16;
    const size_t b_nt_elems = static_cast<size_t>(n_kt) * 512;

    scratch.b_vnni.resize(static_cast<size_t>(n_nt) * b_nt_elems);
    uint16_t* b_vnni = scratch.b_vnni.data();
    pack_queries_to_vnni(b_l, n_kt, q_ptrs, b_vnni);

    // Path 1: b_l <= 32 (at most 2 N-tiles). Accumulate across all n_kt
    // dimension slices directly inside AMX tile registers tmm4..tmm7 with
    // zero intermediate C memory traffic.
    if (n_nt <= 2) {
        alignas(64) uint16_t a_kt[32 * 32];
        alignas(64) float c00[256];
        alignas(64) float c01[256];
        alignas(64) float c10[256];
        alignas(64) float c11[256];

        const uint16_t* b0 = b_vnni;
        const uint16_t* b1 = (n_nt == 2) ? (b_vnni + b_nt_elems) : nullptr;
        const int cols0 = std::min(16, b_l);
        const int cols1 = (n_nt == 2) ? (b_l - 16) : 0;

        load_16x64_tile_cfg();

        for (size_t i0 = 0; i0 < list_len; i0 += 32) {
            const int m_rows =
                    static_cast<int>(std::min<size_t>(32, list_len - i0));
            const bool two_m = (m_rows > 16);
            const uint8_t* codes_base = codes + i0 * m;

            _tile_zero(4);
            if (n_nt == 2) {
                _tile_zero(5);
            }
            if (two_m) {
                _tile_zero(6);
                if (n_nt == 2) {
                    _tile_zero(7);
                }
            }

            for (int kt = 0; kt < n_kt; ++kt) {
                if (m_rows < 32) {
                    std::memset(
                            a_kt + m_rows * 32,
                            0,
                            static_cast<size_t>(32 - m_rows) * 64);
                }
                decode_kt_slice(codes_base, m_rows, m, dsub, kt, cb_bf16, a_kt);

                _tile_loadd(0, a_kt, 64);
                _tile_loadd(2, b0 + static_cast<size_t>(kt) * 512, 64);
                _tile_dpbf16ps(4, 0, 2);

                if (n_nt == 2) {
                    _tile_loadd(3, b1 + static_cast<size_t>(kt) * 512, 64);
                    _tile_dpbf16ps(5, 0, 3);
                }

                if (two_m) {
                    _tile_loadd(1, a_kt + 16 * 32, 64);
                    _tile_dpbf16ps(6, 1, 2);
                    if (n_nt == 2) {
                        _tile_dpbf16ps(7, 1, 3);
                    }
                }
            }

            const int rows0 = std::min(16, m_rows);
            _tile_stored(4, c00, 64);
            store_c_tile_transposed(c00, rows0, cols0, i0, offs, out_ptrs);
            if (n_nt == 2) {
                _tile_stored(5, c01, 64);
                store_c_tile_transposed(
                        c01, rows0, cols1, i0, offs + 16, out_ptrs + 16);
            }
            if (two_m) {
                const int rows1 = m_rows - 16;
                _tile_stored(6, c10, 64);
                store_c_tile_transposed(
                        c10, rows1, cols0, i0 + 16, offs, out_ptrs);
                if (n_nt == 2) {
                    _tile_stored(7, c11, 64);
                    store_c_tile_transposed(
                            c11,
                            rows1,
                            cols1,
                            i0 + 16,
                            offs + 16,
                            out_ptrs + 16);
                }
            }
        }
        _tile_release();
        return;
    }

    // Path 2: b_l > 32. Decode kKBlk = 8 slices (256 dims, 16 KiB in L1d)
    // once and reuse across all N-tile query pairs without re-decoding.
    constexpr int kKBlk = 8;
    alignas(64) uint16_t a_blk[kKBlk * 32 * 32];
    scratch.c_acc.resize(static_cast<size_t>(n_nt) * 512);
    float* c_acc = scratch.c_acc.data();

    load_16x64_tile_cfg();

    for (size_t i0 = 0; i0 < list_len; i0 += 32) {
        const int m_rows =
                static_cast<int>(std::min<size_t>(32, list_len - i0));
        const bool two_m = (m_rows > 16);
        const uint8_t* codes_base = codes + i0 * m;

        for (int kt0 = 0; kt0 < n_kt; kt0 += kKBlk) {
            const int kcnt = std::min(kKBlk, n_kt - kt0);
            for (int kk = 0; kk < kcnt; ++kk) {
                uint16_t* a_kt = a_blk + static_cast<size_t>(kk) * 1024;
                if (m_rows < 32) {
                    std::memset(
                            a_kt + m_rows * 32,
                            0,
                            static_cast<size_t>(32 - m_rows) * 64);
                }
                decode_kt_slice(
                        codes_base, m_rows, m, dsub, kt0 + kk, cb_bf16, a_kt);
            }

            for (int nt = 0; nt < n_nt; nt += 2) {
                const bool has_nt1 = (nt + 1 < n_nt);
                const uint16_t* b0 =
                        b_vnni + static_cast<size_t>(nt) * b_nt_elems;
                const uint16_t* b1 = has_nt1 ? (b0 + b_nt_elems) : nullptr;
                float* c0_top = c_acc + static_cast<size_t>(nt) * 512;
                float* c0_bot = c0_top + 256;
                float* c1_top = has_nt1 ? (c0_top + 512) : nullptr;
                float* c1_bot = has_nt1 ? (c1_top + 256) : nullptr;

                if (kt0 == 0) {
                    _tile_zero(4);
                    if (has_nt1) {
                        _tile_zero(5);
                    }
                    if (two_m) {
                        _tile_zero(6);
                        if (has_nt1) {
                            _tile_zero(7);
                        }
                    }
                } else {
                    _tile_loadd(4, c0_top, 64);
                    if (has_nt1) {
                        _tile_loadd(5, c1_top, 64);
                    }
                    if (two_m) {
                        _tile_loadd(6, c0_bot, 64);
                        if (has_nt1) {
                            _tile_loadd(7, c1_bot, 64);
                        }
                    }
                }

                for (int kk = 0; kk < kcnt; ++kk) {
                    const uint16_t* a_kt =
                            a_blk + static_cast<size_t>(kk) * 1024;
                    const size_t b_off = static_cast<size_t>(kt0 + kk) * 512;

                    _tile_loadd(0, a_kt, 64);
                    _tile_loadd(2, b0 + b_off, 64);
                    _tile_dpbf16ps(4, 0, 2);

                    if (has_nt1) {
                        _tile_loadd(3, b1 + b_off, 64);
                        _tile_dpbf16ps(5, 0, 3);
                    }

                    if (two_m) {
                        _tile_loadd(1, a_kt + 16 * 32, 64);
                        _tile_dpbf16ps(6, 1, 2);
                        if (has_nt1) {
                            _tile_dpbf16ps(7, 1, 3);
                        }
                    }
                }

                _tile_stored(4, c0_top, 64);
                if (has_nt1) {
                    _tile_stored(5, c1_top, 64);
                }
                if (two_m) {
                    _tile_stored(6, c0_bot, 64);
                    if (has_nt1) {
                        _tile_stored(7, c1_bot, 64);
                    }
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
    _tile_release();
}

} // namespace pq_code_distance
} // namespace faiss
