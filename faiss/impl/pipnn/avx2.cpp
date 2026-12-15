/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/pipnn/simd_kernels.h>
#include <faiss/impl/pipnn/topk_impl.h>
#include <faiss/utils/transpose/transpose-avx2-inl.h>

#include <immintrin.h>

#include <algorithm>

namespace faiss {
namespace pipnn {

namespace {

constexpr size_t MR = 6;  // rows per tile
constexpr size_t NR = 16; // columns per tile: two 8-float registers

/// Lanes [0, n) of an 8-lane masked load.
__m256i lane_mask(size_t n) {
    return _mm256_cmpgt_epi32(
            _mm256_set1_epi32(int(n)),
            _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7));
}

unsigned lane_bits(size_t n) {
    return n >= 8 ? 0xFFu : (1u << n) - 1;
}

/// panel[k * NR + j] = B[j * K + k] for the rows j < nj, else 0.
void pack_panel(const float* B, size_t nj, size_t K, float* panel) {
    for (size_t h = 0; h < NR; h += 8) {
        for (size_t k0 = 0; k0 < K; k0 += 8) {
            const __m256i km = lane_mask(K - k0);
            __m256 r[8];
            for (size_t j = 0; j < 8; j++) {
                r[j] = h + j < nj ? _mm256_maskload_ps(B + (h + j) * K + k0, km)
                                  : _mm256_setzero_ps();
            }
            transpose_8x8(
                    r[0],
                    r[1],
                    r[2],
                    r[3],
                    r[4],
                    r[5],
                    r[6],
                    r[7],
                    r[0],
                    r[1],
                    r[2],
                    r[3],
                    r[4],
                    r[5],
                    r[6],
                    r[7]);
            const size_t nk = std::min<size_t>(K - k0, 8);
            for (size_t k = 0; k < nk; k++) {
                _mm256_storeu_ps(panel + (k0 + k) * NR + h, r[k]);
            }
        }
    }
}

/// Dot products of the rows A[i0 + r] (r < R) with the 16 panel columns,
/// passed to ep(i0 + r, columns 0-7, columns 8-15).
template <int R, class Epilogue>
void tile(
        const float* A,
        size_t i0,
        size_t K,
        const float* panel,
        Epilogue& ep) {
    const float* a[R];
    for (int r = 0; r < R; r++) {
        a[r] = A + (i0 + r) * K;
    }
    __m256 acc0[R], acc1[R];
    for (int r = 0; r < R; r++) {
        acc0[r] = _mm256_setzero_ps();
        acc1[r] = _mm256_setzero_ps();
    }
    // Unrolling k doubles the live registers and spills the accumulators.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (size_t k = 0; k < K; k++) {
        const __m256 b0 = _mm256_loadu_ps(panel + k * NR);
        const __m256 b1 = _mm256_loadu_ps(panel + k * NR + 8);
        for (int r = 0; r < R; r++) {
            const __m256 av = _mm256_broadcast_ss(a[r] + k);
            acc0[r] = _mm256_fmadd_ps(av, b0, acc0[r]);
            acc1[r] = _mm256_fmadd_ps(av, b1, acc1[r]);
        }
    }
    for (int r = 0; r < R; r++) {
        ep(i0 + r, acc0[r], acc1[r]);
    }
}

/// All tiles of rows [i, M) against one panel.
template <class Epilogue>
void tile_rows(
        const float* A,
        size_t i,
        size_t M,
        size_t K,
        const float* panel,
        Epilogue ep) {
    for (; i + MR <= M; i += MR) {
        tile<MR>(A, i, K, panel, ep);
    }
    for (; i + 2 <= M; i += 2) {
        tile<2>(A, i, K, panel, ep);
    }
    for (; i < M; i++) {
        tile<1>(A, i, K, panel, ep);
    }
}

__m256 nan_to_inf(__m256 v) {
    return _mm256_blendv_ps(
            v, _mm256_set1_ps(kInf), _mm256_cmp_ps(v, v, _CMP_UNORD_Q));
}

unsigned le_bits(__m256 v, __m256 t) {
    return _mm256_movemask_ps(_mm256_cmp_ps(v, t, _CMP_LE_OQ));
}

/// Offers the distances v of point i to the first n columns from jb in both
/// directions. <= lets +inf fill empty slots; topk_insert decides ties.
void offer_pairs(TopK& t, size_t i, size_t jb, __m256 v, size_t n) {
    const unsigned valid = lane_bits(n);
    unsigned col =
            le_bits(v, _mm256_maskload_ps(t.thr + jb, lane_mask(n))) & valid;
    unsigned row = le_bits(v, _mm256_set1_ps(t.thr[i])) & valid;
    if ((col | row) == 0) {
        return;
    }
    alignas(32) float v8[8];
    _mm256_store_ps(v8, v);
    for (; col; col &= col - 1) {
        const int b = __builtin_ctz(col);
        t.insert(jb + b, v8[b], int32_t(i));
    }
    for (; row; row &= row - 1) {
        const int b = __builtin_ctz(row);
        t.insert(i, v8[b], int32_t(jb + b));
    }
}

} // namespace

template <>
void leaf_knn<SIMDLevel::AVX2>(
        const float* X,
        const float* norms,
        size_t s,
        size_t d,
        bool is_l2,
        size_t k,
        float*,
        int32_t* nn_idx,
        float* nn_dist) {
    thread_local Scratch<float> panel_buf, thr_buf;
    float* panel = panel_buf.get(d * NR);
    TopK t(s, k, nn_dist, nn_idx, thr_buf.get(s));
    auto distances = [&](__m256 g, __m256 ni, __m256 nj_norms) {
        if (is_l2) {
            const __m256 v = _mm256_fnmadd_ps(
                    _mm256_set1_ps(2), g, _mm256_add_ps(ni, nj_norms));
            return _mm256_max_ps(nan_to_inf(v), _mm256_setzero_ps());
        }
        return nan_to_inf(_mm256_sub_ps(_mm256_setzero_ps(), g));
    };
    for (size_t j0 = 0; j0 < s; j0 += NR) {
        const size_t nj = std::min(NR, s - j0);
        pack_panel(X + j0 * d, nj, d, panel);
        const __m256 nrm0 = is_l2
                ? _mm256_maskload_ps(norms + j0, lane_mask(nj))
                : _mm256_setzero_ps();
        const __m256 nrm1 = is_l2 && nj > 8
                ? _mm256_maskload_ps(norms + j0 + 8, lane_mask(nj - 8))
                : _mm256_setzero_ps();
        // pairs j < i
        tile_rows(X, j0 + 1, s, d, panel, [&](size_t i, __m256 g0, __m256 g1) {
            const __m256 ni = _mm256_set1_ps(is_l2 ? norms[i] : 0.0f);
            offer_pairs(t, i, j0, distances(g0, ni, nrm0), i - j0);
            if (i > j0 + 8) {
                offer_pairs(t, i, j0 + 8, distances(g1, ni, nrm1), i - j0 - 8);
            }
        });
    }
    for (size_t p = 0; p < s * k; p++) {
        if (nn_idx[p] == kEmpty) {
            nn_idx[p] = -1;
        }
    }
}

template <>
void stripe_assign<SIMDLevel::AVX2>(
        const float* P,
        size_t S,
        const float* leaders,
        size_t L,
        size_t d,
        const float* a,
        const float* b,
        size_t f,
        float*,
        uint16_t* out) {
    thread_local Scratch<float> panel_buf, thr_buf, D_buf;
    thread_local Scratch<int32_t> I_buf;
    float* panel = panel_buf.get(d * NR);
    int32_t* I = I_buf.get(S * f);
    TopK t(S, f, D_buf.get(S * f), I, thr_buf.get(S));
    auto offer_row = [&](size_t i, size_t jb, __m256 v, size_t n) {
        unsigned hit = le_bits(v, _mm256_set1_ps(t.thr[i])) & lane_bits(n);
        if (hit == 0) {
            return;
        }
        alignas(32) float v8[8];
        _mm256_store_ps(v8, v);
        for (; hit; hit &= hit - 1) {
            const int c = __builtin_ctz(hit);
            t.insert(i, v8[c], int32_t(jb + c));
        }
    };
    for (size_t j0 = 0; j0 < L; j0 += NR) {
        const size_t nj = std::min(NR, L - j0);
        pack_panel(leaders + j0 * d, nj, d, panel);
        const size_t n1 = nj > 8 ? nj - 8 : 0;
        const __m256 a0 = _mm256_maskload_ps(a + j0, lane_mask(nj));
        const __m256 b0 = _mm256_maskload_ps(b + j0, lane_mask(nj));
        const __m256 a1 = _mm256_maskload_ps(a + j0 + 8, lane_mask(n1));
        const __m256 b1 = _mm256_maskload_ps(b + j0 + 8, lane_mask(n1));
        tile_rows(P, 0, S, d, panel, [&](size_t i, __m256 g0, __m256 g1) {
            offer_row(i, j0, nan_to_inf(_mm256_fmadd_ps(b0, g0, a0)), nj);
            offer_row(i, j0 + 8, nan_to_inf(_mm256_fmadd_ps(b1, g1, a1)), n1);
        });
    }
    for (size_t i = 0; i < S * f; i++) {
        out[i] = uint16_t(I[i]);
    }
}

template <>
void sketch_rows<SIMDLevel::AVX2>(
        const float* X,
        size_t n,
        size_t d,
        const float* ht,
        float* out) {
    // One row at a time: two rows need 16 accumulators of the 16 registers.
    for (size_t r = 0; r < n; r++) {
        const float* x = X + r * d;
        __m256 lo[4], hi[4];
        for (int u = 0; u < 4; u++) {
            lo[u] = _mm256_setzero_ps();
            hi[u] = _mm256_setzero_ps();
        }
        size_t j = 0;
        for (; j + 4 <= d; j += 4) {
            for (int u = 0; u < 4; u++) {
                const __m256 xj = _mm256_set1_ps(x[j + u]);
                const float* h = ht + (j + u) * 16;
                lo[u] = _mm256_fmadd_ps(xj, _mm256_loadu_ps(h), lo[u]);
                hi[u] = _mm256_fmadd_ps(xj, _mm256_loadu_ps(h + 8), hi[u]);
            }
        }
        for (; j < d; j++) {
            const __m256 xj = _mm256_set1_ps(x[j]);
            lo[0] = _mm256_fmadd_ps(xj, _mm256_loadu_ps(ht + j * 16), lo[0]);
            hi[0] = _mm256_fmadd_ps(
                    xj, _mm256_loadu_ps(ht + j * 16 + 8), hi[0]);
        }
        _mm256_storeu_ps(
                out + r * 16,
                _mm256_add_ps(
                        _mm256_add_ps(lo[0], lo[1]),
                        _mm256_add_ps(lo[2], lo[3])));
        _mm256_storeu_ps(
                out + r * 16 + 8,
                _mm256_add_ps(
                        _mm256_add_ps(hi[0], hi[1]),
                        _mm256_add_ps(hi[2], hi[3])));
    }
}

} // namespace pipnn
} // namespace faiss
