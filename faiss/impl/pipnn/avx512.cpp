/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/pipnn/simd_kernels.h>
#include <faiss/impl/pipnn/topk_impl.h>

#include <immintrin.h>

#include <algorithm>

namespace faiss {
namespace pipnn {

namespace {

constexpr size_t MR = 12; // rows per tile
constexpr size_t NR = 32; // columns per tile: two 16-float registers

__mmask16 lane_mask(size_t n) {
    return __mmask16(n >= 16 ? 0xFFFF : (1u << n) - 1);
}

/// Transposes the 16 x 16 block r[0..16) in place: r[i][j] <- r[j][i].
void transpose16(__m512 r[16]) {
    __m512 t[16];
    for (int i = 0; i < 16; i += 2) {
        t[i] = _mm512_unpacklo_ps(r[i], r[i + 1]);
        t[i + 1] = _mm512_unpackhi_ps(r[i], r[i + 1]);
    }
    for (int i = 0; i < 16; i += 4) {
        const __m512d a = _mm512_castps_pd(t[i]),
                      b = _mm512_castps_pd(t[i + 2]);
        const __m512d c = _mm512_castps_pd(t[i + 1]),
                      e = _mm512_castps_pd(t[i + 3]);
        r[i] = _mm512_castpd_ps(_mm512_unpacklo_pd(a, b));
        r[i + 1] = _mm512_castpd_ps(_mm512_unpackhi_pd(a, b));
        r[i + 2] = _mm512_castpd_ps(_mm512_unpacklo_pd(c, e));
        r[i + 3] = _mm512_castpd_ps(_mm512_unpackhi_pd(c, e));
    }
    for (int i = 0; i < 16; i += 8) {
        for (int j = 0; j < 4; j++) {
            t[i + j] = _mm512_shuffle_f32x4(r[i + j], r[i + j + 4], 0x88);
            t[i + j + 4] = _mm512_shuffle_f32x4(r[i + j], r[i + j + 4], 0xdd);
        }
    }
    for (int j = 0; j < 8; j++) {
        r[j] = _mm512_shuffle_f32x4(t[j], t[j + 8], 0x88);
        r[j + 8] = _mm512_shuffle_f32x4(t[j], t[j + 8], 0xdd);
    }
}

/// panel[k * NR + j] = B[j * K + k] for the rows j < nj, else 0.
void pack_panel(const float* B, size_t nj, size_t K, float* panel) {
    for (size_t h = 0; h < NR; h += 16) {
        for (size_t k0 = 0; k0 < K; k0 += 16) {
            const __mmask16 km = lane_mask(K - k0);
            __m512 r[16];
            for (size_t j = 0; j < 16; j++) {
                r[j] = h + j < nj
                        ? _mm512_maskz_loadu_ps(km, B + (h + j) * K + k0)
                        : _mm512_setzero_ps();
            }
            transpose16(r);
            const size_t nk = std::min<size_t>(K - k0, 16);
            for (size_t k = 0; k < nk; k++) {
                _mm512_storeu_ps(panel + (k0 + k) * NR + h, r[k]);
            }
        }
    }
}

/// Dot products of the rows A[i0 + r] (r < R) with the 32 panel columns,
/// passed to ep(i0 + r, columns 0-15, columns 16-31).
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
    __m512 acc0[R], acc1[R];
    for (int r = 0; r < R; r++) {
        acc0[r] = _mm512_setzero_ps();
        acc1[r] = _mm512_setzero_ps();
    }
    // Unrolling k doubles the live registers and spills the accumulators.
#if defined(__clang__)
#pragma clang loop unroll(disable)
#endif
    for (size_t k = 0; k < K; k++) {
        const __m512 b0 = _mm512_loadu_ps(panel + k * NR);
        const __m512 b1 = _mm512_loadu_ps(panel + k * NR + 16);
        for (int r = 0; r < R; r++) {
            const __m512 av = _mm512_set1_ps(a[r][k]);
            acc0[r] = _mm512_fmadd_ps(av, b0, acc0[r]);
            acc1[r] = _mm512_fmadd_ps(av, b1, acc1[r]);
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
    for (; i + 4 <= M; i += 4) {
        tile<4>(A, i, K, panel, ep);
    }
    for (; i < M; i++) {
        tile<1>(A, i, K, panel, ep);
    }
}

__m512 nan_to_inf(__m512 v) {
    return _mm512_mask_blend_ps(
            _mm512_cmp_ps_mask(v, v, _CMP_UNORD_Q), v, _mm512_set1_ps(kInf));
}

/// Offers the 16 distances v of point i to columns [jb, jb + 16) in both
/// directions; valid masks the pairs to consider. <= lets +inf fill empty
/// slots; topk_insert decides ties.
void offer_pairs(TopK& t, size_t i, size_t jb, __m512 v, __mmask16 valid) {
    __mmask16 col = _mm512_mask_cmp_ps_mask(
            valid, v, _mm512_maskz_loadu_ps(valid, t.thr + jb), _CMP_LE_OQ);
    __mmask16 row = _mm512_mask_cmp_ps_mask(
            valid, v, _mm512_set1_ps(t.thr[i]), _CMP_LE_OQ);
    if ((col | row) == 0) {
        return;
    }
    alignas(64) float v16[16];
    _mm512_store_ps(v16, v);
    for (; col; col &= col - 1) {
        const int b = __builtin_ctz(col);
        t.insert(jb + b, v16[b], int32_t(i));
    }
    for (; row; row &= row - 1) {
        const int b = __builtin_ctz(row);
        t.insert(i, v16[b], int32_t(jb + b));
    }
}

} // namespace

template <>
void leaf_knn<SIMDLevel::AVX512>(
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
    auto distances = [&](__m512 g, __m512 ni, __m512 nj_norms) {
        if (is_l2) {
            const __m512 v = _mm512_fnmadd_ps(
                    _mm512_set1_ps(2), g, _mm512_add_ps(ni, nj_norms));
            return _mm512_max_ps(nan_to_inf(v), _mm512_setzero_ps());
        }
        return nan_to_inf(_mm512_sub_ps(_mm512_setzero_ps(), g));
    };
    for (size_t j0 = 0; j0 < s; j0 += NR) {
        const size_t nj = std::min(NR, s - j0);
        pack_panel(X + j0 * d, nj, d, panel);
        const __m512 nrm0 = is_l2
                ? _mm512_maskz_loadu_ps(lane_mask(nj), norms + j0)
                : _mm512_setzero_ps();
        const __m512 nrm1 = is_l2 && nj > 16
                ? _mm512_maskz_loadu_ps(lane_mask(nj - 16), norms + j0 + 16)
                : _mm512_setzero_ps();
        // pairs j < i
        tile_rows(X, j0 + 1, s, d, panel, [&](size_t i, __m512 g0, __m512 g1) {
            const __m512 ni = _mm512_set1_ps(is_l2 ? norms[i] : 0);
            offer_pairs(t, i, j0, distances(g0, ni, nrm0), lane_mask(i - j0));
            if (i > j0 + 16) {
                offer_pairs(
                        t,
                        i,
                        j0 + 16,
                        distances(g1, ni, nrm1),
                        lane_mask(i - j0 - 16));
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
void stripe_assign<SIMDLevel::AVX512>(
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
    auto offer_row = [&](size_t i, size_t jb, __m512 v, __mmask16 m) {
        __mmask16 hit = _mm512_mask_cmp_ps_mask(
                m, v, _mm512_set1_ps(t.thr[i]), _CMP_LE_OQ);
        if (hit == 0) {
            return;
        }
        alignas(64) float v16[16];
        _mm512_store_ps(v16, v);
        for (; hit; hit &= hit - 1) {
            const int c = __builtin_ctz(hit);
            t.insert(i, v16[c], int32_t(jb + c));
        }
    };
    for (size_t j0 = 0; j0 < L; j0 += NR) {
        const size_t nj = std::min(NR, L - j0);
        pack_panel(leaders + j0 * d, nj, d, panel);
        const __mmask16 m0 = lane_mask(nj);
        const __mmask16 m1 = lane_mask(nj > 16 ? nj - 16 : 0);
        const __m512 a0 = _mm512_maskz_loadu_ps(m0, a + j0);
        const __m512 b0 = _mm512_maskz_loadu_ps(m0, b + j0);
        const __m512 a1 = _mm512_maskz_loadu_ps(m1, a + j0 + 16);
        const __m512 b1 = _mm512_maskz_loadu_ps(m1, b + j0 + 16);
        tile_rows(P, 0, S, d, panel, [&](size_t i, __m512 g0, __m512 g1) {
            offer_row(i, j0, nan_to_inf(_mm512_fmadd_ps(b0, g0, a0)), m0);
            offer_row(i, j0 + 16, nan_to_inf(_mm512_fmadd_ps(b1, g1, a1)), m1);
        });
    }
    for (size_t i = 0; i < S * f; i++) {
        out[i] = uint16_t(I[i]);
    }
}

namespace {

/// Sketches of R rows sharing the hyperplane loads.
template <int R>
void sketch_tile(const float* x, size_t d, const float* ht, float* out) {
    __m512 acc[R][4];
    for (int r = 0; r < R; r++) {
        for (int u = 0; u < 4; u++) {
            acc[r][u] = _mm512_setzero_ps();
        }
    }
    size_t j = 0;
    for (; j + 4 <= d; j += 4) {
        for (int u = 0; u < 4; u++) {
            const __m512 h = _mm512_loadu_ps(ht + (j + u) * 16);
            for (int r = 0; r < R; r++) {
                acc[r][u] = _mm512_fmadd_ps(
                        _mm512_set1_ps(x[r * d + j + u]), h, acc[r][u]);
            }
        }
    }
    for (; j < d; j++) {
        const __m512 h = _mm512_loadu_ps(ht + j * 16);
        for (int r = 0; r < R; r++) {
            acc[r][0] =
                    _mm512_fmadd_ps(_mm512_set1_ps(x[r * d + j]), h, acc[r][0]);
        }
    }
    for (int r = 0; r < R; r++) {
        _mm512_storeu_ps(
                out + r * 16,
                _mm512_add_ps(
                        _mm512_add_ps(acc[r][0], acc[r][1]),
                        _mm512_add_ps(acc[r][2], acc[r][3])));
    }
}

} // namespace

template <>
void sketch_rows<SIMDLevel::AVX512>(
        const float* X,
        size_t n,
        size_t d,
        const float* ht,
        float* out) {
    size_t r = 0;
    for (; r + 2 <= n; r += 2) {
        sketch_tile<2>(X + r * d, d, ht, out + r * 16);
    }
    if (r < n) {
        sketch_tile<1>(X + r * d, d, ht, out + r * 16);
    }
}

} // namespace pipnn
} // namespace faiss
