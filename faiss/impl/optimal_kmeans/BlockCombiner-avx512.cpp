/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// AVX-512 kernels of the block engine (04_simd.md). Compiled with
// AVX-512 flags (FAISS_SIMD_AVX512_SRC) and -ffp-contract=off.
//
// One zmm register holds 16 floats: the 16 values below a node of the trees,
// or 16 accumulator entries. The 81 children (p, q) of a node are 6 rows of
// 16 lanes (ChildTable); a row gathers a[p], b[q] and acc[p | q] with
// permutexvar. Directed rounding uses the embedded rounding of AVX-512
// (_mm512_add_round_ps), which gives the same bounds as the TwoSum code of
// the generic kernels or tighter ones.

#include <faiss/impl/optimal_kmeans/BlockCombiner-inl.h>

#include <immintrin.h>

namespace faiss {
namespace optimal_kmeans {

namespace {

constexpr int kRD = _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC;
constexpr int kRU = _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC;
constexpr int kRN = _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC;

inline __m512i load_i(const int32_t* p) {
    return _mm512_load_si512(p);
}

inline __m512i load_i(const int64_t* p) {
    return _mm512_load_si512(p);
}

/// next float above x, for all lanes (-0 -> smallest positive, inf -> inf)
inline __m512 nextup_ps(__m512 x) {
    x = _mm512_add_ps(x, _mm512_setzero_ps()); // -0 -> +0
    __m512i b = _mm512_castps_si512(x);
    const __mmask16 neg = _mm512_movepi32_mask(b);
    const __mmask16 inf =
            _mm512_cmp_ps_mask(x, _mm512_set1_ps(kInf), _CMP_EQ_OQ);
    const __m512i one = _mm512_set1_epi32(1);
    b = _mm512_mask_add_epi32(b, __mmask16(~neg & ~inf), b, one);
    b = _mm512_mask_sub_epi32(b, neg, b, one);
    return _mm512_castsi512_ps(b);
}

/*********************************************************
 * 16 x 16 transposed reduction: red16(v)[j] = min (max) of the 16 lanes of
 * v[j], in 4 steps of permutex2var + min
 *********************************************************/

struct RedTables {
    alignas(64) int32_t i1[4][16];
    alignas(64) int32_t i2[4][16];
    RedTables() {
        for (int s = 0, w = 16; s < 4; s++, w /= 2) {
            const int G = 16 / w, h = w / 2;
            for (int i = 0; i < 16; i++) {
                const int g = i / h, o = i % h;
                if (g < G) {
                    i1[s][i] = g * w + o;
                    i2[s][i] = g * w + h + o;
                } else {
                    i1[s][i] = 16 + (g - G) * w + o;
                    i2[s][i] = 16 + (g - G) * w + h + o;
                }
            }
        }
    }
};

const RedTables& red_tables() {
    static const RedTables t;
    return t;
}

template <bool MAX>
inline __m512 red16(__m512* v) {
    const RedTables& R = red_tables();
    for (int s = 0, cnt = 16; s < 4; s++, cnt /= 2) {
        const __m512i a = load_i(R.i1[s]), b = load_i(R.i2[s]);
        for (int j = 0; j < cnt / 2; j++) {
            const __m512 x = _mm512_permutex2var_ps(v[2 * j], a, v[2 * j + 1]);
            const __m512 y = _mm512_permutex2var_ps(v[2 * j], b, v[2 * j + 1]);
            v[j] = MAX ? _mm512_max_ps(x, y) : _mm512_min_ps(x, y);
        }
    }
    return v[0];
}

/*********************************************************
 * Dense tile: the 81 candidates of 16 outputs in registers. A sorting
 * network of lexicographic minima, smallest split on ties.
 *********************************************************/

struct Cand16 {
    __m512 cost;
    __m512i split; // p (32-bit)
};

inline Cand16 mk16(
        __m512 in1,
        __m512 in2,
        __m512i left,
        __m512i right,
        __mmask16 active = 0xffff) {
    const __m512 a = _mm512_permutexvar_ps(left, in1);
    const __m512 b = _mm512_permutexvar_ps(right, in2);
    return {_mm512_mask_add_ps(_mm512_set1_ps(kInf), active, a, b), left};
}

inline Cand16 perm2(Cand16 a, Cand16 b, __m512i idx) {
    return {_mm512_permutex2var_ps(a.cost, idx, b.cost),
            _mm512_permutex2var_epi32(a.split, idx, b.split)};
}

inline Cand16 blend16(Cand16 dest, Cand16 src, __m512i idx, __mmask16 m) {
    return {_mm512_mask_permutexvar_ps(dest.cost, m, idx, src.cost),
            _mm512_mask_permutexvar_epi32(dest.split, m, idx, src.split)};
}

/// lexicographic min, a wins ties (a has the smaller splits)
inline Cand16 omin16(Cand16 a, Cand16 b, __mmask16 m = 0xffff) {
    const __mmask16 imp =
            _mm512_mask_cmp_ps_mask(m, b.cost, a.cost, _CMP_LT_OQ);
    return {_mm512_mask_min_ps(a.cost, m, b.cost, a.cost),
            _mm512_mask_mov_epi32(a.split, imp, b.split)};
}

#define S16 _mm512_setr_epi32
/// out[z] = lexicographic min over p subset of z of (a[p] + b[z ^ p], p)
inline Cand16 combo16(const float* cost1, const float* cost2) {
    const __m512 input1 = _mm512_loadu_ps(cost1);
    const __m512 input2 = _mm512_loadu_ps(cost2);
    const Cand16 c0 = {_mm512_set1_ps(kInf), _mm512_setzero_si512()};
    // clang-format off
    const Cand16 c1 = mk16(input1, input2, S16(0, 0, 1, 0, 2, 0, 1, 2, 3, 0, 4, 0, 1, 4, 5, 0),
                           S16(0, 1, 0, 2, 0, 3, 2, 1, 0, 4, 0, 5, 4, 1, 0, 6));
    const Cand16 c2 = mk16(input1, input2, S16(2, 4, 6, 0, 1, 2, 3, 4, 5, 6, 7, 0, 8, 0, 1, 8),
                           S16(4, 2, 0, 7, 6, 5, 4, 3, 2, 1, 0, 8, 0, 9, 8, 1));
    const Cand16 c3 = mk16(input1, input2, S16(9, 0, 2, 8, 10, 0, 1, 2, 3, 8, 9, 10, 11, 0, 4, 8),
                           S16(0, 10, 8, 2, 0, 11, 10, 9, 8, 3, 2, 1, 0, 12, 8, 4));
    const Cand16 c4 = mk16(input1, input2, S16(12, 0, 1, 4, 5, 8, 9, 12, 13, 0, 2, 4, 6, 8, 10, 12),
                           S16(0, 13, 12, 9, 8, 5, 4, 1, 0, 14, 12, 10, 8, 6, 4, 2));
    const Cand16 c5 = mk16(input1, input2, S16(14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14),
                           S16(0, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1));
    const Cand16 c6 = mk16(input1, input2, S16(15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
                           S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), 0x0001);
    Cand16 left1 = perm2(c0, c5, S16(15, 18, 20, 22, 24, 26, 28, 30, 7, 0, 0, 0, 11, 0, 0, 0));
    left1 = blend16(left1, c2, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 6, 8, 0, 0, 0, 0), 0x0e00);
    left1 = blend16(left1, c3, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 6, 8, 10), 0xe000);
    Cand16 right1 = perm2(c5, c2, S16(1, 3, 5, 7, 9, 11, 13, 15, 19, 21, 23, 25, 0, 0, 0, 0));
    right1 = blend16(right1, c3, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 5, 7, 9, 11), 0xf000);
    const Cand16 v1 = omin16(left1, right1);
    Cand16 left2 = perm2(v1, c0, S16(0, 2, 4, 6, 29, 0, 0, 0, 30, 0, 0, 0, 8, 10, 12, 14));
    left2 = blend16(left2, c4, S16(0, 0, 0, 0, 0, 2, 4, 6, 0, 10, 12, 14, 0, 0, 0, 0), 0x0ee0);
    Cand16 right2 = perm2(v1, c4, S16(1, 3, 5, 7, 17, 19, 21, 23, 25, 27, 29, 31, 9, 11, 13, 15));
    const Cand16 v2 = omin16(left2, right2);
    Cand16 left3 = perm2(v2, c0, S16(0, 2, 4, 6, 8, 10, 19, 0, 21, 0, 22, 0, 25, 0, 26, 0));
    left3 = blend16(left3, c1, S16(0, 0, 0, 0, 0, 0, 0, 6, 0, 12, 0, 0, 0, 0, 0, 0), 0x0280);
    left3 = blend16(left3, c2, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 14, 0, 0), 0x2800);
    left3 = blend16(left3, c3, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2), 0x8000);
    Cand16 right3 = perm2(v2, c1, S16(1, 3, 5, 7, 9, 11, 21, 23, 27, 29, 31, 0, 0, 0, 0, 0));
    right3 = blend16(right3, c2, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 13, 15, 0, 0), 0x3800);
    right3 = blend16(right3, c3, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3), 0xc000);
    const Cand16 v3 = omin16(left3, right3);
    Cand16 left4 = perm2(c0, c3, S16(12, 30, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 2, 4, 8));
    left4 = blend16(left4, v3, S16(0, 0, 0, 0, 0, 2, 4, 6, 8, 10, 12, 14, 0, 0, 0, 0), 0x0fe4);
    left4 = blend16(left4, v2, S16(0, 0, 0, 12, 14, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), 0x0018);
    Cand16 right4 = perm2(c3, v3, S16(13, 15, 17, 0, 0, 19, 21, 23, 25, 27, 29, 31, 0, 0, 0, 0));
    right4 = blend16(right4, v2, S16(0, 0, 0, 13, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), 0x0018);
    right4 = blend16(right4, c1, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 3, 9, 0), 0x7000);
    right4 = blend16(right4, c2, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 11), 0x8000);
    const Cand16 v4 = omin16(left4, right4);
    Cand16 left5 = perm2(c0, v4, S16(0, 28, 29, 23, 30, 24, 25, 19, 31, 26, 27, 20, 16, 21, 22, 18));
    Cand16 right5 = perm2(c1, c2, S16(0, 2, 4, 8, 10, 14, 18, 26, 28, 0, 0, 0, 0, 0, 0, 0));
    right5 = blend16(right5, c3, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 4, 12, 0, 0, 0, 0), 0x0e00);
    right5 = blend16(right5, v4, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0), 0x1000);
    right5 = blend16(right5, c4, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 0, 0), 0x2000);
    right5 = blend16(right5, c5, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), 0x4000);
    right5 = blend16(right5, c6, S16(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0), 0x8000);
    // clang-format on
    Cand16 v5 = omin16(left5, right5);
    const Cand16 remaining = blend16(v5, c4, _mm512_setzero_si512(), 0x1000);
    v5 = omin16(v5, remaining, 0x1000);
    return v5;
}
#undef S16

/// lexicographic merge of 16 (cost, hi | local split) into ac, as
inline void merge16(
        float* ac,
        uint64_t* as,
        __m512 c,
        __m512i loc,
        uint64_t hi) {
    const __m512 o = _mm512_loadu_ps(ac);
    __mmask16 better = _mm512_cmp_ps_mask(c, o, _CMP_LT_OQ);
    const __mmask16 eq = _mm512_cmp_ps_mask(c, o, _CMP_EQ_OQ);
    const __m512i vhi = _mm512_set1_epi64(int64_t(hi));
    const __m512i f0 = _mm512_or_si512(
            _mm512_cvtepu32_epi64(_mm512_castsi512_si256(loc)), vhi);
    const __m512i f1 = _mm512_or_si512(
            _mm512_cvtepu32_epi64(_mm512_extracti64x4_epi64(loc, 1)), vhi);
    if (eq) {
        const __mmask8 t0 = _mm512_mask_cmplt_epu64_mask(
                __mmask8(eq), f0, _mm512_loadu_si512(as));
        const __mmask8 t1 = _mm512_mask_cmplt_epu64_mask(
                __mmask8(eq >> 8), f1, _mm512_loadu_si512(as + 8));
        better |= __mmask16(t0) | __mmask16(__mmask16(t1) << 8);
    }
    if (better) {
        _mm512_mask_storeu_ps(ac, better, c);
        _mm512_mask_storeu_epi64(as, __mmask8(better), f0);
        _mm512_mask_storeu_epi64(as + 8, __mmask8(better >> 8), f1);
    }
}

/*********************************************************
 * The kernels
 *********************************************************/

template <>
struct BlockKernels<SIMDLevel::AVX512> {
    static int stage(const StageInputs& in, uint32_t* list) {
        const ChildTable& T = child_table();
        const __m512 la = _mm512_loadu_ps(in.ta);
        const __m512 lb = _mm512_loadu_ps(in.tb);
        const __m512 hu = _mm512_loadu_ps(in.tu);
        const __m512 hus = _mm512_loadu_ps(in.tus);
        const __m512i hm0 = _mm512_loadu_si512(in.tm);
        const __m512i hm1 = _mm512_loadu_si512(in.tm + 8);
        const __m512i vb = _mm512_set1_epi64(int64_t(in.split_base));
        const uint16_t* act = in.mirror ? T.mirror : T.active;
        int cnt = 0;
        for (int j = 0; j < 6; j++) {
            const __m512i out = load_i(T.out[j]);
            const __m512 sa = _mm512_permutexvar_ps(load_i(T.left[j]), la);
            const __m512 sb = _mm512_permutexvar_ps(load_i(T.right[j]), lb);
            const __m512 su = _mm512_permutexvar_ps(out, hu);
            const __m512 lo = _mm512_add_round_ps(sa, sb, kRD);
            // kept unless lo > U (unordered: kept)
            __mmask16 mk = _mm512_mask_cmp_ps_mask(act[j], lo, su, _CMP_NGT_UQ);
            const __mmask16 ge = _mm512_mask_cmp_ps_mask(
                    mk, lo, _mm512_permutexvar_ps(out, hus), _CMP_GE_OQ);
            if (ge) {
                // ties would lose: max output split <= smallest split
                const __m512i ml = _mm512_permutex2var_epi64(
                        hm0, load_i(T.out64[j][0]), hm1);
                const __m512i mh = _mm512_permutex2var_epi64(
                        hm0, load_i(T.out64[j][1]), hm1);
                const __m512i cl = _mm512_or_si512(
                        vb, _mm512_slli_epi64(load_i(T.left64[j][0]), in.sh));
                const __m512i ch = _mm512_or_si512(
                        vb, _mm512_slli_epi64(load_i(T.left64[j][1]), in.sh));
                const __mmask16 tie_lose =
                        __mmask16(_mm512_mask_cmple_epu64_mask(
                                __mmask8(ge), ml, cl)) |
                        __mmask16(
                                __mmask16(_mm512_mask_cmple_epu64_mask(
                                        __mmask8(ge >> 8), mh, ch))
                                << 8);
                mk &= __mmask16(~tie_lose);
            }
            _mm512_storeu_si512(
                    list + cnt,
                    _mm512_maskz_compress_epi32(mk, load_i(T.eidx[j])));
            cnt += popcount32(mk);
        }
        return cnt;
    }

    static int bottom(
            const float* a,
            const float* b,
            float* ac,
            uint64_t* as,
            uint64_t split_base,
            bool mirror,
            uint64_t* passes) {
        const ChildTable& T = child_table();
        const __m512 la = _mm512_loadu_ps(a);
        const __m512 lb = _mm512_loadu_ps(b);
        const __m512 hu = _mm512_loadu_ps(ac);
        const uint16_t* act = mirror ? T.mirror : T.active;
        __mmask16 m[6];
        __mmask16 any = 0;
        alignas(64) float sums[96];
        for (int j = 0; j < 6; j++) {
            const __m512 sa = _mm512_permutexvar_ps(load_i(T.left[j]), la);
            const __m512 sb = _mm512_permutexvar_ps(load_i(T.right[j]), lb);
            const __m512 su = _mm512_permutexvar_ps(load_i(T.out[j]), hu);
            const __m512 c = _mm512_add_round_ps(sa, sb, kRN);
            m[j] = _mm512_mask_cmp_ps_mask(act[j], c, su, _CMP_LE_OQ);
            any |= m[j];
            _mm512_store_ps(sums + 16 * j, c);
        }
        if (any == 0) {
            return 0;
        }
        // rare: candidates <= acc (at the time of the test), in order
        int nimp = 0;
        for (int j = 0; j < 6; j++) {
            uint32_t mm = m[j];
            while (mm) {
                const int e = 16 * j + __builtin_ctz(mm);
                mm &= mm - 1;
                const int p = T.P[e], z = p | T.Q[e];
                if (sums[e] <= ac[z]) {
                    (*passes)++;
                    nimp += lex_update(
                            sums[e], split_base | uint64_t(p), ac + z, as + z);
                }
            }
        }
        return nimp;
    }

    static uint64_t dense_tile(
            const float* a,
            const float* b,
            uint64_t Tt,
            bool mirror,
            float* ac,
            uint64_t* as,
            uint64_t split_base) {
        if (Tt >= (uint64_t(1) << 28)) { // local splits need > 32 bits
            return BlockKernels<SIMDLevel::NONE>::dense_tile(
                    a, b, Tt, mirror, ac, as, split_base);
        }
        const uint64_t hb = Tt ? (uint64_t(1) << highbit(Tt)) : 0;
        uint64_t nk = 0;
        Cand16 run;
        uint64_t X = 0;
        do { // X increasing: earlier candidates have smaller splits
            if (!(mirror && (X & hb))) {
                Cand16 c = combo16(a + (X << 4), b + ((Tt ^ X) << 4));
                c.split = _mm512_or_si512(
                        c.split, _mm512_set1_epi32(int(uint32_t(X << 4))));
                run = nk == 0 ? c : omin16(run, c);
                nk++;
            }
            X = (X - Tt) & Tt;
        } while (X != 0);
        if (nk) {
            merge16(ac, as, run.cost, run.split, split_base);
        }
        return nk;
    }

    template <int KIND>
    static void level4(
            const float* src,
            const float* wlo,
            const float* wup,
            uint64_t ng,
            float* out) {
        const __m512 vwlo = _mm512_loadu_ps(wlo);
        auto one = [&](uint64_t g) {
            __m512 x = _mm512_loadu_ps(src + (g << 4));
            if (KIND == 1) {
                x = nextup_ps(x);
            }
            const __m512 wv = _mm512_add_ps(vwlo, _mm512_set1_ps(wup[g]));
            return KIND ? _mm512_sub_round_ps(x, wv, kRU)
                        : _mm512_sub_round_ps(x, wv, kRD);
        };
        uint64_t g = 0;
        for (; g + 16 <= ng; g += 16) {
            __m512 v[16];
            for (int j = 0; j < 16; j++) {
                v[j] = one(g + j);
            }
            _mm512_storeu_ps(out + g, red16<KIND != 0>(v));
        }
        for (; g < ng; g++) {
            out[g] = KIND ? _mm512_reduce_max_ps(one(g))
                          : _mm512_reduce_min_ps(one(g));
        }
    }

    template <bool MAX>
    static void reduce16(const float* in, uint64_t nout, float* out) {
        uint64_t g = 0;
        for (; g + 16 <= nout; g += 16) {
            __m512 v[16];
            for (int j = 0; j < 16; j++) {
                v[j] = _mm512_loadu_ps(in + ((g + j) << 4));
            }
            _mm512_storeu_ps(out + g, red16<MAX>(v));
        }
        for (; g < nout; g++) {
            const __m512 x = _mm512_loadu_ps(in + (g << 4));
            out[g] = MAX ? _mm512_reduce_max_ps(x) : _mm512_reduce_min_ps(x);
        }
    }

    static void max16_u64(const uint64_t* in, uint64_t nout, uint64_t* out) {
        for (uint64_t g = 0; g < nout; g++) {
            const __m512i x = _mm512_max_epu64(
                    _mm512_loadu_si512(in + (g << 4)),
                    _mm512_loadu_si512(in + (g << 4) + 8));
            out[g] = _mm512_reduce_max_epu64(x);
        }
    }
};

} // namespace

template <>
OptimalKMeansBlockCombiner* make_block_combiner<SIMDLevel::AVX512>(
        int n,
        int L,
        uint64_t s_hi,
        const float* A,
        const float* B,
        bool sym,
        float* acc_cost,
        uint64_t* acc_split,
        const OptimalKMeansCombineParams& params) {
    return new BlockCombiner<SIMDLevel::AVX512>(
            n, L, s_hi, A, B, sym, acc_cost, acc_split, params);
}

} // namespace optimal_kmeans
} // namespace faiss
