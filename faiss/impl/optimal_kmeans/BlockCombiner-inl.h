/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Private header: the engine that combines one block (03_pruned.md).
//
// The engine is a template on the SIMD level. Its inner kernels are the
// static functions of BlockKernels<SL>: the primary template below is plain
// C++ (SIMDLevel::NONE); BlockCombiner-avx512.cpp specializes it for AVX-512
// and instantiates the engine with it. Everything else is shared.
//
// ODR: the TUs that include this header are compiled with different SIMD
// flags, so everything except make_block_combiner is in an anonymous
// namespace (internal linkage): the linker must not merge an AVX-512 copy of
// an inline function into the generic code.

#include <faiss/impl/optimal_kmeans/OptimalKMeans.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/utils/popcount.h>
#include <faiss/utils/simd_levels.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <memory>
#include <mutex>
#include <vector>

namespace faiss {
namespace optimal_kmeans {

/// engine for one SIMD level; specialized in OptimalKMeans.cpp (NONE) and
/// BlockCombiner-avx512.cpp (AVX512)
template <SIMDLevel SL, class Enable = SIMDLevelIn<SL, SIMDLevel::AVX512>>
OptimalKMeansBlockCombiner* make_block_combiner(
        int n,
        int L,
        uint64_t s_hi,
        const float* A,
        const float* B,
        bool sym,
        float* acc_cost,
        uint64_t* acc_split,
        const OptimalKMeansCombineParams& params);

template <>
OptimalKMeansBlockCombiner* make_block_combiner<SIMDLevel::NONE>(
        int n,
        int L,
        uint64_t s_hi,
        const float* A,
        const float* B,
        bool sym,
        float* acc_cost,
        uint64_t* acc_split,
        const OptimalKMeansCombineParams& params);

#ifdef COMPILE_SIMD_AVX512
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
        const OptimalKMeansCombineParams& params);
#endif

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();
constexpr float kMax = std::numeric_limits<float>::max();

/*********************************************************
 * Small helpers
 *********************************************************/

inline int highbit(uint64_t x) {
    return 63 - __builtin_clzll(x);
}

/// i-th sub-group of mask (bits of i deposited at the set bits of mask)
inline uint64_t deposit_bits(uint64_t i, uint64_t mask) {
    uint64_t r = 0;
    for (uint64_t m = mask; m && i; m &= m - 1, i >>= 1) {
        if (i & 1) {
            r |= m & (~m + 1);
        }
    }
    return r;
}

/// inverse of deposit_bits: the bits of x at the set bits of mask, packed
inline uint64_t extract_bits(uint64_t x, uint64_t mask) {
    uint64_t r = 0;
    int k = 0;
    for (uint64_t m = mask; m; m &= m - 1, k++) {
        if (x & m & (~m + 1)) {
            r |= uint64_t(1) << k;
        }
    }
    return r;
}

inline uint64_t pow3(int k) {
    uint64_t r = 1;
    while (k-- > 0) {
        r *= 3;
    }
    return r;
}

/// lexicographic update: (c, s) replaces (*ac, *as) if strictly better
inline bool lex_update(float c, uint64_t s, float* ac, uint64_t* as) {
    if (c < *ac || (c == *ac && s < *as)) {
        *ac = c;
        *as = s;
        return true;
    }
    return false;
}

inline float next_up(float x) {
    return std::nextafter(x + 0.0f, kInf); // -0 -> +0 first
}

inline float next_down(float x) {
    return std::nextafter(x + 0.0f, -kInf);
}

/** Additions and subtractions rounded down or up, without changing the
 * rounding mode: the rounded-to-nearest result plus the sign of its exact
 * error (TwoSum). An overflow to +inf rounds down to FLT_MAX, an overflow to
 * -inf rounds up to -FLT_MAX. */
inline float add_rd(float a, float b) {
    float s = a + b;
    if (!std::isfinite(s)) {
        return (s == kInf && std::isfinite(a) && std::isfinite(b)) ? kMax : s;
    }
    float bb = s - a;
    float err = (a - (s - bb)) + (b - bb);
    return err < 0 ? next_down(s) : s;
}

inline float add_ru(float a, float b) {
    float s = a + b;
    if (!std::isfinite(s)) {
        return (s == -kInf && std::isfinite(a) && std::isfinite(b)) ? -kMax : s;
    }
    float bb = s - a;
    float err = (a - (s - bb)) + (b - bb);
    return err > 0 ? next_up(s) : s;
}

inline float sub_rd(float a, float b) {
    return add_rd(a, -b);
}

inline float sub_ru(float a, float b) {
    return add_ru(a, -b);
}

/*********************************************************
 * The 81 children of a node
 *********************************************************/

/** Deciding 4 more points has 3^4 = 81 outcomes: the pairs (p, q) of 4-bit
 * disjoint sub-groups, ordered by z = p | q then by increasing p, packed in
 * 6 rows of 16 (the last row has one entry). */
struct ChildTable {
    alignas(64) int32_t left[6][16];  // p
    alignas(64) int32_t right[6][16]; // q
    alignas(64) int32_t out[6][16];   // p | q
    alignas(64) int32_t eidx[6][16];  // entry number 16 * row + lane
    // out and left as 64-bit lanes (lanes 0-7 and 8-15)
    alignas(64) int64_t out64[6][2][8];
    alignas(64) int64_t left64[6][2][8];
    uint16_t active[6]; // valid lanes
    uint16_t mirror[6]; // lanes kept below a mirrored node: z == 0 or the
                        // highest point of z goes to B (q)
    uint8_t P[96], Q[96];
    int n_active = 0, n_mirror = 0;

    ChildTable() {
        std::memset(this, 0, sizeof(*this));
        int e = 0;
        for (int z = 0; z < 16; z++) {
            int p = 0;
            do {
                int q = z ^ p, row = e / 16, lane = e % 16;
                left[row][lane] = p;
                right[row][lane] = q;
                out[row][lane] = z;
                eidx[row][lane] = e;
                out64[row][lane / 8][lane % 8] = z;
                left64[row][lane / 8][lane % 8] = p;
                active[row] |= uint16_t(1u << lane);
                n_active++;
                if (z == 0 || ((q >> highbit(z)) & 1)) {
                    mirror[row] |= uint16_t(1u << lane);
                    n_mirror++;
                }
                P[e] = uint8_t(p);
                Q[e] = uint8_t(q);
                e++;
                p = (p - z) & z;
            } while (p != 0);
        }
    }
};

inline const ChildTable& child_table() {
    static const ChildTable t;
    return t;
}

/*********************************************************
 * Kernels (generic version)
 *********************************************************/

/** Inputs of the test of the 81 children of a node (u, v) at level k. */
struct StageInputs {
    const float* ta;    ///< 16 level-(k-4) minima of A' below u
    const float* tb;    ///< 16 level-(k-4) minima of B' below v
    const float* tu;    ///< 16 maxima of U = ru(nextup(acc) - W) of the outputs
    const float* tus;   ///< 16 maxima of Us = ru(acc - W)
    const uint64_t* tm; ///< 16 maxima of the accumulator splits
    uint64_t split_base; ///< smallest split of child (p, q) is split_base | p
                         ///< << sh
    int sh;              ///< k - 4
    bool mirror;         ///< mirrored node: only the mirror lanes
};

template <SIMDLevel SL>
struct BlockKernels {
    /** Test the 81 children of a node; write the entry numbers of the kept
     * children to list (at most 81 + 15 slots) and return their number.
     * A child is skipped if lo > max U (no candidate can be <= acc), or if
     * lo >= max Us and every output split is <= the child's smallest split
     * (no candidate < acc, and a tie would lose). */
    static int stage(const StageInputs& in, uint32_t* list) {
        const ChildTable& T = child_table();
        int cnt = 0;
        for (int e = 0; e < 81; e++) {
            int row = e / 16, lane = e % 16;
            uint16_t act = in.mirror ? T.mirror[row] : T.active[row];
            if (!((act >> lane) & 1)) {
                continue;
            }
            int p = T.P[e], q = T.Q[e], z = p | q;
            float lo = add_rd(in.ta[p], in.tb[q]);
            if (lo > in.tu[z]) {
                continue;
            }
            if (lo >= in.tus[z] &&
                in.tm[z] <= (in.split_base | (uint64_t(p) << in.sh))) {
                continue;
            }
            list[cnt++] = uint32_t(e);
        }
        return cnt;
    }

    /** The 81 candidates of a level-4 node: a[p] + b[q] (rounded to nearest)
     * merged into the 16 accumulator entries ac / as (lexicographic, split =
     * split_base | p). Returns the number of candidates that changed the
     * accumulator; *passes counts those that were <= acc. */
    static int bottom(
            const float* a,
            const float* b,
            float* ac,
            uint64_t* as,
            uint64_t split_base,
            bool mirror,
            uint64_t* passes) {
        const ChildTable& T = child_table();
        int nimp = 0;
        for (int e = 0; e < 81; e++) {
            int row = e / 16, lane = e % 16;
            uint16_t act = mirror ? T.mirror[row] : T.active[row];
            if (!((act >> lane) & 1)) {
                continue;
            }
            int p = T.P[e], q = T.Q[e], z = p | q;
            float c = a[p] + b[q];
            if (c <= ac[z]) {
                (*passes)++;
                nimp += lex_update(c, split_base | uint64_t(p), ac + z, as + z);
            }
        }
        return nimp;
    }

    /** Dense evaluation of the output tile Tt (16 outputs (Tt << 4) | z):
     * all the candidates a[(X << 4) | p] + b[((Tt ^ X) << 4) | q] for X
     * sub-group of Tt, with split split_base | (X << 4) | p, merged into
     * ac[0..15], as[0..15]. mirror: skip the X that contain the highest bit
     * of Tt. Returns the number of (X, 81 candidates) evaluated. */
    static uint64_t dense_tile(
            const float* a,
            const float* b,
            uint64_t Tt,
            bool mirror,
            float* ac,
            uint64_t* as,
            uint64_t split_base) {
        const ChildTable& T = child_table();
        const uint64_t hb = Tt ? (uint64_t(1) << highbit(Tt)) : 0;
        uint64_t nk = 0;
        uint64_t X = 0;
        do {
            if (!(mirror && (X & hb))) {
                const float* ax = a + (X << 4);
                const float* bx = b + ((Tt ^ X) << 4);
                const uint64_t sx = split_base | (X << 4);
                for (int e = 0; e < 81; e++) {
                    int p = T.P[e], q = T.Q[e];
                    lex_update(
                            ax[p] + bx[q],
                            sx | uint64_t(p),
                            ac + (p | q),
                            as + (p | q));
                }
                nk++;
            }
            X = (X - Tt) & Tt;
        } while (X != 0);
        return nk;
    }

    /** Level-4 reduction of 16 consecutive values of each of ng groups,
     * after subtracting the offsets W (wlo[x] for the 4 low points, wup[g]
     * for the others): KIND 0: min of rd(x - W); 1: max of ru(nextup(x) - W);
     * 2: max of ru(x - W). */
    template <int KIND>
    static void level4(
            const float* src,
            const float* wlo,
            const float* wup,
            uint64_t ng,
            float* out) {
        for (uint64_t g = 0; g < ng; g++) {
            float r = KIND == 0 ? kInf : -kInf;
            for (int j = 0; j < 16; j++) {
                float x = src[g * 16 + j];
                float w = wlo[j] + wup[g];
                if (KIND == 0) {
                    r = std::min(r, sub_rd(x, w));
                } else if (KIND == 1) {
                    r = std::max(r, sub_ru(next_up(x), w));
                } else {
                    r = std::max(r, sub_ru(x, w));
                }
            }
            out[g] = r;
        }
    }

    /// out[g] = min (MAX: max) of in[16 g ... 16 g + 15]
    template <bool MAX>
    static void reduce16(const float* in, uint64_t nout, float* out) {
        for (uint64_t g = 0; g < nout; g++) {
            float r = in[g * 16];
            for (int j = 1; j < 16; j++) {
                r = MAX ? std::max(r, in[g * 16 + j])
                        : std::min(r, in[g * 16 + j]);
            }
            out[g] = r;
        }
    }

    /// out[g] = max of in[16 g ... 16 g + 15]
    static void max16_u64(const uint64_t* in, uint64_t nout, uint64_t* out) {
        for (uint64_t g = 0; g < nout; g++) {
            uint64_t r = in[g * 16];
            for (int j = 1; j < 16; j++) {
                r = std::max(r, in[g * 16 + j]);
            }
            out[g] = r;
        }
    }
};

/*********************************************************
 * The engine
 *********************************************************/

template <SIMDLevel SL>
struct BlockCombiner : OptimalKMeansBlockCombiner {
    using Kern = BlockKernels<SL>;

    struct Pair {
        uint64_t l, r;
        uint32_t ia, ib; // slice numbers among the sub-groups of s_hi
        bool dense;
        bool mirror; // sym and l == r == 0: mirrored candidates are skipped
        int64_t prio;
        float lb;
    };

    struct Item { // a region of outputs and a range of its nodes
        uint32_t R;
        uint64_t n0, n1; // node = pair rank << popcount(R) | division of R
        bool priv;       // the region has several items: private accumulator
        uint64_t weight;
    };

    /// per-thread state of run_items
    struct Worker {
        std::vector<float> ut, us; // region max trees of U and Us
        std::vector<uint64_t> um;  // region max tree of the splits
        std::vector<float> pc;     // private accumulator
        std::vector<uint64_t> ps;
        float* ac = nullptr;
        uint64_t* as = nullptr;
        const float *a = nullptr, *b = nullptr, *TA = nullptr, *TB = nullptr;
        uint64_t hi = 0;
        bool dirty = true;
        uint64_t nimp = 0; // accumulator updates since the trees were built
        OptimalKMeansStats st;
    };

    // inputs
    int n, L;
    uint64_t s_hi;
    const float *A, *B;
    bool sym;
    float* acc_c;
    uint64_t* acc_s;
    OptimalKMeansCombineParams P;
    const ChildTable& tab = child_table();

    // output tables of the whole combination, for the context guesses
    const uint64_t* ctx_s = nullptr;

    // state
    bool pruned = false;
    std::vector<float> snap_c;
    std::vector<uint64_t> snap_s;
    OptimalKMeansStats st; // setup counters

    // offsets
    float w[64] = {0};
    float wlo16[16] = {0};
    std::vector<float> wup; // W of the points 4 .. L-1, indexed by z >> 4

    // slice trees (levels 4, 8, ..., K) and slice minima
    int K = 0;
    size_t toff[16] = {0};
    size_t tsz = 0;
    uint32_t nsub = 1;
    std::vector<float> treeA, treeB, minA, minB;
    const float *pTB = nullptr, *pminB = nullptr;
    float maxU_block = kInf, maxUs_block = kInf;
    uint64_t maxS_block = 0;

    // pairs, regions and items
    std::vector<Pair> pairs;
    uint64_t n_pairs_total = 0, n_skipped = 0;
    int t = 0, Lp = 0, KR = 0;
    size_t uoff[16] = {0};
    size_t usz = 1;
    std::unique_ptr<std::mutex[]> locks;
    // the most promising pair may be run alone in a first phase, then the
    // other pairs are sampled again against the improved accumulator
    bool resample = false;
    int phase = 0;
    std::vector<Item> items;          // of the current phase
    std::atomic<size_t> next_item{0}; // first item not claimed yet

    BlockCombiner(
            int n_in,
            int L_in,
            uint64_t s_hi_in,
            const float* A_in,
            const float* B_in,
            bool sym_in,
            float* acc_cost,
            uint64_t* acc_split,
            const OptimalKMeansCombineParams& params)
            : n(n_in),
              L(L_in),
              s_hi(s_hi_in),
              A(A_in),
              B(B_in),
              sym(sym_in),
              acc_c(acc_cost),
              acc_s(acc_split),
              P(params) {
        pruned = P.pruned && L >= 4;
    }

    uint64_t N() const {
        return uint64_t(1) << L;
    }

    /*********************** guess pass */

    /* For a group S and each of its gbits highest points p, the best known
     * division of S \ {p} with p added on either side. Block points: the
     * division is read in the accumulator (already improved for the smaller
     * z). Context points: in the output of the block s_hi ^ (bit of p), if
     * set_context gave it. With the context and >= 2 context points, the
     * context guesses are good enough: gbits = guess_bits_ctx. */
    void guess_pass() {
        const int gbits = ctx_s && popcount64(s_hi) >= 2 ? P.guess_bits_ctx
                                                         : P.guess_bits;
        uint64_t ncand = 0, nimp = 0;
        for (uint64_t z = 0; z < N(); z++) {
            const uint64_t S = (s_hi << L) | z;
            float bc = acc_c[z];
            uint64_t bs = acc_s[z];
            bool changed = false;
            uint64_t bits = S;
            for (int cnt = 0; bits && cnt < gbits; cnt++) {
                const int p = highbit(bits);
                const uint64_t bit = uint64_t(1) << p;
                bits ^= bit;
                const uint64_t Tm = S ^ bit;
                uint64_t Lt;
                if (p >= L) {
                    if (!ctx_s) {
                        continue;
                    }
                    Lt = ctx_s[Tm] & Tm;
                } else {
                    Lt = acc_s[z ^ bit] & Tm;
                }
                const uint64_t Rt = Tm ^ Lt;
                ncand += 2;
                if (lex_update(A[Lt | bit] + B[Rt], Lt | bit, &bc, &bs)) {
                    changed = true;
                    nimp++;
                }
                if (lex_update(A[Lt] + B[Rt | bit], Lt, &bc, &bs)) {
                    changed = true;
                    nimp++;
                }
            }
            if (changed) {
                acc_c[z] = bc;
                acc_s[z] = bs;
            }
        }
        st.guess_candidates += ncand;
        st.guess_improved += nimp;
    }

    /*********************** offsets */

    void fit_offsets() {
        const uint64_t mask = N() - 1;
        const uint64_t nsamp = std::min<uint64_t>(N(), 1 << 14);
        double wd[64], m = 0;
        for (int i = 0; i < L; i++) {
            double s = 0;
            uint64_t c = 0;
            const uint64_t bit = uint64_t(1) << i;
            for (uint64_t j = 0; j < nsamp; j++) {
                const uint64_t z =
                        (nsamp == N() ? j : (j * 2654435761ull + (j >> 7))) &
                        mask & ~bit;
                const float a = acc_c[z], b = acc_c[z | bit];
                if (std::isfinite(a) && std::isfinite(b)) {
                    double d = double(b) - double(a);
                    if (std::isfinite(d)) {
                        s += d;
                        c++;
                    }
                }
            }
            wd[i] = c ? s / double(c) : 0.0;
            if (!std::isfinite(wd[i])) {
                wd[i] = 0;
            }
            m += std::fabs(wd[i]);
        }
        // quantize to multiples of q: sum |w_i| < 2^22 q, so that every sum
        // W(X) of offsets is exact in float
        const bool ok = m > 1e-30 && m < 1e30;
        int e = 0;
        std::frexp(m, &e);
        const double q = std::ldexp(1.0, e - 21);
        for (int i = 0; i < L; i++) {
            w[i] = ok ? float(std::rint(wd[i] / q) * q) : 0.f;
        }
        for (int x = 0; x < 16; x++) {
            float s = 0;
            for (int i = 0; i < 4 && i < L; i++) {
                if ((x >> i) & 1) {
                    s += w[i];
                }
            }
            wlo16[x] = s;
        }
        const uint64_t nu = uint64_t(1) << (L - 4);
        wup.resize(nu);
        wup[0] = 0.f;
        for (uint64_t u = 1; u < nu; u++) {
            wup[u] = wup[u & (u - 1)] + w[4 + __builtin_ctzll(u)];
        }
    }

    /*********************** trees */

    void build_trees() {
        K = (L / 4) * 4;
        size_t off = 0;
        for (int k = 4, i = 0; k <= K; k += 4, i++) {
            toff[i] = off;
            off += size_t(1) << (L - k);
        }
        tsz = off;
        nsub = uint32_t(1) << popcount64(s_hi);
        const int nlev = K / 4;
        auto build = [&](const float* table,
                         std::vector<float>& tree,
                         std::vector<float>& mins) {
            tree.resize(size_t(nsub) * tsz);
            mins.resize(nsub);
            for (uint32_t si = 0; si < nsub; si++) {
                const uint64_t hs = deposit_bits(si, s_hi);
                const float* src = table + (hs << L);
                float* tr = tree.data() + size_t(si) * tsz;
                Kern::template level4<0>(
                        src, wlo16, wup.data(), uint64_t(1) << (L - 4), tr);
                for (int i = 1; i < nlev; i++) {
                    Kern::template reduce16<false>(
                            tr + toff[i - 1],
                            uint64_t(1) << (L - 4 - 4 * i),
                            tr + toff[i]);
                }
                const float* top = tr + toff[nlev - 1];
                float mn = top[0];
                for (size_t j = 1; j < (size_t(1) << (L - K)); j++) {
                    mn = std::min(mn, top[j]);
                }
                mins[si] = mn;
            }
        };
        build(A, treeA, minA);
        if (!sym) {
            build(B, treeB, minB);
        }
        pTB = sym ? treeA.data() : treeB.data();
        pminB = sym ? minA.data() : minB.data();
        // block maxima of U and Us, and of the splits
        const uint64_t ng = uint64_t(1) << (L - 4);
        std::vector<float> tmp(std::min<uint64_t>(ng, 4096));
        float mx = -kInf, mxs = -kInf;
        for (uint64_t g0 = 0; g0 < ng; g0 += tmp.size()) {
            const uint64_t cnt = std::min<uint64_t>(tmp.size(), ng - g0);
            Kern::template level4<1>(
                    acc_c + (g0 << 4), wlo16, wup.data() + g0, cnt, tmp.data());
            for (uint64_t j = 0; j < cnt; j++) {
                mx = std::max(mx, tmp[j]);
            }
            Kern::template level4<2>(
                    acc_c + (g0 << 4), wlo16, wup.data() + g0, cnt, tmp.data());
            for (uint64_t j = 0; j < cnt; j++) {
                mxs = std::max(mxs, tmp[j]);
            }
        }
        maxU_block = mx;
        maxUs_block = mxs;
        uint64_t ms = 0;
        for (uint64_t z = 0; z < N(); z++) {
            ms = std::max(ms, acc_s[z]);
        }
        maxS_block = ms;
    }

    /// region trees of the current accumulator of region R (2^Lp outputs)
    void build_region_trees(Worker& W, uint32_t R) const {
        const uint64_t ng = uint64_t(1) << (Lp - 4);
        const float* wu = wup.data() + (uint64_t(R) << (Lp - 4));
        Kern::template level4<1>(W.ac, wlo16, wu, ng, W.ut.data() + uoff[0]);
        Kern::template level4<2>(W.ac, wlo16, wu, ng, W.us.data() + uoff[0]);
        Kern::max16_u64(W.as, ng, W.um.data() + uoff[0]);
        for (int i = 1; i < KR / 4; i++) {
            const uint64_t n2 = uint64_t(1) << (Lp - 4 * (i + 1));
            Kern::template reduce16<true>(
                    W.ut.data() + uoff[i - 1], n2, W.ut.data() + uoff[i]);
            Kern::template reduce16<true>(
                    W.us.data() + uoff[i - 1], n2, W.us.data() + uoff[i]);
            Kern::max16_u64(
                    W.um.data() + uoff[i - 1], n2, W.um.data() + uoff[i]);
        }
        W.dirty = false;
        W.nimp = 0;
    }

    /// skip test of one node with lower bound lo and smallest split ms
    /// against entry `at` of level i of the region trees
    bool skip1(const Worker& W, int i, uint64_t at, float lo, uint64_t ms)
            const {
        if (lo > W.ut[uoff[i] + at]) {
            return true;
        }
        return lo >= W.us[uoff[i] + at] && W.um[uoff[i] + at] <= ms;
    }

    /*********************** pruned depth-first search */

    void bottom(Worker& W, uint64_t u, uint64_t v, bool mirror) {
        const uint64_t loc = (u | v) & ((uint64_t(1) << (Lp - 4)) - 1);
        uint64_t passes = 0;
        int nimp = Kern::bottom(
                W.a + (u << 4),
                W.b + (v << 4),
                W.ac + (loc << 4),
                W.as + (loc << 4),
                W.hi | (u << 4),
                mirror,
                &passes);
        W.nimp += nimp;
        W.st.candidates_evaluated += mirror ? tab.n_mirror : tab.n_active;
        W.st.bottom_nodes++;
        W.st.bottom_passes += passes;
    }

    /// node (u, v) at level k >= 8, kept: test its 81 children at level k - 4
    void stage(Worker& W, int k, uint64_t u, uint64_t v, bool mirror) {
        const int i = (k - 4) / 4 - 1; // tree index of level k - 4
        const uint64_t loc = (u | v) & ((uint64_t(1) << (Lp - k)) - 1);
        StageInputs in;
        in.ta = W.TA + toff[i] + (u << 4);
        in.tb = W.TB + toff[i] + (v << 4);
        in.tu = W.ut.data() + uoff[i] + (loc << 4);
        in.tus = W.us.data() + uoff[i] + (loc << 4);
        in.tm = W.um.data() + uoff[i] + (loc << 4);
        in.split_base = W.hi | (u << k);
        in.sh = k - 4;
        in.mirror = mirror;
        uint32_t list[96 + 16];
        const int cnt = Kern::stage(in, list);
        W.st.nodes_tested += mirror ? tab.n_mirror : tab.n_active;
        W.st.nodes_kept += cnt;
        for (int x = 0; x < cnt; x++) {
            const uint32_t e = list[x];
            const uint64_t cu = (u << 4) | tab.P[e], cv = (v << 4) | tab.Q[e];
            const bool cm = mirror && e == 0;
            if (k == 8) {
                bottom(W, cu, cv, cm);
            } else {
                stage(W, k - 4, cu, cv, cm);
            }
        }
    }

    /// node (u, v) at the top of the region (level Lp)
    void enter_node(Worker& W, uint64_t u, uint64_t v, bool mirror) {
        const int r = Lp % 4, k0 = Lp - r;
        if (r == 0) {
            if (k0 == 4) {
                bottom(W, u, v, mirror);
            } else {
                stage(W, k0, u, v, mirror);
            }
            return;
        }
        // the r highest points one at a time, then 4 at a time
        const int i = k0 / 4 - 1;
        const float *ta = W.TA + toff[i], *tb = W.TB + toff[i];
        for (uint32_t z = 0; z < (1u << r); z++) {
            uint32_t p = 0;
            do {
                const uint32_t q = z ^ p;
                if (!mirror || z == 0 || ((q >> highbit(z)) & 1)) {
                    const uint64_t cu = (u << r) | p, cv = (v << r) | q;
                    W.st.nodes_tested++;
                    if (!skip1(W,
                               i,
                               (cu | cv) & ((1u << r) - 1),
                               add_rd(ta[cu], tb[cv]),
                               W.hi | (cu << k0))) {
                        W.st.nodes_kept++;
                        const bool cm = mirror && z == 0;
                        if (k0 == 4) {
                            bottom(W, cu, cv, cm);
                        } else {
                            stage(W, k0, cu, cv, cm);
                        }
                    }
                }
                p = (p - z) & z;
            } while (p != 0);
        }
    }

    /*********************** dense node */

    /// all candidates of node (u, v) at level Lp, by output tiles of 16
    void dense_node(Worker& W, uint64_t u, uint64_t v, bool mirror) {
        const float* a = W.a + (u << Lp);
        const float* b = W.b + (v << Lp);
        const uint64_t sb = W.hi | (u << Lp);
        uint64_t nk = 0;
        for (uint64_t Tt = 0; Tt < (uint64_t(1) << (Lp - 4)); Tt++) {
            nk += Kern::dense_tile(
                    a, b, Tt, mirror, W.ac + (Tt << 4), W.as + (Tt << 4), sb);
        }
        W.st.candidates_evaluated += 81 * nk;
    }

    /// L < 4: plain loops
    void scalar_node(Worker& W) {
        uint64_t nc = 0;
        for (uint64_t z = 0; z < N(); z++) {
            uint64_t x = 0;
            do {
                lex_update(W.a[x] + W.b[z ^ x], W.hi | x, W.ac + z, W.as + z);
                nc++;
                x = (x - z) & z;
            } while (x != 0);
        }
        W.st.candidates_evaluated += nc;
    }

    /*********************** pairs */

    /// fraction of the candidates of 'samples' random level-4 nodes of the
    /// pair that are < acc
    double sample_rate(const Pair& p, uint64_t seed) const {
        uint64_t x = seed * 0x9E3779B97F4A7C15ull + 0x632BE59BD9B4E019ull;
        auto rnd = [&]() {
            x ^= x >> 12;
            x ^= x << 25;
            x ^= x >> 27;
            return x * 0x2545F4914F6CDD1Dull;
        };
        uint64_t pass = 0, tot = 0;
        const float *a = A + (p.l << L), *b = B + (p.r << L);
        for (int s = 0; s < P.samples; s++) {
            uint64_t u = 0, v = 0;
            for (int bi = 0; bi < L - 4; bi++) {
                const uint64_t r3 = rnd() % 3;
                if (r3 == 1) {
                    u |= uint64_t(1) << bi;
                } else if (r3 == 2) {
                    v |= uint64_t(1) << bi;
                }
            }
            for (int e = 0; e < 81; e++) {
                int pp = tab.P[e], qq = tab.Q[e];
                pass += a[(u << 4) | pp] + b[(v << 4) | qq] <
                        acc_c[((u | v) << 4) | (pp | qq)];
            }
            tot += 81;
        }
        return tot ? double(pass) / double(tot) : 1.0;
    }

    void make_pairs() {
        const int ms = popcount64(s_hi);
        nsub = uint32_t(1) << ms;
        std::vector<int64_t> hist;
        if (pruned) {
            hist.resize(nsub);
            for (uint64_t z = 0; z < N(); z++) {
                const uint64_t h = acc_s[z] >> L;
                if ((h & ~s_hi) == 0) {
                    hist[extract_bits(h, s_hi)]++;
                }
            }
        }
        for (uint32_t ia = 0; ia < nsub; ia++) {
            const uint64_t l = deposit_bits(ia, s_hi), r = s_hi ^ l;
            n_pairs_total++;
            if (sym && l > r) {
                continue; // mirrored pair: same costs, larger splits
            }
            Pair p;
            p.l = l;
            p.r = r;
            p.ia = ia;
            p.ib = uint32_t(extract_bits(r, s_hi));
            p.mirror = sym && l == 0 && r == 0;
            p.dense = !pruned;
            p.prio = 0;
            p.lb = -kInf;
            if (pruned) {
                p.lb = add_rd(minA[p.ia], pminB[p.ib]);
                if (p.lb > maxU_block ||
                    (p.lb >= maxUs_block && maxS_block <= (l << L))) {
                    n_skipped++;
                    continue;
                }
                // most promising first: entries whose split comes from this
                // slice
                p.prio = hist[p.ia] + (sym ? hist[p.ib] : 0);
            }
            pairs.push_back(p);
        }
        if (pruned) {
            std::stable_sort(
                    pairs.begin(),
                    pairs.end(),
                    [](const Pair& x, const Pair& y) {
                        if (x.prio != y.prio) {
                            return x.prio > y.prio;
                        }
                        return x.lb < y.lb;
                    });
            bool anyd = false;
            for (size_t i = 0; i < pairs.size(); i++) {
                pairs[i].dense = P.dense_rate < 1 &&
                        sample_rate(pairs[i], s_hi * 1000003ull + i) >
                                P.dense_rate;
                anyd |= pairs[i].dense;
            }
            // run the most promising pair first and sample the others again
            if (anyd && pairs.size() > 1) {
                pairs[0].dense = false;
                resample = true;
            }
        }
    }

    /// items of the pairs [pb, pe)
    void make_items(size_t pb, size_t pe, int nthreads_hint) {
        const uint64_t np = pe - pb;
        if (np == 0) {
            return;
        }
        const uint64_t nreg = uint64_t(1) << t;
        const uint64_t tot = np * pow3(t);
        const uint64_t target = std::max<uint64_t>(
                1, tot / (uint64_t(std::max(1, nthreads_hint)) * 4));
        for (uint64_t R = 0; R < nreg; R++) {
            const uint64_t nn = np << popcount64(R);
            const uint64_t nch = (nn + target - 1) / target;
            for (uint64_t c = 0; c < nch; c++) {
                Item it;
                it.R = uint32_t(R);
                it.n0 = (pb << popcount64(R)) + nn * c / nch;
                it.n1 = (pb << popcount64(R)) + nn * (c + 1) / nch;
                it.priv = nch > 1;
                it.weight = it.n1 - it.n0;
                if (it.n1 > it.n0) {
                    items.push_back(it);
                }
            }
        }
    }

    /*********************** OptimalKMeansBlockCombiner */

    void set_context(const uint64_t* split) override {
        ctx_s = split;
    }

    void setup() override {
        snap_c.assign(acc_c, acc_c + N());
        snap_s.assign(acc_s, acc_s + N());
        if (pruned) {
            guess_pass();
            fit_offsets();
            build_trees();
        }
        make_pairs();
        Lp = P.region_level >= 4 && P.region_level < L ? P.region_level & ~3
                                                       : L;
        t = L - Lp;
        KR = (Lp / 4) * 4;
        size_t off = 0;
        for (int k = 4, i = 0; k <= KR; k += 4, i++) {
            uoff[i] = off;
            off += size_t(1) << (Lp - k);
        }
        usz = std::max<size_t>(off, 1);
        locks.reset(new std::mutex[uint64_t(1) << t]);
        st.pairs_total += n_pairs_total;
        st.pairs_skipped += n_skipped;
        st.candidates_total += n_pairs_total * pow3(L);
    }

    size_t next_phase() override {
        items.clear();
        next_item = 0;
        const size_t np = pairs.size();
        if (phase == 0) {
            make_items(0, resample ? 1 : np, P.nthreads_hint);
        } else if (phase == 1 && resample) {
            // sample the dense pairs again against the improved accumulator
            for (size_t i = 1; i < np; i++) {
                if (pairs[i].dense) {
                    pairs[i].dense =
                            sample_rate(
                                    pairs[i], s_hi * 1000003ull + i + 7777) >
                            P.dense_rate;
                }
            }
            make_items(1, np, P.nthreads_hint);
        }
        phase++;
        // heaviest first
        std::stable_sort(
                items.begin(), items.end(), [](const Item& x, const Item& y) {
                    return x.weight > y.weight;
                });
        return items.size();
    }

    void run_item(Worker& W, const Item& it) {
        const uint32_t R = it.R;
        const int pr = popcount64(R);
        const uint64_t npp = uint64_t(1) << pr;
        const size_t rsz = size_t(1) << Lp;
        if (it.priv) {
            std::lock_guard<std::mutex> lk(locks[R]);
            W.pc.assign(
                    acc_c + (size_t(R) << Lp), acc_c + (size_t(R) << Lp) + rsz);
            W.ps.assign(
                    acc_s + (size_t(R) << Lp), acc_s + (size_t(R) << Lp) + rsz);
            W.ac = W.pc.data();
            W.as = W.ps.data();
        } else {
            W.ac = acc_c + (size_t(R) << Lp);
            W.as = acc_s + (size_t(R) << Lp);
        }
        const uint64_t hbR = R ? (uint64_t(1) << highbit(R)) : 0;
        int64_t cur = -1;
        W.dirty = true; // the region trees belong to the previous item
        for (uint64_t nd = it.n0; nd < it.n1; nd++) {
            const uint64_t pi = nd >> pr;
            const uint64_t ut = deposit_bits(nd & (npp - 1), R), vt = R ^ ut;
            const Pair& p = pairs[pi];
            if (p.mirror && (ut & hbR)) {
                continue; // mirrored division of the region points
            }
            const bool mirror = p.mirror && R == 0;
            const bool use_pruned = !p.dense && pruned;
            if (int64_t(pi) != cur) {
                cur = int64_t(pi);
                W.a = A + (p.l << L);
                W.b = B + (p.r << L);
                W.hi = p.l << L;
                if (use_pruned) {
                    W.TA = treeA.data() + size_t(p.ia) * tsz;
                    W.TB = pTB + size_t(p.ib) * tsz;
                    // stale trees stay valid (acc only decreases)
                    if (W.dirty ||
                        W.nimp > (uint64_t(1)
                                  << std::max(Lp - P.rebuild_shift, 0))) {
                        build_region_trees(W, R);
                    }
                }
            }
            if (L < 4) {
                scalar_node(W);
            } else if (!use_pruned) {
                dense_node(W, ut, vt, mirror);
            } else {
                if (t > 0) {
                    const int i = Lp / 4 - 1;
                    W.st.nodes_tested++;
                    if (skip1(W,
                              i,
                              0,
                              add_rd(W.TA[toff[i] + ut], W.TB[toff[i] + vt]),
                              W.hi | (ut << Lp))) {
                        continue;
                    }
                    W.st.nodes_kept++;
                }
                enter_node(W, ut, vt, mirror);
            }
        }
        if (it.priv) {
            std::lock_guard<std::mutex> lk(locks[R]);
            float* dc = acc_c + (size_t(R) << Lp);
            uint64_t* ds = acc_s + (size_t(R) << Lp);
            for (size_t j = 0; j < rsz; j++) {
                lex_update(W.pc[j], W.ps[j], dc + j, ds + j);
            }
        }
    }

    void init_worker(Worker& W) const {
        if (pruned) {
            W.ut.resize(usz);
            W.us.resize(usz);
            W.um.resize(usz);
        }
    }

    void run_items(size_t i0, size_t i1, OptimalKMeansStats* stats) override {
        FAISS_THROW_IF_NOT(i0 <= i1 && i1 <= items.size());
        Worker W;
        init_worker(W);
        for (size_t i = i0; i < i1; i++) {
            run_item(W, items[i]);
            W.st.items++;
        }
        if (stats) {
            stats->add(W.st);
        }
    }

    size_t run_pending_items(OptimalKMeansStats* stats) override {
        Worker W;
        init_worker(W);
        size_t nrun = 0;
        for (;;) {
            const size_t i = next_item.fetch_add(1);
            if (i >= items.size()) {
                break;
            }
            run_item(W, items[i]);
            W.st.items++;
            nrun++;
        }
        if (stats) {
            stats->add(W.st);
        }
        return nrun;
    }

    void finish(OptimalKMeansStats* stats) override {
        if (!stats) {
            return;
        }
        for (const Pair& p : pairs) {
            if (p.dense || !pruned) {
                st.pairs_dense++;
            } else {
                st.pairs_pruned++;
            }
        }
        uint64_t nimp = 0;
        for (uint64_t z = 0; z < N(); z++) {
            nimp += std::memcmp(acc_c + z, &snap_c[z], 4) != 0 ||
                    acc_s[z] != snap_s[z];
        }
        st.entries_improved += nimp;
        stats->add(st);
    }
};

} // namespace

} // namespace optimal_kmeans
} // namespace faiss
