/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Compiled with -ffp-contract=off (faiss/CMakeLists.txt): the T1 formulas
// must not be contracted into fused multiply-adds.

#include <faiss/impl/optimal_kmeans/OptimalKMeans.h>

#include <faiss/impl/FaissAssert.h>

#include <cstring>
#include <limits>

namespace faiss {

namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

/// lexicographic update: (c, s) replaces (*ac, *as) if strictly better
inline bool update(float c, uint64_t s, float* ac, uint64_t* as) {
    if (c < *ac || (c == *ac && s < *as)) {
        *ac = c;
        *as = s;
        return true;
    }
    return false;
}

uint64_t pow3(int k) {
    uint64_t r = 1;
    while (k-- > 0) {
        r *= 3;
    }
    return r;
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

} // namespace

/*********************************************************
 * T1
 *********************************************************/

OptimalKMeansCost1::OptimalKMeansCost1(int n_in, int d, const float* x)
        : n(n_in) {
    FAISS_THROW_IF_NOT_FMT(n >= 0 && n <= 64, "n = %d out of range", n);
    gram.assign(size_t(n) * n, 0.0);
    // each term accumulated over the dimensions in increasing order
    for (int a = 0; a < n; a++) {
        for (int b = a; b < n; b++) {
            double s = 0;
            for (int l = 0; l < d; l++) {
                s = s +
                        double(x[size_t(a) * d + l]) *
                                double(x[size_t(b) * d + l]);
            }
            gram[size_t(a) * n + b] = gram[size_t(b) * n + a] = s;
        }
    }
}

float OptimalKMeansCost1::entry(uint64_t S) const {
    double s2 = 0, sg = 0;
    int ns = 0, sel[64];
    for (int b = n - 1; b >= 0; b--) {
        if (!((S >> b) & 1)) {
            continue;
        }
        double cross = 0;
        for (int t = 0; t < ns; t++) {
            cross = cross + gram[size_t(b) * n + sel[t]];
        }
        double nb = gram[size_t(b) * n + b];
        sg = (sg + nb) + 2.0 * cross;
        s2 = s2 + nb;
        sel[ns++] = b;
    }
    return ns ? float(s2 - sg / double(ns)) : 0.f;
}

// the fixed high bits as in entry(), then a recursion over the nbits low bits
// in which cross[j] holds the sum of gram[j, k] over the points k added so far
void OptimalKMeansCost1::range_rec(
        int nbits,
        uint64_t i,
        int ns,
        double s2,
        double sg,
        const double* cross,
        float* out) const {
    if (nbits == 0) {
        out[i] = ns ? float(s2 - sg / double(ns)) : 0.f;
        return;
    }
    int b = nbits - 1;
    range_rec(b, i, ns, s2, sg, cross, out);
    double c2[64];
    for (int j = 0; j < b; j++) {
        c2[j] = cross[j] + gram[size_t(j) * n + b];
    }
    double nb = gram[size_t(b) * n + b];
    range_rec(
            b,
            i | (uint64_t(1) << b),
            ns + 1,
            s2 + nb,
            (sg + nb) + 2.0 * cross[b],
            c2,
            out);
}

void OptimalKMeansCost1::range(uint64_t lo, uint64_t hi, float* out) const {
    FAISS_THROW_IF_NOT(lo <= hi);
    uint64_t i = lo;
    while (i < hi) {
        // largest aligned power-of-two piece starting at i that fits
        int nfree = 0;
        while (nfree < n && (i & ((uint64_t(2) << nfree) - 1)) == 0 &&
               i + (uint64_t(2) << nfree) <= hi) {
            nfree++;
        }
        if (nfree < 4) {
            out[i - lo] = entry(i);
            i++;
            continue;
        }
        uint64_t prefix = i >> nfree;
        double s2 = 0, sg = 0;
        int ns = 0;
        double cross[64] = {0};
        for (int b = n - 1; b >= nfree; b--) {
            if (!((prefix >> (b - nfree)) & 1)) {
                continue;
            }
            double cb = 0;
            for (int k = n - 1; k > b; k--) {
                if ((prefix >> (k - nfree)) & 1) {
                    cb = cb + gram[size_t(b) * n + k];
                }
            }
            double nb = gram[size_t(b) * n + b];
            sg = (sg + nb) + 2.0 * cb;
            s2 = s2 + nb;
            ns++;
            for (int j = 0; j < nfree; j++) {
                cross[j] = cross[j] + gram[size_t(j) * n + b];
            }
        }
        range_rec(nfree, 0, ns, s2, sg, cross, out + (i - lo));
        i += uint64_t(1) << nfree;
    }
}

/*********************************************************
 * Stats
 *********************************************************/

void OptimalKMeansStats::reset() {
    *this = OptimalKMeansStats();
}

void OptimalKMeansStats::add(const OptimalKMeansStats& o) {
    pairs_total += o.pairs_total;
    candidates_total += o.candidates_total;
    candidates_evaluated += o.candidates_evaluated;
    entries_improved += o.entries_improved;
}

/*********************************************************
 * Combination
 *********************************************************/

void optimal_kmeans_combine_block(
        int n,
        int L,
        uint64_t s_hi,
        const float* A,
        const float* B,
        bool sym,
        float* acc_cost,
        uint64_t* acc_split,
        const OptimalKMeansCombineParams& params,
        OptimalKMeansStats* stats) {
    FAISS_THROW_IF_NOT_FMT(n >= 1 && n <= 40, "n = %d out of range", n);
    FAISS_THROW_IF_NOT_FMT(L >= 1 && L <= n, "L = %d out of range", L);
    FAISS_THROW_IF_NOT_FMT(
            s_hi < (uint64_t(1) << (n - L)),
            "s_hi = %zd out of range",
            size_t(s_hi));
    (void)sym; // every candidate is evaluated: mirrored ones cannot win
    (void)params;
    const uint64_t N = uint64_t(1) << L;
    const int npairs_log = __builtin_popcountll(s_hi);
    std::vector<float> snap(acc_cost, acc_cost + N);
    std::vector<uint64_t> snaps(acc_split, acc_split + N);
    for (uint64_t ip = 0; ip < (uint64_t(1) << npairs_log); ip++) {
        const uint64_t l_hi = deposit_bits(ip, s_hi);
        const uint64_t r_hi = s_hi ^ l_hi;
        const float* a = A + (l_hi << L);
        const float* b = B + (r_hi << L);
        const uint64_t hi = l_hi << L;
        for (uint64_t z = 0; z < N; z++) {
            float bc = acc_cost[z];
            uint64_t bs = acc_split[z];
            uint64_t x = 0;
            do { // all sub-groups x of z, in increasing order
                update(a[x] + b[z ^ x], hi | x, &bc, &bs);
                x = (x - z) & z;
            } while (x != 0);
            acc_cost[z] = bc;
            acc_split[z] = bs;
        }
    }
    if (stats) {
        uint64_t nimp = 0;
        for (uint64_t z = 0; z < N; z++) {
            nimp += std::memcmp(acc_cost + z, &snap[z], 4) != 0 ||
                    acc_split[z] != snaps[z];
        }
        uint64_t np = uint64_t(1) << npairs_log;
        stats->pairs_total += np;
        stats->candidates_total += np * pow3(L);
        stats->candidates_evaluated += np * pow3(L);
        stats->entries_improved += nimp;
    }
}

void optimal_kmeans_combine(
        int n,
        const float* A,
        const float* B,
        bool sym,
        float* C,
        uint64_t* split,
        const OptimalKMeansCombineParams& params,
        OptimalKMeansStats* stats) {
    const uint64_t N = uint64_t(1) << n;
    for (uint64_t i = 0; i < N; i++) {
        C[i] = kInf;
        split[i] = 0;
    }
    optimal_kmeans_combine_block(n, n, 0, A, B, sym, C, split, params, stats);
}

void optimal_kmeans_full_set_row(
        int n,
        const float* A,
        const float* B,
        uint64_t lo,
        uint64_t hi,
        float* cost,
        uint64_t* split) {
    FAISS_THROW_IF_NOT_FMT(n >= 1 && n <= 40, "n = %d out of range", n);
    const uint64_t U = (uint64_t(1) << n) - 1;
    FAISS_THROW_IF_NOT(lo <= hi && hi <= U + 1);
    float bc = *cost;
    uint64_t bs = *split;
    for (uint64_t l = lo; l < hi; l++) {
        update(A[l - lo] + B[U ^ l], l, &bc, &bs);
    }
    *cost = bc;
    *split = bs;
}

} // namespace faiss
