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
#include <faiss/impl/optimal_kmeans/BlockCombiner-inl.h>
#include <faiss/impl/simd_dispatch.h>

#include <cstring>
#include <limits>
#include <memory>

namespace faiss {

using optimal_kmeans::kInf;
using optimal_kmeans::lex_update;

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
    pairs_skipped += o.pairs_skipped;
    pairs_dense += o.pairs_dense;
    pairs_pruned += o.pairs_pruned;
    guess_candidates += o.guess_candidates;
    guess_improved += o.guess_improved;
    nodes_tested += o.nodes_tested;
    nodes_kept += o.nodes_kept;
    bottom_nodes += o.bottom_nodes;
    bottom_passes += o.bottom_passes;
    items += o.items;
    roots_tested += o.roots_tested;
    roots_kept += o.roots_kept;
    leaf_hits += o.leaf_hits;
    samples += o.samples;
    samples_kept += o.samples_kept;
}

/*********************************************************
 * Combination
 *********************************************************/

namespace optimal_kmeans {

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
        const OptimalKMeansCombineParams& params) {
    return new BlockCombiner<SIMDLevel::NONE>(
            n, L, s_hi, A, B, sym, acc_cost, acc_split, params);
}

} // namespace optimal_kmeans

OptimalKMeansBlockCombiner* optimal_kmeans_block_combiner(
        int n,
        int L,
        uint64_t s_hi,
        const float* A,
        const float* B,
        bool sym,
        float* acc_cost,
        uint64_t* acc_split,
        const OptimalKMeansCombineParams& params) {
    FAISS_THROW_IF_NOT_FMT(n >= 1 && n <= 40, "n = %d out of range", n);
    FAISS_THROW_IF_NOT_FMT(L >= 1 && L <= n, "L = %d out of range", L);
    FAISS_THROW_IF_NOT_FMT(
            s_hi < (uint64_t(1) << (n - L)),
            "s_hi = %zd out of range",
            size_t(s_hi));
    // kernels of the SIMD level of the library; AVX512_SPR uses AVX512,
    // AVX2 uses NONE
    constexpr int levels =
            (1 << int(SIMDLevel::NONE)) | (1 << int(SIMDLevel::AVX512));
    return with_selected_simd_levels<levels>(
            [&]<SIMDLevel SL>() -> OptimalKMeansBlockCombiner* {
                return optimal_kmeans::make_block_combiner<SL>(
                        n, L, s_hi, A, B, sym, acc_cost, acc_split, params);
            });
}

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
    std::unique_ptr<OptimalKMeansBlockCombiner> bc(
            optimal_kmeans_block_combiner(
                    n, L, s_hi, A, B, sym, acc_cost, acc_split, params));
    OptimalKMeansStats st;
    bc->setup();
    while (size_t ni = bc->next_phase()) {
        bc->run_items(0, ni, &st);
    }
    bc->finish(&st);
    if (stats) {
        stats->add(st);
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
        lex_update(A[l - lo] + B[U ^ l], l, &bc, &bs);
    }
    *cost = bc;
    *split = bs;
}

} // namespace faiss
