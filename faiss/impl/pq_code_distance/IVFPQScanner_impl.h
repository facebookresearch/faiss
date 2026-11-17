/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#ifndef THE_SIMD_LEVEL
#error "THE_SIMD_LEVEL must be defined before including IVFPQScanner_impl.h"
#endif

#include <algorithm>
#include <cstring>
#include <type_traits>

#include <faiss/IndexIVFPQ.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/impl/pq_code_distance/IVFPQ_QueryTables.h>
#include <faiss/impl/pq_code_distance/pq_code_distance-inl.h>
#include <faiss/invlists/DirectMap.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/hamming.h>

#include <limits>

namespace faiss {
namespace pq_code_distance {

template <class C, bool use_sel>
struct WrappedSearchResult {
    ResultHandler& res;
    size_t nup = 0;
    idx_t list_no;
    size_t list_size;
    const idx_t* ids;
    IDSelectorContextDispatch dispatch;

    static constexpr bool use_selector = use_sel;

    WrappedSearchResult(
            idx_t list_no_in,
            size_t list_size_in,
            const idx_t* ids_in,
            const IDSelector* sel_in,
            ResultHandler& res_in)
            : res(res_in),
              list_no(list_no_in),
              list_size(list_size_in),
              ids(ids_in),
              // A selector implies real ids, so ids==nullptr iff store_pairs;
              // that disables the context path exactly when ids[] is synthetic.
              dispatch(sel_in, /*store_pairs=*/ids_in == nullptr) {}

    FAISS_ALWAYS_INLINE bool skip_entry(idx_t j) {
        return use_sel &&
                !dispatch.is_member(
                        ids ? ids[j] : lo_build(list_no, j),
                        IDScanContext{ids, list_size, static_cast<size_t>(j)});
    }

    FAISS_ALWAYS_INLINE void add(idx_t j, float dis, size_t& nscan) {
        // Reached only for codes that passed skip_entry — i.e. distance
        // was actually computed for this code (post-filter).
        nscan++;
        if (C::cmp(res.threshold, dis)) {
            idx_t id = ids ? ids[j] : lo_build(this->list_no, j);
            if (res.add_result(dis, id)) {
                res.stats.nheap_updates++;
                nup++;
            }
        }
    }

    FAISS_ALWAYS_INLINE void flush_scan_cnt(size_t nscan) {
        res.stats.scan_cnt += nscan;
    }
};

/** Below this many codes, pq_distances_8bit_by_block is slower than the
 * per-code kernel: each sum in memory waits for the store of the previous
 * group of sub-quantizers. */
constexpr size_t kPQBlockMinCodes = 16;

/** For each sub-quantizer, a block of codes reads one 1 KB table slice, which
 * stays in L1; code by code, a table larger than L1 makes every lookup an L1
 * miss. SL as in PQCodeDistanceScalar. */
template <SIMDLevel SL>
void pq_distances_8bit_by_block(
        size_t M,
        const float* sim_table,
        float dis0,
        size_t n,
        const uint8_t* codes,
        float* distances) {
    constexpr size_t kBlock = 64;
    constexpr size_t ksub = PQCodeDistanceScalar8<SL>::ksub;
    for (size_t j0 = 0; j0 < n; j0 += kBlock) {
        const size_t nb = std::min(kBlock, n - j0);
        const uint8_t* block = codes + j0 * M;
        float* acc = distances + j0;
        std::fill(acc, acc + nb, 0.0f);
        const float* tab = sim_table;
        size_t m = 0;
        for (; m + 4 <= M; m += 4, tab += 4 * ksub) {
            const uint8_t* c = block + m;
            for (size_t b = 0; b < nb; b++) {
                uint32_t w;
                memcpy(&w, c + b * M, sizeof(w));
                acc[b] += (tab[w & 255] + tab[ksub + ((w >> 8) & 255)]) +
                        (tab[2 * ksub + ((w >> 16) & 255)] +
                         tab[3 * ksub + (w >> 24)]);
            }
        }
        for (; m < M; m++, tab += ksub) {
            const uint8_t* c = block + m;
            for (size_t b = 0; b < nb; b++) {
                acc[b] += tab[c[b * M]];
            }
        }
        for (size_t b = 0; b < nb; b++) {
            acc[b] += dis0;
        }
    }
}

/*****************************************************
 * Scaning the codes.
 * The scanning functions call their favorite precompute_*
 * function to precompute the tables they need.
 *****************************************************/
template <typename IDType, MetricType METRIC_TYPE, class PQCodeDist>
struct IVFPQScannerT : QueryTables {
    using PQDecoder = typename PQCodeDist::PQDecoder;
    const uint8_t* list_codes = nullptr;
    const IDType* list_ids;
    size_t list_size = 0;

    IVFPQScannerT(
            const IndexIVFPQ& ivfpq_in,
            const IVFSearchParameters* params_in)
            : QueryTables(ivfpq_in, params_in) {
        FAISS_THROW_IF_NOT(METRIC_TYPE == metric_type);
    }

    /*****************************************************
     * Scaning the codes: simple PQ scan.
     *****************************************************/

    // This is the baseline version of scan_list_with_tables().
    // It demonstrates what this function actually does.
    //
    // /// version of the scan where we use precomputed tables.
    // template <class SearchResultType>
    // void scan_list_with_table(
    //         size_t ncode,
    //         const uint8_t* codes,
    //         SearchResultType& res) const {
    //
    //     for (size_t j = 0; j < ncode; j++, codes += pq.code_size) {
    //         if (res.skip_entry(j)) {
    //             continue;
    //         }
    //         float dis = dis0 + PQCodeDist::distance_single_code(
    //             pq, sim_table, codes);
    //         res.add(j, dis);
    //     }
    // }

    // This is the modified version of scan_list_with_tables().
    // It was observed that doing manual unrolling of the loop that
    //    utilizes distance_single_code() speeds up the computations.

    /// version of the scan where we use precomputed tables.
    template <class SearchResultType>
    void scan_list_with_table(
            size_t ncode,
            const uint8_t* codes,
            SearchResultType& res) const {
        size_t nscan = 0;

        if constexpr (!SearchResultType::use_selector) {
            size_t j = 0;

            if constexpr (
                    PQCodeDist::simd_level == SIMDLevel::ARM_SVE &&
                    std::is_same_v<
                            typename PQCodeDist::PQDecoder,
                            PQDecoder8>) {
                constexpr size_t kMinGroupKernelList = 512;
                if (ncode >= kMinGroupKernelList) {
                    float group_dis[128];
                    while (j + 8 <= ncode) {
                        const size_t group =
                                pq_code_distance_8bit_sve_lanes_codes_scan(
                                        pq.M,
                                        sim_table,
                                        codes + j * pq.code_size,
                                        ncode - j,
                                        group_dis);
                        if (group == 0) {
                            break;
                        }
                        for (size_t t = 0; t < group; t++) {
                            res.add(j + t, dis0 + group_dis[t], nscan);
                        }
                        j += group;
                    }
                }
            }

            const size_t ncode4 = (ncode / 4) * 4;
            for (; j < ncode4; j += 4) {
                float distance_0 = 0;
                float distance_1 = 0;
                float distance_2 = 0;
                float distance_3 = 0;
                PQCodeDist::distance_four_codes(
                        pq.M,
                        pq.nbits,
                        sim_table,
                        codes + (j + 0) * pq.code_size,
                        codes + (j + 1) * pq.code_size,
                        codes + (j + 2) * pq.code_size,
                        codes + (j + 3) * pq.code_size,
                        distance_0,
                        distance_1,
                        distance_2,
                        distance_3);

                res.add(j + 0, dis0 + distance_0, nscan);
                res.add(j + 1, dis0 + distance_1, nscan);
                res.add(j + 2, dis0 + distance_2, nscan);
                res.add(j + 3, dis0 + distance_3, nscan);
            }

            for (; j < ncode; j++) {
                float dis = dis0 +
                        PQCodeDist::distance_single_code(
                                    pq.M,
                                    pq.nbits,
                                    sim_table,
                                    codes + j * pq.code_size);
                res.add(j, dis, nscan);
            }
        } else {
            int counter = 0;

            size_t saved_j[4] = {0, 0, 0, 0};
            for (size_t j = 0; j < ncode; j++) {
                if (res.skip_entry(j)) {
                    continue;
                }

                saved_j[0] = (counter == 0) ? j : saved_j[0];
                saved_j[1] = (counter == 1) ? j : saved_j[1];
                saved_j[2] = (counter == 2) ? j : saved_j[2];
                saved_j[3] = (counter == 3) ? j : saved_j[3];

                counter += 1;
                if (counter == 4) {
                    float distance_0 = 0;
                    float distance_1 = 0;
                    float distance_2 = 0;
                    float distance_3 = 0;
                    PQCodeDist::distance_four_codes(
                            pq.M,
                            pq.nbits,
                            sim_table,
                            codes + saved_j[0] * pq.code_size,
                            codes + saved_j[1] * pq.code_size,
                            codes + saved_j[2] * pq.code_size,
                            codes + saved_j[3] * pq.code_size,
                            distance_0,
                            distance_1,
                            distance_2,
                            distance_3);

                    res.add(saved_j[0], dis0 + distance_0, nscan);
                    res.add(saved_j[1], dis0 + distance_1, nscan);
                    res.add(saved_j[2], dis0 + distance_2, nscan);
                    res.add(saved_j[3], dis0 + distance_3, nscan);
                    counter = 0;
                }
            }

            for (int kk = 0; kk < counter; kk++) {
                float dis = dis0 +
                        PQCodeDist::distance_single_code(
                                    pq.M,
                                    pq.nbits,
                                    sim_table,
                                    codes + saved_j[kk] * pq.code_size);
                res.add(saved_j[kk], dis, nscan);
            }
        }

        res.flush_scan_cnt(nscan);
    }

    /// tables are not precomputed, but pointers are provided to the
    /// relevant X_c|x_r tables
    template <class SearchResultType>
    void scan_list_with_pointer(
            size_t ncode,
            const uint8_t* codes,
            SearchResultType& res) const {
        size_t nscan = 0;
        FAISS_THROW_IF_NOT_MSG(
                sim_table_ptrs[0],
                "mode 1 scan requires non-null pointer tables "
                "(by_residual must be true)");
        for (size_t j = 0; j < ncode; j++, codes += pq.code_size) {
            if (res.skip_entry(j)) {
                continue;
            }
            res.add(j, distance_single_code_pointer_tables(codes), nscan);
        }
        res.flush_scan_cnt(nscan);
    }

    float on_the_fly_dis0 = 0;

    void prepare_on_the_fly_distance() {
        on_the_fly_dis0 = 0;
        if (!by_residual) {
            return;
        }
        if (METRIC_TYPE == METRIC_INNER_PRODUCT) {
            ivfpq.quantizer->reconstruct(key, residual_vec);
            on_the_fly_dis0 = fvec_inner_product(residual_vec, qi, d);
        } else {
            ivfpq.quantizer->compute_residual(qi, residual_vec, key);
        }
    }

    float distance_to_code_on_the_fly(const uint8_t* code) const {
        pq.decode(code, decoded_vec);
        if (METRIC_TYPE == METRIC_INNER_PRODUCT) {
            return on_the_fly_dis0 + fvec_inner_product(decoded_vec, qi, d);
        }
        const float* dvec = by_residual ? residual_vec : qi;
        return fvec_L2sqr(decoded_vec, dvec, d);
    }

    float distance_single_code_pointer_tables(const uint8_t* code) const {
        PQDecoder decoder(code, pq.nbits);
        float dis = dis0;
        const float* tab = sim_table_2;
        for (size_t m = 0; m < pq.M; m++) {
            int ci = decoder.decode();
            dis += sim_table_ptrs[m][ci] - 2 * tab[ci];
            tab += pq.ksub;
        }
        return dis;
    }

    /// nothing is precomputed: access residuals on-the-fly
    template <class SearchResultType>
    void scan_on_the_fly_dist(
            size_t ncode,
            const uint8_t* codes,
            SearchResultType& res) const {
        size_t nscan = 0;
        for (size_t j = 0; j < ncode; j++, codes += pq.code_size) {
            if (!res.skip_entry(j)) {
                res.add(j, distance_to_code_on_the_fly(codes), nscan);
            }
        }
        res.flush_scan_cnt(nscan);
    }

    /*****************************************************
     * Scanning codes with polysemous filtering
     *****************************************************/

    // This is the baseline version of scan_list_polysemous_hc().
    // It demonstrates what this function actually does.

    //     template <class HammingComputer, class SearchResultType>
    //     void scan_list_polysemous_hc(
    //             size_t ncode,
    //             const uint8_t* codes,
    //             SearchResultType& res) const {
    //         int ht = ivfpq.polysemous_ht;
    //         size_t n_hamming_pass = 0, nup = 0;
    //
    //         int code_size = pq.code_size;
    //
    //         HammingComputer hc(q_code.data(), code_size);
    //
    //         for (size_t j = 0; j < ncode; j++, codes += code_size) {
    //             if (res.skip_entry(j)) {
    //                 continue;
    //             }
    //             const uint8_t* b_code = codes;
    //             int hd = hc.hamming(b_code);
    //             if (hd < ht) {
    //                 n_hamming_pass++;
    //
    //                 float dis =
    //                         dis0 +
    //                         PQCodeDist::distance_single_code(
    //                             pq, sim_table, codes);
    //
    //                 res.add(j, dis);
    //             }
    //         }
    // #pragma omp critical
    //         { indexIVFPQ_stats.n_hamming_pass += n_hamming_pass; }
    //     }

    // This is the modified version of scan_list_with_tables().
    // It was observed that doing manual unrolling of the loop that
    //    utilizes distance_single_code() speeds up the computations.

    template <class HammingComputer, class SearchResultType>
    void scan_list_polysemous_hc(
            size_t ncode,
            const uint8_t* codes,
            SearchResultType& res) const {
        int ht = ivfpq.polysemous_ht;
        size_t n_hamming_pass = 0;
        size_t nscan = 0;

        FAISS_THROW_IF_NOT(
                pq.code_size <=
                static_cast<size_t>(std::numeric_limits<int>::max()));
        int code_size = static_cast<int>(pq.code_size);

        size_t saved_j[8] = {};
        int counter = 0;

        HammingComputer hc(q_code.data(), code_size);

        for (size_t j = 0; j < (ncode / 4) * 4; j += 4) {
            const uint8_t* b_code = codes + j * code_size;

            // Unrolling is a key. Basically, doing multiple popcount
            // operations one after another speeds things up.

            // Skipped entries score INT_MAX so they can never pass the
            // hd < ht test (every legal polysemous_ht is far below it).
            int hd0 = (res.skip_entry(j + 0))
                    ? std::numeric_limits<int>::max()
                    : hc.hamming(b_code + 0 * code_size);
            int hd1 = (res.skip_entry(j + 1))
                    ? std::numeric_limits<int>::max()
                    : hc.hamming(b_code + 1 * code_size);
            int hd2 = (res.skip_entry(j + 2))
                    ? std::numeric_limits<int>::max()
                    : hc.hamming(b_code + 2 * code_size);
            int hd3 = (res.skip_entry(j + 3))
                    ? std::numeric_limits<int>::max()
                    : hc.hamming(b_code + 3 * code_size);

            saved_j[counter] = j + 0;
            counter = (hd0 < ht) ? (counter + 1) : counter;
            saved_j[counter] = j + 1;
            counter = (hd1 < ht) ? (counter + 1) : counter;
            saved_j[counter] = j + 2;
            counter = (hd2 < ht) ? (counter + 1) : counter;
            saved_j[counter] = j + 3;
            counter = (hd3 < ht) ? (counter + 1) : counter;

            if (counter >= 4) {
                // process four codes at the same time
                n_hamming_pass += 4;

                float distance_0 = 0;
                float distance_1 = 0;
                float distance_2 = 0;
                float distance_3 = 0;
                PQCodeDist::distance_four_codes(
                        pq.M,
                        pq.nbits,
                        sim_table,
                        codes + saved_j[0] * pq.code_size,
                        codes + saved_j[1] * pq.code_size,
                        codes + saved_j[2] * pq.code_size,
                        codes + saved_j[3] * pq.code_size,
                        distance_0,
                        distance_1,
                        distance_2,
                        distance_3);

                res.add(saved_j[0], dis0 + distance_0, nscan);
                res.add(saved_j[1], dis0 + distance_1, nscan);
                res.add(saved_j[2], dis0 + distance_2, nscan);
                res.add(saved_j[3], dis0 + distance_3, nscan);

                counter -= 4;
                saved_j[0] = saved_j[4];
                saved_j[1] = saved_j[5];
                saved_j[2] = saved_j[6];
                saved_j[3] = saved_j[7];
            }
        }

        for (int kk = 0; kk < counter; kk++) {
            n_hamming_pass++;

            float dis = dis0 +
                    PQCodeDist::distance_single_code(
                                pq.M,
                                pq.nbits,
                                sim_table,
                                codes + saved_j[kk] * pq.code_size);

            res.add(saved_j[kk], dis, nscan);
        }

        // process leftovers
        for (size_t j = (ncode / 4) * 4; j < ncode; j++) {
            if (res.skip_entry(j)) {
                continue;
            }
            const uint8_t* b_code = codes + j * code_size;
            int hd = hc.hamming(b_code);
            if (hd < ht) {
                n_hamming_pass++;

                float dis = dis0 +
                        PQCodeDist::distance_single_code(
                                    pq.M,
                                    pq.nbits,
                                    sim_table,
                                    codes + j * code_size);

                res.add(j, dis, nscan);
            }
        }

        res.flush_scan_cnt(nscan);

        detail::atomic_fetch_add_relaxed(
                indexIVFPQ_stats.n_hamming_pass, n_hamming_pass);
    }

    template <class SearchResultType>
    void scan_list_polysemous(
            size_t ncode,
            const uint8_t* codes,
            SearchResultType& res) const {
        with_HammingComputer<PQCodeDist::simd_level>(
                pq.code_size, [&]<class HammingComputer>() {
                    this->scan_list_polysemous_hc<
                            HammingComputer,
                            SearchResultType>(ncode, codes, res);
                });
    }
};

/* We put as many parameters as possible in template. Hopefully the
 * gain in runtime is worth the code bloat.
 *
 * C is the comparator < or >, it is directly related to METRIC_TYPE.
 *
 * precompute_mode is how much we precompute (2 = precompute distance tables,
 * 1 = precompute pointers to distances, 0 = compute distances one by one).
 *
 * use_sel: store or ignore the IDSelector
 */
template <MetricType METRIC_TYPE, class C, class PQCodeDist, bool use_sel>
struct IVFPQScanner : IVFPQScannerT<idx_t, METRIC_TYPE, PQCodeDist>,
                      InvertedListScanner {
    using InvertedListScanner::scan_codes;
    int precompute_mode;
    const IDSelector* sel;

    IVFPQScanner(
            const IndexIVFPQ& ivfpq_in,
            bool store_pairs_in,
            int precompute_mode_in,
            const IDSelector* sel_in)
            : IVFPQScannerT<idx_t, METRIC_TYPE, PQCodeDist>(ivfpq_in, nullptr),
              precompute_mode(precompute_mode_in),
              sel(sel_in) {
        this->store_pairs = store_pairs_in;
        this->keep_max = is_similarity_metric(METRIC_TYPE);
        this->code_size = this->pq.code_size;
    }

    void set_query(const float* query) override {
        if (precompute_mode == 0) {
            this->qi = query;
        } else {
            this->init_query(query);
        }
    }

    void set_list(idx_t list_no_in, float coarse_dis_in) override {
        this->list_no = list_no_in;
        this->init_list(list_no_in, coarse_dis_in, precompute_mode);
        if (precompute_mode == 0) {
            this->prepare_on_the_fly_distance();
        }
    }

    float distance_to_code(const uint8_t* code) const override {
        if (precompute_mode == 0) {
            return this->distance_to_code_on_the_fly(code);
        }
        if (precompute_mode == 1) {
            FAISS_THROW_IF_NOT_MSG(
                    this->sim_table_ptrs[0],
                    "mode 1 distance_to_code requires non-null pointer "
                    "tables (by_residual must be true)");
            // Fused mode-1 distance, shared with scan_list_with_pointer.
            return this->distance_single_code_pointer_tables(code);
        }
        if (precompute_mode == 2) {
            return this->dis0 +
                    PQCodeDist::distance_single_code(
                            this->pq.M, this->pq.nbits, this->sim_table, code);
        }
        FAISS_THROW_MSG("bad precomp mode");
    }

    void distances_to_codes(size_t n, const uint8_t* codes, float* distances)
            const override {
        // Where gathers are fast (Intel), the block kernel is faster at
        // M <= 64, and the per-code gather kernels are faster at M = 128
        // unless all cores are busy.
        if constexpr (
                has_scalar_8bit_kernel<THE_SIMD_LEVEL>() &&
                std::is_same_v<typename PQCodeDist::PQDecoder, PQDecoder8>) {
            if (precompute_mode == 2 && n >= kPQBlockMinCodes &&
                (SIMDConfig::scalar_gather || this->pq.M <= 64)) {
                pq_distances_8bit_by_block<THE_SIMD_LEVEL>(
                        this->pq.M,
                        this->sim_table,
                        this->dis0,
                        n,
                        codes,
                        distances);
                return;
            }
        }
        InvertedListScanner::distances_to_codes(n, codes, distances);
    }

    size_t scan_codes(
            size_t ncode,
            const uint8_t* codes,
            const idx_t* ids,
            ResultHandler& handler) const override {
        WrappedSearchResult<C, use_sel> res(
                this->key,
                ncode,
                this->store_pairs ? nullptr : ids,
                this->sel,
                handler);

        if (this->polysemous_ht > 0) {
            FAISS_THROW_IF_NOT(precompute_mode == 2);
            this->scan_list_polysemous(ncode, codes, res);
        } else if (precompute_mode == 2) {
            this->scan_list_with_table(ncode, codes, res);
        } else if (precompute_mode == 1) {
            this->scan_list_with_pointer(ncode, codes, res);
        } else if (precompute_mode == 0) {
            this->scan_on_the_fly_dist(ncode, codes, res);
        } else {
            FAISS_THROW_MSG("bad precomp mode");
        }
        return res.nup;
    }
};

template <SIMDLevel SL>
InvertedListScanner* make_IVFPQInvertedListScanner(
        const IndexIVFPQ& ivfpq,
        bool store_pairs,
        const IDSelector* sel,
        IndexIVFPQ::ScannerMode mode);

template <SIMDLevel SL>
inline InvertedListScanner* make_IVFPQInvertedListScanner(
        const IndexIVFPQ& ivfpq,
        bool store_pairs,
        const IDSelector* sel) {
    return make_IVFPQInvertedListScanner<SL>(
            ivfpq, store_pairs, sel, IndexIVFPQ::ScannerMode::Precomputed);
}

// NOLINTNEXTLINE(facebook-hte-MisplacedTemplateSpecialization)
template <>
InvertedListScanner* make_IVFPQInvertedListScanner<THE_SIMD_LEVEL>(
        const IndexIVFPQ& ivfpq,
        bool store_pairs,
        const IDSelector* sel,
        IndexIVFPQ::ScannerMode mode) {
    FAISS_THROW_IF_NOT_FMT(
            ivfpq.use_precomputed_table >= -1 &&
                    ivfpq.use_precomputed_table <= 2,
            "invalid use_precomputed_table %d (must be -1, 0, 1 or 2)",
            ivfpq.use_precomputed_table);

    const double avg_list_len =
            ivfpq.nlist > 0 ? (double)ivfpq.ntotal / (double)ivfpq.nlist : 0.0;
    const bool use_pointer_tables = ivfpq.use_precomputed_table > 0 &&
            ivfpq.by_residual && ivfpq.metric_type == METRIC_L2 &&
            ivfpq.polysemous_ht == 0 &&
            avg_list_len * 4.0 < (double)ivfpq.pq.ksub;
    const int precompute_mode = mode == IndexIVFPQ::ScannerMode::Precomputed
            ? (use_pointer_tables ? 1 : 2)
            : 0;
    auto make = [&]<class PQCodeDist, bool use_sel>() -> InvertedListScanner* {
        if (ivfpq.metric_type == METRIC_INNER_PRODUCT) {
            return new IVFPQScanner<
                    METRIC_INNER_PRODUCT,
                    CMin<float, idx_t>,
                    PQCodeDist,
                    use_sel>(ivfpq, store_pairs, precompute_mode, sel);
        } else if (ivfpq.metric_type == METRIC_L2) {
            return new IVFPQScanner<
                    METRIC_L2,
                    CMax<float, idx_t>,
                    PQCodeDist,
                    use_sel>(ivfpq, store_pairs, precompute_mode, sel);
        } else {
            FAISS_THROW_MSG("unsupported metric type");
        }
    };

    auto with_decoder = [&]<bool use_sel>() -> InvertedListScanner* {
        if (ivfpq.pq.nbits == 8) {
            if constexpr (has_scalar_8bit_kernel<THE_SIMD_LEVEL>()) {
                if (use_scalar_8bit_kernel<THE_SIMD_LEVEL>(ivfpq.pq.M)) {
                    return make.template operator()<
                            PQCodeDistanceScalar8Dist<THE_SIMD_LEVEL>,
                            use_sel>();
                }
            }
            return make.template
            operator()<PQCodeDistance<PQDecoder8, THE_SIMD_LEVEL>, use_sel>();
        } else if (ivfpq.pq.nbits == 16) {
            return make.template
            operator()<PQCodeDistance<PQDecoder16, THE_SIMD_LEVEL>, use_sel>();
        } else {
            return make.template operator()<
                    PQCodeDistance<PQDecoderGeneric, THE_SIMD_LEVEL>,
                    use_sel>();
        }
    };

    if (sel) {
        return with_decoder.template operator()<true>();
    } else {
        return with_decoder.template operator()<false>();
    }
}

} // namespace pq_code_distance
} // namespace faiss
