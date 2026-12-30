/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Structures that collect search results from distance computations
 */

#pragma once

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/InvertedListScannerStats.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/partitioning.h>
#include <faiss/utils/simd_levels.h>
#include <algorithm>
#include <iostream>

namespace faiss {

/* result handlers for a single query */

template <typename T, typename TI>
struct ResultHandlerUnordered {
    // if not better than threshold, then not necessary to call add_result
    T threshold{};

    // per-list scan statistics populated by inverted-list scanners
    InvertedListScannerStats stats;

    // return whether threshold was updated
    virtual bool add_result(T dis, TI idx) = 0;

    virtual ~ResultHandlerUnordered() {}
};

// handler for a single query
template <class C>
struct ResultHandlerT : ResultHandlerUnordered<typename C::T, typename C::TI> {
    ResultHandlerT() {
        this->threshold = C::neutral();
    }

    virtual ~ResultHandlerT() {}
};

// generic handler for searching in float indexes
using ResultHandler = ResultHandlerUnordered<float, idx_t>;

/*****************************************************************
 * The classes below are intended to be used as template arguments
 * they handle results for batches of queries (size nq).
 * They can be called in two ways:
 * - by instantiating a SingleResultHandler that tracks results for a single
 *   query
 * - with begin_multiple/add_results/end_multiple calls where a whole block of
 *   results is submitted
 * All classes are templated on C which to define whether the min or the max of
 * results is to be kept, and on sel, so that the codepaths for with / without
 * selector can be separated at compile time.
 *****************************************************************/

template <class C, bool use_sel = false>
struct BlockResultHandler {
    size_t nq; // number of queries for which we search
    const IDSelector* sel;

    explicit BlockResultHandler(size_t nq_, const IDSelector* sel_ = nullptr)
            : nq(nq_), sel(sel_) {
        assert(!use_sel || sel);
    }

    // currently handled query range
    size_t i0 = 0, i1 = 0;

    // start collecting results for queries [i0, i1)
    virtual void begin_multiple(size_t i0_2, size_t i1_2) {
        this->i0 = i0_2;
        this->i1 = i1_2;
    }

    // add results for queries [i0, i1) and database [j0, j1)
    virtual void add_results(size_t, size_t, const typename C::T*) {}

    // series of results for queries i0..i1 is done
    virtual void end_multiple() {}

    virtual ~BlockResultHandler() {}

    bool is_in_selection(idx_t i) const {
        return !use_sel || sel->is_member(i);
    }
};

/*****************************************************************
 * Convenience classes for float Indexes
 *****************************************************************/

// fake BlockResultHandler for a single query
template <class C, bool use_sel>
struct SingleQueryBlockResultHandler : BlockResultHandler<C, use_sel> {
    using T = typename C::T;
    using TI = typename C::TI;
    using BlockResultHandler<C, use_sel>::i0;
    using BlockResultHandler<C, use_sel>::i1;

    ResultHandler& the_handler;

    explicit SingleQueryBlockResultHandler(
            ResultHandler& the_handler_in,
            const IDSelector* sel_in = nullptr)
            : BlockResultHandler<C, use_sel>(1, sel_in),
              the_handler(the_handler_in) {}

    struct SingleResultHandler : ResultHandlerT<C> {
        ResultHandler& the_handler;
        using ResultHandlerT<C>::threshold;

        explicit SingleResultHandler(SingleQueryBlockResultHandler& hr)
                : the_handler(hr.the_handler) {
            threshold = the_handler.threshold;
        }

        /// begin results for query # i
        void begin(const size_t /* qid */) {
            threshold = the_handler.threshold;
        }

        /// add one result for query i
        bool add_result(T dis, TI idx) final {
            bool updated = the_handler.add_result(dis, idx);
            threshold = the_handler.threshold;
            return updated;
        }

        /// series of results for query i is done
        void end() {}
    };
};

/*****************************************************************
 * Common ancestor for top-k search results.
 *****************************************************************/

template <class C, bool use_sel = false>
struct TopkBlockResultHandler : BlockResultHandler<C, use_sel> {
    using T = typename C::T;
    using TI = typename C::TI;
    T* dis_tab;
    TI* ids_tab;

    int64_t k; // number of results to keep

    TopkBlockResultHandler(
            size_t nq_,
            T* dis_tab_,
            TI* ids_tab_,
            size_t k_,
            const IDSelector* sel_ = nullptr)
            : BlockResultHandler<C, use_sel>(nq_, sel_),
              dis_tab(dis_tab_),
              ids_tab(ids_tab_),
              k(k_) {}

    ~TopkBlockResultHandler() {}
};

/*****************************************************************
 * Single best result handler.
 * Tracks the only best result, thus avoiding storing
 * some temporary data in memory.
 *****************************************************************/

template <class C, bool use_sel = false>
struct Top1BlockResultHandler : TopkBlockResultHandler<C, use_sel> {
    using T = typename C::T;
    using TI = typename C::TI;
    using BlockResultHandler<C, use_sel>::i0;
    using BlockResultHandler<C, use_sel>::i1;

    Top1BlockResultHandler(
            size_t nq_,
            T* dis_tab_,
            TI* ids_tab_,
            const IDSelector* sel_ = nullptr)
            : TopkBlockResultHandler<C, use_sel>(
                      nq_,
                      dis_tab_,
                      ids_tab_,
                      1,
                      sel_) {}

    struct SingleResultHandler : ResultHandlerT<C> {
        Top1BlockResultHandler& hr;
        using ResultHandlerT<C>::threshold;

        TI min_idx;
        size_t current_idx = 0;

        explicit SingleResultHandler(Top1BlockResultHandler& hr_) : hr(hr_) {}

        /// begin results for query # i
        void begin(const size_t current_idx_2) {
            this->current_idx = current_idx_2;
            threshold = C::neutral();
            min_idx = -1;
        }

        /// add one result for query i
        bool add_result(T dis, TI idx) final {
            if (C::cmp(this->threshold, dis)) {
                threshold = dis;
                min_idx = idx;
                return true;
            }
            return false;
        }

        /// series of results for query i is done
        void end() {
            hr.dis_tab[current_idx] = threshold;
            hr.ids_tab[current_idx] = min_idx;
        }
    };

    /// begin
    void begin_multiple(size_t i0_in, size_t i1_in) final {
        this->i0 = i0_in;
        this->i1 = i1_in;

        for (size_t i = i0; i < i1; i++) {
            this->dis_tab[i] = C::neutral();
            this->ids_tab[i] = -1;
        }
    }

    /// add results for query i0..i1 and j0..j1
    /// Implemented in result_handler.cpp; dispatches via
    /// with_simd_level to top1_add_results_tpl<C, use_sel, SL>.
    void add_results(size_t j0, size_t j1, const T* dis_tab_2) final;

    void add_result(const size_t i, const T dis, const TI idx) {
        auto& min_distance = this->dis_tab[i];
        auto& min_index = this->ids_tab[i];

        if (C::cmp(min_distance, dis)) {
            min_distance = dis;
            min_index = idx;
        }
    }
};

/*****************************************************************
 * Two best results handler.
 * Keeps the two best results of each query, best first, without a heap.
 *****************************************************************/

/** Insert a result into a pair sorted best first.
 *
 * Results are ordered by C::cmp2, as in the heaps: equal distances are
 * ordered by id (the lower id first for CMax, the higher id first for CMin).
 *
 * @param dis   distance of the result
 * @param idx   id of the result
 * @param dis2  in/out: the two best distances, best first, size 2
 * @param ids2  in/out: their ids (-1 for none), size 2
 */
template <class C>
inline void top2_insert(
        typename C::T dis,
        typename C::TI idx,
        typename C::T* dis2,
        typename C::TI* ids2) {
    if (C::cmp2(dis2[1], dis, ids2[1], idx)) {
        const bool first = C::cmp2(dis2[0], dis, ids2[0], idx);
        dis2[1] = first ? dis2[0] : dis;
        ids2[1] = first ? ids2[0] : idx;
        if (first) {
            dis2[0] = dis;
            ids2[0] = idx;
        }
    }
}

/** Top-2 search results: query i's two best results, best first, are stored
 * at dis_tab[2 * i] and ids_tab[2 * i]. Queries with fewer than two results
 * get C::neutral() and id -1. Results are admitted as in the heaps (strict
 * comparison against the current second best, so NaN is never admitted) and
 * equal distances are ordered as in top2_insert, so the results match the
 * heap handler's.
 */
template <class C, bool use_sel = false>
struct Top2BlockResultHandler : TopkBlockResultHandler<C, use_sel> {
    using T = typename C::T;
    using TI = typename C::TI;
    using BlockResultHandler<C, use_sel>::i0;
    using BlockResultHandler<C, use_sel>::i1;

    Top2BlockResultHandler(
            size_t nq_,
            T* dis_tab_,
            TI* ids_tab_,
            const IDSelector* sel_ = nullptr)
            : TopkBlockResultHandler<C, use_sel>(
                      nq_,
                      dis_tab_,
                      ids_tab_,
                      2,
                      sel_) {}

    struct SingleResultHandler : ResultHandlerT<C> {
        Top2BlockResultHandler& hr;
        using ResultHandlerT<C>::threshold;

        T dis2[2];
        TI ids2[2];
        size_t current_idx = 0;

        explicit SingleResultHandler(Top2BlockResultHandler& hr_) : hr(hr_) {}

        /// begin results for query # i
        void begin(const size_t current_idx_2) {
            current_idx = current_idx_2;
            threshold = dis2[0] = dis2[1] = C::neutral();
            ids2[0] = ids2[1] = -1;
        }

        /// add one result for query i; threshold is the second best
        bool add_result(T dis, TI idx) final {
            if (C::cmp(threshold, dis)) {
                top2_insert<C>(dis, idx, dis2, ids2);
                threshold = dis2[1];
                return true;
            }
            return false;
        }

        /// series of results for query i is done
        void end() {
            std::copy(dis2, dis2 + 2, hr.dis_tab + 2 * current_idx);
            std::copy(ids2, ids2 + 2, hr.ids_tab + 2 * current_idx);
        }
    };

    /// begin
    void begin_multiple(size_t i0_in, size_t i1_in) final {
        this->i0 = i0_in;
        this->i1 = i1_in;
        std::fill(this->dis_tab + 2 * i0, this->dis_tab + 2 * i1, C::neutral());
        std::fill(this->ids_tab + 2 * i0, this->ids_tab + 2 * i1, TI(-1));
    }

    /// add results for query i0..i1 and j0..j1
    /// Implemented in result_handler.cpp; dispatches via
    /// with_simd_level to top2_add_results_tpl<C, use_sel, SL>.
    void add_results(size_t j0, size_t j1, const T* dis_tab_2) final;
};

/*****************************************************************
 * Heap based result handler
 *****************************************************************/

template <class C, bool use_sel = false>
struct HeapResultHandler : ResultHandlerT<C> {
    using T = typename C::T;
    using TI = typename C::TI;
    using ResultHandlerT<C>::threshold;
    size_t k;

    T* heap_dis;
    TI* heap_ids;

    HeapResultHandler(size_t k_, T* heap_dis_, TI* heap_ids_)
            : k(k_), heap_dis(heap_dis_), heap_ids(heap_ids_) {
        if (heap_dis) {
            this->threshold = heap_dis[0];
        }
    }

    /// add one result for query i
    bool add_result(T dis, TI idx) final {
        if (C::cmp(threshold, dis)) {
            heap_replace_top<C>(k, heap_dis, heap_ids, dis, idx);
            threshold = heap_dis[0];
            return true;
        }
        return false;
    }
};

template <class C, bool use_sel = false>
struct HeapBlockResultHandler : TopkBlockResultHandler<C, use_sel> {
    using T = typename C::T;
    using TI = typename C::TI;
    using BlockResultHandler<C, use_sel>::i0;
    using BlockResultHandler<C, use_sel>::i1;
    using TopkBlockResultHandler<C, use_sel>::k;

    HeapBlockResultHandler(
            size_t nq_,
            T* dis_tab_,
            TI* ids_tab_,
            size_t k_,
            const IDSelector* sel_ = nullptr)
            : TopkBlockResultHandler<C, use_sel>(
                      nq_,
                      dis_tab_,
                      ids_tab_,
                      k_,
                      sel_) {}

    /******************************************************
     * API for 1 result at a time (each SingleResultHandler is
     * called from 1 thread)
     */

    struct SingleResultHandler : HeapResultHandler<C, use_sel> {
        HeapBlockResultHandler& hr;

        explicit SingleResultHandler(HeapBlockResultHandler& hr_)
                : HeapResultHandler<C, use_sel>(hr_.k, nullptr, nullptr),
                  hr(hr_) {}

        /// begin results for query # i
        void begin(size_t i) {
            this->heap_dis = hr.dis_tab + i * this->k;
            this->heap_ids = hr.ids_tab + i * this->k;
            heap_heapify<C>(this->k, this->heap_dis, this->heap_ids);
            this->threshold = this->heap_dis[0];
        }

        /// series of results for query i is done
        void end() {
            heap_reorder<C>(this->k, this->heap_dis, this->heap_ids);
        }
    };

    /******************************************************
     * API for multiple results (called from 1 thread)
     */

    /// begin
    void begin_multiple(size_t i0_2, size_t i1_2) final {
        this->i0 = i0_2;
        this->i1 = i1_2;
        for (size_t i = i0; i < i1; i++) {
            heap_heapify<C>(
                    k, this->dis_tab + i * this->k, this->ids_tab + i * k);
        }
    }

    /// add results for query i0..i1 and j0..j1
    void add_results(size_t j0, size_t j1, const T* dis_in) final {
#pragma omp parallel for
        for (int64_t i = static_cast<int64_t>(i0); i < static_cast<int64_t>(i1);
             i++) {
            T* heap_dis = this->dis_tab + i * k;
            TI* heap_ids = this->ids_tab + i * k;
            const T* dis_tab_i =
                    dis_in + (j1 - j0) * (i - static_cast<int64_t>(i0)) - j0;
            T thresh = heap_dis[0];
            for (size_t j = j0; j < j1; j++) {
                T dis = dis_tab_i[j];
                if (C::cmp(thresh, dis)) {
                    heap_replace_top<C>(k, heap_dis, heap_ids, dis, j);
                    thresh = heap_dis[0];
                }
            }
        }
    }

    /// series of results for queries i0..i1 is done
    void end_multiple() final {
#pragma omp parallel for schedule(static) if ((i1 - i0) * k >= 1024)
        for (int64_t i = static_cast<int64_t>(i0); i < static_cast<int64_t>(i1);
             i++) {
            heap_reorder<C>(k, this->dis_tab + i * k, this->ids_tab + i * k);
        }
    }
};

/*****************************************************************
 * Reservoir result handler
 *
 * A reservoir is a result array of size capacity > n (number of requested
 * results) all results below a threshold are stored in an arbitrary order.
 *When the capacity is reached, a new threshold is chosen by partitioning
 *the distance array.
 *****************************************************************/

/// Reservoir for a single query
template <class C>
struct ReservoirTopN : ResultHandlerT<C> {
    using T = typename C::T;
    using TI = typename C::TI;
    using ResultHandlerT<C>::threshold;

    T* vals;
    TI* ids;

    size_t i;        // number of stored elements
    size_t n;        // number of requested elements
    size_t capacity; // size of storage

    ReservoirTopN() {}

    ReservoirTopN(size_t n_, size_t capacity_, T* vals_, TI* ids_)
            : vals(vals_), ids(ids_), i(0), n(n_), capacity(capacity_) {
        assert(n < capacity);
        threshold = C::neutral();
    }

    bool add_result(T val, TI id) final {
        bool updated_threshold = false;
        if (C::cmp(threshold, val)) {
            if (i == capacity) {
                shrink_fuzzy();
                updated_threshold = true;
            }
            vals[i] = val;
            ids[i] = id;
            i++;
        }
        return updated_threshold;
    }

    void add(T val, TI id) {
        add_result(val, id);
    }

    // reduce storage from capacity to anything
    // between n and (capacity + n) / 2
    void shrink_fuzzy() {
        assert(i == capacity);

        threshold = partition_fuzzy<C>(
                vals, ids, capacity, n, (capacity + n) / 2, &i);
    }

    void shrink() {
        threshold = partition<C>(vals, ids, i, n);
        i = n;
    }

    void to_result(T* heap_dis, TI* heap_ids) const {
        for (size_t j = 0; j < std::min(i, n); j++) {
            heap_push<C>(j + 1, heap_dis, heap_ids, vals[j], ids[j]);
        }

        if (i < n) {
            heap_reorder<C>(i, heap_dis, heap_ids);
            // add empty results
            heap_heapify<C>(n - i, heap_dis + i, heap_ids + i);
        } else {
            // add remaining elements
            heap_addn<C>(n, heap_dis, heap_ids, vals + n, ids + n, i - n);
            heap_reorder<C>(n, heap_dis, heap_ids);
        }
    }
};

template <class C, bool use_sel = false>
struct ReservoirBlockResultHandler : TopkBlockResultHandler<C, use_sel> {
    using T = typename C::T;
    using TI = typename C::TI;
    using BlockResultHandler<C, use_sel>::i0;
    using BlockResultHandler<C, use_sel>::i1;
    using TopkBlockResultHandler<C, use_sel>::k;

    size_t capacity; // capacity of the reservoirs

    ReservoirBlockResultHandler(
            size_t nq_,
            T* dis_tab_,
            TI* ids_tab_,
            size_t k_,
            const IDSelector* sel_ = nullptr)
            : TopkBlockResultHandler<C, use_sel>(
                      nq_,
                      dis_tab_,
                      ids_tab_,
                      k_,
                      sel_) {
        // double then round up to multiple of 16 (for SIMD alignment)
        capacity = (2 * k + 15) & ~15;
    }

    /******************************************************
     * API for 1 result at a time (each SingleResultHandler is
     * called from 1 thread)
     */

    struct SingleResultHandler : ReservoirTopN<C> {
        ReservoirBlockResultHandler& hr;

        std::vector<T> reservoir_dis;
        std::vector<TI> reservoir_ids;

        explicit SingleResultHandler(ReservoirBlockResultHandler& hr_)
                : ReservoirTopN<C>(hr_.k, hr_.capacity, nullptr, nullptr),
                  hr(hr_) {}

        size_t qno;

        /// begin results for query # i
        void begin(size_t qno_2) {
            reservoir_dis.resize(hr.capacity);
            reservoir_ids.resize(hr.capacity);
            this->vals = reservoir_dis.data();
            this->ids = reservoir_ids.data();
            this->i = 0; // size of reservoir
            this->threshold = C::neutral();
            this->qno = qno_2;
        }

        /// series of results for query qno is done
        void end() {
            T* heap_dis = hr.dis_tab + qno * hr.k;
            TI* heap_ids = hr.ids_tab + qno * hr.k;
            this->to_result(heap_dis, heap_ids);
        }
    };

    /******************************************************
     * API for multiple results (called from 1 thread)
     */

    std::vector<T> reservoir_dis;
    std::vector<TI> reservoir_ids;
    std::vector<ReservoirTopN<C>> reservoirs;

    /// begin
    void begin_multiple(size_t i0_2, size_t i1_2) {
        this->i0 = i0_2;
        this->i1 = i1_2;
        reservoir_dis.resize((i1 - i0) * capacity);
        reservoir_ids.resize((i1 - i0) * capacity);
        reservoirs.clear();
        for (size_t i = i0_2; i < i1_2; i++) {
            reservoirs.emplace_back(
                    this->k,
                    capacity,
                    reservoir_dis.data() + (i - i0_2) * capacity,
                    reservoir_ids.data() + (i - i0_2) * capacity);
        }
    }

    /// add results for query i0..i1 and j0..j1
    /// Implemented in result_handler.cpp; dispatches via
    /// with_simd_level to reservoir_add_results_tpl<C, use_sel, SL>.
    void add_results(size_t j0, size_t j1, const T* dis_in);

    /// series of results for queries i0..i1 is done
    void end_multiple() final {
#pragma omp parallel for schedule(static) if ((i1 - i0) * this->k >= 1024)
        for (int64_t i = static_cast<int64_t>(i0); i < static_cast<int64_t>(i1);
             i++) {
            reservoirs[i - static_cast<int64_t>(i0)].to_result(
                    this->dis_tab + i * this->k, this->ids_tab + i * this->k);
        }
    }
};

/*****************************************************************
 * Result handler for range searches
 *****************************************************************/

template <class C, bool use_sel = false>
struct RangeResultHandler : ResultHandlerT<C> {
    using T = typename C::T;
    using TI = typename C::TI;
    using ResultHandlerT<C>::threshold;

    RangeQueryResult* qr = nullptr;

    RangeResultHandler(RangeQueryResult* qr_, T threshold_) : qr(qr_) {
        this->threshold = threshold_;
    }

    /// add one result for query i
    bool add_result(T dis, TI idx) final {
        if (C::cmp(threshold, dis)) {
            qr->add(dis, idx);
            return true;
        }
        return false;
    }
};

template <class C, bool use_sel = false>
struct RangeSearchBlockResultHandler : BlockResultHandler<C, use_sel> {
    using T = typename C::T;
    using TI = typename C::TI;
    using BlockResultHandler<C, use_sel>::i0;
    using BlockResultHandler<C, use_sel>::i1;

    RangeSearchResult* res;
    T radius;

    RangeSearchBlockResultHandler(
            RangeSearchResult* res_,
            float radius_,
            const IDSelector* sel_ = nullptr)
            : BlockResultHandler<C, use_sel>(res_->nq, sel_),
              res(res_),
              radius(radius_) {}

    /******************************************************
     * API for 1 result at a time (each SingleResultHandler is
     * called from 1 thread)
     ******************************************************/

    struct SingleResultHandler : RangeResultHandler<C> {
        // almost the same interface as RangeSearchResultHandler
        using ResultHandlerT<C>::threshold;
        RangeSearchPartialResult pres;

        explicit SingleResultHandler(RangeSearchBlockResultHandler& rh)
                : RangeResultHandler<C>(nullptr, rh.radius), pres(rh.res) {}

        /// begin results for query # i
        void begin(size_t i) {
            this->qr = &pres.new_result(i);
        }

        /// series of results for query i is done
        void end() {}

        ~SingleResultHandler() {
            try {
                // finalize the partial result
                pres.finalize();
            } catch ([[maybe_unused]] const faiss::FaissException& e) {
                // Do nothing if allocation fails in finalizing partial
                // results.
#ifndef NDEBUG
                std::cerr << e.what() << std::endl;
#endif
            }
        }
    };

    /******************************************************
     * API for multiple results (called from 1 thread)
     ******************************************************/

    std::vector<RangeSearchPartialResult*> partial_results;
    std::vector<size_t> j0s;
    int pr = 0;

    /// begin
    void begin_multiple(size_t i0_2, size_t i1_2) {
        this->i0 = i0_2;
        this->i1 = i1_2;
    }

    /// add results for query i0..i1 and j0..j1

    void add_results(size_t j0, size_t j1, const T* dis_tab) {
        RangeSearchPartialResult* pres;
        // there is one RangeSearchPartialResult structure per j0
        // (= block of columns of the large distance matrix)
        // it is a bit tricky to find the proper PartialResult structure
        // because the inner loop is on db not on queries.

        if (static_cast<size_t>(pr) < j0s.size() && j0 == j0s[pr]) {
            pres = partial_results[pr];
            pr++;
        } else if (j0 == 0 && j0s.size() > 0) {
            pr = 0;
            pres = partial_results[pr];
            pr++;
        } else { // did not find this j0
            pres = new RangeSearchPartialResult(res);
            partial_results.push_back(pres);
            j0s.push_back(j0);
            pr = partial_results.size();
        }

        for (size_t i = i0; i < i1; i++) {
            const float* ip_line = dis_tab + (i - i0) * (j1 - j0);
            RangeQueryResult& qres = pres->new_result(i);

            for (size_t j = j0; j < j1; j++) {
                float dis = *ip_line++;
                if (C::cmp(radius, dis)) {
                    qres.add(dis, j);
                }
            }
        }
    }

    ~RangeSearchBlockResultHandler() {
        try {
            if (partial_results.size() > 0) {
                RangeSearchPartialResult::merge(partial_results);
            }
        } catch ([[maybe_unused]] const faiss::FaissException& e) {
            // Do nothing if allocation fails in merge.
#ifndef NDEBUG
            std::cerr << e.what() << std::endl;
#endif
        }
    }
};

/*****************************************************************
 * Dispatcher function to choose the right knn result handler depending on k
 *****************************************************************/

// declared in distances.cpp
FAISS_API extern int distance_compute_min_k_reservoir;

template <class Consumer, class... Types>
typename Consumer::T dispatch_knn_ResultHandler(
        size_t nx,
        float* vals,
        int64_t* ids,
        size_t k,
        MetricType metric,
        const IDSelector* sel,
        Consumer& consumer,
        Types... args) {
#define DISPATCH_C_SEL(C, use_sel)                                          \
    if (k == 1) {                                                           \
        Top1BlockResultHandler<C, use_sel> res(nx, vals, ids, sel);         \
        return consumer.template f<>(res, args...);                         \
    } else if (k == 2) {                                                    \
        Top2BlockResultHandler<C, use_sel> res(nx, vals, ids, sel);         \
        return consumer.template f<>(res, args...);                         \
    } else if (k < static_cast<size_t>(distance_compute_min_k_reservoir)) { \
        HeapBlockResultHandler<C, use_sel> res(nx, vals, ids, k, sel);      \
        return consumer.template f<>(res, args...);                         \
    } else {                                                                \
        ReservoirBlockResultHandler<C, use_sel> res(nx, vals, ids, k, sel); \
        return consumer.template f<>(res, args...);                         \
    }

    if (is_similarity_metric(metric)) {
        using C = CMin<float, int64_t>;
        if (sel) {
            DISPATCH_C_SEL(C, true);
        } else {
            DISPATCH_C_SEL(C, false);
        }
    } else {
        using C = CMax<float, int64_t>;
        if (sel) {
            DISPATCH_C_SEL(C, true);
        } else {
            DISPATCH_C_SEL(C, false);
        }
    }
#undef DISPATCH_C_SEL
}

template <class Consumer, class... Types>
typename Consumer::T dispatch_range_ResultHandler(
        RangeSearchResult* res,
        float radius,
        MetricType metric,
        const IDSelector* sel,
        Consumer& consumer,
        Types... args) {
#define DISPATCH_C_SEL(C, use_sel)                                    \
    RangeSearchBlockResultHandler<C, use_sel> resb(res, radius, sel); \
    return consumer.template f<>(resb, args...);

    if (is_similarity_metric(metric)) {
        using C = CMin<float, int64_t>;
        if (sel) {
            DISPATCH_C_SEL(C, true);
        } else {
            DISPATCH_C_SEL(C, false);
        }
    } else {
        using C = CMax<float, int64_t>;
        if (sel) {
            DISPATCH_C_SEL(C, true);
        } else {
            DISPATCH_C_SEL(C, false);
        }
    }
#undef DISPATCH_C_SEL
}

// ------------------------------------------------------------------
// SIMD-dispatch entry points for Top1 and Reservoir add_results.
// ------------------------------------------------------------------

template <
        class C,
        bool use_sel,
        SIMDLevel SL,
        class Enable = SIMDLevelIn<SL, SIMDLevel::AVX2, SIMDLevel::AVX512>>
void top1_add_results_tpl(
        Top1BlockResultHandler<C, use_sel>* self,
        size_t j0,
        size_t j1,
        const typename C::T* dis_tab);

template <
        class C,
        bool use_sel,
        SIMDLevel SL,
        class Enable = SIMDLevelIn<SL, SIMDLevel::AVX2>>
void top2_add_results_tpl(
        Top2BlockResultHandler<C, use_sel>* self,
        size_t j0,
        size_t j1,
        const typename C::T* dis_tab);

/// Needs an instruction that packs the selected lanes, which AVX2 does not
/// have.
template <
        class C,
        bool use_sel,
        SIMDLevel SL,
        class Enable = SIMDLevelIn<SL, SIMDLevel::AVX512>>
void reservoir_add_results_tpl(
        ReservoirBlockResultHandler<C, use_sel>* self,
        size_t j0,
        size_t j1,
        const typename C::T* dis_in);

} // namespace faiss
