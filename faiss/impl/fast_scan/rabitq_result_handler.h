/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <memory>
#include <vector>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/fast_scan/FastScanDistancePostProcessing.h>
#include <faiss/impl/fast_scan/simd_result_handlers.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/utils/Heap.h>

namespace faiss {

// Forward declaration — full definition in IndexIVFRaBitQFastScan.h
struct IndexIVFRaBitQFastScan;

namespace simd_result_handlers {

// Import shared utilities from RaBitQUtils
using rabitq_utils::ExtraBitsFactors;
using rabitq_utils::SignBitFactors;
using rabitq_utils::SignBitFactorsWithError;

/** Base of the SIMD result handlers for IndexIVFRaBitQFastScan. It applies
 * the RaBitQ-specific distance corrections during batch processing and leaves
 * what to do with the corrected distances to the derived classes.
 *
 * @tparam C Comparator type (CMin/CMax): which distances are better
 * @tparam SL SIMD level for dynamic dispatch
 */
template <class C, SIMDLevel SL = SINGLE_SIMD_LEVEL_256>
struct IVFRaBitQHandlerBase : ResultHandlerCompare<C, true, SL> {
    using RHC = ResultHandlerCompare<C, true, SL>;
    using typename RHC::simd16uint16;

    const IndexIVFRaBitQFastScan* index;
    size_t current_list_no = 0;
    std::vector<int>
            probe_indices; // probe index for each query in current batch
    const FastScanDistancePostProcessing*
            context;        // Processing context with query factors
    const bool is_multibit; // Whether to use multi-bit two-stage search
    size_t nup = 0;         // Number of result updates

    // Cached block-layout constants (invariant for handler lifetime)
    const size_t storage_size;
    const size_t packed_block_size;
    const size_t full_block_size;
    std::vector<uint8_t> unpack_buf; // sign bits scratch buffer

    // Cached per-list values (set in set_list_context, avoid recomputing in
    // handle)
    size_t cached_nprobe = 0;
    bool is_similarity = false; // metric == INNER_PRODUCT

    // Use float-based comparator for the corrected distances
    using Cfloat = typename std::conditional<
            C::is_max,
            CMax<float, int64_t>,
            CMin<float, int64_t>>::type;

    // Constructor and method bodies are defined at the bottom of
    // IndexIVFRaBitQFastScan.h (after the full struct definition is
    // available) to break the circular header dependency.
    IVFRaBitQHandlerBase(
            const IndexIVFRaBitQFastScan* idx,
            size_t nq_val,
            const IDSelector* sel,
            const FastScanDistancePostProcessing* ctx,
            bool multibit);

    /** Compute the corrected distances of one block of 32 vectors.
     *
     * @param threshold  threshold(q) returns the distance to improve on
     * @param add        add(q, dis, id) is called for each distance better than
     *                   the threshold, returns whether the results were updated
     */
    template <class Threshold, class Add>
    void handle_block(
            size_t q,
            size_t b,
            simd16uint16 d0,
            simd16uint16 d1,
            Threshold&& threshold,
            Add&& add);

    void set_list_context(size_t list_no, const std::vector<int>& probe_map)
            override;

    void begin(const float* norms) override;

    size_t num_updates() override {
        return nup;
    }

    float compute_full_multibit_distance(
            size_t local_q,
            size_t global_q,
            size_t local_offset,
            const uint8_t* aux_ptr);
};

/// Collects the k nearest neighbors of each query in a heap.
template <class C, SIMDLevel SL = SINGLE_SIMD_LEVEL_256>
struct IVFRaBitQHeapHandler : IVFRaBitQHandlerBase<C, SL> {
    using Base = IVFRaBitQHandlerBase<C, SL>;
    using typename Base::Cfloat;
    using typename Base::simd16uint16;

    float* heap_distances; // [nq * k]
    int64_t* heap_labels;  // [nq * k]
    const size_t k;

    IVFRaBitQHeapHandler(
            const IndexIVFRaBitQFastScan* idx,
            size_t nq_val,
            size_t k_val,
            float* distances,
            int64_t* labels,
            const IDSelector* sel,
            const FastScanDistancePostProcessing* ctx = nullptr,
            bool multibit = false);

    void handle(size_t q, size_t b, simd16uint16 d0, simd16uint16 d1) final;

    void end() override;
};

/// Passes the results of a single query on to a ResultHandler, for instance
/// for range search.
template <class C, SIMDLevel SL = SINGLE_SIMD_LEVEL_256>
struct IVFRaBitQSingleQueryHandler : IVFRaBitQHandlerBase<C, SL> {
    using Base = IVFRaBitQHandlerBase<C, SL>;
    using typename Base::simd16uint16;

    ResultHandler& result_handler;

    IVFRaBitQSingleQueryHandler(
            const IndexIVFRaBitQFastScan* idx,
            ResultHandler& result_handler_in,
            const IDSelector* sel,
            const FastScanDistancePostProcessing* ctx,
            bool multibit);

    void handle(size_t q, size_t b, simd16uint16 d0, simd16uint16 d1) final;

    void end() override {}
};

} // namespace simd_result_handlers

} // namespace faiss
