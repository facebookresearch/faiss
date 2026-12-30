/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Portions Copyright 2026 Arm Limited and/or its affiliates
 * <open-source-office@arm.com>
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/**
 * @file dispatching.h
 * @brief Per-SIMD TU dispatch template for fast scan.
 *
 * This header is included once per SIMD TU with THE_LEVEL_TO_DISPATCH
 * set to the desired SIMDLevel. It provides:
 *   - ScannerMixIn (via scanner_mixin.h)
 *   - make_fast_scan_scanner_impl<SL> (unless FAISS_FAST_SCAN_NO_KNN or
 *     FAISS_FAST_SCAN_KNN_MIN_ONLY is defined; with
 *     FAISS_FAST_SCAN_KNN_MAX_ONLY, delegates !is_max to
 *     make_fast_scan_scanner_min_impl<SL>)
 *   - make_fast_scan_scanner_min_impl<SL> (when FAISS_FAST_SCAN_KNN_MIN_ONLY
 *     is defined)
 *   - make_range_scanner_impl<SL> and make_partial_range_scanner_impl<SL>
 *     (unless FAISS_FAST_SCAN_NO_RANGE is defined)
 *
 * Usage (in a per-SIMD .cpp file):
 *   #define THE_LEVEL_TO_DISPATCH SIMDLevel::AVX2
 *   #include <faiss/impl/fast_scan/dispatching.h>
 */

#ifndef THE_LEVEL_TO_DISPATCH
#error "Define THE_LEVEL_TO_DISPATCH before including this header"
#endif

#include <faiss/impl/fast_scan/scanner_mixin.h>

namespace faiss {

using namespace simd_result_handlers;

#ifndef FAISS_FAST_SCAN_NO_KNN

namespace {

template <class CNoIdMap, class CWithIdMap>
std::unique_ptr<FastScanCodeScanner> make_fast_scan_knn_scanner_for_cmp(
        int impl,
        size_t nq,
        size_t ntotal,
        int64_t k,
        float* distances,
        int64_t* ids,
        const IDSelector* sel,
        bool with_id_map) {
    auto make = [&]<class C, bool W>() -> std::unique_ptr<FastScanCodeScanner> {
        if (k == 1) {
            using H = SingleResultHandler<C, W, THE_LEVEL_TO_DISPATCH>;
            return std::make_unique<ScannerMixIn<H>>(
                    nq, ntotal, distances, ids, sel);
        } else if (impl % 2 == 0) {
            using H = HeapHandler<C, W, THE_LEVEL_TO_DISPATCH>;
            return std::make_unique<ScannerMixIn<H>>(
                    nq, ntotal, k, distances, ids, sel);
        } else {
            using H = ReservoirHandler<C, W, THE_LEVEL_TO_DISPATCH>;
            return std::make_unique<ScannerMixIn<H>>(
                    nq, ntotal, size_t(k), size_t(2 * k), distances, ids, sel);
        }
    };

    if (with_id_map) {
        return make.template operator()<CWithIdMap, true>();
    } else {
        return make.template operator()<CNoIdMap, false>();
    }
}

} // namespace

#ifdef FAISS_FAST_SCAN_KNN_MIN_ONLY

template <>
std::unique_ptr<FastScanCodeScanner> make_fast_scan_scanner_min_impl<
        THE_LEVEL_TO_DISPATCH>(
        int impl,
        size_t nq,
        size_t ntotal,
        int64_t k,
        float* distances,
        int64_t* ids,
        const IDSelector* sel,
        bool with_id_map) {
    return make_fast_scan_knn_scanner_for_cmp<
            CMin<uint16_t, int>,
            CMin<uint16_t, int64_t>>(
            impl, nq, ntotal, k, distances, ids, sel, with_id_map);
}

#else

/***************************************************************
 * Factory specialization for this SIMD level.
 *
 * Combinatorial dispatch: is_max x with_id_map x handler type
 *   k == 1:  SingleResultHandler
 *   impl even: HeapHandler
 *   impl odd:  ReservoirHandler (capacity = 2*k)
 ***************************************************************/

template <>
std::unique_ptr<FastScanCodeScanner> make_fast_scan_scanner_impl<
        THE_LEVEL_TO_DISPATCH>(
        bool is_max,
        int impl,
        size_t nq,
        size_t ntotal,
        int64_t k,
        float* distances,
        int64_t* ids,
        const IDSelector* sel,
        bool with_id_map) {
    if (is_max) {
        return make_fast_scan_knn_scanner_for_cmp<
                CMax<uint16_t, int>,
                CMax<uint16_t, int64_t>>(
                impl, nq, ntotal, k, distances, ids, sel, with_id_map);
    } else {
#ifdef FAISS_FAST_SCAN_KNN_MAX_ONLY
        return make_fast_scan_scanner_min_impl<THE_LEVEL_TO_DISPATCH>(
                impl, nq, ntotal, k, distances, ids, sel, with_id_map);
#else
        return make_fast_scan_knn_scanner_for_cmp<
                CMin<uint16_t, int>,
                CMin<uint16_t, int64_t>>(
                impl, nq, ntotal, k, distances, ids, sel, with_id_map);
#endif
    }
}

#endif // FAISS_FAST_SCAN_KNN_MIN_ONLY
#endif // FAISS_FAST_SCAN_NO_KNN

#ifndef FAISS_FAST_SCAN_NO_RANGE
/***************************************************************
 * Range search scanner factories.
 ***************************************************************/

template <>
std::unique_ptr<FastScanCodeScanner> make_range_scanner_impl<
        THE_LEVEL_TO_DISPATCH>(
        bool is_max,
        RangeSearchResult& rres,
        float radius,
        size_t ntotal,
        const IDSelector* sel) {
    if (is_max) {
        using C = CMax<uint16_t, int64_t>;
        return std::make_unique<
                ScannerMixIn<RangeHandler<C, true, THE_LEVEL_TO_DISPATCH>>>(
                rres, radius, ntotal, sel);
    } else {
        using C = CMin<uint16_t, int64_t>;
        return std::make_unique<
                ScannerMixIn<RangeHandler<C, true, THE_LEVEL_TO_DISPATCH>>>(
                rres, radius, ntotal, sel);
    }
}

template <>
std::unique_ptr<FastScanCodeScanner> make_partial_range_scanner_impl<
        THE_LEVEL_TO_DISPATCH>(
        bool is_max,
        RangeSearchPartialResult& pres,
        float radius,
        size_t ntotal,
        size_t q0,
        size_t q1,
        const IDSelector* sel) {
    if (is_max) {
        using C = CMax<uint16_t, int64_t>;
        return std::make_unique<ScannerMixIn<
                PartialRangeHandler<C, true, THE_LEVEL_TO_DISPATCH>>>(
                pres, radius, ntotal, q0, q1, sel);
    } else {
        using C = CMin<uint16_t, int64_t>;
        return std::make_unique<ScannerMixIn<
                PartialRangeHandler<C, true, THE_LEVEL_TO_DISPATCH>>>(
                pres, radius, ntotal, q0, q1, sel);
    }
}
#endif // FAISS_FAST_SCAN_NO_RANGE

} // namespace faiss
