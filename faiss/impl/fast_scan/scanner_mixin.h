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

#ifndef THE_LEVEL_TO_DISPATCH
#error "Define THE_LEVEL_TO_DISPATCH before including this header"
#endif

#include <memory>
#include <utility>

#include <faiss/impl/fast_scan/accumulate_loops.h>
#include <faiss/impl/fast_scan/fast_scan.h>
#include <faiss/utils/simd_levels.h>

#if FAISS_SIMD_TU(AVX512)
#include <faiss/impl/fast_scan/accumulate_loops_512.h>
#endif

namespace faiss {

using namespace simd_result_handlers;

/***************************************************************
 * ScannerMixIn: wraps a concrete handler + calls accumulation
 * kernels. Lives behind the virtual FastScanCodeScanner interface
 * so callers don't need to know the handler type.
 ***************************************************************/

// SIMDLevel SL = THE_LEVEL_TO_DISPATCH added to make the mangled
// symbol name unique per translation unit.
template <class Handler, SIMDLevel SL = THE_LEVEL_TO_DISPATCH>
struct ScannerMixIn : FastScanCodeScanner {
    Handler handler_;

    template <typename... Args>
    explicit ScannerMixIn(Args&&... args)
            : handler_(std::forward<Args>(args)...) {}

    SIMDResultHandlerToFloat* handler() override {
        return &handler_;
    }

    void accumulate_loop(
            int nq,
            size_t nb,
            int bbs,
            int nsq,
            const uint8_t* codes,
            const uint8_t* LUT,
            int pq2x4_scale,
            size_t block_stride) override {
        if (pq2x4_scale) {
            NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
            pq4_accumulate_loop_fixed_scaler<THE_LEVEL_TO_DISPATCH>(
                    nq,
                    nb,
                    bbs,
                    nsq,
                    codes,
                    LUT,
                    handler_,
                    scaler,
                    block_stride);
        } else {
            DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
            pq4_accumulate_loop_fixed_scaler<THE_LEVEL_TO_DISPATCH>(
                    nq,
                    nb,
                    bbs,
                    nsq,
                    codes,
                    LUT,
                    handler_,
                    dummy,
                    block_stride);
        }
    }

    void accumulate_loop_qbs(
            int qbs,
            size_t nb,
            int nsq,
            const uint8_t* codes,
            const uint8_t* LUT,
            int pq2x4_scale,
            size_t block_stride) override {
#if FAISS_SIMD_TU(AVX512)
        constexpr bool use_avx512_qbs =
                (THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512 ||
                 THE_LEVEL_TO_DISPATCH == SIMDLevel::AVX512_SPR);
#else
        constexpr bool use_avx512_qbs = false;
#endif
        if constexpr (use_avx512_qbs) {
            // Zen 4 runs 512-bit ops on a 256-bit datapath, so the 512-bit QBS
            // kernel is slower there; use the AVX2 kernel.
            if (SIMDConfig::avx512_split) {
                // THE_LEVEL_TO_DISPATCH scalers give these AVX2-loop
                // instantiations symbol names that the AVX2 TU does not emit.
                if (pq2x4_scale) {
                    NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
                    pq4_accumulate_loop_qbs_fixed_scaler_simd<SIMDLevel::AVX2>(
                            qbs,
                            nb,
                            nsq,
                            codes,
                            LUT,
                            handler_,
                            scaler,
                            block_stride);
                } else {
                    DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
                    pq4_accumulate_loop_qbs_fixed_scaler_simd<SIMDLevel::AVX2>(
                            qbs,
                            nb,
                            nsq,
                            codes,
                            LUT,
                            handler_,
                            dummy,
                            block_stride);
                }
            } else if (pq2x4_scale) {
                // Use 512-bit QBS kernels with properly-leveled scalers.
                NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
                pq4_accumulate_loop_qbs_fixed_scaler_512(
                        qbs,
                        nb,
                        nsq,
                        codes,
                        LUT,
                        handler_,
                        scaler,
                        block_stride);
            } else {
                DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
                pq4_accumulate_loop_qbs_fixed_scaler_512(
                        qbs,
                        nb,
                        nsq,
                        codes,
                        LUT,
                        handler_,
                        dummy,
                        block_stride);
            }
        } else {
            if (pq2x4_scale) {
                NormTableScaler<THE_LEVEL_TO_DISPATCH> scaler(pq2x4_scale);
                pq4_accumulate_loop_qbs_fixed_scaler_simd<
                        THE_LEVEL_TO_DISPATCH>(
                        qbs,
                        nb,
                        nsq,
                        codes,
                        LUT,
                        handler_,
                        scaler,
                        block_stride);
            } else {
                DummyScaler<THE_LEVEL_TO_DISPATCH> dummy;
                pq4_accumulate_loop_qbs_fixed_scaler_simd<
                        THE_LEVEL_TO_DISPATCH>(
                        qbs,
                        nb,
                        nsq,
                        codes,
                        LUT,
                        handler_,
                        dummy,
                        block_stride);
            }
        }
    }
};

} // namespace faiss
