/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/**
 * @file simd_dispatch.h
 * @brief Internal dispatch macros for SIMD level selection.
 *
 * This is a PRIVATE header - do not include in public APIs or user code.
 * Only faiss internal .cpp files should include this header.
 *
 * For the public API (SIMDLevel enum, SIMDConfig class), use:
 *   #include <faiss/utils/simd_levels.h>
 */

#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/simd_levels.h>

namespace faiss {

/** Defining which SIMD levels are available for a given function is via a
 * binary mask. Here we predefine the most common masks.
 *  */

constexpr int AVAILABLE_SIMD_LEVELS_NONE = (1 << int(SIMDLevel::NONE));

constexpr int AVAILABLE_SIMD_LEVELS_AVX2_NEON = AVAILABLE_SIMD_LEVELS_NONE |
        (1 << int(SIMDLevel::AVX2)) | (1 << int(SIMDLevel::ARM_NEON));

// BASE: AVX2_NEON + AVX512 + RISCV_RVV
constexpr int AVAILABLE_SIMD_LEVELS_BASE = AVAILABLE_SIMD_LEVELS_AVX2_NEON |
        (1 << int(SIMDLevel::AVX512)) | (1 << int(SIMDLevel::RISCV_RVV));

// BASE_NO_AVX512: BASE minus AVX512, for functions implemented at NONE,
// AVX2, ARM_NEON and RISCV_RVV but with no AVX512 specialization. AVX512
// machines fall through to AVX2, while RISC-V dispatches directly to the
// native vector-length-agnostic RVV kernels.
constexpr int AVAILABLE_SIMD_LEVELS_BASE_NO_AVX512 =
        AVAILABLE_SIMD_LEVELS_BASE & ~(1 << int(SIMDLevel::AVX512));

// BASE_WITH_VPOPCNT: BASE + AVX512_VPOPCNT, for kernels that need only
// VPOPCNTDQ on top of baseline AVX-512 (Ice Lake, Zen 4, Zen 5).
constexpr int AVAILABLE_SIMD_LEVELS_BASE_WITH_VPOPCNT =
        AVAILABLE_SIMD_LEVELS_BASE | (1 << int(SIMDLevel::AVX512_VPOPCNT));

// BASE_WITH_SPR: BASE + AVX512_SPR, for kernels that need the whole SPR
// feature set rather than VPOPCNTDQ alone.
constexpr int AVAILABLE_SIMD_LEVELS_BASE_WITH_SPR =
        AVAILABLE_SIMD_LEVELS_BASE | (1 << int(SIMDLevel::AVX512_SPR));

// BASE_WITH_SPR_SVE_BF16: BASE_WITH_SPR + ARM_SVE_BF16, for the scalar
// quantizer distance computers and scanners, which have BF16 versions at both
// levels.
constexpr int AVAILABLE_SIMD_LEVELS_BASE_WITH_SPR_SVE_BF16 =
        AVAILABLE_SIMD_LEVELS_BASE_WITH_SPR |
        (1 << int(SIMDLevel::ARM_SVE_BF16));

// BASE_WITH_BF16: BASE_WITH_SPR_SVE_BF16 + ARM_NEON_BF16, for the scalar
// quantizer distance computers and scanners, which have BF16 versions at all
// three levels.
constexpr int AVAILABLE_SIMD_LEVELS_BASE_WITH_BF16 =
        AVAILABLE_SIMD_LEVELS_BASE_WITH_SPR_SVE_BF16 |
        (1 << int(SIMDLevel::ARM_NEON_BF16));

// BASE_WITH_SVE: BASE + ARM_SVE, for functions with dedicated SVE
// implementations.
constexpr int AVAILABLE_SIMD_LEVELS_BASE_WITH_SVE =
        AVAILABLE_SIMD_LEVELS_BASE | (1 << int(SIMDLevel::ARM_SVE));

constexpr int AVAILABLE_SIMD_LEVELS_ALL = -1;

constexpr SIMDLevel get_simd_fallback(SIMDLevel level) {
    switch (level) {
        case SIMDLevel::AVX512_SPR:
            return SIMDLevel::AVX512_VPOPCNT;
        case SIMDLevel::AVX512_VPOPCNT:
            return SIMDLevel::AVX512;
        case SIMDLevel::AVX512:
            return SIMDLevel::AVX2;
        case SIMDLevel::ARM_SVE_BF16:
            return SIMDLevel::ARM_SVE;
        case SIMDLevel::ARM_SVE:
            return SIMDLevel::ARM_NEON;
        case SIMDLevel::ARM_NEON_BF16:
            return SIMDLevel::ARM_NEON;
        case SIMDLevel::AVX2:
        case SIMDLevel::ARM_NEON:
        case SIMDLevel::RISCV_RVV:
            return SIMDLevel::NONE;
        default:
            return SIMDLevel::NONE;
    }
}

template <int available_levels, SIMDLevel current_level, typename LambdaType>
inline auto dispatch_with_fallback(LambdaType&& action) {
    if constexpr (available_levels & (1 << int(current_level))) {
        return action.template operator()<current_level>();
    } else if constexpr (current_level != SIMDLevel::NONE) {
        return dispatch_with_fallback<
                available_levels,
                get_simd_fallback(current_level)>(
                std::forward<LambdaType>(action));
    } else {
        return action.template operator()<SIMDLevel::NONE>();
    }
}

/** Run action at current_level; on a null result, retry the next-lower level,
 * down to NONE (terminal). action is called per level tried, so never moved. */
template <int available_levels, SIMDLevel current_level, typename LambdaType>
inline auto dispatch_simd_level_or_lower(LambdaType& action) {
    if constexpr (current_level == SIMDLevel::NONE) {
        return action.template operator()<SIMDLevel::NONE>();
    } else {
        if constexpr (available_levels & (1 << int(current_level))) {
            if (auto result = action.template operator()<current_level>()) {
                return result;
            }
        }
        return dispatch_simd_level_or_lower<
                available_levels,
                get_simd_fallback(current_level)>(action);
    }
}

/** The complete dispatching function. It takes into account:
 * - the currently selected SIMD level
 * - the compiled in SIMD levels (given by COMPILE_SIMD_XXX)
 * - the available SIMD implementations for that particular function (given by
 * available_levels)
 */

template <int available_levels, typename LambdaType>
inline auto with_selected_simd_levels(LambdaType&& action) {
#ifdef FAISS_ENABLE_DD
    switch (SIMDConfig::level) {
        // For x86 -- try from highest to lowest level

#ifdef COMPILE_SIMD_AVX512_SPR
        case SIMDLevel::AVX512_SPR:
            if constexpr (
                    available_levels & (1 << int(SIMDLevel::AVX512_SPR))) {
                return action.template operator()<SIMDLevel::AVX512_SPR>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_AVX512_VPOPCNT
        case SIMDLevel::AVX512_VPOPCNT:
            if constexpr (
                    available_levels & (1 << int(SIMDLevel::AVX512_VPOPCNT))) {
                return action.template operator()<SIMDLevel::AVX512_VPOPCNT>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_AVX512
        case SIMDLevel::AVX512:
            if constexpr (available_levels & (1 << int(SIMDLevel::AVX512))) {
                return action.template operator()<SIMDLevel::AVX512>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_AVX2
        case SIMDLevel::AVX2:
            if constexpr (available_levels & (1 << int(SIMDLevel::AVX2))) {
                return action.template operator()<SIMDLevel::AVX2>();
            }
            [[fallthrough]];
#endif

            // For ARM, try from highest to lowest level. ARM_NEON_BF16 is
            // not on the SVE chain: it falls back to ARM_NEON only, so it
            // dispatches through get_simd_fallback instead of falling through.
#ifdef COMPILE_SIMD_ARM_NEON_BF16
        case SIMDLevel::ARM_NEON_BF16:
            return dispatch_with_fallback<
                    available_levels,
                    SIMDLevel::ARM_NEON_BF16>(std::forward<LambdaType>(action));
#endif

#ifdef COMPILE_SIMD_ARM_SVE_BF16
        case SIMDLevel::ARM_SVE_BF16:
            if constexpr (
                    available_levels & (1 << int(SIMDLevel::ARM_SVE_BF16))) {
                return action.template operator()<SIMDLevel::ARM_SVE_BF16>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_ARM_SVE
        case SIMDLevel::ARM_SVE:
            if constexpr (available_levels & (1 << int(SIMDLevel::ARM_SVE))) {
                return action.template operator()<SIMDLevel::ARM_SVE>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_ARM_NEON
        case SIMDLevel::ARM_NEON:
            if constexpr (available_levels & (1 << int(SIMDLevel::ARM_NEON))) {
                return action.template operator()<SIMDLevel::ARM_NEON>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_RISCV_RVV
        case SIMDLevel::RISCV_RVV:
            if constexpr (available_levels & (1 << int(SIMDLevel::RISCV_RVV))) {
                return action.template operator()<SIMDLevel::RISCV_RVV>();
            }
            [[fallthrough]];
#endif
        default:
            return action.template operator()<SIMDLevel::NONE>();
    }
#else // static dispatch
    // In static mode, SINGLE_SIMD_LEVEL is a constexpr resolved at compile
    // time. We mirror the DD fallthrough behavior at compile time via
    // dispatch_with_fallback, which recursively walks get_simd_fallback:
    //   x86:   AVX512_SPR -> AVX512_VPOPCNT -> AVX512 -> AVX2 -> NONE
    //   ARM:   ARM_SVE_BF16 -> ARM_SVE -> ARM_NEON -> NONE
    //          ARM_NEON_BF16 -> ARM_NEON -> NONE (DD builds only)
    //   RISCV: RISCV_RVV -> NONE
    // The first level in the chain that appears in available_levels is
    // selected; if none match, NONE is used unconditionally.
    return dispatch_with_fallback<available_levels, SINGLE_SIMD_LEVEL>(
            std::forward<LambdaType>(action));
#endif
}

/** Like with_selected_simd_levels, but for factory actions that return null to
 * decline a level (e.g. AVX-512 needing d % 16 == 0). Falls back to the next
 * lower level, down to NONE. */
template <int available_levels, typename LambdaType>
inline auto with_simd_level_fallback(const LambdaType& action) {
    return with_selected_simd_levels<available_levels>(
            [&action]<SIMDLevel SL>() {
                return dispatch_simd_level_or_lower<available_levels, SL>(
                        action);
            });
}

/**
 * Dispatch to a lambda with SIMDLevel as a compile-time constant.
 *
 * This function calls the provided templated lambda with the current
 * runtime SIMD level (from SIMDConfig::level) as a compile-time template
 * argument. This enables SIMD-specialized code paths while keeping the
 * dispatch logic centralized.
 *
 * The key benefit is that the SIMD dispatch happens once, outside any loops,
 * so the loop body runs with the optimal SIMD implementation without
 * per-iteration dispatch overhead.
 *
 * Example with a loop (the dispatch happens once, not per iteration):
 *
 *   std::vector<float> distances(n);
 *   with_simd_level([&]<SIMDLevel level>() {
 *       for (size_t i = 0; i < n; i++) {
 *           distances[i] = fvec_L2sqr<level>(query, vectors + i * d, d);
 *       }
 *   });
 *
 * The lambda must be a generic lambda with a SIMDLevel template parameter.
 * By default, the lambda uses levels AVX2 + AVX512 + NEON + RVV, since these
 * are the most common cases.
 *
 * @param action A generic lambda with signature `template<SIMDLevel> T
 * operator()()`
 * @return The return value of the lambda
 */
template <typename LambdaType>
inline auto with_simd_level(LambdaType&& action) {
    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE>(
            std::forward<LambdaType>(action));
}

/**
 * Use for functions implemented with simdXintY (256-bit) operations
 * that don't have dedicated AVX512 or SVE implementations.
 */
template <typename LambdaType>
inline auto with_simd_level_256bit(LambdaType&& action) {
    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_AVX2_NEON>(
            std::forward<LambdaType>(action));
}

// Plain with_simd_level() uses BASE, which omits the optional levels below.
// A call site must opt in, or its specialization is never instantiated.

/// BASE + ARM_SVE.
template <typename LambdaType>
inline auto with_simd_level_with_sve(LambdaType&& action) {
    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_SVE>(
            std::forward<LambdaType>(action));
}

/// BASE + AVX512_VPOPCNT.
template <typename LambdaType>
inline auto with_simd_level_with_vpopcnt(LambdaType&& action) {
    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_VPOPCNT>(
            std::forward<LambdaType>(action));
}

} // namespace faiss
