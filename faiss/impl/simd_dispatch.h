/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

/**
 * @file simd_dispatch.h
 * @brief Internal dispatch to the per-level kernels.
 *
 * This is a PRIVATE header - do not include in public APIs or user code.
 * Only faiss internal .cpp files should include this header.
 *
 * For the public API (SIMDLevel enum, SIMDConfig class), use:
 *   #include <faiss/utils/simd_levels.h>
 */

#include <type_traits>
#include <utility>

#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/simd_levels.h>

namespace faiss {

/// The next lower level on the same architecture. NONE is the last one.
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
        case SIMDLevel::AVX2:
        case SIMDLevel::ARM_NEON:
        case SIMDLevel::RISCV_RVV:
            return SIMDLevel::NONE;
        default:
            return SIMDLevel::NONE;
    }
}

/// Whether action can run at level SL. It cannot if its template parameters
/// name a kernel that level SL does not have.
template <typename LambdaType, SIMDLevel SL, typename = void>
inline constexpr bool RunsAtSIMDLevel = false;

template <typename LambdaType, SIMDLevel SL>
inline constexpr bool RunsAtSIMDLevel<
        LambdaType,
        SL,
        std::void_t<decltype(std::declval<LambdaType&>()
                                     .template operator()<SL>())>> = true;

/// Checks at compile time that the template parameters of action name a kernel
/// that has a list of levels.
template <typename LambdaType>
constexpr void check_simd_action() {
    static_assert(
            RunsAtSIMDLevel<LambdaType, SIMDLevel::NONE>,
            "action must run at SIMDLevel::NONE; check the kernel in its "
            "template parameters");
    // COUNT is not a level. Without a kernel that has a level list, action
    // would run at every level, also at those without a specialization.
    static_assert(
            !RunsAtSIMDLevel<LambdaType, SIMDLevel::COUNT>,
            "action must name a kernel that is declared with SIMDLevelIn, or "
            "AnySIMDLevel");
}

/**
 * Run action at the highest level that has its kernel, from SL down to NONE.
 * Like with_simd_level, but from a level that is known at compile time.
 *
 * An object that uses several kernels is a template on the level. Each kernel
 * selects its own level, and the calls are direct:
 *
 *   template <SIMDLevel L>
 *   struct MyDistanceComputer : DistanceComputer {
 *       static constexpr auto l2sqr = dispatch_with_fallback<L>(
 *               []<SIMDLevel SL, auto* kernel = &fvec_L2sqr<SL>>() {
 *                   return kernel;
 *               });
 *       ...
 *   };
 *
 *   with_simd_level([&]<SIMDLevel L, class = AnySIMDLevel<L>>() {
 *       dc = new MyDistanceComputer<L>(...);
 *   });
 */
template <SIMDLevel SL, typename LambdaType>
constexpr auto dispatch_with_fallback(LambdaType&& action) {
    check_simd_action<LambdaType>();
    if constexpr (SL == SIMDLevel::NONE || RunsAtSIMDLevel<LambdaType, SL>) {
        return action.template operator()<SL>();
    } else {
        return dispatch_with_fallback<get_simd_fallback(SL)>(
                std::forward<LambdaType>(action));
    }
}

/** Run action at level SL; on a null result, retry the next-lower level, down
 * to NONE (terminal). action is called per level tried, so never moved. */
template <SIMDLevel SL, typename LambdaType>
inline auto dispatch_simd_level_or_lower(LambdaType& action) {
    if constexpr (SL == SIMDLevel::NONE) {
        return action.template operator()<SIMDLevel::NONE>();
    } else {
        if constexpr (RunsAtSIMDLevel<LambdaType, SL>) {
            if (auto result = action.template operator()<SL>()) {
                return result;
            }
        }
        return dispatch_simd_level_or_lower<get_simd_fallback(SL)>(action);
    }
}

/// Valid for every level, for an action that must run at the current level.
template <SIMDLevel L>
using AnySIMDLevel = std::enable_if_t<L != SIMDLevel::COUNT>;

/**
 * Run action at the highest SIMD level that has its kernel.
 *
 * Put a loop into action, not around this function: the loop is then compiled
 * once per level, so the calls are direct and the compiler can inline them.
 *
 * action is a lambda with two template parameters: the level, and the kernel
 * that it calls:
 *
 *   with_simd_level([&]<SIMDLevel SL, auto* = &fvec_L2sqr<SL>>() {
 *       for (size_t i = 0; i < n; i++) {
 *           distances[i] = fvec_L2sqr<SL>(query, vectors + i * d, d);
 *       }
 *   });
 *
 * This function starts at the current level (SIMDConfig::level, or
 * SINGLE_SIMD_LEVEL in a static build), tries each lower level in turn, and
 * ends at NONE. At a level that is not in the list of the kernel (see
 * SIMDLevelIn), &fvec_L2sqr<SL> is not valid, so action cannot be called.
 *
 * Name exactly one kernel. A second kernel in action would run at the level of
 * the first one, even if it has a higher level. For several kernels, name
 * AnySIMDLevel instead, and let each kernel select its own level with
 * dispatch_with_fallback.
 *
 * Name a class template with `class = MyKernel<SL>`, and a kernel with
 * overloads with its call: `class = decltype(fvec_add<SL>(d, a, b, c))`.
 *
 * In a header that a .cu file can include, name the kernel with
 * `class = decltype(&fvec_L2sqr<SL>)`. nvcc does not accept `auto* = &...`.
 *
 * If a kernel has no NONE version, test the level in the lambda:
 * `if constexpr (SL == SIMDLevel::NONE) { call_blas(x, n); } else { ... }`.
 *
 * @return The return value of action
 */
template <typename LambdaType>
inline auto with_simd_level(LambdaType&& action) {
    check_simd_action<LambdaType>();
#ifdef FAISS_ENABLE_DD
    switch (SIMDConfig::level) {
        // For x86 -- try from highest to lowest level

#ifdef COMPILE_SIMD_AVX512_SPR
        case SIMDLevel::AVX512_SPR:
            if constexpr (RunsAtSIMDLevel<LambdaType, SIMDLevel::AVX512_SPR>) {
                return action.template operator()<SIMDLevel::AVX512_SPR>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_AVX512_VPOPCNT
        case SIMDLevel::AVX512_VPOPCNT:
            if constexpr (RunsAtSIMDLevel<
                                  LambdaType,
                                  SIMDLevel::AVX512_VPOPCNT>) {
                return action.template operator()<SIMDLevel::AVX512_VPOPCNT>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_AVX512
        case SIMDLevel::AVX512:
            if constexpr (RunsAtSIMDLevel<LambdaType, SIMDLevel::AVX512>) {
                return action.template operator()<SIMDLevel::AVX512>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_AVX2
        case SIMDLevel::AVX2:
            if constexpr (RunsAtSIMDLevel<LambdaType, SIMDLevel::AVX2>) {
                return action.template operator()<SIMDLevel::AVX2>();
            }
            [[fallthrough]];
#endif

            // For ARM, try from highest to lowest level
#ifdef COMPILE_SIMD_ARM_SVE_BF16
        case SIMDLevel::ARM_SVE_BF16:
            if constexpr (RunsAtSIMDLevel<
                                  LambdaType,
                                  SIMDLevel::ARM_SVE_BF16>) {
                return action.template operator()<SIMDLevel::ARM_SVE_BF16>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_ARM_SVE
        case SIMDLevel::ARM_SVE:
            if constexpr (RunsAtSIMDLevel<LambdaType, SIMDLevel::ARM_SVE>) {
                return action.template operator()<SIMDLevel::ARM_SVE>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_ARM_NEON
        case SIMDLevel::ARM_NEON:
            if constexpr (RunsAtSIMDLevel<LambdaType, SIMDLevel::ARM_NEON>) {
                return action.template operator()<SIMDLevel::ARM_NEON>();
            }
            [[fallthrough]];
#endif

#ifdef COMPILE_SIMD_RISCV_RVV
        case SIMDLevel::RISCV_RVV:
            if constexpr (RunsAtSIMDLevel<LambdaType, SIMDLevel::RISCV_RVV>) {
                return action.template operator()<SIMDLevel::RISCV_RVV>();
            }
            [[fallthrough]];
#endif
        default:
            return action.template operator()<SIMDLevel::NONE>();
    }
#else // static dispatch
    return dispatch_with_fallback<SINGLE_SIMD_LEVEL>(
            std::forward<LambdaType>(action));
#endif
}

/** Like with_simd_level, but for factory actions that return null to decline a
 * level (e.g. AVX-512 needing d % 16 == 0). Falls back to the next lower level,
 * down to NONE. */
template <typename LambdaType>
inline auto with_simd_level_fallback(const LambdaType& action) {
    return with_simd_level(
            [&action]<
                    SIMDLevel SL,
                    class = std::enable_if_t<
                            RunsAtSIMDLevel<const LambdaType, SL>>>() {
                return dispatch_simd_level_or_lower<SL>(action);
            });
}

} // namespace faiss
