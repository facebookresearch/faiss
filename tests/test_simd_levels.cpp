/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Core SIMDConfig API tests - works in both static and DD modes.
// Hardware execution tests (DD-only) are in separate files:
// - test_simd_levels_x86_avx2.cpp (compiled with AVX2 flags)
// - test_simd_levels_x86_avx512.cpp (compiled with AVX512 flags)

#include <utility>

#include <gtest/gtest.h>

#include <faiss/impl/FaissException.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/utils/simd_levels.h>
#include <faiss/utils/utils.h>

static bool is_dd_mode() {
    return faiss::get_compile_options().find("DD") != std::string::npos;
}

TEST(SIMDConfig, supported_simd_levels_not_empty) {
    EXPECT_TRUE(
            faiss::SIMDConfig::is_simd_level_available(
                    faiss::SIMDConfig::get_level()));
}

TEST(SIMDConfig, set_level_to_supported_level_succeeds) {
    faiss::SIMDLevel original_level = faiss::SIMDConfig::get_level();

    for (int i = 0; i < static_cast<int>(faiss::SIMDLevel::COUNT); ++i) {
        auto level = static_cast<faiss::SIMDLevel>(i);
        if (faiss::SIMDConfig::is_simd_level_available(level)) {
            EXPECT_NO_THROW(faiss::SIMDConfig::set_level(level))
                    << "set_level(" << faiss::to_string(level)
                    << ") should succeed";
            EXPECT_EQ(faiss::SIMDConfig::get_level(), level);
        }
    }

    faiss::SIMDConfig::set_level(original_level);
}

TEST(SIMDConfig, set_level_to_unsupported_level_throws) {
    faiss::SIMDLevel unsupported = faiss::SIMDLevel::COUNT;
    for (int i = 0; i < static_cast<int>(faiss::SIMDLevel::COUNT); ++i) {
        auto level = static_cast<faiss::SIMDLevel>(i);
        if (!faiss::SIMDConfig::is_simd_level_available(level)) {
            unsupported = level;
            break;
        }
    }

    if (unsupported != faiss::SIMDLevel::COUNT) {
        EXPECT_THROW(
                faiss::SIMDConfig::set_level(unsupported),
                faiss::FaissException)
                << "set_level(" << faiss::to_string(unsupported)
                << ") should throw";
    }
}

TEST(SIMDConfig, static_mode_has_single_level) {
    // Static mode should have exactly 1 level: the compiled-in level
    if (is_dd_mode()) {
        GTEST_SKIP() << "DD build - has multiple levels";
    }

    int count = 0;
    for (int i = 0; i < static_cast<int>(faiss::SIMDLevel::COUNT); ++i) {
        if (faiss::SIMDConfig::is_simd_level_available(
                    static_cast<faiss::SIMDLevel>(i))) {
            ++count;
        }
    }
    EXPECT_EQ(count, 1)
            << "Static mode should have exactly 1 level (compiled-in)";
}

TEST(SIMDConfig, get_dispatched_level_matches_get_level) {
    faiss::SIMDLevel level = faiss::SIMDConfig::get_level();
    faiss::SIMDLevel dispatched = faiss::SIMDConfig::get_dispatched_level();
    EXPECT_EQ(level, dispatched)
            << "get_level() returned " << faiss::to_string(level)
            << " but get_dispatched_level() returned "
            << faiss::to_string(dispatched);
}

namespace {

using faiss::SIMDLevel;

template <
        SIMDLevel SL,
        class Enable = faiss::SIMDLevelIn<
                SL,
                SIMDLevel::AVX2,
                SIMDLevel::AVX512_SPR,
                SIMDLevel::ARM_NEON>>
SIMDLevel avx2_spr_neon_kernel() {
    return SL;
}

template <
        SIMDLevel SL,
        class Enable = faiss::
                SIMDLevelIn<SL, SIMDLevel::AVX2, SIMDLevel::AVX512_VPOPCNT>>
SIMDLevel avx2_vpopcnt_kernel() {
    return SL;
}

template <SIMDLevel SL>
SIMDLevel kernel_without_levels() {
    return SL;
}

/// The levels of the two kernels on a machine of the given level, written out
/// from their lists, not taken from the dispatch code.
std::pair<SIMDLevel, SIMDLevel> expected_levels(SIMDLevel level) {
    switch (level) {
        case SIMDLevel::AVX512_SPR:
            return {SIMDLevel::AVX512_SPR, SIMDLevel::AVX512_VPOPCNT};
        case SIMDLevel::AVX512_VPOPCNT:
            return {SIMDLevel::AVX2, SIMDLevel::AVX512_VPOPCNT};
        case SIMDLevel::AVX512:
        case SIMDLevel::AVX2:
            return {SIMDLevel::AVX2, SIMDLevel::AVX2};
        case SIMDLevel::ARM_SVE_BF16:
        case SIMDLevel::ARM_SVE:
        case SIMDLevel::ARM_NEON:
            return {SIMDLevel::ARM_NEON, SIMDLevel::NONE};
        default:
            return {SIMDLevel::NONE, SIMDLevel::NONE};
    }
}

/// The levels that dispatch_with_fallback() selects for the two kernels.
template <SIMDLevel L>
std::pair<SIMDLevel, SIMDLevel> selected_levels() {
    constexpr auto kernel_1 = faiss::dispatch_with_fallback<L>(
            []<SIMDLevel SL, auto* kernel = &avx2_spr_neon_kernel<SL>>() {
                return kernel;
            });
    constexpr auto kernel_2 = faiss::dispatch_with_fallback<L>(
            []<SIMDLevel SL, auto* kernel = &avx2_vpopcnt_kernel<SL>>() {
                return kernel;
            });
    return {kernel_1(), kernel_2()};
}

} // namespace

TEST(SIMDDispatch, dispatch_with_fallback_selects_the_highest_level) {
    using L = SIMDLevel;
    EXPECT_EQ(selected_levels<L::AVX512_SPR>(), expected_levels(L::AVX512_SPR));
    EXPECT_EQ(
            selected_levels<L::AVX512_VPOPCNT>(),
            expected_levels(L::AVX512_VPOPCNT));
    EXPECT_EQ(selected_levels<L::AVX512>(), expected_levels(L::AVX512));
    EXPECT_EQ(selected_levels<L::AVX2>(), expected_levels(L::AVX2));
    EXPECT_EQ(
            selected_levels<L::ARM_SVE_BF16>(),
            expected_levels(L::ARM_SVE_BF16));
    EXPECT_EQ(selected_levels<L::ARM_SVE>(), expected_levels(L::ARM_SVE));
    EXPECT_EQ(selected_levels<L::ARM_NEON>(), expected_levels(L::ARM_NEON));
    EXPECT_EQ(selected_levels<L::RISCV_RVV>(), expected_levels(L::RISCV_RVV));
    EXPECT_EQ(selected_levels<L::NONE>(), expected_levels(L::NONE));
}

// Needs the dispatch definitions of the library (FAISS_ENABLE_DD and
// COMPILE_SIMD_*), because with_simd_level() is compiled into this file.
TEST(SIMDDispatch, with_simd_level_selects_the_highest_level) {
    const SIMDLevel original_level = faiss::SIMDConfig::level;
    for (int i = 0; i < static_cast<int>(SIMDLevel::COUNT); ++i) {
        const auto level = static_cast<SIMDLevel>(i);
        if (is_dd_mode()) {
            if (!(faiss::compiled_simd_levels() >> i & 1)) {
                continue;
            }
            // Not set_level(): these kernels run on every CPU.
            faiss::SIMDConfig::level = level;
        } else if (level != original_level) {
            continue;
        }
        const std::pair<SIMDLevel, SIMDLevel> selected = {
                faiss::with_simd_level(
                        []<SIMDLevel SL, auto* = &avx2_spr_neon_kernel<SL>>() {
                            return avx2_spr_neon_kernel<SL>();
                        }),
                faiss::with_simd_level(
                        []<SIMDLevel SL, auto* = &avx2_vpopcnt_kernel<SL>>() {
                            return avx2_vpopcnt_kernel<SL>();
                        })};
        EXPECT_EQ(selected, expected_levels(level)) << faiss::to_string(level);
    }
    faiss::SIMDConfig::level = original_level;
}

TEST(SIMDDispatch, rejects_a_kernel_without_levels) {
    // with_simd_level() and dispatch_with_fallback() assert that this is false.
    auto action = []<SIMDLevel SL, auto* = &kernel_without_levels<SL>>() {};
    EXPECT_TRUE((faiss::RunsAtSIMDLevel<decltype(action), SIMDLevel::COUNT>));
    auto listed = []<SIMDLevel SL, auto* = &avx2_spr_neon_kernel<SL>>() {};
    EXPECT_FALSE((faiss::RunsAtSIMDLevel<decltype(listed), SIMDLevel::COUNT>));
}

TEST(SIMDLevel, to_string_all_levels) {
    EXPECT_EQ("NONE", faiss::to_string(faiss::SIMDLevel::NONE));
    EXPECT_EQ("AVX2", faiss::to_string(faiss::SIMDLevel::AVX2));
    EXPECT_EQ("AVX512", faiss::to_string(faiss::SIMDLevel::AVX512));
    EXPECT_EQ(
            "AVX512_VPOPCNT",
            faiss::to_string(faiss::SIMDLevel::AVX512_VPOPCNT));
    EXPECT_EQ("AVX512_SPR", faiss::to_string(faiss::SIMDLevel::AVX512_SPR));
    EXPECT_EQ("ARM_NEON", faiss::to_string(faiss::SIMDLevel::ARM_NEON));
    EXPECT_EQ("ARM_SVE", faiss::to_string(faiss::SIMDLevel::ARM_SVE));
    EXPECT_EQ("ARM_SVE_BF16", faiss::to_string(faiss::SIMDLevel::ARM_SVE_BF16));
    EXPECT_EQ("RISCV_RVV", faiss::to_string(faiss::SIMDLevel::RISCV_RVV));

    EXPECT_THROW(
            faiss::to_string(faiss::SIMDLevel::COUNT), faiss::FaissException);
}

TEST(SIMDLevel, to_simd_level_all_strings) {
    EXPECT_EQ(faiss::SIMDLevel::NONE, faiss::to_simd_level("NONE"));
    EXPECT_EQ(faiss::SIMDLevel::AVX2, faiss::to_simd_level("AVX2"));
    EXPECT_EQ(faiss::SIMDLevel::AVX512, faiss::to_simd_level("AVX512"));
    EXPECT_EQ(
            faiss::SIMDLevel::AVX512_VPOPCNT,
            faiss::to_simd_level("AVX512_VPOPCNT"));
    EXPECT_EQ(faiss::SIMDLevel::AVX512_SPR, faiss::to_simd_level("AVX512_SPR"));
    EXPECT_EQ(faiss::SIMDLevel::ARM_NEON, faiss::to_simd_level("ARM_NEON"));
    EXPECT_EQ(faiss::SIMDLevel::ARM_SVE, faiss::to_simd_level("ARM_SVE"));
    EXPECT_EQ(
            faiss::SIMDLevel::ARM_SVE_BF16,
            faiss::to_simd_level("ARM_SVE_BF16"));
    EXPECT_EQ(faiss::SIMDLevel::RISCV_RVV, faiss::to_simd_level("RISCV_RVV"));

    EXPECT_THROW(faiss::to_simd_level("INVALID"), faiss::FaissException);
    EXPECT_THROW(faiss::to_simd_level(""), faiss::FaissException);
}

TEST(SIMDConfig, modern_hardware_has_simd_support) {
    if (!is_dd_mode()) {
        GTEST_SKIP() << "Static build - level is fixed at compile time";
    }

    faiss::SIMDLevel detected = faiss::SIMDConfig::auto_detect_simd_level();

#if defined(__x86_64__) || defined(_M_X64)
    // All modern x86_64 machines (Haswell 2013+) support at least AVX2
    EXPECT_NE(detected, faiss::SIMDLevel::NONE)
            << "x86_64 machines should support at least AVX2";
#elif defined(__aarch64__) || defined(_M_ARM64)
    // NEON is mandatory on aarch64
    EXPECT_NE(detected, faiss::SIMDLevel::NONE)
            << "ARM64 machines should support at least NEON";
#endif
}

TEST(CompileOptions, lists_expected_levels) {
    std::string options = faiss::get_compile_options();

    for (int i = 0; i < static_cast<int>(faiss::SIMDLevel::COUNT); ++i) {
        auto level = static_cast<faiss::SIMDLevel>(i);
        if (!faiss::SIMDConfig::is_simd_level_available(level)) {
            continue;
        }
        if (level == faiss::SIMDLevel::NONE) {
            continue; // NONE is not reported in options
        }
        std::string name = faiss::to_string(level);
        EXPECT_NE(options.find(name), std::string::npos)
                << "Supported level " << name
                << " should be in compile options: " << options;
    }
}
