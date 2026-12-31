/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include <faiss/utils/rabitq_simd.h>
#include <faiss/utils/simd_levels.h>

using faiss::SIMDLevel;

// The kernels add into 16-bit lanes. At this size the dot products overflow
// them at every vector length up to 4096 bits, unless the lanes are reduced on
// the way.
TEST(RaBitQRvv, LongCodesDoNotOverflow) {
    if (!faiss::SIMDConfig::is_simd_level_available(SIMDLevel::RISCV_RVV)) {
        GTEST_SKIP() << "RISCV_RVV is not available on this CPU";
    }

    constexpr size_t size = 70000;
    constexpr size_t qb = 8;
    const std::vector<uint8_t> ones(size * qb, 0xff);
    const std::vector<uint8_t> zeros(size, 0);
    const uint64_t popcount = size * 8;
    const uint64_t dot = popcount * ((1 << qb) - 1);

    EXPECT_EQ(
            faiss::rabitq::bitwise_and_dot_product<SIMDLevel::RISCV_RVV>(
                    ones.data(), ones.data(), size, qb),
            dot);
    EXPECT_EQ(
            faiss::rabitq::bitwise_xor_dot_product<SIMDLevel::RISCV_RVV>(
                    ones.data(), zeros.data(), size, qb),
            dot);
    EXPECT_EQ(
            faiss::rabitq::popcount<SIMDLevel::RISCV_RVV>(ones.data(), size),
            popcount);
    const auto fused = faiss::rabitq::bitwise_and_dot_product_with_popcount<
            SIMDLevel::RISCV_RVV>(ones.data(), ones.data(), size, qb);
    EXPECT_EQ(fused.dot_product, dot);
    EXPECT_EQ(fused.popcount, popcount);
}
