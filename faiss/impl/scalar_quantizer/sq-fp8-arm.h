/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Private implementation header for the scalar quantizer TUs.
// Do not include in public APIs.

#pragma once

#include <cstddef>
#include <vector>

#include <faiss/MetricType.h>
#include <faiss/impl/ScalarQuantizer.h>

namespace faiss {

struct IDSelector;
struct Index;
struct InvertedListScanner;

namespace scalar_quantizer {

// QT_fp8_e4m3 distance computer and IVF scanner using Arm FP8 dot products
// and FAMAX. Both return nullptr if the required intrinsics or hardware
// capabilities are unavailable, or if d < 16. The caller uses sq-fp8.h.

ScalarQuantizer::SQDistanceComputer* sq_fp8_arm_distance_computer(
        MetricType metric,
        size_t d,
        const std::vector<float>& trained);

InvertedListScanner* sq_fp8_arm_InvertedListScanner(
        MetricType metric,
        size_t d,
        size_t code_size,
        const std::vector<float>& trained,
        const Index* quantizer,
        bool store_pairs,
        const IDSelector* sel,
        bool by_residual);

} // namespace scalar_quantizer
} // namespace faiss
