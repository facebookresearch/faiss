/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// rabitq_multibit::compute_optimal_scaling_factor picks the scale t whose
// code min(floor(t * |o_i|), 2^ex_bits - 1) + 1/2 has the largest cosine with
// |o|. It is checked against a brute force over every scale where a code
// changes. The search covers a fixed range of scales, which at 4 bits can
// start just above the best one (cosine loss about 2e-5), hence the tolerance.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <random>
#include <vector>

#include <faiss/impl/RaBitQuantizerMultiBit.h>

namespace {

// Same rounding as quantize_ex_bits.
double code_cosine(const std::vector<float>& o_abs, double t, int max_code) {
    double num = 0, den = 0;
    for (float v : o_abs) {
        int c = std::min(static_cast<int>(t * v + 1e-5), max_code);
        num += (c + 0.5) * v;
        den += (c + 0.5) * (c + 0.5);
    }
    return num / std::sqrt(den); // |o| = 1
}

void check_scale_search(size_t nb_bits) {
    const size_t d = 768;
    const int max_code = (1 << (nb_bits - 1)) - 1;
    std::mt19937 rng(123);
    std::normal_distribution<float> gauss;
    for (int trial = 0; trial < 10; trial++) {
        std::vector<float> o_abs(d);
        double norm2 = 0;
        for (auto& v : o_abs) {
            v = gauss(rng);
            norm2 += double(v) * v;
        }
        for (auto& v : o_abs) {
            v = std::fabs(v) / std::sqrt(norm2);
        }
        double best = 0;
        for (float v : o_abs) {
            for (int c = 1; c <= max_code; c++) {
                best = std::max(
                        best, code_cosine(o_abs, c / double(v), max_code));
            }
        }
        float t = faiss::rabitq_multibit::compute_optimal_scaling_factor(
                o_abs.data(), d, nb_bits);
        EXPECT_GE(code_cosine(o_abs, t, max_code), best - 5e-5)
                << "nb_bits=" << nb_bits << " trial=" << trial;
    }
}

} // namespace

TEST(RaBitQMultiBit, ScaleSearch2Bits) {
    check_scale_search(2);
}

TEST(RaBitQMultiBit, ScaleSearch3Bits) {
    check_scale_search(3);
}

TEST(RaBitQMultiBit, ScaleSearch4Bits) {
    check_scale_search(4);
}

TEST(RaBitQMultiBit, ScaleSearch5Bits) {
    check_scale_search(5);
}
