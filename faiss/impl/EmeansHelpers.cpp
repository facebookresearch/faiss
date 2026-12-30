/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/EmeansHelpers.h>

#include <bit>
#include <cmath>
#include <numbers>

#include <faiss/impl/FaissAssert.h>

namespace faiss {
namespace detail {

namespace {

constexpr int kAutoQualityMaxD = 16;
constexpr double kThroughputLaw[4] = {0.014486, -0.023788, 1.028066, 0.900220};
constexpr double kQualityLaw[4] = {0.00181075, -0.023788, 1.028066, 0.900220};
constexpr double kAlphaLaw[5] = {1.1171, -0.5596, 0.9644, -0.4310, -0.1379};

/// nearest power of two in log scale
size_t round_power_of_two(double value) {
    if (value <= 1) {
        return 1;
    }
    const size_t low = std::bit_floor(size_t(value));
    return value * value < 2.0 * low * low ? low : 2 * low;
}

double step_law(size_t n, size_t k, double nepochs, size_t batch_size) {
    const double* c = kAlphaLaw;
    const double alpha0 = c[0] * std::pow(double(k), c[1]) *
            std::pow(double(batch_size), c[2]) * std::pow(double(n), c[3]) *
            std::pow(nepochs, c[4]);
    return std::clamp(alpha0, 1e-4, 1.0);
}

std::vector<size_t> epoch_rows(size_t n, double nepochs) {
    const double whole = std::floor(nepochs);
    const size_t remainder = size_t(std::nearbyint((nepochs - whole) * n));
    if (whole == 0) {
        return {remainder};
    }
    std::vector<size_t> rows(size_t(whole) - 1, n);
    if (remainder) {
        rows.push_back(remainder);
    }
    rows.push_back(n);
    return rows;
}

} // namespace

EmeansRecipe emeans_recipe(
        const EmeansCommonParameters& p,
        double nepochs,
        size_t n,
        size_t k,
        size_t d) {
    FAISS_THROW_IF_NOT_MSG(
            p.alpha0 >= 0 && p.alpha0 <= 1,
            "alpha0 must be in [0, 1] (0: chosen by the step law)");
    EmeansRecipe r;
    if (p.batch_size == 0) {
        const bool quality = p.batch_law == EmeansBatchLaw::QUALITY ||
                (p.batch_law == EmeansBatchLaw::AUTO && d <= kAutoQualityMaxD);
        const double* c = quality ? kQualityLaw : kThroughputLaw;
        const double raw = c[0] * std::pow(double(k), c[1]) *
                std::pow(double(n), c[2]) * std::pow(nepochs, c[3]);
        size_t batch = round_power_of_two(std::min(raw, double(n)));
        // the two fitted recipes cap the batch differently
        batch = std::min(batch, quality ? n / 2 : round_power_of_two(n / 2.0));
        r.batch_size = std::max<size_t>(1, batch);
    } else {
        r.batch_size = std::min(p.batch_size, n);
    }
    r.alpha0 = p.alpha0 > 0 ? p.alpha0 : step_law(n, k, nepochs, r.batch_size);
    r.epoch_rows = epoch_rows(n, nepochs);
    for (size_t rows : r.epoch_rows) {
        r.total_steps += (rows + r.batch_size - 1) / r.batch_size;
    }
    return r;
}

double cosine_decay(size_t step, size_t total) {
    return 0.5 * (1.0 + std::cos(std::numbers::pi * (double(step) / total)));
}

float mass_threshold(double total, double coefficient, size_t k) {
    return float(total) * float(coefficient) / float(k);
}

void check_found(size_t n, const int64_t* ids) {
    for (size_t i = 0; i < n; i++) {
        FAISS_THROW_IF_MSG(
                ids[i] < 0, "input contains NaN, Inf or overflowing values");
    }
}

} // namespace detail
} // namespace faiss
