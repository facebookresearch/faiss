/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

#include <faiss/EmeansBase.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/utils.h>

namespace faiss {
namespace detail {

// Constants of the Python version (faiss/contrib/e_means).
constexpr size_t kEmeansCheckUnusedEvery = 5;
constexpr size_t kEmeansChunkSize = 65536;
/// float counts are exact up to 2^24 rows
constexpr size_t kEmeansFloat32CountLimit = size_t(1) << 24;

EmeansRecipe emeans_recipe(
        const EmeansCommonParameters& p,
        double nepochs,
        size_t n,
        size_t k,
        size_t d);

double cosine_decay(size_t step, size_t total);

/// revival mass threshold, in float as in NumPy
float mass_threshold(double total, double coefficient, size_t k);

/// Training rows: Float32, Float16 or codec-encoded, optionally a subset
struct EmeansRowSource {
    size_t d = 0;
    size_t line_size = 0;
    const uint8_t* base = nullptr;
    bool fp16 = false;
    const Index* codec = nullptr;
    const int* subset = nullptr;
    size_t decode_block_size = 0;

    size_t physical_row(int64_t i) const {
        return subset ? static_cast<size_t>(subset[i]) : static_cast<size_t>(i);
    }

    const float* raw_f32() const {
        return (!codec && !fp16) ? reinterpret_cast<const float*>(base)
                                 : nullptr;
    }

    /// rows ids[0:m], as floats; the copies run in parallel, as serial random
    /// reads cost about a fifth of the training time
    template <class Id>
    void gather(
            const Id* ids,
            size_t m,
            float* out,
            std::vector<uint8_t>& code_scratch) const {
        if (m == 0) {
            return;
        }
        if (codec) {
            const size_t blk = std::min(m, decode_block_size);
            FAISS_THROW_IF_NOT_MSG(
                    blk <= std::numeric_limits<size_t>::max() / line_size,
                    "encoded decode block byte size overflow");
            code_scratch.resize(blk * line_size);
            for (size_t b0 = 0; b0 < m; b0 += blk) {
                const size_t mb = std::min(blk, m - b0);
                for (size_t r = 0; r < mb; r++) {
                    std::memcpy(
                            code_scratch.data() + r * line_size,
                            base + physical_row(ids[b0 + r]) * line_size,
                            line_size);
                }
                codec->sa_decode(
                        static_cast<idx_t>(mb),
                        code_scratch.data(),
                        out + b0 * d);
            }
        } else if (fp16) {
            const uint16_t* x16 = reinterpret_cast<const uint16_t*>(base);
#pragma omp parallel for if (m > 1000)
            for (int64_t r = 0; r < int64_t(m); r++) {
                fp16_to_fp32(d, x16 + physical_row(ids[r]) * d, out + r * d);
            }
        } else {
            const float* xf = reinterpret_cast<const float*>(base);
#pragma omp parallel for if (m > 1000)
            for (int64_t r = 0; r < int64_t(m); r++) {
                std::copy_n(xf + physical_row(ids[r]) * d, d, out + r * d);
            }
        }
    }
};

/// throws if a search left id -1 to a row: no finite distance to any centroid
void check_found(size_t n, const int64_t* ids);

} // namespace detail
} // namespace faiss
