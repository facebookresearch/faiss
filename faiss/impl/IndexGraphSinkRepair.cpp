/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/IndexGraphSinkRepair.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

#include <faiss/impl/DistanceComputer.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/utils.h>

namespace faiss::detail {
namespace {

constexpr size_t kSinkChunk = 16384;

struct IndexGraphLinkSample {
    const Index& index;
    const Index& storage;
    const uint8_t* x;
    NumericType numeric_type;
    const Index* codec;
    const SearchParameters* search_params;

    size_t line_size() const {
        return codec ? codec->sa_code_size()
                     : get_numeric_type_size(numeric_type) * index.d;
    }

    void decode(size_t m, const uint8_t* rows, float* out) const {
        if (codec) {
            codec->sa_decode(m, rows, out);
        } else if (numeric_type == NumericType::Float16) {
            fp16_to_fp32(
                    m * index.d, reinterpret_cast<const uint16_t*>(rows), out);
        } else {
            memcpy(out, rows, m * index.d * sizeof(float));
        }
    }

    void decode_rows(
            size_t begin,
            size_t m,
            const idx_t* ids,
            std::vector<uint8_t>& rows,
            float* out) const {
        const size_t ls = line_size();
        if (!ids) {
            decode(m, x + begin * ls, out);
            return;
        }
        if (!codec && numeric_type == NumericType::Float32) {
            for (size_t j = 0; j < m; j++) {
                memcpy(out + j * index.d, x + ids[begin + j] * ls, ls);
            }
            return;
        }
        rows.resize(m * ls);
        for (size_t j = 0; j < m; j++) {
            memcpy(rows.data() + j * ls, x + ids[begin + j] * ls, ls);
        }
        decode(m, rows.data(), out);
    }

    void search(size_t total, const idx_t* ids, idx_t* labels) const {
        if (!ids && !codec && numeric_type == NumericType::Float32) {
            std::vector<float> distances(total);
            index.search(
                    total,
                    reinterpret_cast<const float*>(x),
                    1,
                    distances.data(),
                    labels,
                    search_params);
            return;
        }
        std::vector<uint8_t> rows;
        std::vector<float> block, distances(kSinkChunk);
        for (size_t begin = 0; begin < total; begin += kSinkChunk) {
            const size_t m = std::min(kSinkChunk, total - begin);
            block.resize(m * index.d);
            decode_rows(begin, m, ids, rows, block.data());
            index.search(
                    m,
                    block.data(),
                    1,
                    distances.data(),
                    labels + begin,
                    search_params);
        }
    }

    void search_exact(
            size_t total,
            const idx_t* ids,
            const idx_t* found,
            idx_t* exact,
            uint8_t* nearer) const {
        const size_t d = index.d;
        const bool similarity = is_similarity_metric(index.metric_type);
        std::vector<float> distances(kSinkChunk);
        std::vector<uint8_t> rows;
        std::vector<float> chunk;
        for (size_t begin = 0; begin < total; begin += kSinkChunk) {
            const size_t m = std::min(kSinkChunk, total - begin);
            chunk.resize(m * d);
            decode_rows(begin, m, ids, rows, chunk.data());
            storage.search(m, chunk.data(), 1, distances.data(), exact + begin);
            // Compare with one distance function to avoid BLAS rounding ties.
#pragma omp parallel
            {
                std::unique_ptr<DistanceComputer> dis(
                        storage.get_distance_computer());
#pragma omp for schedule(static)
                for (int64_t j = 0; j < static_cast<int64_t>(m); j++) {
                    const idx_t e = exact[begin + j], f = found[begin + j];
                    if (e < 0 || e == f) {
                        continue;
                    }
                    dis->set_query(chunk.data() + j * d);
                    const float a = (*dis)(e), b = (*dis)(f);
                    const float tolerance =
                            1e-5f * std::max(std::fabs(a), std::fabs(b));
                    nearer[begin + j] =
                            similarity ? a > b + tolerance : a < b - tolerance;
                }
            }
        }
    }
};

} // namespace

GraphSinkRepairCallbacks make_index_graph_sink_callbacks(
        const Index& index,
        const Index& storage,
        idx_t n,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec,
        const SearchParameters* search_params) {
    FAISS_THROW_IF_NOT(n >= 0);
    FAISS_THROW_IF_NOT_MSG(n == 0 || x, "graph sink repair needs sample rows");
    FAISS_THROW_IF_NOT_MSG(
            !codec || codec->d == index.d,
            "graph sink repair codec dimension mismatch");
    FAISS_THROW_IF_NOT_MSG(
            codec || numeric_type == NumericType::Float32 ||
                    numeric_type == NumericType::Float16,
            "graph sink repair supports Float32 and Float16");
    const auto sample =
            std::make_shared<IndexGraphLinkSample>(IndexGraphLinkSample{
                    index, storage, x, numeric_type, codec, search_params});
    GraphSinkRepairCallbacks callbacks;
    callbacks.search = [sample](size_t m, const idx_t* ids, idx_t* labels) {
        sample->search(m, ids, labels);
    };
    callbacks.search_exact = [sample](
                                     size_t m,
                                     const idx_t* ids,
                                     const idx_t* found,
                                     idx_t* exact,
                                     uint8_t* nearer) {
        sample->search_exact(m, ids, found, exact, nearer);
    };
    return callbacks;
}

} // namespace faiss::detail
