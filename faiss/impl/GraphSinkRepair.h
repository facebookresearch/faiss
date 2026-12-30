/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>

#include <faiss/impl/HNSW.h>
#include <faiss/utils/utils.h>

namespace faiss::detail {

// Relative difference below which two distances are equal: float rounding,
// or near-duplicate nodes. Exact duplicates give equal distances already.
inline constexpr float kSinkDistanceTolerance = 1e-5f;

// True when distance (or similarity) a is better than b by more than the
// tolerance.
inline bool is_better(float a, float b, bool similarity) {
    const float tolerance =
            kSinkDistanceTolerance * std::max(std::fabs(a), std::fabs(b));
    return similarity ? a > b + tolerance : a < b - tolerance;
}

inline constexpr size_t kSinkChunk = 16384;

struct SinkScan {
    size_t n_exact_searches = 0;
    std::vector<idx_t> sinks; // sorted
    // For each sink, the nearest nodes of its wrong vectors with their
    // counts, most frequent first. Ties go to the smaller node ID.
    std::vector<std::vector<std::pair<idx_t, idx_t>>> targets;
};

// Finds the sinks from the graph labels of the sample vectors. Searches the
// vectors that arrive at candidate sinks also with the exact search, unless
// their exact result is already known. exact[i] is the nearer node that the
// exact search found for labels[i], or labels[i] if none (-1: not computed).
inline SinkScan find_sinks(
        size_t ntotal,
        const HNSWLinkSampleSearch& sample,
        const HNSWLevel0LinkParameters& params,
        const std::vector<idx_t>& labels,
        std::vector<idx_t>& exact) {
    const idx_t n = sample.n;
    std::vector<idx_t> counts(ntotal, 0);
    for (idx_t i = 0; i < n; i++) {
        if (labels[i] >= 0) {
            counts[labels[i]]++;
        }
    }

    const double min_count =
            std::max(2.0, params.min_mean_factor * double(n) / ntotal);
    // candidates: vectors that arrive at candidate sinks
    std::vector<idx_t> candidates, unknown, found;
    candidates.reserve(n);
    for (idx_t i = 0; i < n; i++) {
        if (labels[i] >= 0 && counts[labels[i]] >= min_count) {
            candidates.push_back(i);
            if (exact[i] < 0) {
                unknown.push_back(i);
                found.push_back(labels[i]);
            }
        }
    }
    std::vector<idx_t> exact_labels(unknown.size());
    std::vector<uint8_t> nearer(unknown.size(), 0);
    sample.search_exact(
            unknown.size(),
            unknown.data(),
            found.data(),
            exact_labels.data(),
            nearer.data());
    for (size_t j = 0; j < unknown.size(); j++) {
        exact[unknown[j]] = nearer[j] ? exact_labels[j] : found[j];
    }

    // (sink candidate, nearest node) for each vector with a nearer node
    std::vector<std::pair<idx_t, idx_t>> wrong;
    wrong.reserve(candidates.size());
    std::vector<idx_t> closer(ntotal, 0);
    for (size_t j = 0; j < candidates.size(); j++) {
        const idx_t i = candidates[j];
        if (exact[i] != labels[i]) {
            closer[labels[i]]++;
            wrong.emplace_back(labels[i], exact[i]);
        }
    }
    std::sort(wrong.begin(), wrong.end());

    SinkScan scan;
    scan.n_exact_searches = unknown.size();
    for (size_t a = 0; a < wrong.size();) {
        const idx_t sink = wrong[a].first;
        size_t b = a;
        while (b < wrong.size() && wrong[b].first == sink) {
            b++;
        }
        if (closer[sink] >= params.min_closer_fraction * counts[sink]) {
            std::vector<std::pair<idx_t, idx_t>> targets;
            for (size_t c = a; c < b;) {
                size_t e = c;
                while (e < b && wrong[e].second == wrong[c].second) {
                    e++;
                }
                targets.emplace_back(wrong[c].second, e - c);
                c = e;
            }
            std::sort(
                    targets.begin(),
                    targets.end(),
                    [](const auto& p, const auto& q) {
                        return p.second != q.second ? p.second > q.second
                                                    : p.first < q.first;
                    });
            scan.sinks.push_back(sink);
            scan.targets.push_back(std::move(targets));
        }
        a = b;
    }
    return scan;
}

// Gives `row` links to up to `max_links` targets that it does not
// link to yet: first in free slots, then in place of its farthest links. It
// keeps at least half of its links. Returns (links added, links replaced).
template <class Distance>
std::pair<size_t, size_t> link_sink(
        int32_t* row,
        size_t capacity,
        const std::vector<std::pair<idx_t, idx_t>>& targets,
        int max_links,
        bool similarity,
        Distance distance) {
    size_t degree = 0;
    while (degree < capacity && row[degree] >= 0) {
        degree++;
    }

    std::vector<int32_t> fresh;
    for (const auto& [target, count] : targets) {
        if (static_cast<int>(fresh.size()) >= max_links) {
            break;
        }
        if (std::find(row, row + degree, target) == row + degree &&
            std::find(fresh.begin(), fresh.end(), target) == fresh.end()) {
            fresh.push_back(static_cast<int32_t>(target));
        }
    }

    const size_t added = std::min(fresh.size(), capacity - degree);
    for (size_t k = 0; k < added; k++) {
        row[degree + k] = fresh[k];
    }

    size_t replaced = 0;
    if (added < fresh.size()) {
        // (distance from the sink, slot), farthest first
        std::vector<std::pair<float, size_t>> links;
        links.reserve(degree);
        for (size_t k = 0; k < degree; k++) {
            links.emplace_back(distance(row[k]), k);
        }
        std::sort(
                links.begin(), links.end(), [&](const auto& p, const auto& q) {
                    if (p.first != q.first) {
                        return similarity ? p.first < q.first
                                          : p.first > q.first;
                    }
                    return p.second < q.second;
                });
        const size_t replaceable = degree / 2;
        for (size_t k = added; k < fresh.size() && replaced < replaceable;
             k++, replaced++) {
            row[links[replaced].second] = fresh[k];
        }
    }
    return {added, replaced};
}

// The sample of a graph index: fp32 or packed fp16 rows, or rows encoded by a
// codec.
template <class IndexT>
struct IndexGraphLinkSample : HNSWLinkSampleSearch {
    const IndexT& index;
    const uint8_t* x;
    NumericType numeric_type;
    const Index* codec;

    IndexGraphLinkSample(
            const IndexT& index_in,
            idx_t n_in,
            const uint8_t* x_in,
            NumericType numeric_type_in,
            const Index* codec_in)
            : index(index_in),
              x(x_in),
              numeric_type(numeric_type_in),
              codec(codec_in) {
        n = n_in;
    }

    size_t line_size() const {
        return codec ? codec->sa_code_size()
                     : get_numeric_type_size(numeric_type) * index.d;
    }

    // Decodes m contiguous rows to fp32.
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

    // Decodes the sample vectors by blocks of kSinkChunk.
    void search(
            const SearchParametersHNSW* params,
            size_t m_total,
            const idx_t* ids,
            idx_t* labels) const override {
        if (!ids && !codec && numeric_type == NumericType::Float32) {
            std::vector<float> distances(m_total);
            index.search(
                    m_total,
                    reinterpret_cast<const float*>(x),
                    1,
                    distances.data(),
                    labels,
                    params);
            return;
        }
        std::vector<uint8_t> rows;
        std::vector<float> block, distances(kSinkChunk);
        for (size_t i0 = 0; i0 < m_total; i0 += kSinkChunk) {
            const size_t m = std::min(kSinkChunk, m_total - i0);
            block.resize(m * index.d);
            decode_rows(i0, m, ids, rows, block.data());
            index.search(
                    m, block.data(), 1, distances.data(), labels + i0, params);
        }
    }

    void search_exact(
            size_t m_total,
            const idx_t* ids,
            const idx_t* found,
            idx_t* exact,
            uint8_t* nearer) const override {
        const size_t d = index.d;
        const bool similarity = is_similarity_metric(index.metric_type);
        std::vector<float> exact_distances(kSinkChunk);
        std::vector<uint8_t> rows;
        std::vector<float> chunk;
        for (size_t begin = 0; begin < m_total; begin += kSinkChunk) {
            const size_t m = std::min(kSinkChunk, m_total - begin);
            chunk.resize(m * d);
            decode_rows(begin, m, ids, rows, chunk.data());
            index.storage->search(
                    m, chunk.data(), 1, exact_distances.data(), exact + begin);

            // Compute both distances again with the same distance function.
            // The batched exact search and the graph search round
            // differently, which can make a node look nearer when the two
            // distances are almost equal.
#pragma omp parallel
            {
                std::unique_ptr<DistanceComputer> dis(
                        index.storage->get_distance_computer());
#pragma omp for schedule(static)
                for (int64_t j = 0; j < static_cast<int64_t>(m); j++) {
                    const idx_t e = exact[begin + j], f = found[begin + j];
                    if (e < 0 || e == f) {
                        continue;
                    }
                    dis->set_query(chunk.data() + j * d);
                    nearer[begin + j] =
                            is_better((*dis)(e), (*dis)(f), similarity);
                }
            }
        }
    }
};

template <class Link>
HNSWLevel0LinkStats repair_graph_sinks(
        size_t ntotal,
        const HNSWLinkSampleSearch& sample,
        const HNSWLevel0LinkParameters& params,
        Link link) {
    HNSWLevel0LinkStats stats;
    if (ntotal == 0 || sample.n == 0) {
        return stats;
    }
    std::vector<idx_t> labels(sample.n), exact(sample.n, -1);
    sample.search(params.search_params, sample.n, nullptr, labels.data());
    for (int round = 0;; round++) {
        const SinkScan scan = find_sinks(ntotal, sample, params, labels, exact);
        stats.n_exact_searches += scan.n_exact_searches;
        if (round == 0) {
            stats.n_sinks_found = scan.sinks.size();
        }
        stats.n_sinks_remaining = scan.sinks.size();
        if (scan.sinks.empty() || round == params.max_rounds) {
            break;
        }
        size_t changed = 0;
        for (size_t i = 0; i < scan.sinks.size(); i++) {
            const auto [added, replaced] = link(
                    scan.sinks[i], scan.targets[i], params.max_links_per_sink);
            stats.n_links_added += added;
            stats.n_links_replaced += replaced;
            changed += added + replaced;
        }
        if (changed == 0) {
            break;
        }
        stats.n_rounds++;

        // The new links leave from the sinks, so search again only the
        // vectors that arrived at a sink.
        // Approximate: searches that only pass through a sink can change too.
        std::vector<idx_t> ids;
        for (idx_t i = 0; i < sample.n; i++) {
            if (std::binary_search(
                        scan.sinks.begin(), scan.sinks.end(), labels[i])) {
                ids.push_back(i);
            }
        }
        std::vector<idx_t> found(ids.size());
        sample.search(
                params.search_params, ids.size(), ids.data(), found.data());
        for (size_t j = 0; j < ids.size(); j++) {
            if (labels[ids[j]] != found[j]) {
                labels[ids[j]] = found[j];
                exact[ids[j]] = -1;
            }
        }
    }
    return stats;
}

} // namespace faiss::detail
