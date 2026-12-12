/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>

namespace faiss {

struct GraphSinkRepairParameters {
    float min_mean_factor = 3.0f;
    float min_closer_fraction = 0.5f;
    int max_links_per_sink = 32;
    int max_rounds = 3;
};

struct GraphSinkRepairStats {
    size_t n_sinks_found = 0;
    size_t n_sinks_remaining = 0;
    size_t n_links_added = 0;
    size_t n_links_replaced = 0;
    int n_rounds = 0;
    size_t n_exact_searches = 0;
};

} // namespace faiss

#ifndef SWIG

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <functional>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace faiss::detail {

using GraphSinkNode = int64_t;
using GraphSinkTargets = std::vector<std::pair<GraphSinkNode, GraphSinkNode>>;

template <class Distance>
std::pair<size_t, size_t> link_graph_sink(
        int32_t* row,
        size_t capacity,
        GraphSinkNode sink,
        const GraphSinkTargets& targets,
        int max_links,
        bool similarity,
        Distance distance) {
    size_t degree = 0;
    while (degree < capacity && row[degree] >= 0) {
        degree++;
    }
    std::vector<int32_t> fresh;
    for (const auto& [target, count] : targets) {
        (void)count;
        if (static_cast<int>(fresh.size()) >= max_links) {
            break;
        }
        if (target < 0 || target > std::numeric_limits<int32_t>::max()) {
            throw std::runtime_error("graph sink link target is invalid");
        }
        if (target == sink ||
            std::find(row, row + degree, target) != row + degree ||
            std::find(fresh.begin(), fresh.end(), target) != fresh.end()) {
            continue;
        }
        fresh.push_back(static_cast<int32_t>(target));
    }
    const size_t added = std::min(fresh.size(), capacity - degree);
    for (size_t k = 0; k < added; k++) {
        row[degree + k] = fresh[k];
    }
    size_t replaced = 0;
    if (added < fresh.size()) {
        std::vector<std::pair<float, size_t>> links;
        for (size_t k = 0; k < degree; k++) {
            links.emplace_back(distance(row[k]), k);
        }
        std::sort(links.begin(), links.end(), [&](auto p, auto q) {
            return p.first != q.first
                    ? (similarity ? p.first < q.first : p.first > q.first)
                    : p.second < q.second;
        });
        for (size_t k = added; k < fresh.size() && replaced < degree / 2;
             k++, replaced++) {
            row[links[replaced].second] = fresh[k];
        }
    }
    return {added, replaced};
}

struct GraphSinkRepairCallbacks {
    std::function<void(size_t, const GraphSinkNode*, GraphSinkNode*)> search;
    std::function<void(
            size_t,
            const GraphSinkNode*,
            const GraphSinkNode*,
            GraphSinkNode*,
            uint8_t*)>
            search_exact;
    std::function<std::pair<size_t, size_t>(
            GraphSinkNode,
            const GraphSinkTargets&,
            int)>
            link_sink;
};

struct GraphSinkScan {
    size_t n_exact_searches = 0;
    std::vector<GraphSinkNode> sinks;
    std::vector<GraphSinkTargets> targets;
};

inline void check_graph_sink_label(GraphSinkNode label, size_t ntotal) {
    if (label < -1 || (label >= 0 && uint64_t(label) >= ntotal)) {
        throw std::runtime_error("graph sink search returned an invalid node");
    }
}

inline GraphSinkScan find_graph_sinks(
        size_t ntotal,
        const GraphSinkRepairCallbacks& callbacks,
        const GraphSinkRepairParameters& params,
        const std::vector<GraphSinkNode>& labels,
        std::vector<GraphSinkNode>& exact) {
    const size_t n = labels.size();
    std::vector<GraphSinkNode> counts(ntotal, 0);
    for (const auto label : labels) {
        check_graph_sink_label(label, ntotal);
        if (label >= 0) {
            counts[label]++;
        }
    }
    const double min_count =
            std::max(2.0, params.min_mean_factor * double(n) / ntotal);
    std::vector<GraphSinkNode> candidates, unknown, found;
    candidates.reserve(n);
    for (size_t i = 0; i < n; i++) {
        if (labels[i] >= 0 && counts[labels[i]] >= min_count) {
            candidates.push_back(GraphSinkNode(i));
            if (exact[i] < 0) {
                unknown.push_back(GraphSinkNode(i));
                found.push_back(labels[i]);
            }
        }
    }
    std::vector<GraphSinkNode> exact_labels(unknown.size());
    std::vector<uint8_t> nearer(unknown.size(), 0);
    if (!unknown.empty()) {
        callbacks.search_exact(
                unknown.size(),
                unknown.data(),
                found.data(),
                exact_labels.data(),
                nearer.data());
    }
    for (size_t j = 0; j < unknown.size(); j++) {
        check_graph_sink_label(exact_labels[j], ntotal);
        if (nearer[j] && exact_labels[j] < 0) {
            throw std::runtime_error(
                    "graph sink exact search returned no node");
        }
        exact[unknown[j]] = nearer[j] ? exact_labels[j] : found[j];
    }
    std::vector<std::pair<GraphSinkNode, GraphSinkNode>> wrong;
    std::vector<GraphSinkNode> closer(ntotal, 0);
    wrong.reserve(candidates.size());
    for (const auto i : candidates) {
        if (exact[i] != labels[i]) {
            closer[labels[i]]++;
            wrong.emplace_back(labels[i], exact[i]);
        }
    }
    std::sort(wrong.begin(), wrong.end());
    GraphSinkScan scan;
    scan.n_exact_searches = unknown.size();
    for (size_t a = 0; a < wrong.size();) {
        const auto sink = wrong[a].first;
        size_t b = a;
        while (b < wrong.size() && wrong[b].first == sink) {
            b++;
        }
        if (closer[sink] >= params.min_closer_fraction * counts[sink]) {
            GraphSinkTargets targets;
            for (size_t c = a; c < b;) {
                size_t e = c;
                while (e < b && wrong[e].second == wrong[c].second) {
                    e++;
                }
                targets.emplace_back(wrong[c].second, GraphSinkNode(e - c));
                c = e;
            }
            std::sort(targets.begin(), targets.end(), [](auto p, auto q) {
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

inline GraphSinkRepairStats repair_graph_sinks(
        size_t ntotal,
        size_t n,
        const GraphSinkRepairCallbacks& callbacks,
        const GraphSinkRepairParameters& params) {
    if (params.max_rounds < 0 || params.max_links_per_sink <= 0 ||
        !std::isfinite(params.min_mean_factor) || params.min_mean_factor < 0 ||
        !std::isfinite(params.min_closer_fraction) ||
        params.min_closer_fraction < 0 || params.min_closer_fraction > 1 ||
        n > size_t(std::numeric_limits<GraphSinkNode>::max())) {
        throw std::invalid_argument("invalid graph sink repair parameters");
    }
    GraphSinkRepairStats stats;
    if (ntotal == 0 || n == 0) {
        return stats;
    }
    std::vector<GraphSinkNode> labels(n), exact(n, -1);
    callbacks.search(n, nullptr, labels.data());
    for (int round = 0;; round++) {
        const auto scan =
                find_graph_sinks(ntotal, callbacks, params, labels, exact);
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
            const auto [added, replaced] = callbacks.link_sink(
                    scan.sinks[i], scan.targets[i], params.max_links_per_sink);
            stats.n_links_added += added;
            stats.n_links_replaced += replaced;
            changed += added + replaced;
        }
        if (changed == 0) {
            break;
        }
        stats.n_rounds++;
        std::vector<GraphSinkNode> ids;
        for (size_t i = 0; i < n; i++) {
            if (std::binary_search(
                        scan.sinks.begin(), scan.sinks.end(), labels[i])) {
                ids.push_back(GraphSinkNode(i));
            }
        }
        std::vector<GraphSinkNode> found(ids.size());
        callbacks.search(ids.size(), ids.data(), found.data());
        for (size_t j = 0; j < ids.size(); j++) {
            check_graph_sink_label(found[j], ntotal);
            if (labels[ids[j]] != found[j]) {
                labels[ids[j]] = found[j];
                exact[ids[j]] = -1;
            }
        }
    }
    return stats;
}

} // namespace faiss::detail

#endif // SWIG
