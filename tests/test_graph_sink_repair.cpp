/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstdint>
#include <map>
#include <set>
#include <stdexcept>
#include <vector>

#include <faiss/impl/GraphSinkRepair.h>

namespace {

struct AssignmentFixture {
    std::vector<int64_t> labels;
    std::vector<int64_t> exact;
    std::map<int64_t, std::set<int64_t>> links;
    std::vector<size_t> subset_sizes;

    faiss::detail::GraphSinkRepairCallbacks callbacks() {
        faiss::detail::GraphSinkRepairCallbacks result;
        result.search = [this](size_t m, const int64_t* ids, int64_t* out) {
            if (ids) {
                subset_sizes.push_back(m);
            }
            for (size_t j = 0; j < m; j++) {
                const auto i = ids ? size_t(ids[j]) : j;
                out[j] =
                        links[labels[i]].count(exact[i]) ? exact[i] : labels[i];
            }
        };
        result.search_exact = [this](size_t m,
                                     const int64_t* ids,
                                     const int64_t* found,
                                     int64_t* out,
                                     uint8_t* nearer) {
            for (size_t j = 0; j < m; j++) {
                out[j] = exact[ids[j]];
                nearer[j] = out[j] != found[j];
            }
        };
        result.link_sink =
                [this](int64_t sink,
                       const faiss::detail::GraphSinkTargets& targets,
                       int max_links) {
                    size_t added = 0;
                    for (const auto& [target, count] : targets) {
                        (void)count;
                        if (added == size_t(max_links)) {
                            break;
                        }
                        added += links[sink].insert(target).second;
                    }
                    return std::make_pair(added, size_t(0));
                };
        return result;
    }
};

} // namespace

TEST(GraphSinkRepair, NaturalHotBucketIsNotASink) {
    AssignmentFixture sample;
    sample.labels.assign(30, 0);
    sample.exact = sample.labels;
    const auto stats = faiss::detail::repair_graph_sinks(
            10, sample.labels.size(), sample.callbacks(), {});
    EXPECT_EQ(stats.n_sinks_found, 0u);
    EXPECT_EQ(stats.n_links_added, 0u);
    EXPECT_TRUE(sample.links[0].empty());
}

TEST(GraphSinkRepair, RepairsInFrequencyOrderAndRechecksOnlySinks) {
    AssignmentFixture sample;
    sample.labels.assign(30, 0);
    sample.exact.assign(30, 2);
    std::fill(sample.exact.begin(), sample.exact.begin() + 10, 1);
    faiss::GraphSinkRepairParameters params;
    params.max_links_per_sink = 1;
    const auto stats = faiss::detail::repair_graph_sinks(
            10, sample.labels.size(), sample.callbacks(), params);
    EXPECT_EQ(stats.n_sinks_found, 1u);
    EXPECT_EQ(stats.n_sinks_remaining, 0u);
    EXPECT_EQ(stats.n_links_added, 2u);
    EXPECT_EQ(stats.n_rounds, 2);
    EXPECT_EQ(sample.subset_sizes, (std::vector<size_t>{30, 10}));
    EXPECT_EQ(sample.links[0], (std::set<int64_t>{1, 2}));
}

TEST(GraphSinkRepair, RequiresWrongAssignmentsForHalfTheBucket) {
    AssignmentFixture sample;
    sample.labels.assign(30, 0);
    sample.exact = sample.labels;
    std::fill(sample.exact.begin(), sample.exact.begin() + 10, 1);
    const auto stats = faiss::detail::repair_graph_sinks(
            10, sample.labels.size(), sample.callbacks(), {});
    EXPECT_EQ(stats.n_sinks_found, 0u);
    EXPECT_EQ(stats.n_links_added, 0u);
}

TEST(GraphSinkRepair, ZeroRoundsOnlyDiagnoses) {
    AssignmentFixture sample;
    sample.labels.assign(30, 0);
    sample.exact.assign(30, 1);
    faiss::GraphSinkRepairParameters params;
    params.max_rounds = 0;
    const auto stats = faiss::detail::repair_graph_sinks(
            10, sample.labels.size(), sample.callbacks(), params);
    EXPECT_EQ(stats.n_sinks_found, 1u);
    EXPECT_EQ(stats.n_sinks_remaining, 1u);
    EXPECT_EQ(stats.n_links_added, 0u);
}

TEST(GraphSinkRepair, StopsWhenNoLinkCanBeChanged) {
    AssignmentFixture sample;
    sample.labels.assign(30, 0);
    sample.exact.assign(30, 1);
    auto callbacks = sample.callbacks();
    callbacks.link_sink =
            [](int64_t, const faiss::detail::GraphSinkTargets&, int) {
                return std::make_pair(size_t(0), size_t(0));
            };
    const auto stats = faiss::detail::repair_graph_sinks(
            10, sample.labels.size(), callbacks, {});
    EXPECT_EQ(stats.n_sinks_remaining, 1u);
    EXPECT_EQ(stats.n_rounds, 0);
}

TEST(GraphSinkRepair, MissingLabelsDoNotCauseExactSearches) {
    AssignmentFixture sample;
    sample.labels.assign(30, -1);
    sample.exact.assign(30, 1);
    const auto stats = faiss::detail::repair_graph_sinks(
            10, sample.labels.size(), sample.callbacks(), {});
    EXPECT_EQ(stats.n_sinks_found, 0u);
    EXPECT_EQ(stats.n_exact_searches, 0u);
}

TEST(GraphSinkRepair, EmptyInputsDoNotInvokeCallbacks) {
    EXPECT_EQ(faiss::detail::repair_graph_sinks(0, 30, {}, {}).n_rounds, 0);
    EXPECT_EQ(faiss::detail::repair_graph_sinks(10, 0, {}, {}).n_rounds, 0);
}

TEST(GraphSinkRepair, RejectsInvalidSearchLabels) {
    AssignmentFixture sample;
    sample.labels.assign(30, 10);
    sample.exact.assign(30, 1);
    EXPECT_THROW(
            faiss::detail::repair_graph_sinks(
                    10, sample.labels.size(), sample.callbacks(), {}),
            std::runtime_error);
}

TEST(GraphSinkRepair, RejectsInvalidParameters) {
    faiss::GraphSinkRepairParameters params;
    params.max_rounds = -1;
    EXPECT_THROW(
            faiss::detail::repair_graph_sinks(0, 0, {}, params),
            std::invalid_argument);
    params.max_rounds = 3;
    params.min_closer_fraction = 1.1f;
    EXPECT_THROW(
            faiss::detail::repair_graph_sinks(0, 0, {}, params),
            std::invalid_argument);
}

TEST(GraphSinkRepair, ReplacesFarthestLinksAndKeepsHalf) {
    int32_t row[] = {1, 2, 3, 4};
    const auto stats = faiss::detail::link_graph_sink(
            row,
            4,
            0,
            {{5, 10}, {6, 9}, {7, 8}, {8, 7}},
            4,
            false,
            [](int32_t target) { return float(target); });
    EXPECT_EQ(stats.first, 0u);
    EXPECT_EQ(stats.second, 2u);
    EXPECT_EQ(
            (std::set<int32_t>(row, row + 4)), (std::set<int32_t>{1, 2, 5, 6}));
}

TEST(GraphSinkRepair, FillsFreeSlotsWithoutSelfOrDuplicateLinks) {
    int32_t row[] = {1, -1, -1, -1};
    const auto stats = faiss::detail::link_graph_sink(
            row,
            4,
            0,
            {{0, 10}, {1, 9}, {2, 8}, {2, 7}, {3, 6}},
            4,
            false,
            [](int32_t target) { return float(target); });
    EXPECT_EQ(stats.first, 2u);
    EXPECT_EQ(stats.second, 0u);
    EXPECT_EQ(
            (std::vector<int32_t>(row, row + 4)),
            (std::vector<int32_t>{1, 2, 3, -1}));
}

TEST(GraphSinkRepair, InnerProductReplacesLowestSimilarity) {
    int32_t row[] = {1, 2, 3, 4};
    const auto stats = faiss::detail::link_graph_sink(
            row, 4, 0, {{6, 10}, {7, 9}}, 4, true, [](int32_t target) {
                return float(target);
            });
    EXPECT_EQ(stats.second, 2u);
    EXPECT_EQ(
            (std::set<int32_t>(row, row + 4)), (std::set<int32_t>{3, 4, 6, 7}));
}
