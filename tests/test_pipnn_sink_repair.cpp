/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <memory>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexPiPNN.h>
#include <faiss/impl/io.h>
#include <faiss/index_io.h>

namespace {

struct TestGraphOwner : faiss::MaybeOwnedVectorOwner {
    std::vector<int32_t> links;
    explicit TestGraphOwner(size_t n) : links(n, -1) {}
};

std::shared_ptr<TestGraphOwner> install_sink(faiss::IndexPiPNN& index) {
    auto owner = std::make_shared<TestGraphOwner>(
            size_t(index.ntotal) * size_t(index.pipnn.R));
    owner->links[0] = 1;
    owner->links[index.pipnn.R] = 0;
    owner->links[index.pipnn.R + 1] = 2;
    owner->links[2 * index.pipnn.R] = 0;
    owner->links[2 * index.pipnn.R + 1] = 1;
    index.pipnn.graph = faiss::MaybeOwnedVector<int32_t>::create_view(
            owner->links.data(), owner->links.size(), owner);
    index.pipnn.entry_point = 0;
    return owner;
}

void build_centroids(faiss::IndexPiPNN& index) {
    const float centroids[] = {0, 100, 200, 300, 400, 500, 600, 700};
    index.add(8, centroids);
}

std::vector<faiss::idx_t> assign(
        const faiss::Index& index,
        const std::vector<float>& queries) {
    std::vector<faiss::idx_t> labels(queries.size());
    index.assign(queries.size(), queries.data(), labels.data());
    return labels;
}

struct BrokenGraphQuantizer : faiss::IndexPiPNNFlat {
    BrokenGraphQuantizer() : faiss::IndexPiPNNFlat(1, 32) {}

    void add(faiss::idx_t n, const float* x) override {
        faiss::IndexPiPNNFlat::add(n, x);
        pipnn.graph =
                std::vector<int32_t>(size_t(ntotal) * size_t(pipnn.R), -1);
        pipnn.entry_point = 0;
    }
};

void check_automatic_ivf_repair(bool enabled) {
    BrokenGraphQuantizer quantizer;
    quantizer.link_samples_per_node = enabled ? 16 : 0;
    faiss::IndexFlatL2 training_assignment(1);
    faiss::IndexIVFFlat index(&quantizer, 1, 8);
    index.clustering_index = &training_assignment;
    index.cp.min_points_per_centroid = 1;
    std::vector<float> training(128);
    for (size_t i = 0; i < training.size(); i++) {
        training[i] = float(i % 8) * 100 + float(i / 8) * 0.01f;
    }
    index.train(training.size(), training.data());
    const auto expected = assign(*quantizer.storage, training);
    const auto actual = assign(quantizer, training);
    if (enabled) {
        EXPECT_EQ(actual, expected);
    } else {
        EXPECT_TRUE(
                std::all_of(
                        actual.begin(), actual.end(), [](faiss::idx_t label) {
                            return label == 0;
                        }));
        EXPECT_NE(actual, expected);
    }
}

} // namespace

TEST(PiPNNSinkRepair, RepairsWrongAssignmentsWithoutMutatingSharedGraph) {
    faiss::IndexPiPNNFlat index(1, 2);
    build_centroids(index);
    const auto owner = install_sink(index);
    const auto original = owner->links;
    const std::vector<float> queries(20, 690);
    EXPECT_EQ(assign(index, queries), (std::vector<faiss::idx_t>(20, 2)));

    const auto stats =
            index.add_links_from_sample(queries.size(), queries.data());
    EXPECT_EQ(stats.n_sinks_found, 1u);
    EXPECT_EQ(stats.n_sinks_remaining, 0u);
    EXPECT_EQ(stats.n_links_replaced, 1u);
    EXPECT_EQ(owner->links, original);
    EXPECT_TRUE(index.pipnn.graph.is_owned);
    EXPECT_EQ(index.pipnn.graph.size(), size_t(index.ntotal * index.pipnn.R));
    EXPECT_EQ(assign(index, queries), assign(*index.storage, queries));
    const int32_t* row = index.pipnn.graph.data() + 2 * index.pipnn.R;
    EXPECT_NE(std::find(row, row + index.pipnn.R, 1), row + index.pipnn.R);
}

TEST(PiPNNSinkRepair, KeepsCorrectHotAssignments) {
    faiss::IndexPiPNNFlat index(1, 2);
    build_centroids(index);
    const auto owner = install_sink(index);
    const std::vector<float> queries(20, 0.1f);
    const auto stats =
            index.add_links_from_sample(queries.size(), queries.data());
    EXPECT_EQ(stats.n_sinks_found, 0u);
    EXPECT_EQ(stats.n_links_added, 0u);
    EXPECT_EQ(index.pipnn.graph.data(), owner->links.data());
}

TEST(PiPNNSinkRepair, SupportsInnerProduct) {
    faiss::IndexPiPNNFlat index(1, 2, faiss::METRIC_INNER_PRODUCT);
    build_centroids(index);
    install_sink(index);
    const std::vector<float> queries(20, 1.0f);
    const auto stats =
            index.add_links_from_sample(queries.size(), queries.data());
    EXPECT_EQ(stats.n_sinks_remaining, 0u);
    EXPECT_EQ(assign(index, queries), assign(*index.storage, queries));
}

TEST(PiPNNSinkRepair, RepairedGraphSurvivesSerialization) {
    faiss::IndexPiPNNFlat index(1, 2);
    build_centroids(index);
    install_sink(index);
    const std::vector<float> queries(20, 690);
    index.add_links_from_sample(queries.size(), queries.data());
    faiss::VectorIOWriter writer;
    faiss::write_index(&index, &writer);
    faiss::VectorIOReader reader;
    reader.data = writer.data;
    std::unique_ptr<faiss::Index> restored(faiss::read_index(&reader));
    EXPECT_EQ(assign(*restored, queries), assign(index, queries));
}

TEST(PiPNNSinkRepair, AutomaticIVFRepairRunsBeforeAssignment) {
    check_automatic_ivf_repair(true);
}

TEST(PiPNNSinkRepair, AutomaticIVFRepairCanBeDisabled) {
    check_automatic_ivf_repair(false);
}
