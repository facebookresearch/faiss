/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <omp.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexPiPNN.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/utils.h>

namespace {

constexpr size_t kDim = 64;
constexpr size_t kCentroids = 16384;
constexpr size_t kDocuments = 524288;
constexpr size_t kQueries = 128;
constexpr size_t kEvaluation = 8192;
constexpr size_t k = 10;
constexpr int kRepeats = 5;

struct Data {
    std::vector<float> centroids, documents, queries, evaluation;
    std::vector<faiss::idx_t> exact_assignment, exact_results;
};

Data make_data(const std::string& scenario) {
    const bool clustered = scenario == "clustered";
    std::mt19937 rng(1234);
    std::normal_distribution<float> normal;
    Data data;
    data.centroids.resize(kCentroids * kDim);
    for (size_t i = 0; i < kCentroids; i++) {
        const size_t group = i / (kCentroids / 16);
        for (size_t d = 0; d < kDim; d++) {
            data.centroids[i * kDim + d] = clustered
                    ? float(d == group) + 0.01f * normal(rng)
                    : normal(rng);
        }
    }
    faiss::fvec_renorm_L2(kDim, kCentroids, data.centroids.data());
    data.documents.resize(kDocuments * kDim);
    for (size_t i = 0; i < kDocuments; i++) {
        for (size_t d = 0; d < kDim; d++) {
            data.documents[i * kDim + d] =
                    data.centroids[(i % kCentroids) * kDim + d] +
                    0.003f * normal(rng);
        }
    }
    faiss::fvec_renorm_L2(kDim, kDocuments, data.documents.data());
    std::uniform_int_distribution<size_t> pick(0, kDocuments - 1);
    data.queries.resize(kQueries * kDim);
    for (size_t i = 0; i < kQueries; i++) {
        const size_t source = pick(rng);
        for (size_t d = 0; d < kDim; d++) {
            data.queries[i * kDim + d] =
                    data.documents[source * kDim + d] + 0.003f * normal(rng);
        }
    }
    faiss::fvec_renorm_L2(kDim, kQueries, data.queries.data());
    data.evaluation.resize(kEvaluation * kDim);
    for (size_t i = 0; i < kEvaluation; i++) {
        const size_t source = pick(rng);
        std::copy_n(
                data.documents.data() + source * kDim,
                kDim,
                data.evaluation.data() + i * kDim);
    }
    if (scenario == "centroid_norms") {
        for (size_t i = 0; i < kCentroids; i++) {
            const float radius = i < 128 ? 0.02f + float(i % 7) * 0.003f
                                         : 0.6f + float(i % 7) * 0.025f;
            for (size_t d = 0; d < kDim; d++) {
                data.centroids[i * kDim + d] *= radius;
            }
        }
    }
    faiss::IndexFlatL2 exact_coarse(kDim);
    exact_coarse.add(kCentroids, data.centroids.data());
    data.exact_assignment.resize(kEvaluation);
    exact_coarse.assign(
            kEvaluation, data.evaluation.data(), data.exact_assignment.data());
    faiss::IndexFlatL2 exact_documents(kDim);
    exact_documents.add(kDocuments, data.documents.data());
    data.exact_results.resize(kQueries * k);
    std::vector<float> distances(kQueries * k);
    exact_documents.search(
            kQueries,
            data.queries.data(),
            k,
            distances.data(),
            data.exact_results.data());
    return data;
}

double assignment_recall(const faiss::Index& quantizer, const Data& data) {
    std::vector<faiss::idx_t> labels(kEvaluation);
    quantizer.assign(kEvaluation, data.evaluation.data(), labels.data());
    size_t correct = 0;
    for (size_t i = 0; i < kEvaluation; i++) {
        correct += labels[i] == data.exact_assignment[i];
    }
    return double(correct) / kEvaluation;
}

double reachable_fraction(const faiss::IndexPiPNN& index) {
    std::vector<uint8_t> seen(index.ntotal, 0);
    std::vector<int32_t> stack{index.pipnn.entry_point};
    seen[index.pipnn.entry_point] = 1;
    size_t count = 0;
    while (!stack.empty()) {
        const auto node = stack.back();
        stack.pop_back();
        count++;
        const auto* row =
                index.pipnn.graph.data() + size_t(node) * index.pipnn.R;
        for (int i = 0; i < index.pipnn.R && row[i] >= 0; i++) {
            if (!seen[row[i]]) {
                seen[row[i]] = 1;
                stack.push_back(row[i]);
            }
        }
    }
    return double(count) / index.ntotal;
}

void measure(
        const std::string& scenario,
        const std::string& arm,
        faiss::Index& quantizer,
        const Data& data,
        double reachable) {
    omp_set_num_threads(8);
    const double assignment = assignment_recall(quantizer, data);
    faiss::IndexIVFScalarQuantizer index(
            &quantizer,
            kDim,
            kCentroids,
            faiss::ScalarQuantizer::QT_4bit,
            faiss::METRIC_L2,
            true);
    index.nprobe = 64;
    index.train(65536, data.documents.data());
    index.add(kDocuments, data.documents.data());
    std::vector<int64_t> histogram(kCentroids);
    for (size_t i = 0; i < kCentroids; i++) {
        histogram[i] = index.invlists->list_size(i);
    }
    const auto largest = *std::max_element(histogram.begin(), histogram.end());
    const double imbalance =
            faiss::imbalance_factor(kCentroids, histogram.data());
    omp_set_num_threads(1);
    std::vector<float> distances(kQueries * k);
    std::vector<faiss::idx_t> results(kQueries * k);
    index.search(
            kQueries, data.queries.data(), k, distances.data(), results.data());
    faiss::indexIVF_stats.reset();
    const auto wall_start = std::chrono::steady_clock::now();
    const auto cpu_start = std::clock();
    for (int repeat = 0; repeat < kRepeats; repeat++) {
        index.search(
                kQueries,
                data.queries.data(),
                k,
                distances.data(),
                results.data());
    }
    const double cpu_us = 1e6 * double(std::clock() - cpu_start) /
            CLOCKS_PER_SEC / (kQueries * kRepeats);
    const double wall_us =
            std::chrono::duration<double, std::micro>(
                    std::chrono::steady_clock::now() - wall_start)
                    .count() /
            (kQueries * kRepeats);
    size_t common = 0;
    for (size_t i = 0; i < kQueries; i++) {
        common += faiss::ranklist_intersection_size(
                k,
                results.data() + i * k,
                k,
                data.exact_results.data() + i * k);
    }
    std::cout << std::setprecision(9) << "RESULT {\"scenario\":\"" << scenario
              << "\",\"arm\":\"" << arm
              << "\",\"assignment_recall\":" << assignment
              << ",\"reachable_fraction\":" << reachable
              << ",\"largest_bucket\":" << largest
              << ",\"imbalance\":" << imbalance
              << ",\"recall_at_10\":" << double(common) / (kQueries * k)
              << ",\"cpu_us_per_query\":" << cpu_us
              << ",\"wall_us_per_query\":" << wall_us
              << ",\"candidates_per_query\":"
              << double(faiss::indexIVF_stats.ndis) / (kQueries * kRepeats)
              << "}" << std::endl;
}

void run(const std::string& scenario) {
    omp_set_num_threads(8);
    const Data data = make_data(scenario);
    faiss::IndexHNSWFlat hnsw(kDim, 32);
    hnsw.hnsw.efConstruction = 128;
    hnsw.hnsw.efSearch = 16;
    hnsw.add(kCentroids, data.centroids.data());
    hnsw.add_level_0_links_from_sample(3 * kCentroids, data.documents.data());
    measure(scenario, "hnsw", hnsw, data, -1);
    omp_set_num_threads(8);
    faiss::IndexPiPNNFlat pipnn(kDim, 32);
    pipnn.link_samples_per_node = 0;
    pipnn.pipnn.search_L = 64;
    pipnn.add(kCentroids, data.centroids.data());
    measure(scenario, "pipnn_before", pipnn, data, reachable_fraction(pipnn));
    omp_set_num_threads(8);
    const auto start = std::chrono::steady_clock::now();
    const auto stats =
            pipnn.add_links_from_sample(3 * kCentroids, data.documents.data());
    const double seconds = std::chrono::duration<double>(
                                   std::chrono::steady_clock::now() - start)
                                   .count();
    std::cout << "REPAIR {\"scenario\":\"" << scenario
              << "\",\"sinks_found\":" << stats.n_sinks_found
              << ",\"sinks_remaining\":" << stats.n_sinks_remaining
              << ",\"links_added\":" << stats.n_links_added
              << ",\"links_replaced\":" << stats.n_links_replaced
              << ",\"seconds\":" << seconds << "}" << std::endl;
    measure(scenario, "pipnn_after", pipnn, data, reachable_fraction(pipnn));
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2 ||
        (std::string(argv[1]) != "gaussian" &&
         std::string(argv[1]) != "clustered" &&
         std::string(argv[1]) != "centroid_norms")) {
        std::cerr
                << "usage: benchmark_pipnn_sink_repair gaussian|clustered|centroid_norms\n";
        return 2;
    }
    try {
        run(argv[1]);
    } catch (const std::exception& e) {
        std::cerr << e.what() << std::endl;
        return 1;
    }
    return 0;
}
