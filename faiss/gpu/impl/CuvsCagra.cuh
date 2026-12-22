// @lint-ignore-every LICENSELINT
/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */
/*
 * Copyright (c) 2024-2025, NVIDIA CORPORATION.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include <faiss/gpu/Dataset.h>
#include <faiss/gpu/GpuIndicesOptions.h>
#include <faiss/gpu/GpuResources.h>
#include <cstddef>
#include <faiss/gpu/utils/Tensor.cuh>
#include <memory>
#include <optional>

#include <faiss/MetricType.h>
#include <faiss/impl/IDSelector.h>

#include <cuvs/neighbors/cagra.hpp>
#include <cuvs/neighbors/ivf_pq.hpp>
#include <raft/core/device_mdarray.hpp>

#ifdef USE_AMD_ROCM
#include <raft/core/device_resources.hpp>
#include <vector>
#endif

namespace faiss {

/// Algorithm used to build underlying CAGRA graph
enum class cagra_build_algo { IVF_PQ, NN_DESCENT };

enum class cagra_search_algo {
    SINGLE_CTA = 0,
    MULTI_CTA = 1,
    MULTI_KERNEL = 2,
    AUTO = 100
};

enum class cagra_hash_mode { HASH = 0, SMALL = 1, AUTO = 100 };

namespace gpu {

#ifdef USE_AMD_ROCM
// hipVS has the older cuVS CAGRA API: cagra::index with a member
// update_dataset, in place of device_padded_index.
template <typename T>
using CuvsCagraIndex = cuvs::neighbors::cagra::index<T, uint32_t>;

/// hipVS builds only from dense rows. The caller attaches the vectors with
/// updateDataset.
template <typename T>
std::shared_ptr<CuvsCagraIndex<T>> buildCagraGraph(
        const raft::device_resources& res,
        cuvs::neighbors::cagra::index_params params,
        const Dataset& dataset) {
    params.attach_dataset_on_build = false;
    auto build = [&](auto view) {
        return std::make_shared<CuvsCagraIndex<T>>(
                cuvs::neighbors::cagra::build(res, params, view));
    };
    const auto n = dataset.getNumRows();
    const auto dim = dataset.getDim();
    const auto* data = static_cast<const T*>(dataset.getData());
    if (dataset.getRowStride() == dim) {
        return dataset.isDevice()
                ? build(raft::make_device_matrix_view<const T, int64_t>(
                          data, n, dim))
                : build(raft::make_host_matrix_view<const T, int64_t>(
                          data, n, dim));
    }
    std::vector<T> packed(static_cast<size_t>(n) * dim);
    dataset.copyToHost(packed.data());
    auto index =
            build(raft::make_host_matrix_view<const T, int64_t>(
                    packed.data(), n, dim));
    // The packed rows are temporary; finish the build before releasing them.
    res.sync_stream();
    return index;
}
#else
template <typename T>
using CuvsCagraIndex = cuvs::neighbors::cagra::device_padded_index<T, uint32_t>;
#endif

template <typename data_t = float>
class CuvsCagra {
   public:
    CuvsCagra(
            GpuResources* resources,
            int dim,
            idx_t intermediate_graph_degree,
            idx_t graph_degree,
            faiss::cagra_build_algo graph_build_algo,
            size_t nn_descent_niter,
            faiss::MetricType metric,
            float metricArg,
            IndicesOptions indicesOptions,
            std::optional<cuvs::neighbors::ivf_pq::index_params> ivf_pq_params =
                    std::nullopt,
            std::optional<cuvs::neighbors::ivf_pq::search_params>
                    ivf_pq_search_params = std::nullopt,
            float refine_rate = 2.0f,
            bool guarantee_connectivity = false);

    CuvsCagra(
            GpuResources* resources,
            int dim,
            idx_t n,
            int graph_degree,
            const Dataset* dataset,
            const idx_t* knn_graph,
            faiss::MetricType metric,
            float metricArg,
            IndicesOptions indicesOptions);

    ~CuvsCagra() = default;

    void train(const Dataset& dataset);

    void updateDataset(const Dataset& dataset);

    bool isSearchReady() const;

    void search(
            Tensor<data_t, 2, true>& queries,
            int k,
            Tensor<float, 2, true>& outDistances,
            Tensor<idx_t, 2, true>& outIndices,
            idx_t max_queries,
            idx_t itopk_size,
            idx_t max_iterations,
            faiss::cagra_search_algo graph_search_algo,
            idx_t team_size,
            idx_t search_width,
            idx_t min_iterations,
            idx_t thread_block_size,
            faiss::cagra_hash_mode hash_mode,
            idx_t hashmap_min_bitlen,
            float hashmap_max_fill_rate,
            idx_t num_random_samplings,
            idx_t rand_xor_mask,
            const IDSelector* sel = nullptr);

    void reset();

    idx_t get_knngraph_degree() const;

    std::vector<idx_t> get_knngraph() const;

    const Dataset& getDataset() const;

   private:
    using CuvsIndex = CuvsCagraIndex<data_t>;
    /// Collection of GPU resources that we use
    GpuResources* resources_;

    /// Borrowed metadata only; the caller owns the backing allocation.
    std::optional<Dataset> dataset_;
    idx_t n_ = 0;

    /// Expected dimensionality of the vectors
    const int dim_;

    /// Metric type of the index
    faiss::MetricType metric_;

    /// Metric arg
    float metricArg_;

    /// Parameters to build cuVS CAGRA index
    faiss::cagra_build_algo graph_build_algo_;
    cuvs::neighbors::cagra::index_params index_params_;

    /// Parameters to build CAGRA graph using IVF PQ
    std::optional<cuvs::neighbors::ivf_pq::index_params> ivf_pq_params_;
    std::optional<cuvs::neighbors::ivf_pq::search_params> ivf_pq_search_params_;
    std::optional<float> refine_rate_;

    /// Parameters to build CAGRA graph using NN Descent
    size_t nn_descent_niter_ = 20;

    /// Parameter to use MST optimization to guarantee graph connectivity
    bool guarantee_connectivity_ = false;

    /// Instance of trained cuVS CAGRA index
    std::shared_ptr<CuvsIndex> cuvs_index{nullptr};
};
} // namespace gpu
} // namespace faiss
