// @lint-ignore-every LICENSELINT
/**
 * Copyright (c) Facebook, Inc. and its affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */
/*
 * Copyright (c) 2024, NVIDIA CORPORATION.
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

#include <faiss/gpu/GpuIndex.h>
#include <faiss/gpu/utils/CuvsUtils.h>
#include <raft/core/device_mdarray.hpp>
#include <raft/core/device_mdspan.hpp>
#include <raft/linalg/coalesced_reduction.cuh>
#include <raft/linalg/map.cuh>
#include <raft/matrix/gather.cuh>

#include <thrust/copy.h>
#include <thrust/for_each.h>
#include <thrust/gather.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/reduce.h>
#include <thrust/transform.h>

#include <limits>

namespace faiss {
namespace gpu {

void validRowIndices(
        GpuResources* res,
        Tensor<float, 2, true>& vecs,
        bool* validRows) {
    idx_t n_rows = vecs.getSize(0);
    idx_t dim = vecs.getSize(1);

    raft::linalg::coalescedReduction(
            validRows,
            vecs.data(),
            dim,
            n_rows,
            true,
            res->getDefaultStreamCurrentDevice(),
            false,
            [] __device__(float v, idx_t i) { return isfinite(v); },
            raft::mul_op());
}

idx_t inplaceGatherFilteredRows(
        GpuResources* res,
        Tensor<float, 2, true>& vecs,
        Tensor<idx_t, 1, true>& indices) {
    raft::device_resources& raft_handle = res->getRaftHandleCurrentDevice();
    idx_t n_rows = vecs.getSize(0);
    idx_t dim = vecs.getSize(1);

    auto valid_rows =
            raft::make_device_vector<bool, idx_t>(raft_handle, n_rows);

    validRowIndices(res, vecs, valid_rows.data_handle());

    idx_t n_rows_valid = thrust::reduce(
            raft_handle.get_thrust_policy(),
            valid_rows.data_handle(),
            valid_rows.data_handle() + n_rows,
            0);

    if (n_rows_valid < n_rows) {
        auto gather_indices = raft::make_device_vector<idx_t, idx_t>(
                raft_handle, n_rows_valid);

        auto count = thrust::make_counting_iterator(0);

        thrust::copy_if(
                raft_handle.get_thrust_policy(),
                count,
                count + n_rows,
                gather_indices.data_handle(),
                [valid_rows = valid_rows.data_handle()] __device__(auto i) {
                    return valid_rows[i];
                });

        raft::matrix::gather(
                raft_handle,
                raft::make_device_matrix_view<float, idx_t>(
                        vecs.data(), n_rows, dim),
                raft::make_const_mdspan(gather_indices.view()),
                (idx_t)16);

        auto validIndices = raft::make_device_vector<idx_t, idx_t>(
                raft_handle, n_rows_valid);

        thrust::gather(
                raft_handle.get_thrust_policy(),
                gather_indices.data_handle(),
                gather_indices.data_handle() + gather_indices.size(),
                indices.data(),
                validIndices.data_handle());
        thrust::copy(
                raft_handle.get_thrust_policy(),
                validIndices.data_handle(),
                validIndices.data_handle() + n_rows_valid,
                indices.data());
    }
    return n_rows_valid;
}

void sanitizeCuvsIndices(
        GpuResources* res,
        uint32_t* src,
        idx_t* dst,
        size_t count,
        idx_t n) {
    raft::device_resources& raft_handle = res->getRaftHandleCurrentDevice();
    thrust::transform(
            raft_handle.get_thrust_policy(),
            src,
            src + count,
            dst,
            [n] __device__(uint32_t idx) -> idx_t {
                return idx < static_cast<uint32_t>(n) ? static_cast<idx_t>(idx)
                                                      : idx_t{-1};
            });
}

void padCuvsResults(
        GpuResources* res,
        MetricType metric,
        idx_t kFound,
        Tensor<float, 2, true>& outDistances,
        Tensor<idx_t, 2, true>& outIndices) {
    raft::device_resources& raft_handle = res->getRaftHandleCurrentDevice();
    auto policy = raft_handle.get_thrust_policy();
    idx_t n = outIndices.getSize(0);
    idx_t k = outIndices.getSize(1);
    float* distances = outDistances.data();
    idx_t* indices = outIndices.data();

    // Rows move when kFound < k, so read them from a copy
    idx_t numCopied = kFound < k ? n * kFound : 0;
    auto distancesCopy =
            raft::make_device_vector<float, idx_t>(raft_handle, numCopied);
    auto indicesCopy =
            raft::make_device_vector<idx_t, idx_t>(raft_handle, numCopied);
    thrust::copy_n(policy, distances, numCopied, distancesCopy.data_handle());
    thrust::copy_n(policy, indices, numCopied, indicesCopy.data_handle());
    const float* inDistances =
            kFound < k ? distancesCopy.data_handle() : distances;
    const idx_t* inIndices = kFound < k ? indicesCopy.data_handle() : indices;

    float worst = is_similarity_metric(metric)
            ? std::numeric_limits<float>::lowest()
            : std::numeric_limits<float>::max();
    idx_t noLabel = std::numeric_limits<idx_t>::max();

    thrust::for_each_n(
            policy,
            thrust::make_counting_iterator<idx_t>(0),
            n * k,
            [=] __device__(idx_t i) {
                idx_t col = i % k;
                idx_t j = i / k * kFound + col;
                bool found = col < kFound && inIndices[j] != noLabel &&
                        isfinite(inDistances[j]);
                distances[i] = found ? inDistances[j] : worst;
                indices[i] = found ? inIndices[j] : idx_t(-1);
            });
}

} // namespace gpu
} // namespace faiss
