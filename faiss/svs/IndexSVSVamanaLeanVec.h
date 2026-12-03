/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Portions Copyright 2025 Intel Corporation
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

#include <faiss/svs/IndexSVSVamana.h>

namespace faiss {

struct IndexSVSVamanaLeanVec : IndexSVSVamana {
    IndexSVSVamanaLeanVec();

    IndexSVSVamanaLeanVec(
            idx_t d,
            size_t degree,
            MetricType metric = METRIC_L2,
            size_t leanvec_dims = 0,
            SVSStorageKind storage = SVSStorageKind::SVS_LeanVec4x4,
            bool is_static = false,
            bool store_vectors = true,
            bool primary_only = false);

    ~IndexSVSVamanaLeanVec() override;

    void add(idx_t n, const float* x) override;

    /* Default train assumes in-distribution data */
    void train(idx_t n, const float* x) override;

    /* Generic train with out-of-distribution parameters.
     * Out-of-distribution (OOD) means database vectors and queries _can_ be
     * sampled from different distributions (e.g., cross-modal). More details in
     * the original publication, arXiv:2312.16335.
     */
    void train_with_queries(
            idx_t n,
            const float* x,
            idx_t n_train_q,
            const float* xq_train) override;

    void reset() override;

    void serialize_training_data(std::ostream& out) const;
    void deserialize_training_data(std::istream& in);
    void deserialize_impl(std::istream& in) override;
    void map_to(MappedFileIOReader* mf) override;

    size_t leanvec_d;

    /// Use only the reduced-dimension primary data for traversal and scoring
    /// (no full-dimension reranking): less memory, lower recall.
    bool primary_only = false;

    /* Training information */
    svs_runtime::LeanVecTrainingData* training_data{nullptr};

   protected:
    void create_impl(idx_t n, const float* x) override;
};

} // namespace faiss
