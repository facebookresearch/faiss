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

#include <faiss/Index.h>
#include <faiss/svs/IndexSVSFaissUtils.h>

#include <svs/runtime/api_defs.h>
#include <svs/runtime/dynamic_vamana_index.h>

#include <iostream>
#include <memory>
#include <type_traits>
#include <vector>

namespace faiss {

// Forward declarations
struct MappedFileIOReader;
struct MmappedFileMappingOwner;

struct SearchParametersSVSVamana : public SearchParameters {
    size_t search_window_size = 0;
    size_t search_buffer_capacity = 0;
};

// redefinition for swig export
enum SVSStorageKind {
    SVS_FP32,
    SVS_FP16,
    SVS_SQ8,
    SVS_LVQ4x0,
    SVS_LVQ4x4,
    SVS_LVQ4x8,
    SVS_LVQ8x0,
    SVS_LeanVec4x4,
    SVS_LeanVec4x8,
    SVS_LeanVec8x8,
    // LeanVec without the full-dimension secondary tier (no reranking).
    SVS_LeanVecLVQ4PrimaryOnly,
    SVS_LeanVecLVQ8PrimaryOnly,
    SVS_count,
};

inline svs_runtime::StorageKind to_svs_storage_kind(SVSStorageKind kind) {
    switch (kind) {
        case SVS_FP32:
            return svs_runtime::StorageKind::FP32;
        case SVS_FP16:
            return svs_runtime::StorageKind::FP16;
        case SVS_SQ8:
            return svs_runtime::StorageKind::SQI8;
        case SVS_LVQ4x0:
            return svs_runtime::StorageKind::LVQ4x0;
        case SVS_LVQ4x4:
            return svs_runtime::StorageKind::LVQ4x4;
        case SVS_LVQ4x8:
            return svs_runtime::StorageKind::LVQ4x8;
        case SVS_LVQ8x0:
            return svs_runtime::StorageKind::LVQ8x0;
        case SVS_LeanVec4x4:
            return svs_runtime::StorageKind::LeanVec4x4;
        case SVS_LeanVec4x8:
            return svs_runtime::StorageKind::LeanVec4x8;
        case SVS_LeanVec8x8:
            return svs_runtime::StorageKind::LeanVec8x8;
        case SVS_LeanVecLVQ4PrimaryOnly:
            return svs_runtime::StorageKind::LeanVecLVQ4PrimaryOnly;
        case SVS_LeanVecLVQ8PrimaryOnly:
            return svs_runtime::StorageKind::LeanVecLVQ8PrimaryOnly;
        default:
            FAISS_THROW_FMT(
                    "SVSStorageKind (%d) not supported",
                    static_cast<std::underlying_type_t<SVSStorageKind>>(kind));
    }
}

struct IndexSVSVamana : Index {
    // Same defaults as IndexSVSVamana(d, /*degree=*/64).
    size_t graph_max_degree = 64;
    size_t prune_to = 60;
    float alpha = 1.2;
    size_t search_window_size = 10;
    size_t search_buffer_capacity = 10;
    size_t construction_window_size = 40;
    size_t max_candidate_pool_size = 200;
    bool use_full_search_history = true;

    /// Whether this is a static (immutable) Vamana index
    bool is_static = false;

    SVSStorageKind storage_kind = SVS_FP32;

    IndexSVSVamana();

    IndexSVSVamana(
            idx_t d,
            size_t degree,
            MetricType metric = METRIC_L2,
            SVSStorageKind storage = SVSStorageKind::SVS_FP32,
            bool is_static = false,
            bool store_vectors = true);

    ~IndexSVSVamana() override;

    // static member that exposes whether or not LVQ/LeanVec are enabled for
    // this build and runtime.
    static bool is_lvq_leanvec_enabled();

    void add(idx_t n, const float* x) override;

    void reconstruct(idx_t key, float* recons) const override;

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void range_search(
            idx_t n,
            const float* x,
            float radius,
            RangeSearchResult* result,
            const SearchParameters* params = nullptr) const override;

    size_t remove_ids(const IDSelector& sel) override;

    void reset() override;

    /* Serialization and deserialization helpers */
    void serialize_impl(std::ostream& out) const;
    virtual void deserialize_impl(std::istream& in);

    /* Memory-mapped deserialization for static indices */
    virtual void map_to(MappedFileIOReader* mf);

    /* The actual SVS implementation (VamanaIndex is the base for both
       static and dynamic variants) */
    svs_runtime::VamanaIndex* impl{nullptr};

    // Holds a reference to the memory-mapped file owner to keep the memory
    // mapping alive for the lifetime of this index. Only used when index is
    // loaded via map_to() with memory-mapped I/O.
    std::shared_ptr<MmappedFileMappingOwner> mmap_owner{nullptr};

    // The SVS runtime API does not expose vector retrieval, so we keep a copy
    // of added vectors to support reconstruct(). When used as a coarse
    // quantizer this holds only nlist centroids.
    std::vector<float> stored_vectors;
    bool stored_vectors_valid{true};

    // Set to false before the first add() to skip the stored_vectors copy,
    // saving ntotal * d * 4 bytes at the cost of reconstruct() support and
    // hence of use as an IVF coarse quantizer. Clearing it after vectors have
    // been added drops the copy, which can no longer be aligned with the ids.
    bool store_vectors{true};

   protected:
    /* Initializes the implementation. For static indexes the data is consumed
       at build time; for dynamic indexes n/x are ignored and add() populates
       the index afterwards. */
    virtual void create_impl(idx_t n, const float* x);

    /* Returns the dynamic impl pointer, throwing if static */
    svs_runtime::DynamicVamanaIndex* dynamic_impl() const;
};

} // namespace faiss
