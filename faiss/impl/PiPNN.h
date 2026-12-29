/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <faiss/MetricType.h>
#include <faiss/impl/maybe_owned_vector.h>

namespace faiss {

struct DistanceComputer;
struct IDSelector;
struct Index;
struct PiPNN;
struct VisitedTable;

namespace pipnn {

struct BuildBackend;

// Internal build pieces, exposed for tests; hidden from SWIG.
#ifndef SWIG

/// Points per medoid block. It fixes the summation order of the mean, so
/// changing it changes the entry point.
constexpr size_t kMedoidBlock = size_t(1) << 16;

/// Throws unless every vector is finite with squared norm <= FLT_MAX / 8, and
/// returns the L2 medoid: the point closest to the mean, lowest id on ties.
int32_t medoid_and_validate(const Index& storage, float* norm_cv = nullptr);

/// RobustPrune of x = rows[0] over cand[t] = rows[1 + t] in (dist, id) order,
/// dist squared L2 or -dot (times scale[a] * scale[b] for rows a and b if scale
/// is set). Writes <= R ids to out, -1 padded; if saturate, fills out up to R
/// with the nearest pruned candidates. dx, order: m - 1 entries.
void robust_prune(
        const float* const* rows,
        const float* scale,
        size_t m,
        size_t d,
        const int32_t* cand,
        MetricType metric,
        float alpha,
        int R,
        float* dx,
        int* order,
        int32_t* out,
        bool saturate);

namespace detail {

/// PiPNN::build with a given reservoir chunk size and offer chunk size (in
/// offers), for tests.
void build_with_chunk(
        PiPNN& p,
        const Index& storage,
        size_t reservoir_chunk,
        size_t offer_chunk,
        bool verbose,
        BuildBackend* backend = nullptr);

} // namespace detail

#endif // SWIG

} // namespace pipnn

/// PiPNN graph (Rubel et al., KDD '26, arXiv:2602.21247).
struct PiPNN {
    // build parameters
    int R = 64;             ///< max out-degree
    int leaf_k = 0;         ///< neighbours each point offers per leaf; 0 = auto
    int hash_bits = 12;     ///< HashPrune keeps one candidate per hash bucket
    int reservoir_size = 0; ///< candidates kept per point; 0 = auto
    int c_max = 1024;       ///< largest leaf
    int c_min = 128;        ///< smaller partition children are merged
    int leader_cap = 1000;  ///< most leaders per split
    float leader_fraction = 0.005f; ///< leaders per split, fraction of its size
    float alpha = 0;                ///< 0 = 1.2
    std::vector<int> fanout = {10, 3}; ///< leaders joined per depth, then 1
    int64_t seed = 1234;
    /// IP: rank partition leaders by angle, not inner product
    bool ip_partition_by_angle = false;
    /// point instances per partition wave, which bounds memory
    size_t partition_wave_budget = size_t(1) << 30;
    /// fill each row up to R with the nearest pruned candidates; not serialized
    bool saturate = false;

    int search_L = 64; ///< default beam width of search

    // result
    MaybeOwnedVector<int32_t> graph; ///< ntotal x R, -1 padded
    /// next higher row with the same code, or -1; empty if all codes differ.
    /// Such copies have empty graph rows; search returns them with the first.
    MaybeOwnedVector<int32_t> next_copy;
    int32_t entry_point = -1; ///< L2 medoid
    idx_t ntotal = 0;

    PiPNN() = default;
    explicit PiPNN(int R_in) : R(R_in) {}

    float effective_alpha(MetricType metric) const;
    /// leaf_k, or max(2, ceil(R / 32))
    int effective_leaf_k() const;
    /// reservoir_size, or max(64, R)
    int effective_reservoir_size() const;

    void check_params() const;

#ifndef SWIG
    /// Builds over the vectors and metric of storage. Strong guarantee: the
    /// results are unchanged if it throws. A backend, if given, runs the
    /// leaf k-NN and the leader assignments (see pipnn/BuildBackend.h).
    void build(
            const Index& storage,
            bool verbose = false,
            pipnn::BuildBackend* backend = nullptr);

    /// Beam max(L, k); qdis smaller-is-better; vt: ntotal slots, clean in/out.
    /// Writes the k nearest in sel by (dis, id), padded; sel does not prune.
    void search(
            DistanceComputer& qdis,
            int L,
            idx_t k,
            idx_t* I,
            float* D,
            VisitedTable& vt,
            const IDSelector* sel) const;
#endif

    /// Empties the graph; entry_point = -1, ntotal = 0.
    void reset();
};

} // namespace faiss
