/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <vector>

#include <faiss/impl/pipnn/Partition.h>

namespace faiss {

struct Index;

namespace pipnn {

struct Hyperplanes;

/// The k nearest neighbours of each point of one leaf, with the k given to
/// BuildBackend::begin. Row i (entries i * k to i * k + k - 1) belongs to leaf
/// point i.
struct LeafNeighbors {
    /// neighbour positions in the leaf, never i itself; -1 pads a short row
    const int32_t* nn;
    /// squared L2 distance, or -dot for the inner product
    const float* dist;
    /// HashPrune hash for the reservoir of point i
    const uint16_t* hash_fwd;
    /// HashPrune hash for the reservoir of the neighbour
    const uint16_t* hash_bwd;
    /// squared norm of each leaf point (inner product only)
    const float* norms;
};

/// The backend calls the sink with the neighbours of one leaf, from any
/// thread. The sink never throws: PiPNN::build throws a bad input after
/// run_level returns.
using LeafSink = std::function<void(size_t leaf, const LeafNeighbors&)>;

/// Runs the two costly steps of PiPNN::build elsewhere, for example on
/// accelerators: the k-NN in each leaf and the nearest leaders of each split.
/// A pair must get the same hashes in every leaf, also in the leaves that the
/// CPU runs: each reservoir keeps one candidate per hash.
struct BuildBackend {
    virtual ~BuildBackend() = default;

    /// Called once before the partition. k: neighbours per leaf point. hp:
    /// the hyperplanes of the hashes.
    virtual void begin(const Index& storage, const Hyperplanes& hp, int k) = 0;

    /// Runs the independent leaves and splits of one partition level. Gives
    /// each leaf that it runs to sink, and fills `out` of each split that it
    /// runs. Lists the other splits in cpu_splits. The CPU runs these splits
    /// and the leaves that the sink did not get.
    ///
    /// The sink, the tasks and `out` are valid only until run_level returns.
    /// run_level must not change the OpenMP thread count. PiPNN::build rejects
    /// an out-of-range or repeated position, but it cannot detect an entry of
    /// `out` that is not written.
    virtual void run_level(
            const std::vector<LeafTask>& leaves,
            const std::vector<SplitTask>& splits,
            const LeafSink& sink,
            std::vector<size_t>& cpu_splits) = 0;

    /// Called once after the partition, so that the backend can free its
    /// resources before the final prune. Not called if the build throws: the
    /// destructor must free them then.
    virtual void end() noexcept {}
};

} // namespace pipnn
} // namespace faiss
