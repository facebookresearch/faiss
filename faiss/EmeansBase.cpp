/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/EmeansBase.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <numeric>
#include <unordered_map>

#include <faiss/impl/ClusteringHelpers.h>
#include <faiss/impl/EmeansHelpers.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>

namespace faiss {

namespace {

constexpr float kInitUsage = 1.0f / 65536; // Python _INIT_USAGE

/// Exact sorted first limit entries of rand_perm(n_in, seed). Uses sparse
/// displaced-slot tracking when limit << n_in to keep memory O(limit) instead
/// of O(n_in).
std::vector<int> emeans_sample_subset(size_t n_in, size_t limit, int64_t seed) {
    RandomGenerator rng(seed);
    std::vector<int> subset;
    if (limit <= n_in / 16) {
        subset.resize(limit);
        std::unordered_map<int, int> displaced;
        displaced.reserve(limit);
        for (size_t i = 0; i < limit; i++) {
            const int ii = static_cast<int>(i);
            const int j = ii + rng.rand_int(static_cast<int>(n_in - i));
            auto it_i = displaced.find(ii);
            const int val_i = (it_i != displaced.end()) ? it_i->second : ii;
            if (it_i != displaced.end()) {
                displaced.erase(it_i);
            }
            if (j == ii) {
                subset[i] = val_i;
            } else {
                auto it_j = displaced.find(j);
                const int val_j = (it_j != displaced.end()) ? it_j->second : j;
                subset[i] = val_j;
                displaced[j] = val_i;
            }
        }
    } else {
        subset.resize(n_in);
        std::iota(subset.begin(), subset.end(), 0);
        for (size_t i = 0; i < limit; i++) {
            std::swap(subset[i], subset[i + rng.rand_int(int(n_in - i))]);
        }
        subset.resize(limit);
    }
    std::sort(subset.begin(), subset.end());
    return subset;
}

} // namespace

EmeansBase::EmeansBase(int d_, int k_) : d(d_), k(k_) {
    FAISS_THROW_IF_NOT(d_ > 0 && k_ > 0);
}

void EmeansBase::train_sampled(
        const EmeansCommonParameters& p,
        idx_t n_in,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec,
        const float* init_centroids,
        bool export_assignments) {
    FAISS_THROW_IF_MSG(
            n_in < 0 || n_in > std::numeric_limits<int>::max(),
            "train() takes 0 to 2^31 - 1 rows: subsample them, or stream "
            "them from begin()");
    size_t code_size = 0;
    if (codec) {
        FAISS_THROW_IF_NOT_FMT(
                static_cast<size_t>(codec->d) == d,
                "Codec dimension %d not the same as data dimension %zu",
                codec->d,
                d);
        FAISS_THROW_IF_NOT_MSG(
                codec->is_trained, "codec must be trained before decoding");
        code_size = codec->sa_code_size();
        FAISS_THROW_IF_NOT_MSG(
                code_size > 0, "codec must have positive sa_code_size()");
        FAISS_THROW_IF_NOT_MSG(
                static_cast<size_t>(n_in) <=
                        std::numeric_limits<size_t>::max() / code_size,
                "encoded training input byte size overflow");
        FAISS_THROW_IF_NOT_MSG(
                p.decode_block_size > 0, "decode_block_size must be positive");
    } else {
        FAISS_THROW_IF_NOT_FMT(
                numeric_type == NumericType::Float32 ||
                        numeric_type == NumericType::Float16,
                "Emeans::train_ex: unsupported numeric type %d",
                static_cast<int>(numeric_type));
    }
    FAISS_THROW_IF_NOT_MSG(
            n_in == 0 || x != nullptr, "training data must not be null");
    if (init_centroids != nullptr) {
        for (size_t i = 0; i < k * d; i++) {
            FAISS_THROW_IF_NOT_MSG(
                    std::isfinite(init_centroids[i]),
                    "init_centroids contains NaN or Inf");
        }
    }
    const bool fp16 = !codec && numeric_type == NumericType::Float16;
    if (fp16 && n_in > 0) {
        FAISS_THROW_IF_NOT_MSG(
                detail::fp16_all_finite(
                        static_cast<size_t>(n_in) * d,
                        reinterpret_cast<const uint16_t*>(x)),
                "input contains NaN's or Inf's");
    }

    detail::EmeansRowSource src;
    src.d = d;
    src.base = x;
    src.fp16 = fp16;
    src.codec = codec;
    src.line_size = codec ? code_size
            : fp16        ? sizeof(uint16_t) * d
                          : sizeof(float) * d;
    src.decode_block_size = p.decode_block_size;

    auto run = [&](size_t m, std::vector<int64_t>& labels) {
        std::vector<float> init;
        if (!init_centroids) {
            FAISS_THROW_IF_NOT_FMT(m >= k, "need at least k=%zd rows", k);
            std::vector<int> perm(m);
            rand_perm(perm.data(), m, p.seed);
            init.resize(k * d);
            std::vector<uint8_t> code_scratch;
            src.gather(perm.data(), k, init.data(), code_scratch);
        }
        train_rows(
                m, src, init_centroids ? init_centroids : init.data(), labels);
    };
    const size_t limit = p.max_points_per_centroid > 0
            ? static_cast<size_t>(p.max_points_per_centroid) * k
            : 0;
    if (p.max_points_per_centroid <= 0 || static_cast<size_t>(n_in) <= limit) {
        if (export_assignments) {
            run(n_in, assignments);
        } else {
            std::vector<int64_t> labels;
            run(n_in, labels);
            assignments.clear();
        }
        return;
    }
    if (p.verbose) {
        printf("WARNING clustering %zd points to %zd centroids: sampling %zd "
               "points (max_points_per_centroid=%d)\n",
               size_t(n_in),
               k,
               limit,
               p.max_points_per_centroid);
    }
    std::vector<int> subset = emeans_sample_subset(n_in, limit, p.seed);
    src.subset = subset.data();
    std::vector<int64_t> labels;
    run(limit, labels);
    if (!export_assignments || labels.empty()) {
        assignments.clear();
        return;
    }
    assignments.assign(n_in, -1);
    for (size_t i = 0; i < labels.size(); i++) {
        assignments[subset[i]] = labels[i];
    }
}

void EmeansBase::start_training(int64_t seed, const float* init_centroids) {
    positions.assign(init_centroids, init_centroids + k * d);
    usage.assign(k, kInitUsage);
    centroids.clear();
    assignments.clear();
    iteration_stats.clear();
    n_splits = 0;
    step = epoch = 0;
    split_rng = RandomGenerator(uint64_t(seed) + 15486557);
    t0 = getmillisecs();
}

void EmeansBase::start_pass() {
    splits_before = n_splits;
    objective = 0;
    pass_counts.assign(k, 0);
}

size_t EmeansBase::draw_donors(
        std::vector<int64_t>& donors,
        size_t nreceivers) {
    const size_t nsplit = std::min(nreceivers, donors.size());
    if (nsplit == 0) {
        return 0;
    }
    std::vector<double> keys(k);
    for (size_t j = 0; j < k; j++) {
        // in (0, 1), so both logs stay finite
        const double u = (split_rng.rand_int() + 0.5) / 0x1p31;
        keys[j] = std::log(usage[j]) - std::log(-std::log(u));
    }
    std::partial_sort(
            donors.begin(),
            donors.begin() + nsplit,
            donors.end(),
            [&](int64_t a, int64_t b) { return keys[a] > keys[b]; });
    return nsplit;
}

ClusteringIterationStats EmeansBase::end_pass(double rows) {
    const double count_square = std::inner_product(
            pass_counts.begin(), pass_counts.end(), pass_counts.begin(), 0.0);
    ClusteringIterationStats stat{};
    stat.obj = objective;
    stat.time = (getmillisecs() - t0) / 1000.0;
    stat.imbalance_factor = k * count_square / (rows * rows);
    stat.nsplit = static_cast<int>(n_splits - splits_before);
    iteration_stats.push_back(stat);
    epoch++;
    return stat;
}

void EmeansBase::free_training_state() {
    positions = std::vector<float>();
    usage = std::vector<float>();
    pass_counts = std::vector<double>();
}

} // namespace faiss
