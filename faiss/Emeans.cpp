/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/Emeans.h>

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numbers>
#include <numeric>
#include <unordered_map>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/ClusteringHelpers.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>

namespace faiss {

namespace {

// Constants of the Python version (faiss/contrib/e_means).
constexpr double kAlphaMinFactor = 0.1;
constexpr size_t kCheckUnusedEvery = 5;
constexpr size_t kFloat32CountLimit = size_t(1) << 24;
constexpr float kInitUsage = 1.0f / 65536;
constexpr double kRemovalThreshold = 0.3;
constexpr double kSplitGain = 2.0 / std::numbers::pi;
constexpr int kAutoQualityMaxD = 16;
constexpr size_t kAssignmentChunkSize = 65536;
// (C_B, b_k, b_n, b_T) of B = C_B k^b_k n^b_n nepochs^b_T
constexpr double kThroughputLaw[4] = {0.014486, -0.023788, 1.028066, 0.900220};
constexpr double kQualityLaw[4] = {0.00181075, -0.023788, 1.028066, 0.900220};
// (C_a, a_k, a_B, a_n, a_T) of alpha0 = C_a k^a_k B^a_B n^a_n nepochs^a_T
constexpr double kAlphaLaw[5] = {1.1171, -0.5596, 0.9644, -0.4310, -0.1379};

/*********************************************************
 * Recipe
 *********************************************************/

/// nearest power of two in log scale, at least 1
size_t round_power_of_two(double value) {
    if (value <= 1) {
        return 1;
    }
    const size_t low = std::bit_floor(size_t(value));
    return value * value < 2.0 * low * low ? low : 2 * low;
}

double step_law(size_t n, size_t k, double nepochs, size_t batch_size) {
    const double* c = kAlphaLaw;
    const double alpha0 = c[0] * std::pow(double(k), c[1]) *
            std::pow(double(batch_size), c[2]) * std::pow(double(n), c[3]) *
            std::pow(nepochs, c[4]);
    return std::clamp(alpha0, 1e-4, 1.0);
}

std::vector<size_t> epoch_rows(size_t n, double nepochs) {
    const double whole = std::floor(nepochs);
    const size_t remainder = size_t(std::nearbyint((nepochs - whole) * n));
    if (whole == 0) {
        return {remainder};
    }
    std::vector<size_t> rows(size_t(whole) - 1, n);
    if (remainder) {
        rows.push_back(remainder);
    }
    rows.push_back(n);
    return rows;
}

double scheduled_alpha(double alpha0, size_t step, size_t total_steps) {
    const double fraction = double(step) / total_steps;
    const double cosine = 0.5 * (1.0 + std::cos(std::numbers::pi * fraction));
    return alpha0 * (kAlphaMinFactor + (1.0 - kAlphaMinFactor) * cosine);
}

EmeansRecipe make_recipe(
        const EmeansParameters& p,
        size_t n,
        size_t k,
        size_t d) {
    EmeansRecipe r;
    if (p.batch_size == 0) {
        const bool quality = p.batch_law == EmeansBatchLaw::QUALITY ||
                (p.batch_law == EmeansBatchLaw::AUTO && d <= kAutoQualityMaxD);
        const double* c = quality ? kQualityLaw : kThroughputLaw;
        const double raw = c[0] * std::pow(double(k), c[1]) *
                std::pow(double(n), c[2]) * std::pow(p.nepochs, c[3]);
        size_t batch = round_power_of_two(std::min(raw, double(n)));
        // the two fitted recipes cap the batch differently
        batch = std::min(batch, quality ? n / 2 : round_power_of_two(n / 2.0));
        r.batch_size = std::max<size_t>(1, batch);
    } else {
        r.batch_size = std::min(p.batch_size, n);
    }
    r.alpha0 =
            p.alpha0 > 0 ? p.alpha0 : step_law(n, k, p.nepochs, r.batch_size);
    r.epoch_rows = epoch_rows(n, p.nepochs);
    for (size_t rows : r.epoch_rows) {
        r.total_steps += (rows + r.batch_size - 1) / r.batch_size;
    }
    return r;
}

/*********************************************************
 * Assignment
 *********************************************************/

/// the centroids rows are assigned to (unit directions if spherical)
const float* current_centroids(const Emeans& em) {
    return em.spherical ? em.unit_positions.data() : em.positions.data();
}

/** Nearest centroid of each row, and with second != nullptr the
 * second-nearest. Distances are squared L2, or -2 * inner product if
 * spherical. */
void assign_rows(
        const Emeans& em,
        size_t n,
        const float* x,
        const float* centroids,
        float* distances,
        int64_t* labels,
        float* second = nullptr,
        int32_t* second_labels = nullptr) {
    const size_t nn = second ? 2 : 1;
    std::vector<float> dis(n * nn);
    std::vector<int64_t> ids(n * nn);
    if (em.spherical) {
        knn_inner_product(
                x, centroids, em.d, n, em.k, nn, dis.data(), ids.data());
        for (float& v : dis) {
            v *= -2;
        }
    } else {
        knn_L2sqr(x, centroids, em.d, n, em.k, nn, dis.data(), ids.data());
    }
    for (size_t i = 0; i < n; i++) {
        const float d0 = dis[i * nn], d1 = dis[i * nn + nn - 1];
        int64_t l0 = ids[i * nn], l1 = ids[i * nn + nn - 1];
        if (d0 == d1 && l1 < l0) { // a tie keeps the lower label, as in NumPy
            std::swap(l0, l1);
        }
        distances[i] = d0;
        labels[i] = l0;
        if (second) {
            second[i] = d1;
        }
        if (second_labels) {
            second_labels[i] = int32_t(l1);
        }
    }
}

/*********************************************************
 * Revival
 *********************************************************/

/// |x|, summed in double: the squares of a finite float can overflow
double norm_L2(size_t d, const float* x) {
    double s = 0;
    for (size_t t = 0; t < d; t++) {
        s += double(x[t]) * x[t];
    }
    return std::sqrt(s);
}

/// scale each of the n rows of x to unit L2 norm (zero rows stay zero), with
/// the norm in double: float squares of large or small values overflow
void normalize_rows(size_t d, size_t n, float* x) {
    for (size_t i = 0; i < n; i++) {
        float* row = x + i * d;
        const double norm = norm_L2(d, row);
        if (norm > 0) {
            for (size_t t = 0; t < d; t++) {
                row[t] = row[t] / norm;
            }
        }
    }
}

struct Splits {
    std::vector<int64_t> sources; // donors, split in two
    std::vector<int64_t> targets; // centroids moved to the donors
};

/// cost-based: pair the centroids cheapest to remove with the donors with the
/// longest axes, while the split gains more than the removal costs
Splits choose_removal_splits(const Emeans& em) {
    const size_t k = em.k, d = em.d;
    std::vector<double> removal(k);
    std::vector<float> axis_norm(k);
    for (size_t j = 0; j < k; j++) {
        const float* row = em.removal_stats.data() + j * (d + 1);
        removal[j] = row[d];
        axis_norm[j] = norm_L2(d, row);
    }
    std::vector<double> sorted = removal;
    std::sort(sorted.begin(), sorted.end());
    const double median =
            k % 2 ? sorted[k / 2] : (sorted[k / 2 - 1] + sorted[k / 2]) / 2;
    std::vector<int64_t> candidates, donors;
    for (size_t j = 0; j < k; j++) {
        if (removal[j] <= 0 || removal[j] < kRemovalThreshold * median) {
            candidates.push_back(j);
        } else if (em.usage[j] > 0) {
            donors.push_back(j);
        }
    }
    std::stable_sort(
            candidates.begin(), candidates.end(), [&](int64_t a, int64_t b) {
                return removal[a] < removal[b];
            });
    std::stable_sort(donors.begin(), donors.end(), [&](int64_t a, int64_t b) {
        return axis_norm[a] > axis_norm[b];
    });
    Splits s;
    for (size_t i = 0; i < std::min(candidates.size(), donors.size()); i++) {
        const double cost = removal[candidates[i]];
        const double gain = kSplitGain * axis_norm[donors[i]];
        if (cost > 0 && gain <= cost) {
            break;
        }
        s.sources.push_back(donors[i]);
        s.targets.push_back(candidates[i]);
    }
    return s;
}

/// revive light clusters by splitting mass-sampled donors
Splits choose_mass_splits(Emeans& em) {
    const size_t k = em.k;
    const float threshold =
            std::accumulate(em.usage.begin(), em.usage.end(), 0.0) *
            em.unused_threshold / k;
    std::vector<int64_t> unused, donors;
    for (size_t j = 0; j < k; j++) {
        if (em.usage[j] < threshold) {
            unused.push_back(j);
        } else {
            donors.push_back(j);
        }
    }
    const size_t nsplit = std::min(unused.size(), donors.size());
    if (nsplit == 0) {
        return {};
    }
    // Gumbel top-k: sampling without replacement
    std::vector<double> keys(k);
    for (size_t j = 0; j < k; j++) {
        // uniform in (0, 1), both ends excluded
        const double u = (em.split_rng.rand_int() + 0.5) / 0x1p31;
        keys[j] = std::log(em.usage[j]) - std::log(-std::log(u));
    }
    std::partial_sort(
            donors.begin(),
            donors.begin() + nsplit,
            donors.end(),
            [&](int64_t a, int64_t b) { return keys[a] > keys[b]; });
    donors.resize(nsplit);
    unused.resize(nsplit);
    return {donors, unused};
}

/** Move each target onto its source and split the pair along the source's
 * axis u: c -/+ s u, s = sqrt(2 |U| / (pi N)), the half-means of a Gaussian
 * along u. Both get half of the source's mass and statistics. */
void apply_splits(Emeans& em, const Splits& s) {
    const size_t d = em.d;
    for (size_t i = 0; i < s.sources.size(); i++) {
        const int64_t src = s.sources[i], dst = s.targets[i];
        float* rs = em.removal_stats.data() + src * (d + 1);
        const double norm = norm_L2(d, rs);
        const double spread = std::isfinite(norm)
                ? std::sqrt(2.0 * (norm / em.usage[src]) / std::numbers::pi)
                : 0;
        float* c = em.positions.data() + src * d;
        float* child = em.positions.data() + dst * d;
        const float* axis = em.axes.data() + src * d;
        fvec_madd(d, c, float(spread), axis, child);
        fvec_madd(d, c, -float(spread), axis, c);
        if (std::equal(c, c + d, child)) {
            const float next = std::nextafter(child[0], INFINITY);
            child[0] = std::isfinite(next)
                    ? next
                    : std::nextafter(child[0], -INFINITY);
        }
        em.usage[src] = em.usage[dst] = em.usage[src] / 2;
        for (size_t j = 0; j <= d; j++) {
            rs[j] /= 2;
        }
        std::copy(rs, rs + d + 1, em.removal_stats.begin() + dst * (d + 1));
        std::copy(axis, axis + d, em.axes.begin() + dst * d);
        if (!em.moved_at.empty()) {
            const int64_t born = em.epoch_rows_done + em.pending_rows;
            em.moved_at[dst] = born;
            em.split_events.push_back({src, born, dst});
        } else if (!em.pass_sums.empty() && em.unused_threshold < 0) {
            // no handover: neither end keeps its rows from before the split
            for (int64_t j : {src, dst}) {
                std::fill_n(em.pass_sums.begin() + j * d, d, 0.0);
                em.pass_counts[j] = 0;
            }
        }
    }
    em.n_splits += s.sources.size();
}

/*********************************************************
 * Row source (Float32, Float16, or codec-encoded, with optional subset)
 *********************************************************/

struct RowSource {
    size_t d = 0;
    size_t line_size = 0;
    const uint8_t* base = nullptr;
    bool fp16 = false;
    const Index* codec = nullptr;
    const int* subset = nullptr;
    size_t decode_block_size = 0;

    size_t physical_row(int64_t i) const {
        return subset ? static_cast<size_t>(subset[i]) : static_cast<size_t>(i);
    }

    const float* raw_f32() const {
        return (!codec && !fp16) ? reinterpret_cast<const float*>(base)
                                 : nullptr;
    }

    template <class Id>
    void gather(
            const Id* ids,
            size_t m,
            float* out,
            std::vector<uint8_t>& code_scratch) const {
        if (m == 0) {
            return;
        }
        if (codec) {
            const size_t blk = std::min(m, decode_block_size);
            FAISS_THROW_IF_NOT_MSG(
                    blk <= std::numeric_limits<size_t>::max() / line_size,
                    "encoded decode block byte size overflow");
            code_scratch.resize(blk * line_size);
            for (size_t b0 = 0; b0 < m; b0 += blk) {
                const size_t mb = std::min(blk, m - b0);
                for (size_t r = 0; r < mb; r++) {
                    std::memcpy(
                            code_scratch.data() + r * line_size,
                            base + physical_row(ids[b0 + r]) * line_size,
                            line_size);
                }
                codec->sa_decode(
                        static_cast<idx_t>(mb),
                        code_scratch.data(),
                        out + b0 * d);
            }
        } else if (fp16) {
            const uint16_t* x16 = reinterpret_cast<const uint16_t*>(base);
            for (size_t r = 0; r < m; r++) {
                fp16_to_fp32(d, x16 + physical_row(ids[r]) * d, out + r * d);
            }
        } else {
            const float* xf = reinterpret_cast<const float*>(base);
            for (size_t r = 0; r < m; r++) {
                std::copy_n(xf + physical_row(ids[r]) * d, d, out + r * d);
            }
        }
    }
};

/*********************************************************
 * Closing handover (train() with captured labels and cost-based revival)
 *********************************************************/

/** Last-pass rows assigned to a centroid before it moved take their
 * second-nearest centroid (second_labels, in visiting order), unless that one
 * also moved after them; those are assigned again. Returns which rows were
 * relabelled. */
std::vector<bool> hand_over_rows(
        const Emeans& em,
        const RowSource& src,
        const std::vector<int>& order,
        std::vector<int64_t>& labels,
        const std::vector<int32_t>& second_labels,
        std::vector<float>& rows,
        std::vector<uint8_t>& code_scratch) {
    std::vector<bool> stale(labels.size());
    std::vector<int64_t> search;
    for (int64_t rank = 0; rank < int64_t(order.size()); rank++) {
        const int64_t i = order[rank];
        if (rank >= em.moved_at[labels[i]]) {
            continue;
        }
        stale[i] = true;
        const int64_t second = second_labels[rank];
        if (second >= 0 && em.moved_at[second] <= rank) {
            labels[i] = second;
        } else {
            search.push_back(i);
        }
    }
    const size_t d = em.d, chunk = kAssignmentChunkSize;
    std::vector<float> dis;
    std::vector<int64_t> lab;
    for (size_t begin = 0; begin < search.size(); begin += chunk) {
        const size_t m = std::min(chunk, search.size() - begin);
        rows.resize(m * d);
        dis.resize(m);
        lab.resize(m);
        src.gather(search.data() + begin, m, rows.data(), code_scratch);
        assign_rows(
                em,
                m,
                rows.data(),
                current_centroids(em),
                dis.data(),
                lab.data());
        for (size_t r = 0; r < m; r++) {
            labels[search[begin + r]] = lab[r];
        }
    }
    return stale;
}

/// squared L2 distance: float differences, squared and summed in double
double l2sqr(size_t d, const float* a, const float* b) {
    double s = 0;
    for (size_t t = 0; t < d; t++) {
        const double diff = a[t] - b[t];
        s += diff * diff;
    }
    return s;
}

/** A row assigned to a donor before the donor's first split after it goes to
 * the nearer of that split's two centroids, if the moved one has not moved
 * again; rows hand_over_rows relabelled stay. Then rebuild the closing sums of
 * every centroid whose rows changed. */
void close_split_centroids(
        Emeans& em,
        const RowSource& src,
        const std::vector<int>& order,
        std::vector<int64_t>& labels,
        const std::vector<bool>& stale,
        std::vector<float>& rows,
        std::vector<uint8_t>& code_scratch) {
    const size_t k = em.k, d = em.d;
    std::sort(em.split_events.begin(), em.split_events.end());
    std::vector<bool> rebuild(k);
    for (const auto& [src_c, born, dst_c] : em.split_events) {
        rebuild[src_c] = rebuild[dst_c] = true;
    }
    FAISS_THROW_IF_NOT(
            labels.size() >= order.size() && em.pass_counts.size() >= k &&
            em.pass_sums.size() >= k * d && em.moved_at.size() >= k);
    int64_t* labels_ptr = labels.data();
    double* pass_counts = em.pass_counts.data();
    for (int64_t i : order) {
        if (stale[i]) {
            rebuild[labels_ptr[i]] = true;
        }
    }
    for (size_t j = 0; j < k; j++) {
        if (rebuild[j]) {
            std::fill_n(em.pass_sums.begin() + j * d, d, 0.0);
            pass_counts[j] = 0;
        }
    }
    // Every relabel moves a row from a split donor (in rebuild) to its split
    // child (also in rebuild), so initial_label in rebuild <=> final_label in
    // rebuild. A single rank-ordered pass decides relabels and rebuilds
    // pass_sums in exact visitation order; raw Float32 reads directly to avoid
    // allocating a full chunk buffer, while Float16 and codecs gather in
    // chunks so each rebuilt row is decoded at most once.
    const float* c = current_centroids(em);
    auto find_split_child = [&](int64_t rank, int64_t i, int64_t own) {
        if (stale[i]) {
            return int64_t{-1};
        }
        // first split of own after rank
        const auto next = std::lower_bound(
                em.split_events.begin(),
                em.split_events.end(),
                std::array<int64_t, 3>{own, rank + 1, 0});
        if (next != em.split_events.end()) {
            const auto [donor, born, child] = *next;
            if (donor == own && em.moved_at[child] == born) {
                return child;
            }
        }
        return int64_t{-1};
    };

    auto apply_row = [&](int64_t i, int64_t child_cand, const float* row) {
        int64_t j = labels_ptr[i];
        if (child_cand >= 0) {
            const double to_child = l2sqr(d, row, c + child_cand * d);
            const double to_own = l2sqr(d, row, c + j * d);
            if (to_child < to_own || (to_child == to_own && child_cand < j)) {
                labels_ptr[i] = j = child_cand;
            }
        }
        double* sum = em.pass_sums.data() + j * d;
        for (size_t t = 0; t < d; t++) {
            sum[t] += row[t];
        }
        pass_counts[j] += 1;
    };

    if (const float* raw_x = src.raw_f32()) {
        for (int64_t rank = 0; rank < int64_t(order.size()); rank++) {
            const int64_t i = order[rank], own = labels_ptr[i];
            if (!rebuild[own]) {
                continue;
            }
            apply_row(
                    i,
                    find_split_child(rank, i, own),
                    raw_x + src.physical_row(i) * d);
        }
        return;
    }

    const size_t chunk = kAssignmentChunkSize;
    std::vector<int64_t> chunk_ids;
    std::vector<int64_t> chunk_child;
    chunk_ids.reserve(std::min(chunk, order.size()));
    chunk_child.reserve(std::min(chunk, order.size()));

    auto flush = [&]() {
        const size_t m = chunk_ids.size();
        if (m == 0) {
            return;
        }
        rows.resize(m * d);
        src.gather(chunk_ids.data(), m, rows.data(), code_scratch);
        for (size_t r = 0; r < m; r++) {
            apply_row(chunk_ids[r], chunk_child[r], rows.data() + r * d);
        }
        chunk_ids.clear();
        chunk_child.clear();
    };

    for (int64_t rank = 0; rank < int64_t(order.size()); rank++) {
        const int64_t i = order[rank], own = labels_ptr[i];
        if (!rebuild[own]) {
            continue;
        }
        chunk_ids.push_back(i);
        chunk_child.push_back(find_split_child(rank, i, own));
        if (chunk_ids.size() == chunk) {
            flush();
        }
    }
    flush();
}

/*********************************************************
 * Batches
 *********************************************************/

void start_epoch(Emeans& em) {
    em.epoch_rows_done = 0;
    em.splits_before = em.n_splits;
    em.pass_counts.assign(em.k, 0);
    em.objective = 0;
    const bool last = em.epoch + 1 == em.recipe.epoch_rows.size();
    em.pass_sums.assign(last ? em.k * em.d : 0, 0);
}

size_t pass_rows(const Emeans& em) {
    FAISS_THROW_IF_NOT_MSG(
            em.epoch < em.recipe.epoch_rows.size(),
            "no pass to run: call begin() first");
    return em.recipe.epoch_rows[em.epoch];
}

size_t next_batch_size(const Emeans& em) {
    return std::min(em.recipe.batch_size, pass_rows(em) - em.epoch_rows_done);
}

void accumulate_chunk(
        Emeans& em,
        size_t m,
        const float* x,
        int64_t* labels,
        int32_t* second_labels) {
    const size_t d = em.d, k = em.k;
    const float* c = current_centroids(em);
    const bool cost = em.unused_threshold < 0;
    std::vector<float> dis(m), second(cost ? m : 0);
    std::vector<int64_t> own_labels(labels ? 0 : m);
    int64_t* lab = labels ? labels : own_labels.data();
    assign_rows(
            em,
            m,
            x,
            c,
            dis.data(),
            lab,
            cost ? second.data() : nullptr,
            second_labels);
    double obj = 0;
    for (size_t i = 0; i < m; i++) {
        FAISS_THROW_IF_MSG(
                lab[i] < 0, "input contains NaN, Inf or overflowing values");
        obj += dis[i];
    }
    if (!em.removal_stats.empty()) {
        // mass-based revival reads only U: d2 = d1 keeps the removal costs 0;
        // U is the spread around the EMA positions, which splits move
        accumulate_removal_stats(
                d,
                m,
                k,
                x,
                lab,
                dis.data(),
                cost ? second.data() : dis.data(),
                em.positions.data(),
                em.axes.data(),
                em.batch_removal.data());
    }
    if (em.spherical) {
        em.batch_objective += 2.0 * m;
    }
    em.batch_objective += obj;
    if (em.wide_stats.empty()) {
        accumulate_cluster_sums(d, m, k, x, lab, em.batch_stats.data());
        return;
    }
    for (size_t i = 0; i < m; i++) {
        double* row = em.wide_stats.data() + lab[i] * (d + 1);
        for (size_t t = 0; t < d; t++) {
            row[t] += x[i * d + t];
        }
        row[d] += 1;
    }
}

/// accumulate() with optional second-nearest labels for the handover
void accumulate_rows(
        Emeans& em,
        size_t m,
        const float* x,
        int64_t* labels,
        int32_t* second_labels) {
    const size_t target = next_batch_size(em);
    FAISS_THROW_IF_NOT_FMT(
            m <= target - em.pending_rows,
            "the batch takes %zd more rows, got %zd",
            target - em.pending_rows,
            m);
    if (em.pending_rows == 0) {
        std::fill(em.batch_stats.begin(), em.batch_stats.end(), 0.0f);
        em.batch_objective = 0;
        em.wide_stats.assign(
                target > kFloat32CountLimit ? em.k * (em.d + 1) : 0, 0);
    }
    const size_t chunk = kAssignmentChunkSize, d = em.d;
    for (size_t begin = 0; begin < m; begin += chunk) {
        const size_t mi = std::min(chunk, m - begin);
        accumulate_chunk(
                em,
                mi,
                x + begin * d,
                labels ? labels + begin : nullptr,
                second_labels ? second_labels + begin : nullptr);
        em.pending_rows += mi;
    }
}

/// EMA update of the masses, centroids and removal statistics, and the pass
/// totals.
void apply_statistics(Emeans& em, double alpha) {
    const size_t k = em.k, d = em.d;
    const double decay = 1.0 - alpha;
    const float alpha_f = alpha, decay_f = decay;
    const float* stats = em.batch_stats.data();
    if (!em.removal_stats.empty()) {
        // EMAs of U and R: every row decays, then adds its batch sums (U:
        // touched rows only)
        std::vector<int64_t> touched;
        for (size_t j = 0; j < k; j++) {
            float* u = em.removal_stats.data() + j * (d + 1);
            for (size_t t = 0; t <= d; t++) {
                u[t] *= decay_f;
            }
            u[d] += alpha_f * em.batch_removal[j * (d + 1) + d];
            if (stats[j * (d + 1) + d] != 0) {
                touched.push_back(j);
            }
        }
        update_removal_axes(
                d,
                touched.size(),
                touched.data(),
                alpha_f,
                em.batch_removal.data(),
                em.removal_stats.data(),
                em.axes.data());
    }
    em.objective += em.batch_objective;
    // at alpha = 1, touched centroids become their batch means and empty
    // clusters keep their mass
    const bool replace = alpha == 1;
    for (size_t j = 0; j < k; j++) {
        const float* s = stats + j * (d + 1);
        const float count = s[d];
        em.pass_counts[j] += count;
        if (!em.pass_sums.empty()) {
            double* ps = em.pass_sums.data() + j * d;
            for (size_t t = 0; t < d; t++) {
                ps[t] += s[t];
            }
        }
        if (!replace) {
            em.usage[j] *= decay_f;
        }
        if (count <= 0) {
            continue;
        }
        const float retained = replace ? 0.0f : em.usage[j];
        const float added = alpha_f * count;
        const float mass = retained + added;
        const float weight = added / mass;
        float* c = em.positions.data() + j * d;
        for (size_t t = 0; t < d; t++) {
            const float mean = s[t] / count;
            c[t] = weight == 1 ? mean : c[t] + weight * (mean - c[t]);
        }
        em.usage[j] = mass;
    }
}

} // namespace

/*********************************************************
 * Emeans
 *********************************************************/

Emeans::Emeans(int d_, int k_, const EmeansParameters& params)
        : EmeansParameters(params), d(d_), k(k_) {
    FAISS_THROW_IF_NOT(d_ > 0 && k_ > 0);
}

void Emeans::begin(idx_t n_in, const float* init_centroids) {
    FAISS_THROW_IF_NOT(n_in > 0 && nepochs > 0 && nepochs < 0x1p63);
    FAISS_THROW_IF_NOT_MSG(
            alpha0 >= 0 && alpha0 <= 1,
            "alpha0 must be in [0, 1] (0: chosen by the step law)");
    const EmeansRecipe r = make_recipe(*this, n_in, k, d);
    FAISS_THROW_IF_NOT(r.total_steps > 0);
    n = n_in;
    recipe = r;
    positions.assign(init_centroids, init_centroids + k * d);
    centroids.clear();
    assignments.clear();
    if (spherical) {
        normalize_rows(d, k, positions.data());
        unit_positions = positions;
    }
    usage.assign(k, kInitUsage);
    batch_stats.assign(k * (d + 1), 0);
    pending_rows = 0;
    split_rng = RandomGenerator(uint64_t(seed) + 15486557);
    const bool revival = unused_threshold != 0;
    removal_stats.assign(revival ? k * (d + 1) : 0, 0);
    batch_removal.assign(revival ? k * (d + 1) : 0, 0);
    axes.assign(revival ? k * d : 0, 0);
    if (revival) {
        float_randn(axes.data(), k * d, seed);
        fvec_renorm_L2(d, k, axes.data());
    }
    moved_at.clear();
    split_events.clear();
    iteration_stats.clear();
    n_splits = 0;
    step = epoch = 0;
    start_epoch(*this);
    t0 = getmillisecs();
    if (verbose) {
        const size_t total_rows = std::accumulate(
                recipe.epoch_rows.begin(), recipe.epoch_rows.end(), size_t(0));
        printf("Clustering %zd points in %zdD to %zd clusters, %.4g epochs "
               "(batch %zd, alpha0 %.3g)\n",
               n,
               d,
               k,
               double(total_rows) / n,
               recipe.batch_size,
               recipe.alpha0);
    }
}

void Emeans::accumulate(idx_t n_in, const float* x, int64_t* labels) {
    accumulate_rows(*this, n_in, x, labels, nullptr);
}

void Emeans::update() {
    const size_t expected = next_batch_size(*this);
    FAISS_THROW_IF_NOT_FMT(
            pending_rows == expected && expected > 0,
            "update needs a batch of %zd rows, got %zd",
            expected,
            pending_rows);
    if (!wide_stats.empty()) {
        std::copy(wide_stats.begin(), wide_stats.end(), batch_stats.begin());
    }
    apply_statistics(
            *this, scheduled_alpha(recipe.alpha0, step, recipe.total_steps));
    if ((step + 1) % kCheckUnusedEvery == 0 && !removal_stats.empty()) {
        apply_splits(
                *this,
                unused_threshold < 0 ? choose_removal_splits(*this)
                                     : choose_mass_splits(*this));
    }
    if (spherical) {
        unit_positions = positions;
        normalize_rows(d, k, unit_positions.data());
    }
    step++;
    epoch_rows_done += expected;
    pending_rows = 0;
}

void Emeans::end_epoch() {
    const size_t rows = pass_rows(*this);
    FAISS_THROW_IF_NOT_FMT(
            epoch_rows_done == rows,
            "pass %zd takes %zd rows, got %zd",
            epoch,
            rows,
            epoch_rows_done);
    double count_square = 0;
    for (double c : pass_counts) {
        count_square += c * c;
    }
    ClusteringIterationStats stat{};
    stat.obj = objective;
    stat.time = (getmillisecs() - t0) / 1000.0;
    stat.imbalance_factor = k * count_square / (double(rows) * rows);
    stat.nsplit = static_cast<int>(n_splits - splits_before);
    iteration_stats.push_back(stat);
    epoch++;
    if (epoch < recipe.epoch_rows.size()) {
        start_epoch(*this);
    }
    if (verbose) {
        const auto first = recipe.epoch_rows.begin();
        const size_t done_rows =
                std::accumulate(first, first + epoch, size_t(0));
        const size_t total_rows =
                std::accumulate(first, recipe.epoch_rows.end(), size_t(0));
        printf("  Epoch %.4g / %.4g, iteration %zd / %zd (%.2f s): "
               "objective=%g\n",
               double(done_rows) / n,
               double(total_rows) / n,
               step,
               recipe.total_steps,
               stat.time,
               stat.obj);
    }
}

void Emeans::finalize() {
    FAISS_THROW_IF_NOT_MSG(
            epoch == recipe.epoch_rows.size() && pass_counts.size() == k,
            "finalize needs every pass of the recipe");
    centroids = positions;
    for (size_t j = 0; j < k; j++) {
        if (pass_counts[j] > 0) {
            for (size_t t = 0; t < d; t++) {
                centroids[j * d + t] = pass_sums[j * d + t] / pass_counts[j];
            }
        }
    }
    if (spherical) {
        normalize_rows(d, k, centroids.data());
    }
    for (auto* v :
         {&positions,
          &usage,
          &unit_positions,
          &batch_stats,
          &removal_stats,
          &batch_removal,
          &axes}) {
        *v = std::vector<float>();
    }
    wide_stats = std::vector<double>();
    pass_sums = std::vector<double>();
    pass_counts.clear();
}

namespace {

/// gather the rows order[0:m] of src in chunks of kAssignmentChunkSize,
/// accumulate them and, if requested, capture their labels by row and their
/// second-nearest labels in visiting order
void accumulate_batch(
        Emeans& em,
        const RowSource& src,
        const int* order,
        size_t m,
        int64_t* labels,
        int32_t* second_labels,
        std::vector<float>& rows,
        std::vector<uint8_t>& code_scratch,
        std::vector<int64_t>& lab) {
    const size_t d = em.d, chunk = kAssignmentChunkSize;
    if (labels) {
        lab.resize(std::min(chunk, m));
    }
    for (size_t c0 = 0; c0 < m; c0 += chunk) {
        const size_t mc = std::min(chunk, m - c0);
        rows.resize(mc * d);
        src.gather(order + c0, mc, rows.data(), code_scratch);
        accumulate_rows(
                em,
                mc,
                rows.data(),
                labels ? lab.data() : nullptr,
                second_labels ? second_labels + c0 : nullptr);
        if (labels) {
            FAISS_THROW_IF_NOT(lab.size() >= mc);
            const int64_t* lab_ptr = lab.data();
            for (size_t r = 0; r < mc; r++) {
                labels[order[c0 + r]] = lab_ptr[r];
            }
        }
    }
}

void train_rows(
        Emeans& em,
        size_t n,
        const RowSource& src,
        const float* init_centroids,
        std::vector<int64_t>& labels) {
    const size_t k = em.k, d = em.d;
    std::vector<float> rows;
    std::vector<uint8_t> code_scratch;
    std::vector<int64_t> batch_lab;
    std::vector<float> init;
    if (!init_centroids) {
        FAISS_THROW_IF_NOT_FMT(n >= k, "need at least k=%zd rows", k);
        std::vector<int> perm(n);
        rand_perm(perm.data(), n, em.seed);
        init.resize(k * d);
        src.gather(perm.data(), k, init.data(), code_scratch);
        init_centroids = init.data();
    }
    em.begin(n, init_centroids);
    labels.assign(em.capture_assignments ? n : 0, -1);
    std::vector<int32_t> second_labels(
            em.capture_assignments && em.unused_threshold < 0 ? n : 0);
    const size_t nepoch = em.recipe.epoch_rows.size();
    std::vector<int> order(n);
    for (size_t e = 0; e < nepoch; e++) {
        const bool last = e + 1 == nepoch;
        if (last && !second_labels.empty()) {
            em.moved_at.assign(k, -1);
        }
        rand_perm(order.data(), n, uint64_t(em.seed) + 1 + e);
        while (const size_t m = next_batch_size(em)) {
            accumulate_batch(
                    em,
                    src,
                    order.data() + em.epoch_rows_done,
                    m,
                    last && !labels.empty() ? labels.data() : nullptr,
                    last && !second_labels.empty()
                            ? second_labels.data() + em.epoch_rows_done
                            : nullptr,
                    rows,
                    code_scratch,
                    batch_lab);
            em.update();
            InterruptCallback::check();
        }
        em.end_epoch();
    }
    if (!em.split_events.empty()) {
        // below one epoch, the last pass covers a prefix of order
        order.resize(em.recipe.epoch_rows.back());
        const std::vector<bool> stale = hand_over_rows(
                em, src, order, labels, second_labels, rows, code_scratch);
        close_split_centroids(
                em, src, order, labels, stale, rows, code_scratch);
    }
    em.finalize();
}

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

void train_impl(
        Emeans& em,
        idx_t n_in,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec,
        const float* init_centroids,
        bool export_assignments = true) {
    FAISS_THROW_IF_MSG(
            n_in < 0 || n_in > std::numeric_limits<int>::max(),
            "train() takes 0 to 2^31 - 1 rows: subsample them, or use "
            "begin() and accumulate()");
    size_t code_size = 0;
    if (codec) {
        FAISS_THROW_IF_NOT_FMT(
                static_cast<size_t>(codec->d) == em.d,
                "Codec dimension %d not the same as data dimension %zu",
                codec->d,
                em.d);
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
                em.decode_block_size > 0, "decode_block_size must be positive");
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
        for (size_t i = 0; i < em.k * em.d; i++) {
            FAISS_THROW_IF_NOT_MSG(
                    std::isfinite(init_centroids[i]),
                    "init_centroids contains NaN or Inf");
        }
    }
    const bool fp16 = !codec && numeric_type == NumericType::Float16;
    if (fp16 && n_in > 0) {
        FAISS_THROW_IF_NOT_MSG(
                detail::fp16_all_finite(
                        static_cast<size_t>(n_in) * em.d,
                        reinterpret_cast<const uint16_t*>(x)),
                "input contains NaN's or Inf's");
    }

    RowSource src;
    src.d = em.d;
    src.base = x;
    src.fp16 = fp16;
    src.codec = codec;
    src.line_size = codec ? code_size
            : fp16        ? sizeof(uint16_t) * em.d
                          : sizeof(float) * em.d;
    src.decode_block_size = em.decode_block_size;

    const size_t limit = em.max_points_per_centroid > 0
            ? static_cast<size_t>(em.max_points_per_centroid) * em.k
            : 0;
    if (em.max_points_per_centroid <= 0 || static_cast<size_t>(n_in) <= limit) {
        if (export_assignments) {
            train_rows(em, n_in, src, init_centroids, em.assignments);
        } else {
            std::vector<int64_t> labels;
            train_rows(em, n_in, src, init_centroids, labels);
            em.assignments.clear();
        }
        return;
    }
    if (em.verbose) {
        printf("WARNING clustering %zd points to %zd centroids: sampling %zd "
               "points (max_points_per_centroid=%d)\n",
               size_t(n_in),
               em.k,
               limit,
               em.max_points_per_centroid);
    }
    std::vector<int> subset = emeans_sample_subset(n_in, limit, em.seed);
    src.subset = subset.data();
    std::vector<int64_t> labels;
    train_rows(em, limit, src, init_centroids, labels);
    if (!export_assignments || labels.empty()) {
        em.assignments.clear();
        return;
    }
    em.assignments.assign(n_in, -1);
    FAISS_THROW_IF_NOT(labels.size() <= subset.size());
    const int* subset_ptr = subset.data();
    const int64_t* labels_ptr = labels.data();
    for (size_t i = 0; i < labels.size(); i++) {
        em.assignments[static_cast<size_t>(subset_ptr[i])] = labels_ptr[i];
    }
}

} // namespace

namespace emeans_detail {

void train_emeans_centroids(
        Emeans& em,
        idx_t n_in,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec) {
    train_impl(
            em,
            n_in,
            x,
            numeric_type,
            codec,
            /*init_centroids=*/nullptr,
            /*export_assignments=*/false);
}

} // namespace emeans_detail

void Emeans::train(idx_t n_in, const float* x, const float* init_centroids) {
    train_ex(n_in, x, NumericType::Float32, init_centroids);
}

void Emeans::train_ex(
        idx_t n_in,
        const void* x,
        NumericType numeric_type,
        const float* init_centroids) {
    train_impl(
            *this,
            n_in,
            static_cast<const uint8_t*>(x),
            numeric_type,
            nullptr,
            init_centroids);
}

void Emeans::train_encoded(
        idx_t n_in,
        const uint8_t* x,
        const Index* codec,
        const float* init_centroids) {
    FAISS_THROW_IF_NOT_MSG(
            codec != nullptr, "encoded training requires a codec");
    train_impl(*this, n_in, x, NumericType::Float32, codec, init_centroids);
}

void Emeans::assign(
        idx_t n_in,
        const float* x,
        float* distances,
        int64_t* labels) const {
    FAISS_THROW_IF_MSG(n_in < 0, "n must not be negative");
    FAISS_THROW_IF_NOT_MSG(centroids.size() == k * d, "train first");
    const size_t chunk = kAssignmentChunkSize;
    for (size_t begin = 0; begin < size_t(n_in); begin += chunk) {
        const size_t m = std::min(chunk, size_t(n_in) - begin);
        assign_rows(
                *this,
                m,
                x + begin * d,
                centroids.data(),
                distances + begin,
                labels + begin);
    }
    if (spherical) { // -2 * inner product back to the inner product, exactly
        for (idx_t i = 0; i < n_in; i++) {
            distances[i] *= -0.5f;
        }
    }
}

} // namespace faiss
