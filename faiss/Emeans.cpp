/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/Emeans.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numbers>
#include <numeric>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/EmeansHelpers.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>

namespace faiss {

namespace {

// Constants of the Python version (faiss/contrib/e_means).
constexpr double kAlphaMinFactor = 0.1;
constexpr double kRemovalThreshold = 0.3;
constexpr double kSplitGain = 2.0 / std::numbers::pi;

/*********************************************************
 * Recipe
 *********************************************************/

double scheduled_alpha(double alpha0, size_t step, size_t total_steps) {
    const double cosine = detail::cosine_decay(step, total_steps);
    return alpha0 * (kAlphaMinFactor + (1.0 - kAlphaMinFactor) * cosine);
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
    const float threshold = detail::mass_threshold(
            std::accumulate(em.usage.begin(), em.usage.end(), 0.0),
            em.unused_threshold,
            k);
    std::vector<int64_t> unused, donors;
    for (size_t j = 0; j < k; j++) {
        if (em.usage[j] < threshold) {
            unused.push_back(j);
        } else {
            donors.push_back(j);
        }
    }
    const size_t nsplit = em.draw_donors(donors, unused.size());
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
 * Closing handover (train() with captured labels and cost-based revival)
 *********************************************************/

/** Last-pass rows assigned to a centroid before it moved take their
 * second-nearest centroid (second_labels, in visiting order), unless that one
 * also moved after them; those are assigned again. Returns which rows were
 * relabelled. */
std::vector<bool> hand_over_rows(
        const Emeans& em,
        const detail::EmeansRowSource& src,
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
    const size_t d = em.d, chunk = detail::kEmeansChunkSize;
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
        const detail::EmeansRowSource& src,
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

    const size_t chunk = detail::kEmeansChunkSize;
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
    em.start_pass();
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

void accumulate_wide_sums(
        Emeans& em,
        size_t m,
        const float* x,
        const int64_t* labels) {
    const size_t d = em.d;
    for (size_t i = 0; i < m; i++) {
        double* row = em.wide_stats.data() + labels[i] * (d + 1);
        for (size_t t = 0; t < d; t++) {
            row[t] += x[i * d + t];
        }
        row[d] += 1;
    }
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
    detail::check_found(m, lab);
    double obj = 0;
    for (size_t i = 0; i < m; i++) {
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
    accumulate_wide_sums(em, m, x, lab);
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
        const bool wide = target > detail::kEmeansFloat32CountLimit;
        em.wide_stats.assign(wide ? em.k * (em.d + 1) : 0, 0);
    }
    const size_t chunk = detail::kEmeansChunkSize, d = em.d;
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

/// EMAs of U and R: every row decays, then adds its batch sums (U: touched
/// rows only)
void update_removal_stats(Emeans& em, float alpha_f, float decay_f) {
    const size_t k = em.k, d = em.d;
    std::vector<int64_t> touched;
    for (size_t j = 0; j < k; j++) {
        float* u = em.removal_stats.data() + j * (d + 1);
        for (size_t t = 0; t <= d; t++) {
            u[t] *= decay_f;
        }
        u[d] += alpha_f * em.batch_removal[j * (d + 1) + d];
        if (em.batch_stats[j * (d + 1) + d] != 0) {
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

/// EMA update of the masses, centroids and removal statistics, and the pass
/// totals.
void apply_statistics(Emeans& em, double alpha) {
    const size_t k = em.k, d = em.d;
    const double decay = 1.0 - alpha;
    const float alpha_f = alpha, decay_f = decay;
    const float* stats = em.batch_stats.data();
    if (!em.removal_stats.empty()) {
        update_removal_stats(em, alpha_f, decay_f);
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
        : EmeansParameters(params), EmeansBase(d_, k_) {}

void Emeans::begin(idx_t n_in, const float* init_centroids) {
    FAISS_THROW_IF_NOT(n_in > 0 && nepochs > 0 && nepochs < 0x1p63);
    const EmeansRecipe r = detail::emeans_recipe(*this, nepochs, n_in, k, d);
    FAISS_THROW_IF_NOT(r.total_steps > 0);
    n = n_in;
    recipe = r;
    start_training(seed, init_centroids);
    if (spherical) {
        normalize_rows(d, k, positions.data());
        unit_positions = positions;
    }
    batch_stats.assign(k * (d + 1), 0);
    pending_rows = 0;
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
    start_epoch(*this);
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
    if ((step + 1) % detail::kEmeansCheckUnusedEvery == 0 &&
        !removal_stats.empty()) {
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
    const ClusteringIterationStats stat = end_pass(rows);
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
         {&unit_positions,
          &batch_stats,
          &removal_stats,
          &batch_removal,
          &axes}) {
        *v = std::vector<float>();
    }
    wide_stats = std::vector<double>();
    pass_sums = std::vector<double>();
    free_training_state();
}

namespace {

/// gather the rows order[0:m] of src in chunks of kEmeansChunkSize,
/// accumulate them and, if requested, capture their labels by row and their
/// second-nearest labels in visiting order
void accumulate_batch(
        Emeans& em,
        const detail::EmeansRowSource& src,
        const int* order,
        size_t m,
        int64_t* labels,
        int32_t* second_labels,
        std::vector<float>& rows,
        std::vector<uint8_t>& code_scratch,
        std::vector<int64_t>& lab) {
    const size_t d = em.d, chunk = detail::kEmeansChunkSize;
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

} // namespace

void Emeans::train_rows(
        size_t n_in,
        const detail::EmeansRowSource& src,
        const float* init_centroids,
        std::vector<int64_t>& labels) {
    std::vector<float> rows;
    std::vector<uint8_t> code_scratch;
    std::vector<int64_t> batch_lab;
    begin(n_in, init_centroids);
    labels.assign(capture_assignments ? n_in : 0, -1);
    std::vector<int32_t> second_labels(
            capture_assignments && unused_threshold < 0 ? n_in : 0);
    const size_t nepoch = recipe.epoch_rows.size();
    std::vector<int> order(n_in);
    for (size_t e = 0; e < nepoch; e++) {
        const bool last = e + 1 == nepoch;
        if (last && !second_labels.empty()) {
            moved_at.assign(k, -1);
        }
        rand_perm(order.data(), n_in, uint64_t(seed) + 1 + e);
        while (const size_t m = next_batch_size(*this)) {
            accumulate_batch(
                    *this,
                    src,
                    order.data() + epoch_rows_done,
                    m,
                    last && !labels.empty() ? labels.data() : nullptr,
                    last && !second_labels.empty()
                            ? second_labels.data() + epoch_rows_done
                            : nullptr,
                    rows,
                    code_scratch,
                    batch_lab);
            update();
            InterruptCallback::check();
        }
        end_epoch();
    }
    if (!split_events.empty()) {
        // below one epoch, the last pass covers a prefix of order
        order.resize(recipe.epoch_rows.back());
        const std::vector<bool> stale = hand_over_rows(
                *this, src, order, labels, second_labels, rows, code_scratch);
        close_split_centroids(
                *this, src, order, labels, stale, rows, code_scratch);
    }
    finalize();
}

void Emeans::train(idx_t n_in, const float* x, const float* init_centroids) {
    train_ex(n_in, x, NumericType::Float32, init_centroids);
}

void Emeans::train_ex(
        idx_t n_in,
        const void* x,
        NumericType numeric_type,
        const float* init_centroids) {
    train_sampled(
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
    train_sampled(*this, n_in, x, NumericType::Float32, codec, init_centroids);
}

void Emeans::assign(
        idx_t n_in,
        const float* x,
        float* distances,
        int64_t* labels) const {
    FAISS_THROW_IF_MSG(n_in < 0, "n must not be negative");
    FAISS_THROW_IF_NOT_MSG(centroids.size() == k * d, "train first");
    const size_t chunk = detail::kEmeansChunkSize;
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
