# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Balanced (auxiliary-loss-free) E-means on NumPy arrays, assigned by Faiss.

Each centroid j carries a bias b_j, and a row goes to the centroid that
minimises ||x - c_j||^2 - b_j. After every batch the bias moves every cluster
toward an equal share of the batch, so the clusters come out balanced without
an extra loss term. The bias rides in the centroid norms that
``faiss.knn_L2sqr`` already takes (``y_norm2`` = ||c_j||^2 - b_j), so the
search is Faiss's own exact BLAS search, with no extra pass.

``NumpyEmeansBalanced`` is the NumPy counterpart of the tensor class
``EmeansBalanced`` (``e_means_balanced``): same constructor, same defaults,
same step. It never imports PyTorch.
"""

import time

import numpy as np
import faiss

from .base import _CHECK_UNUSED_EVERY, _epoch_seed, _wide_statistics
from .balanced_recipe import (
    _DISTANCE_SCALE_RATE, _POLISH_U_CAP, _SPLIT_EPS,
    _balanced_run_recipe, _balanced_schedule, _validate_balanced_options,
    _check_balanced_batch, _check_balanced_epoch,
    cap_rows as _cap_rows, split_epochs,
)
from .e_means import NumpyEmeans, _numpy_unused_threshold, _add_rows_at


__all__ = [
    "NumpyEmeansBalanced",
    "split_epochs",
    "cap_first_pass",
    "cap_round_evict",
]


# Faiss's BLAS search processes the centroids in blocks of
# distance_compute_blas_database_bs (1024 by default). With at least this many
# rows, a search uses blocks of k / 8 centroids instead (never fewer than the
# default). Measured on 16 Sapphire Rapids cores, top-1, d = 128: 32768 rows x
# 16384 centroids 166 -> 115 ms, 65536 x 65536 1236 -> 923 ms, unchanged at k
# = 4096 and below. (The default block also lets Faiss pick its
# database-parallel search once k >= threads * 1024, which is the slower one
# for a full batch.) Fewer rows keep the default, where that path suits them.
_WIDE_SEARCH_ROWS = 4096
_DATABASE_BLOCK_DIVISOR = 8

# The rounds cap needs a runner-up only for the rows of over-full clusters.
# When fewer than this fraction of the previous step's rows were in one, the
# step searches top-1 and then top-2 for those rows only; otherwise top-2 for
# the whole batch (2-14% dearer than top-1, cheaper than a second search of
# more than a few percent of the batch). On fb-ssnpp-1M, K = 4096, the cap
# binds on 56% of the steps; late in training and in the polish it does not.
_LAZY_RUNNER_UP_FRACTION = 0.03

# A masked search (the repair rounds) runs on the open
# clusters only, copying them, when rows x full clusters > this x open
# clusters: skipping the full clusters then saves more search than the copy
# costs (about 2 flops per skipped row-centroid-dimension at ~1 TFLOP/s
# against 4 bytes per copied centroid-dimension at ~5 GB/s).
_COMPACT_RATIO = 400


# --------------------------------------------------------------------------
# Recipe math on NumPy arrays. Same definitions as the module-level tensor
# functions of ``e_means_balanced``; kept here so this module needs no PyTorch.
# --------------------------------------------------------------------------

def _sortable(values):
    """int64 keys ordered like the FP32 ``values``, as the tensor class's."""
    bits = np.ascontiguousarray(values, dtype="float32").view("int32").astype("int64")
    # Negative floats: flip the magnitude bits so larger magnitude sorts lower.
    return np.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


def _ranks_in_cluster(codes, key, k):
    """Sort rows by (cluster, key) stably, ties by position.

    ``key`` is a non-negative int64 below 2**34. Returns the visiting order,
    each sorted row's rank inside its cluster and the per-cluster counts.
    """
    codes = codes.astype("int64", copy=False)
    order = np.argsort(codes * (1 << 34) + key, kind="stable")  # (n,)
    counts = np.bincount(codes, minlength=k)  # (k,)
    start = np.cumsum(counts) - counts  # (k,)
    rank = np.arange(len(codes)) - start[codes[order]]  # (n,)
    return order, rank, counts


def cap_first_pass(codes, margin, second, cap, k):
    """One-pass capacity cap: over-full clusters send their weakest rows to the runner-up.

    ``codes`` (n,) are the biased first choices, ``margin`` (n,) FP32 the
    biased runner-up score minus the best score and ``second`` (n,) the
    runner-up index. A cluster keeps its ``cap`` rows of largest margin (ties
    by lower batch position); the others take their runner-up. Returns the new
    codes (int64) and a bool mask of the moved rows. A runner-up may end above
    the cap; the repair rounds handle that. Only the rows of over-full
    clusters are ranked.
    """
    codes = codes.astype("int64", copy=False)
    moved = np.zeros(len(codes), dtype=bool)
    over = np.flatnonzero(np.bincount(codes, minlength=k)[codes] > cap)
    if len(over):
        # Descending margin: negate the ordered key, offset into [0, 2**33).
        order, rank, _ = _ranks_in_cluster(
            codes[over], (1 << 31) - _sortable(margin[over]), k)
        moved[over[order[rank >= cap]]] = True
    return np.where(moved, second, codes).astype("int64"), moved


def cap_round_evict(codes, arrived, score, cap, k):
    """One repair round's eviction: which rows leave clusters above the cap.

    ``arrived`` (n,) bool marks rows that reached their cluster by a move;
    the cluster's own first-choice rows keep priority, then arrivals by lowest
    ``score`` (FP32, ties by lower batch position). Rows ranked at or past
    ``cap`` are evicted. Returns the eviction mask (n,) and the mask (k,) of
    full clusters (holding at least ``cap`` rows), which the evicted rows
    must avoid. Only the rows of over-full clusters are ranked.
    """
    codes = codes.astype("int64", copy=False)
    counts = np.bincount(codes, minlength=k)
    evict = np.zeros(len(codes), dtype=bool)
    over = np.flatnonzero(counts[codes] > cap)
    if len(over):
        key = arrived[over].astype("int64") * (1 << 33) + (
            _sortable(score[over]) + (1 << 31))
        order, rank, _ = _ranks_in_cluster(codes[over], key, k)
        evict[over[order[rank >= cap]]] = True
    return evict, counts >= cap


def _band_step(lam, mu, bias, counts, eta, lower_factor=1.0, upper_factor=1.0, *, wide=False):
    """B.3 projected bias update; default [1, 1] retains exact-band arithmetic."""
    dtype = "float64" if wide else "float32"
    counts = counts.astype(dtype, copy=False)
    share = counts.mean(dtype=dtype)
    # At [1, 1], hi == -lo, so lam/mu equal the exact-band update.
    lower = np.float32(lower_factor) * share
    with np.errstate(over="ignore", invalid="ignore"):
        upper = np.float32(0) if share == 0 else np.float32(upper_factor) * share
        hi = (counts - upper) / max(upper, np.float32(1e-6))
    hi = np.where(np.isinf(upper), np.float32(-1), hi)
    lo = (lower - counts) / max(lower, np.float32(1e-6))
    np.maximum(lam + np.float32(eta) * hi.astype("float32", copy=False), 0, out=lam)
    np.maximum(mu + np.float32(eta) * lo.astype("float32", copy=False), 0, out=mu)
    np.subtract(mu, lam, out=bias)


def _select_inplace(dead, bias, quantile=0.5):
    """In-place revival: dead clusters whose bias is below the live median.

    The median is the lower one, as ``torch.median`` gives it (the k-th
    smallest live bias, k = floor((n - 1) q) + 1). Returns (in-place mask,
    reference bias).
    """
    live = bias[~dead]
    if len(live):
        kth = int((len(live) - 1) * quantile)
        reference = np.partition(live, kth)[kth]
    else:
        reference = np.float32(0)
    return dead & (bias < reference), np.float32(reference)


def _largest_donors(weights, receivers, dead):
    """Donors with the largest ``weights``, one receiver each, no draw.

    Neither the ``receivers`` nor the ``dead`` clusters (every cluster found
    dead, including those revived in place) can donate. Each receiver, in
    index order, takes a distinct live donor, largest weight first, ties to
    the lower index. Returns (source, target) or (None, None).
    """
    donors = ~(receivers | dead) & (weights > 0)
    nsplit = min(int(receivers.sum()), int(donors.sum()))
    if nsplit == 0:
        return None, None
    keys = np.where(donors, weights, -np.inf)
    source = np.argsort(-keys, kind="stable")[:nsplit]
    target = np.flatnonzero(receivers)[:nsplit]
    return source, target


def _split_rows(rows, eps=_SPLIT_EPS):
    """faiss split_clusters' multiplicative split: (donor, child) rows."""
    sign = np.ones(rows.shape[1], dtype=rows.dtype)
    sign[1::2] = -1
    return (rows * (1 - np.float32(eps) * sign)).astype(rows.dtype), (
        rows * (1 + np.float32(eps) * sign)).astype(rows.dtype)


def _order_ties(distance, labels):
    """Top-2 results with equal distances: the lower label first, in place."""
    tie = distance[:, 0] == distance[:, 1]
    if tie.any():
        low = labels.min(axis=1)
        high = labels.max(axis=1)
        labels[:, 0] = np.where(tie, low, labels[:, 0])
        labels[:, 1] = np.where(tie, high, labels[:, 1])


# --------------------------------------------------------------------------
# The NumPy class.
# --------------------------------------------------------------------------

class NumpyEmeansBalanced(NumpyEmeans):
    """Balanced E-means on NumPy arrays: ``NumpyEmeans`` plus a per-centroid bias.

    Assignment is argmin_j (||x - c_j||^2 - b_j). After every batch the bias
    follows the B.3 size band: with m_j the rows the batch sent to cluster j and
    Q = B / k the fair share,

        lam_j <- max(0, lam_j + eta (m_j - upper_factor*Q) / (upper_factor*Q))    pushes rows out
        mu_j  <- max(0, mu_j  + eta (lower_factor*Q - m_j) / (lower_factor*Q))    pulls rows in
        b_j    = mu_j - lam_j

    with eta = u * D * s(t): ``u`` the balancing rate, D the running mean
    squared distance from a row to its assigned centroid (rate 0.1, bias not
    included) and s(t) a cosine from 1 to 0 over training.

    One training step, in this order: biased assignment
    with each row's runner-up; the capacity cap; the batch's sums, counts
    and D; every fifth step the dead test and revival; the bias step; the
    centroid EMA at step alpha = alpha0 s(t) (``alpha_min_factor`` 0: down to
    zero, not to the public 0.1 floor).

    With lower_factor < 0.1, the default low-usage revival threshold can
    reseed clusters admitted by the band; revival policy is unchanged.

    Capacity cap (``cap_mode="rounds"``, the default): no cluster keeps more
    than ceil(cap_factor * upper_factor / s(t) * B / k) rows of a batch. An over-full
    cluster keeps its rows of largest biased margin over their runner-up; the
    others move to their runner-up. Then up to ``cap_rounds`` repair rounds:
    clusters still over the cap evict their arrivals (own rows keep priority,
    then lowest score), and the evicted rows are searched again with every
    full cluster masked out of the norms. ``cap_mode=None`` turns the cap
    off. ``cap_phase`` is "both" (training and polish), "train" or "polish".

    ``cap_stats`` counts completed batches with an active cap phase and
    cap < B (``steps``), first-pass relocations (``moved``), and repair
    evictions (``evicted``).

    Revival (every 5 training steps): a cluster is dead when its usage is
    below ``unused_threshold`` times the mean usage. A dead cluster whose
    bias is below the live clusters' median is revived in place: its
    bias set to that median (lam, mu rebuilt from it), its usage to the mean
    usage, its centroid kept. Every other dead cluster takes a split of a
    live donor (faiss's multiplicative split, eps 1e-4); the child copies the
    donor's bias, lam and mu and both keep half its usage. With
    ``donor_rule="proportional"`` (the default) the donors are drawn in
    proportion to usage; ``donor_rule="largest"`` takes the live clusters of
    largest usage, a distinct one per dead cluster, ties to the lower index.

    ``nepochs`` is the whole budget, in passes over the data (default 25).
    The last ``polish_epochs`` of them (default round(0.4 * nepochs), so 10
    of 25) are the polish: the centroids are frozen and there is no revival,
    and the bias keeps learning with its cosine restarted, at rate
    min(u, ``polish_u_cap``), with D still updated and the cap still on. The
    other ``train_epochs`` passes (15 of 25) train the centroids and the bias.
    The returned centroids are the moving averages (no closing mean).

    Every pass is a fresh shuffle and drops its short last batch. The batch
    and alpha0 come from the public laws at T = ``train_epochs`` with the
    quality law by default (``batch_law="quality"``), which is what the
    validated recipe used at every dimension.
    ``batch_law="auto"`` uses this same quality default at every dimension;
    an explicit ``batch_size`` overrides the law.

    ``assign(x, biased=True)`` returns the deployed routing (bias kept) and
    the true squared distances to the chosen centroids; ``biased=False`` is
    plain nearest-centroid assignment. ``bias`` holds b after training.
    Use ``train`` or ``begin``/``step_batch``/``end_epoch``/``finalize``;
    the cap ranks complete row batches.

    ``perfect_balance=True`` makes ``train`` finish with ``exact_balance`` on
    the training rows: the labels it returns put floor(n / k) or ceil(n / k)
    rows in every cluster. The centroids and the bias are unchanged, so new
    rows still go through ``assign``. Off by default. The size bands
    (``lower_factor``, ``upper_factor``) shape training only: with
    ``perfect_balance`` every cluster still gets exactly floor(n / k) or
    ceil(n / k) rows. Classes whose processes each hold only part of the
    rows refuse ``perfect_balance=True``; gather the rows on one process and
    call ``exact_balance`` there.
    """

    _revival_before_update = True
    # True in classes whose processes each hold only part of the training
    # rows: an exact balance of the labels then needs all the rows at once.
    _rows_split_across_processes = False

    def __init__(
        self,
        d,
        k,
        nepochs=25,
        batch_size=None,
        alpha0=None,
        batch_law="quality",
        seed=1234,
        verbose=False,
        assignment_chunk_size=None,
        capture_assignments=True,
        spherical=False,
        *,
        u=0.02,
        lower_factor=1.0,
        upper_factor=1.0,
        polish_epochs=None,
        polish_u_cap=_POLISH_U_CAP,
        cap_mode="rounds",
        cap_factor=2.0,
        cap_rounds=2,
        cap_anneal=True,
        cap_phase="both",
        inplace_quantile=0.5,
        donor_rule="proportional",
        unused_threshold=0.1,
        split_eps=_SPLIT_EPS,
        alpha_min_factor=0.0,
        max_points_per_centroid=None,
        perfect_balance=False,
    ):
        if perfect_balance and self._rows_split_across_processes:
            raise ValueError(
                "%s cannot use perfect_balance=True: each process holds only part "
                "of the rows; gather them on one process and call exact_balance(x)"
                % type(self).__name__)
        if spherical:
            raise ValueError("NumpyEmeansBalanced supports Euclidean clustering only")
        train_epochs, polish_epochs, lower_factor, upper_factor = _validate_balanced_options(
            nepochs, polish_epochs, cap_mode, cap_phase, donor_rule, u,
            alpha_min_factor, unused_threshold, inplace_quantile, batch_law,
            lower_factor, upper_factor)
        super().__init__(
            d, k, train_epochs, batch_size, alpha0, batch_law, seed, verbose,
            assignment_chunk_size, capture_assignments, False,
            unused_threshold=unused_threshold,
            max_points_per_centroid=max_points_per_centroid,
            closing_handover=False,
        )
        self.nepochs = int(nepochs)
        self.train_epochs = train_epochs
        self.polish_epochs = polish_epochs
        self.u = float(u)
        self.lower_factor, self.upper_factor = lower_factor, upper_factor
        self.polish_u_cap = None if polish_u_cap is None else float(polish_u_cap)
        self.cap_mode = cap_mode
        self.cap_factor = float(cap_factor)
        self.cap_rounds = int(cap_rounds)
        self.cap_anneal = bool(cap_anneal)
        self.cap_phase = cap_phase
        self.inplace_quantile = inplace_quantile
        self.donor_rule = donor_rule
        self.split_eps = float(split_eps)
        self.alpha_min_factor = float(alpha_min_factor)
        self.perfect_balance = bool(perfect_balance)
        self._perfect_train = False
        self.exact_balance_stats = None
        self.bias = None
        self.n_inplace = 0
        self.cap_stats = None
        self.timings = None
        self._lam = self._mu = None
        self._distance_scale = self._over_fraction = None

    # ------------------------------------------------------------- recipe

    def _resolve_run_recipe(self, n):
        self.recipe = _balanced_run_recipe(self, n)

    def _schedule(self, step):
        """(training?, bias schedule s, EMA step alpha) at a global step."""
        return _balanced_schedule(self.recipe, step, self.alpha_min_factor)

    def _cap_active(self, training):
        if self.cap_mode is None:
            return False
        return self.cap_phase == "both" or self.cap_phase == (
            "train" if training else "polish")

    def _keeps_removal_stats(self):
        return False  # Mass-based revival: no removal costs or axes.

    # -------------------------------------------------------------- state

    def _initialize_algorithm(self):
        if _wide_statistics(self.recipe["batch_size"]):
            self._batch_stats = np.empty(self._batch_stats.shape, dtype="float64")
        self.bias = np.zeros(self.k, dtype="float32")
        self._lam = np.zeros(self.k, dtype="float32")
        self._mu = np.zeros(self.k, dtype="float32")
        self._distance_scale = None
        self._over_fraction = None
        self.n_inplace = 0
        self.cap_stats = dict(steps=0, moved=0, evicted=0, rounds=0, left_over=0,
                              second_rows=0)
        # Seconds per part of the step; "cap" includes "repair".
        self.timings = dict(assign=0.0, cap=0.0, repair=0.0, stats=0.0,
                            revival=0.0, bias=0.0, update=0.0)


    def _start_algorithm_epoch(self):
        self._inplace_before = getattr(self, "n_inplace", 0)

    def _needs_closing_sums(self):
        return False


    # ---------------------------------------------------------- assignment

    def _biased_norms(self, centroids, bias):
        """||c_j||^2 + (max(b) - b_j), and the shift max(b).

        The shift keeps every biased distance >= the true one, so the clamp
        of negative distances at 0 in Faiss's BLAS search never fires, and
        leaves the ranking and the margins unchanged. The norms come from
        Faiss's own routine, the one ``faiss.knn`` uses.
        """
        norms = np.empty(self.k, dtype="float32")
        faiss.fvec_norms_L2sqr(
            faiss.swig_ptr(norms), faiss.swig_ptr(centroids), self.d, self.k)
        shift = np.float32(bias.max()) if len(bias) else np.float32(0)
        return norms + (shift - bias), shift

    def _knn(self, x, centroids, norms, nearest):
        """Search authoritative biased norms without changing global policy.

        The native entry uses ||x||^2 + y_norm2_j - 2 x.c_j and the same
        norm-expansion kernels as a forced-BLAS plain search. Returns
        (distance (n, nearest), labels (n, nearest)), biased distances plus
        the shift. Wide searches retain their per-call centroid block.
        """
        n = len(x)
        distance = np.empty((n, nearest), dtype="float32")
        labels = np.empty((n, nearest), dtype="int64")
        if n == 0:
            return distance, labels
        knn = getattr(faiss, "knn_L2sqr_with_norms", None)
        if knn is None:
            raise RuntimeError(
                "NumpyEmeansBalanced requires faiss.knn_L2sqr_with_norms; "
                "this Faiss build predates the per-call supplied-norm interface. "
                "Build Faiss from the matching source before using balanced NumPy search.")
        x = np.ascontiguousarray(x, dtype="float32")
        query_block = faiss.cvar.distance_compute_blas_query_bs
        database_block = faiss.cvar.distance_compute_blas_database_bs
        if n >= _WIDE_SEARCH_ROWS:
            database_block = max(
                database_block, len(centroids) // _DATABASE_BLOCK_DIVISOR)
        knn(
            faiss.swig_ptr(x), faiss.swig_ptr(centroids),
            self.d, n, len(centroids), nearest,
            faiss.swig_ptr(distance), faiss.swig_ptr(labels),
            faiss.swig_ptr(norms), query_block, database_block,
        )
        return distance, labels

    def _check_biased_search(self, x, centroids, labels, plain, rows=4):
        """Raise if Faiss returned plain distances, i.e. ignored the norms.

        With the norms honoured, ``plain`` (the returned distance minus the
        shift, plus b) is ||x - c||^2 up to rounding of the norm expansion.
        """
        x4 = x[:rows].astype("float64")
        c4 = centroids[labels[:rows]].astype("float64")
        direct = ((x4 - c4) ** 2).sum(1)
        scale = (x4 ** 2).sum(1) + (c4 ** 2).sum(1) + float(np.abs(self.bias).max())
        gap = np.abs(plain[:rows] - direct)
        if (gap > 1e-3 * scale + 1e-6).any():
            raise RuntimeError(
                "faiss.knn_L2sqr ignored the precomputed norms that carry the "
                "balancing bias (max gap %g); this Faiss build dispatches "
                "differently and the biased assignment would be wrong"
                % float(gap.max()))

    def _assign_batch(self, rows, centroids, norms, shift, bias, nearest):
        """Biased search of one batch, in assignment chunks.

        Returns (distance (n, nearest), labels (n, nearest)): biased
        distances plus the shift, ties to the lower label.
        """
        n = len(rows)
        distance = np.empty((n, nearest), dtype="float32")
        labels = np.empty((n, nearest), dtype="int64")
        chunk = self.recipe["assignment_chunk_size"]
        for begin in range(0, n, chunk):
            end = min(begin + chunk, n)
            distance[begin:end], labels[begin:end] = self._knn(
                rows[begin:end], centroids, norms, nearest)
        if n and labels[0, 0] >= 0:
            plain = distance[:, 0] - (shift - bias[labels[:, 0]])
            self._check_biased_search(rows, centroids, labels[:, 0], plain)
        if nearest == 2:
            _order_ties(distance, labels)
        return distance, labels

    # --------------------------------------------------------------- step

    def _train_step(self, rows, step):
        """One complete FP32 training or polish batch."""
        timings = self.timings
        t0 = time.perf_counter()
        training, scale, alpha = self._schedule(step)
        k, n = self.k, len(rows)
        bias = self.bias.copy()
        centroids = self._centroids
        norms, shift = self._biased_norms(centroids, bias)
        capping = self._cap_active(training)
        global_batch = self._logical_batch_size()
        cap = _cap_rows(global_batch, k, self.cap_factor * self.recipe["upper_factor"], scale, self.cap_anneal) if capping else global_batch
        capping = capping and cap < global_batch
        lazy = (capping and self._over_fraction is not None
                and self._over_fraction < _LAZY_RUNNER_UP_FRACTION)
        nearest = 2 if capping and not lazy else 1
        top_d, top_l = self._assign_batch(rows, centroids, norms, shift, bias, nearest)
        if capping:
            if lazy:
                top_d, top_l = self._runner_up(rows, top_d[:, 0], top_l[:, 0], cap,
                                               centroids, norms)
            over = self._cap_counts(top_l[:, 0])[top_l[:, 0]] > cap
            self._over_fraction = self._cap_fraction(over)
        t1 = time.perf_counter()
        timings["assign"] += t1 - t0
        if capping:
            codes, dist = self._cap_rounds_step(rows, top_d, top_l, cap, centroids, norms)
        else:
            codes, dist = top_l[:, 0], top_d[:, 0]
        t2 = time.perf_counter()
        timings["cap"] += t2 - t1
        # Statistics from the capped codes, against the centroids the
        # assignment used; distances without the bias.
        true_dist = dist - (shift - bias[codes])
        objective = true_dist.sum(dtype="float64")
        if training:
            stats = self._batch_stats
            stats.fill(0)
            if stats.dtype == np.float32:
                faiss.accumulate_cluster_sums(
                    self.d, n, k, *map(faiss.swig_ptr, (rows, codes, stats)))
            else:
                _add_rows_at(stats[:, :-1], codes, rows)
                stats[:, -1] = np.bincount(codes, minlength=k)
            counts = stats[:, -1]
        else:
            counts = np.bincount(codes, minlength=k)
            if not _wide_statistics(self._logical_batch_size()):
                counts = counts.astype("float32")
        t3 = time.perf_counter()
        timings["stats"] += t3 - t2
        stats, counts, complete_objective = self._complete_balanced_statistics(
            stats if training else None, counts, objective)
        self._commit_batch(None, stats[:, :-1] if training else None, counts,
                           objective, alpha, 1.0 - alpha, alpha == 1,
                           (training, scale, step, complete_objective / global_batch, t3))
        return codes

    def _complete_balanced_statistics(self, stats, counts, objective):
        return stats, counts, objective

    def _cap_counts(self, codes):
        return np.bincount(codes, minlength=self.k)

    def _cap_fraction(self, over):
        return float(over.mean())

    def _row_count(self, count):
        return count

    def _before_update(self, counts, context):
        training, scale, step, batch_mean, t3 = context
        if (training and self._unused_threshold > 0
                and (step + 1) % _CHECK_UNUSED_EVERY == 0):
            self._revive_step(None)
        t4 = time.perf_counter()
        self.timings["revival"] += t4 - t3
        self._bias_step(counts, batch_mean, scale, training)
        t5 = time.perf_counter()
        self.timings["bias"] += t5 - t4
        return training, t5

    def _revive_step(self, state):
        self._revive()

    def _apply_batch_statistics(self, ids, sums, counts, objective, alpha, decay, replace, context):
        self._objective += objective
        self._pass_counts += counts
        if context[0]:
            self._ema_step(sums, counts, alpha)
        self.timings["update"] += time.perf_counter() - context[-1]

    def _runner_up(self, rows, dist, codes, cap, centroids, norms):
        """Best and runner-up for the rows of over-full clusters only.

        From a top-1 search of the batch, the rows whose cluster holds more
        than ``cap`` rows are searched again with two neighbors, and both
        their best and runner-up are taken from that search (one evaluation).
        If that moves a row into another over-full cluster, that cluster's
        rows are searched too, until every row of an over-full cluster has its
        runner-up. Returns (n, 2) distances and labels; the other rows' second
        column repeats their first (the first pass never moves them).
        """
        top_d = np.repeat(dist[:, None], 2, axis=1)
        top_l = np.repeat(codes[:, None], 2, axis=1)
        known = np.zeros(len(codes), dtype=bool)
        while True:
            first = top_l[:, 0]
            need = np.flatnonzero((self._cap_counts(first)[first] > cap) & ~known)
            needed = self._row_count(len(need))
            if not needed:
                return top_d, top_l
            d2, l2 = self._knn(rows[need], centroids, norms, 2)
            _order_ties(d2, l2)
            top_d[need], top_l[need] = d2, l2
            known[need] = True
            self.cap_stats["second_rows"] += needed

    def _ema_step(self, sums, counts, alpha):
        """Algorithm 1, line 8, in place: NumpyEmeans' update without temporaries.

        N_j <- (1 - alpha) N_j + alpha n_j, and for occupied clusters
        c_j <- (1 - w_j) c_j + (alpha / N_j') s_j with w_j = alpha n_j / N_j',
        the same algebra as ``_apply_statistics`` (c_j + w_j (s_j / n_j - c_j)),
        in three passes over the (k, d) table with no (k, d) allocation (the
        batch sums are scaled in place: they are not read again). Empty
        clusters keep their positions. A step of one replaces the occupied
        centroids by their batch means.
        """
        usage = self._usage
        touched = counts > 0
        if alpha == 1:
            usage[touched] = counts[touched]
            self._centroids[touched] = sums[touched] / counts[touched, None]
            self._invalidate_readout()
            return
        usage *= np.float32(1 - alpha)
        mass = usage + np.float32(alpha) * counts  # (k,)
        if _wide_statistics(self._logical_batch_size()):
            # Normalize exact raw S/N before rounding the FP32 learned state.
            weight = np.where(touched, np.float32(alpha) * counts / np.where(touched, mass, 1), 0).astype("float32")
            mean = (sums / np.where(touched, counts, 1)[:, None]).astype("float32")
            np.multiply(self._centroids, (1 - weight)[:, None], out=self._centroids)
            np.multiply(mean, weight[:, None], out=mean)
            np.add(self._centroids, mean, out=self._centroids)
            usage[touched] = mass[touched]
            self._invalidate_readout()
            return
        scale = np.where(touched, np.float32(alpha) / np.where(touched, mass, 1), 0)
        keep = (1 - counts * scale).astype("float32")  # 1 - w_j; 1 for empty clusters
        np.multiply(self._centroids, keep[:, None], out=self._centroids)
        np.multiply(sums, scale.astype("float32")[:, None], out=sums)
        np.add(self._centroids, sums, out=self._centroids)
        usage[touched] = mass[touched]
        self._invalidate_readout()

    def _cap_rounds_step(self, rows, top_d, top_l, cap, centroids, norms):
        """The one-pass cap, then up to ``cap_rounds`` masked repair rounds.

        ``top_d``, ``top_l`` (n, 2) are every row's best and runner-up (a
        top-2 search costs 2-14% more than a top-1 one on CPU, less than a
        second search of the rows of over-full clusters).
        """
        n = len(rows)
        dist, second_d = top_d[:, 0], top_d[:, 1]
        codes, moved, _, total = self._select_cap_rows("first", top_l[:, 0], second_d - dist,
                                                       None, cap, top_l[:, 1])
        dist = np.where(moved, second_d, dist)
        # The score at the current cluster with the row norm dropped, which
        # ranks the arrivals. Only arrivals are ever ranked by
        # it (a cluster's own rows are within the cap after the first pass),
        # so the row norms are computed for the moved rows only.
        score = np.zeros(n, dtype="float32")
        ids = np.flatnonzero(moved)
        score[ids] = second_d[ids] - self._row_norms(rows[ids])
        arrived = moved
        stats = self.cap_stats
        stats["steps"] += 1
        stats["moved"] += len(ids) if total is None else int(total)
        t = time.perf_counter()
        for round_ in range(self.cap_rounds):
            _, evict, full, total = self._select_cap_rows("round", codes, score, arrived, cap, round_=round_)
            ids = np.flatnonzero(evict)
            moved_count = len(ids) if total is None else int(total)
            if moved_count == 0:
                break
            stats["rounds"] += 1
            stats["evicted"] += moved_count
            if len(ids) == 0:
                continue
            sub = rows[ids]
            d1, l1 = self._masked_search(sub, centroids, norms, full)
            codes[ids] = l1
            dist[ids] = d1
            score[ids] = d1 - self._row_norms(sub)
            arrived[ids] = True
        if self.cap_rounds and self._cap_counts(codes).max() > cap:
            stats["left_over"] += 1
        self.timings["repair"] += time.perf_counter() - t
        return codes, dist

    def _select_cap_rows(self, phase, codes, values, arrived, cap, second=None, *, round_=0):
        if phase == "first":
            updated, moved = cap_first_pass(codes, values, second, cap, self.k)
            return updated, moved, None, None
        evicted, full = cap_round_evict(codes, arrived, values, cap, self.k)
        return codes, evicted, full, None

    def _masked_search(self, rows, centroids, norms, full):
        """Nearest cluster (bias included) among those not ``full``, per row.

        Either the full clusters' norms are set to +inf (Faiss's heap
        neutral is the largest float, so +inf is never admitted), or, when the
        rows are many and enough clusters are full that skipping them pays
        for the copy, the search runs on the open clusters only. Same argmin,
        ties to the lower index either way. Returns (distances, labels).
        """
        n_full = int(full.sum())
        if len(rows) * n_full > _COMPACT_RATIO * (self.k - n_full):
            open_ids = np.flatnonzero(~full)
            d1, l1 = self._knn(rows, np.ascontiguousarray(centroids[open_ids]),
                               np.ascontiguousarray(norms[open_ids]), 1)
            return d1[:, 0], open_ids[l1[:, 0]]
        d1, l1 = self._knn(rows, centroids, np.where(full, np.float32(np.inf), norms), 1)
        return d1[:, 0], l1[:, 0]

    def _row_norms(self, rows):
        out = np.empty(len(rows), dtype="float32")
        if len(rows):
            rows = np.ascontiguousarray(rows, dtype="float32")
            faiss.fvec_norms_L2sqr(
                faiss.swig_ptr(out), faiss.swig_ptr(rows), self.d, len(rows))
        return out

    # -------------------------------------------------------- bias, revival

    def _bias_step(self, counts, batch_mean, scale, training):
        batch_mean = np.float32(batch_mean)
        if self._distance_scale is None:
            self._distance_scale = batch_mean
        else:
            self._distance_scale = np.float32(
                self._distance_scale * np.float32(1 - _DISTANCE_SCALE_RATE)
                + batch_mean * np.float32(_DISTANCE_SCALE_RATE))
        u = self.u if training else self.recipe["polish_u"]
        eta = u * float(self._distance_scale) * scale
        _band_step(self._lam, self._mu, self.bias, counts, eta, self.recipe["lower_factor"], self.recipe["upper_factor"],
                   wide=_wide_statistics(self._logical_batch_size()))

    def _revival_plan(self, fixed=False):
        usage = self._usage
        dead = usage < _numpy_unused_threshold(usage, self.k, self._unused_threshold)
        if not dead.any():
            return None
        if self.inplace_quantile is not None:
            inplace, reference = _select_inplace(dead, self.bias, self.inplace_quantile)
            mean = usage.mean()
            weights = np.where(inplace, mean, usage)
            rest = dead & ~inplace
        else:
            inplace = reference = mean = None
            weights, rest = usage, dead
        source, target = (_largest_donors(weights, rest, dead) if self.donor_rule == "largest"
                          else self._draw_donors(weights, rest))
        return dict(inplace=inplace, reference=reference, mean=mean, weights=weights,
                    source=source, target=target, count=0 if source is None else len(source))

    def _apply_revival_plan(self, plan, fixed=False):
        if plan is None:
            return
        inplace = plan["inplace"]
        if inplace is not None and inplace.any():
            reference = plan["reference"]
            self._usage[inplace] = plan["mean"]
            self._lam[inplace] = max(-reference, 0)
            self._mu[inplace] = max(reference, 0)
            self.bias[inplace] = reference
            self.n_inplace += int(inplace.sum())
        source, target = plan["source"], plan["target"]
        if source is None:
            return
        donor, child = _split_rows(self._centroids[source], self.split_eps)
        half = self._usage[source] / np.float32(2)
        self._centroids[source], self._centroids[target] = donor, child
        self._usage[source], self._usage[target] = half, half
        for state in (self.bias, self._lam, self._mu):
            state[target] = state[source]
        self.n_splits += len(source)

    def _revive(self):
        self._apply_revival_plan(self._revival_plan())

    def _draw_donors(self, weights, receivers):
        """Donors drawn in proportion to ``weights``, without replacement.

        Gumbel-top-k over log-weights, from the model's split stream; the
        receivers are the first ones in index order.
        """
        donors = (~receivers) & (weights > 0)
        nsplit = min(int(receivers.sum()), int(donors.sum()))
        if nsplit == 0:
            return None, None
        uniform = np.maximum(
            self._split_rng.random_sample(self.k), np.finfo("float64").tiny)
        keys = np.full(self.k, -np.inf)
        keys[donors] = np.log(weights[donors]) - np.log(-np.log(uniform[donors]))
        source = np.argsort(keys, kind="stable")[-nsplit:][::-1]
        target = np.flatnonzero(receivers)[:nsplit]
        return source, target

    # ------------------------------------------------------------ training

    def begin(self, global_n, init_centroids):
        if self.perfect_balance and not self._perfect_train:
            raise ValueError(
                "perfect_balance=True needs train(): batches supplied through "
                "begin / step_batch are never all seen together; call "
                "exact_balance(x) after training instead")
        return super().begin(global_n, init_centroids)

    def _train_rows(self, x, init_centroids=None):
        """Train, then with ``perfect_balance`` balance the training rows exactly."""
        self._perfect_train = True
        try:
            centroids, labels = super()._train_rows(x, init_centroids)
        finally:
            self._perfect_train = False
        if self.perfect_balance:
            labels = self.exact_balance(x, labels)[1]
            self.assignments = labels
        return centroids, labels

    def _prepare_resident(self, x):
        assignments = np.full(len(x), -1, dtype="int64") if self.capture_assignments else None
        return dict(assignments=assignments)

    def _begin_resident_epoch(self, x, epoch, rows, state):
        state["last"] = epoch == len(self.recipe["epoch_rows"]) - 1
        return np.random.RandomState(_epoch_seed(self.seed, epoch)).permutation(len(x))

    def _execute_resident_batch(self, x, batch, position, state):
        codes = self.step_batch(x[batch])
        if state["assignments"] is not None and state["last"]:
            state["assignments"][batch] = codes

    def _finish_resident(self, x, order, rows, state):
        if state["assignments"] is not None and rows < len(x):
            tail = order[rows:]
            _, state["assignments"][tail] = self._assign_biased(x[tail], self._centroids)


    def _validate_row_batch(self, n):
        _check_balanced_batch(self, n)

    def _execute_row_batch(self, rows):
        codes = self._train_step(rows, self._step)
        self._finish_step(self._logical_batch_size())
        return codes


    def _validate_epoch(self):
        if self._step:
            _check_balanced_epoch(self)

    def _complete_epoch(self, stat, epoch):
        stat["ninplace"] = self.n_inplace - self._inplace_before
        stat["phase"] = "train" if epoch < self.train_epochs else "polish"

    def _report_epoch(self, stat, epoch):
        super()._report_epoch(stat, epoch)
        self._say("    %s pass, imbalance %.4f, %d splits, %d in place"
                  % (stat["phase"], stat["imbalance_factor"], stat["nsplit"], stat["ninplace"]))

    def accumulate(self, x):
        raise NotImplementedError(
            "NumpyEmeansBalanced needs whole row batches for the capacity cap; use step_batch()")

    def update(self, stats):
        raise NotImplementedError(
            "NumpyEmeansBalanced needs whole row batches for the capacity cap; use step_batch()")

    def _final_centroid_values(self):
        return np.ascontiguousarray(self._centroids, dtype="float32").copy()


    # ------------------------------------------------------------ queries

    def _assign_biased(self, x, centroids):
        """True squared distances and biased labels (the deployed routing)."""
        x = np.ascontiguousarray(x, dtype="float32")
        norms, shift = self._biased_norms(centroids, self.bias)
        distance = np.empty(len(x), dtype="float32")
        labels = np.empty(len(x), dtype="int64")
        chunk = self._get_assignment_chunk_size()
        for begin in range(0, len(x), chunk):
            end = min(begin + chunk, len(x))
            d1, l1 = self._knn(x[begin:end], centroids, norms, 1)
            l1 = l1[:, 0]
            d1 = d1[:, 0] - (shift - self.bias[l1])
            if end > begin:
                self._check_biased_search(x[begin:end], centroids, l1, d1)
            distance[begin:end] = np.maximum(d1, 0)
            labels[begin:end] = l1
        return distance, labels

    def assign(self, x, biased=True):
        """Distances and labels with the bias (deployed routing) or without.

        Distances are the true squared distances to the chosen centroids
        (bias not included). ``biased=False`` is NumpyEmeans' nearest-centroid
        assignment.
        """
        if self._failed:
            raise RuntimeError("create a new object after execution failure")
        if not biased or self.bias is None:
            return super().assign(x)
        return self._assign_biased(x, self.centroids)

    def exact_balance(self, x, labels=None, **kwargs):
        """Exactly balanced labels: every cluster gets floor(n / k) or ceil(n / k) rows of x.

        A post-processing step after training (module ``e_means_balanced_perfect_numpy``):
        each row moves among its m nearest centroids under the bias, by an
        auction whose prices start at -bias, and the few rows the auction
        cannot place go greedily to the nearest clusters with room.
        ``labels`` are the biased labels of x when already known (from
        ``assign``, or from ``train`` when it labelled every row); otherwise
        one ``assign`` computes them. Keyword arguments go to that module's
        ``exact_balance``. Returns (distances, labels): the true squared
        distances and the balanced labels, a partition of these rows only
        (keep using ``assign`` and the trained bias for new rows).
        ``exact_balance_stats`` keeps the step's statistics.
        """
        from .e_means_balanced_perfect_numpy import exact_balance

        if self.bias is None:
            raise RuntimeError("exact_balance needs a trained model")
        if labels is None:
            labels = self.assign(x)[1]
        distances, labels, self.exact_balance_stats = exact_balance(
            x, self.centroids, self.bias, anchors=labels, **kwargs)
        return distances, labels

    def _report_header(self):
        super()._report_header()
        recipe = self.recipe
        self._say("  Balanced: u %g, %d + %d passes, cap %s, revival %s, %s donor"
                  % (recipe["u"], recipe["train_epochs"], recipe["polish_epochs"],
                     "off" if recipe["cap_mode"] is None else "%s x%g (%s)" % (
                         recipe["cap_mode"], recipe["cap_factor"], recipe["cap_phase"]),
                     recipe["revival"], recipe["donor_rule"]))
