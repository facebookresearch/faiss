# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared recipes and lifecycle for E-means implementations.

Algorithm 1 and equations below refer to "E-Means: Scaling Laws for Mini-Batch
K-Means": https://arxiv.org/abs/2611.09501
"""

import math
import time

import numpy as np

# Epsilon in Equation 5: the cosine schedule's minimum step / initial step.
_ALPHA_MIN_FACTOR = 0.1

# Number of logical batch updates between revival checks (Algorithm 1, line 9).
_CHECK_UNUSED_EVERY = 5

# Above this complete floating contribution, accumulate sums/counts in FP64.
_FLOAT32_COUNT_LIMIT = 2**24

# Initial EMA mass N_j (Algorithm 1, line 1); c_j represents S_j / N_j.
# This implementation uses 2**-16; the paper initializes N_j to 1e-10.
_INIT_USAGE = 2.0**-16

# Revival threshold tau: revive N_j < tau * mean(N) (Algorithm 1, line 9).
_UNUSED_THRESHOLD = 0.1

# Removal threshold tau_R for unused_threshold=None: c_j may move if its
# removal cost R_j, the EMA of d2 - d1 over its rows, is below tau_R * median(R)
# or zero.
_REMOVAL_THRESHOLD = 0.3

# A (donor l, candidate j) pair moves only if the donor's split gain, Oja's
# _SPLIT_GAIN * |U_l| = (2/pi)|U_l|, exceeds the candidate's removal cost R_j
# (a candidate with R_j <= 0 always moves). Without it, every candidate moved:
# two centroids sharing one cluster each look free to remove (the other takes
# its rows), both left together, and the cluster was orphaned.
_SPLIT_GAIN = 2.0 / math.pi

# In classes with mass-based revival, unused_threshold=None (the default) turns
# revival off at or below this dimension and uses _UNUSED_THRESHOLD above it.
# On 2-D data, reviving dead clusters by mass costs held-out error: on the
# foursquare and geonames corpora, switching it off lowered the median held-out
# error by 7-10% (36 paired runs, 3 passes). By d=3 and d=14 it made no
# difference.
_NO_REVIVAL_MAX_D = 2

# batch_law="auto" (the default) picks the quality law at or below this
# dimension and the throughput law above it. At 3 passes, the throughput
# batch makes 8 times fewer updates. At d <= 16 that cost E-means 11-20
# percentage points of wins against Lloyd's algorithm at 25 iterations, and
# 0-6 points above (30,000 synthetic configurations, n in [1e5, 1e6], K in
# [10, 1e4]).
_AUTO_QUALITY_MAX_D = 16

# Batch law B = C_B * k**b_k * n**b_n * T**b_T (Section 4, Equation 7).
# Tuples contain (C_B, b_k, b_n, b_T), with T = nepochs. Quality uses one
# eighth of the throughput coefficient before power-of-two rounding and batch
# caps.
# These shipped fits used full passes with 100K-100M training rows from 23
# datasets, at the step law below; their coefficient values differ from
# those reported in the paper's Table 2.
_BATCH_LAWS = {
    "throughput": (0.014486, -0.023788, 1.028066, 0.900220),
    "quality": (0.00181075, -0.023788, 1.028066, 0.900220),
}

# Step law alpha0 = C_alpha * k**a_k * B**a_B * n**a_n * T**a_T (Equation 6).
# Tuple order is (C_alpha, a_k, a_B, a_n, a_T); B is the resolved batch size.
# This shipped fit used full passes with 100K-100M training rows from 23
# datasets, with the 0.1 floor in _ALPHA_MIN_FACTOR. Its coefficients also
# differ from Table 2. _step_law clamps the result to [1e-4, 1].
_ALPHA_LAW = (1.1171, -0.5596, 0.9644, -0.4310, -0.1379)


def _wide_statistics(batch_size):
    """Choose accumulation width before any chunk of a logical batch."""
    return batch_size > _FLOAT32_COUNT_LIMIT


def _round_power_of_two(value):
    """Round a positive value to the nearest power of two."""
    if value <= 1:
        return 1
    low = 2 ** int(math.floor(math.log2(value)))
    high = 2 * low
    return low if value / low < high / value else high


def _step_law(n, k, nepochs, batch_size):
    """Initial EMA step coupled to a batch size by the fitted step law."""
    coefficient, k_exp, batch_exp, n_exp, iter_exp = _ALPHA_LAW
    alpha0 = (
        coefficient
        * k**k_exp
        * batch_size**batch_exp
        * n**n_exp
        * nepochs**iter_exp
    )
    return min(max(alpha0, 1e-4), 1.0)


def _resolve_batch_law(batch_law, d):
    """Resolve ``batch_law="auto"`` to a fitted law, returning (law, reason).

    Any other value is returned unchanged (an unknown name fails in
    ``_resolve_recipe``).
    """
    if batch_law != "auto":
        return batch_law, "requested"
    if d <= _AUTO_QUALITY_MAX_D:
        return "quality", "d <= %d" % _AUTO_QUALITY_MAX_D
    return "throughput", "d > %d" % _AUTO_QUALITY_MAX_D


def _compact_label_dtype(k):
    """Smallest signed integer type for labels below k and the sentinels -1, -2."""
    return np.int8 if k <= 127 else np.int16 if k <= 32767 else np.int32


def _resolve_unused_threshold(unused_threshold, d):
    """Revival threshold tau for a run, picked from ``d`` if ``None``."""
    if unused_threshold is None:
        return 0.0 if d <= _NO_REVIVAL_MAX_D else _UNUSED_THRESHOLD
    unused_threshold = float(unused_threshold)
    if not unused_threshold >= 0:
        raise ValueError("unused_threshold must be >= 0 (0 disables revival)")
    return unused_threshold


def _divisibility_error(recipe, n, batch, processes):
    """The error raised when a multi-process run cannot split its batches.

    Names the batch law that chose the batch (an automatic choice can pick the
    small quality batch at low dimension) and how to make it divisible.
    """
    law = recipe.get("batch_law")
    if law is None:
        source = "the given batch_size"
    elif recipe.get("batch_law_requested") == "auto":
        source = 'batch_law="auto", which chose the %s law because %s' % (
            law, recipe.get("batch_law_reason"))
    else:
        source = 'batch_law="%s"' % law
    return ValueError(
        "the global batch (%d rows, from %s), the global row count (%d) and "
        "every epoch's rows (%s) must be divisible by the %d processes. Pass "
        'batch_law="throughput", or a batch_size divisible by %d.'
        % (batch, source, n, list(recipe["epoch_rows"]), processes, processes))


def _resolve_recipe(n, k, nepochs, batch_law, batch_size, alpha0):
    """Resolve the recipe's statistical batch size B and initial EMA step.

    The batch comes from ``batch_law`` unless ``batch_size`` is given. The
    step comes from the step law at that batch unless ``alpha0`` is given too.
    """
    if batch_size is None:
        coefficient, k_exp, n_exp, iter_exp = _BATCH_LAWS[batch_law]
        raw_batch = coefficient * k**k_exp * n**n_exp * nepochs**iter_exp
        batch_size = _round_power_of_two(raw_batch)
        # These intentionally differ: they reproduce the two fitted recipes.
        if batch_law == "throughput":
            batch_size = min(batch_size, _round_power_of_two(n / 2))
        else:
            batch_size = min(batch_size, n // 2)
        batch_size = max(1, min(batch_size, n))
    else:
        batch_size = min(int(batch_size), n)
    if alpha0 is None:
        alpha0 = _step_law(n, k, nepochs, batch_size)
    return batch_size, float(alpha0)


def _epoch_rows(n, nepochs):
    """Whole passes, a rounded fractional prefix, then moving closing.

    Round the fractional row count with Python's ties-to-even convention.
    Below one pass, only that prefix contributes to closing means.
    """
    whole = math.floor(nepochs)
    remainder = int(round((nepochs - whole) * n))
    if whole == 0:
        return [remainder]
    return [n] * (whole - 1) + ([remainder] if remainder else []) + [n]


def _twin_reassign(order, labels, rows_of, centroids, moved_at, key, target, source, born, stale, span, chunk):
    """The twin reassignment of ``Emeans._close_split_centroids`` on host arrays, in place on ``labels``."""
    for begin in range(0, len(order), chunk):
        index = order[begin:begin + chunk]
        rank, label = np.arange(begin, begin + len(index)), labels[index]
        split = np.minimum(np.searchsorted(key, label * span + rank, side="right"), len(key) - 1)
        child = target[split]
        twin = ~stale[index] & (source[split] == label) & (born[split] > rank) & (moved_at[child] == born[split])
        own, child, rows = label[twin], child[twin], rows_of(index[twin])
        # FP32 differences, squared and summed in FP64; ties to the lower index.
        near_own = np.square((rows - centroids[own]).astype("float64")).sum(axis=1)
        near_child = np.square((rows - centroids[child]).astype("float64")).sum(axis=1)
        labels[index[twin]] = np.where((near_child < near_own) | ((near_child == near_own) & (child < own)), child, own)


def _epoch_seed(seed, iteration):
    """Derive one reproducible permutation seed without ambient RNG state.

    A pass must not replay the initialization draw, which uses the same stream
    seeded with ``seed``. When the pass seed equals ``seed`` (modulo 2**32;
    at pass 0 only for seeds 0 and 2**31), it moves by the golden-ratio constant.
    """
    s = (seed * 1000003 + iteration) % 2**32
    if s == seed % 2**32:
        s = (s + 0x9E3779B9) % 2**32
    return s


def _scheduled_alpha(alpha0, step, total_steps):
    """Cosine-anneal an EMA step towards one tenth of its initial value."""
    fraction = min(step, total_steps) / max(1, total_steps)
    cosine = 0.5 * (1.0 + math.cos(math.pi * fraction))
    return alpha0 * (_ALPHA_MIN_FACTOR + (1.0 - _ALPHA_MIN_FACTOR) * cosine)


_CITATION = ("This is e-means. If you use our work or find it useful, please cite the e-means "
             "paper (Bessa et al., see faiss/contrib/e_means/README.md).")


def _format_passes(passes):
    """Format a number of passes for verbose output: 3.0 -> '3', 1.4 -> '1.4'."""
    return "%.4g" % passes


def _same_operation(method, implementation, receiver):
    """Check that a bound callback uses this function and receiver."""
    return (getattr(method, "__func__", None) is implementation
            and getattr(method, "__self__", None) is receiver)


class _EmeansBase:
    """Shared batch accounting and update orchestration."""

    _removal_revival = True
    _revival_before_update = False

    def _set_max_points_per_centroid(self, value):
        if value is not None:
            value = int(value)
            if value < 1:
                raise ValueError("max_points_per_centroid must be >= 1 or None")
        self.max_points_per_centroid = value

    def _training_subset(self, n):
        """Sorted row ids kept by max_points_per_centroid, or None for all."""
        if self.max_points_per_centroid is None:
            return None
        limit = self.max_points_per_centroid * self.k
        if n <= limit:
            return None
        if self.verbose:
            print(
                "WARNING clustering %d points to %d centroids: sampling %d "
                "points (max_points_per_centroid=%d)"
                % (n, self.k, limit, self.max_points_per_centroid)
            )
        # Generator.choice without shuffling draws a small subset without
        # permuting the whole input, and seed % 2**64 accepts every seed the
        # tensor model accepts (negative or above 2**32) without changing it.
        rng = np.random.default_rng(self.seed % 2**64)
        keep = rng.choice(n, limit, replace=False, shuffle=False)
        keep.sort()
        return keep

    def _invalidate_readout(self):
        if self.spherical:
            self._unit_generation += 1
            self._unit_version = None

    def _resolve_removal_revival(self):
        """Cost-based revival under the default threshold, if k > 1."""
        if self.unused_threshold is None and self._removal_revival and self.k > 1:
            self._unused_threshold = None

    def _keeps_removal_stats(self):
        """Whether to keep [U | R] and the axes: cost-based revival reads R and
        U, and every split is placed along the donor's axis from U."""
        return self._unused_threshold is None or self._unused_threshold > 0

    def _revive_unused(self, rng):
        source, target = self._choose_splits(rng)
        return 0 if source is None else self._apply_splits(source, target)

    def _choose_removal_splits(self, removal, usage, axis_norm):
        """Move centroids cheap to remove (R_j) to split the longest donors.

        Removal costs R_j are host float64; donor inputs N_j and |U_j|
        follow the donor-selection backend. Evaluate split gain in float64
        from the FP32 donor ranking norm; keep the existing pair order until
        the first unpaid pair. Nonpositive removal costs always pay.
        """
        candidates = np.flatnonzero(
            (removal <= 0) | (removal < _REMOVAL_THRESHOLD * np.median(removal)))
        if len(candidates) == 0:
            return None, None
        kept = candidates[np.argsort(removal[candidates], kind="stable")].astype("int64")
        donors = self._choose_removal_donors(kept, usage, axis_norm)
        n = min(len(kept), len(donors))
        donors, kept = donors[:n], kept[:n]
        gain = _SPLIT_GAIN * axis_norm[donors].astype("float32").astype("float64")
        pays = (removal[kept] <= 0) | (gain > removal[kept])
        n = int(np.cumprod(pays).sum())
        return (donors[:n], kept[:n]) if n else (None, None)

    def _choose_removal_donors(self, kept, usage, axis_norm):
        donors = usage > 0
        donors[kept] = False
        donors = np.flatnonzero(donors)
        return donors[np.argsort(-axis_norm[donors].astype("float32"), kind="stable")]

    def _require_running(self):
        if self._failed:
            raise RuntimeError(
                "create a new object after execution failure"
            )
        self._report_header_once()

    def _logical_batch_size(self):
        return min(
            self.recipe["batch_size"],
            self.recipe["epoch_rows"][self._epoch] - self._epoch_rows,
        )

    def _local_batch_size(self):
        return self._logical_batch_size()

    def _complete_statistics(self, accumulation):
        self._batch_stats[...] = accumulation
        return self._batch_stats

    def step_batch(self, rows):
        """Execute the next row batch and return owned labels at that step.

        Ordinary runs accept the prescribed final remainder. Balanced cap
        repair requires its complete recipe batch. Additive pending statistics
        cannot be implicitly consumed. Caller rows and labels remain caller-owned.
        """
        self._validate_step_rows(rows)
        try:
            rows = self._prepare_batch_rows(rows)
            return self._own_batch_labels(self._execute_row_batch(rows))
        except BaseException:
            self._failed = True
            self.assignments = None
            self._retire_batches(release=True)
            raise

    def _validate_step_rows(self, rows):
        self._validate_row_batch(len(rows))
        self._validate_batch_rows(rows)

    def _validate_row_batch(self, n):
        self._require_running()
        if self.recipe is None or self._centroids is None:
            raise RuntimeError("step_batch requires a running model initialized by begin")
        if self._epoch >= len(self.recipe["epoch_rows"]):
            raise RuntimeError("all prescribed epochs are complete; finalize the model")
        if self._epoch_rows >= self.recipe["epoch_rows"][self._epoch]:
            raise RuntimeError("call end_epoch before supplying another batch")
        if self._pending_stats is not None:
            raise ValueError("step_batch cannot consume pending additive statistics")
        if n != self._local_batch_size():
            raise ValueError("step_batch requires the next complete logical batch")

    def _retire_batches(self, *, release=False):
        pass

    def update(self, stats):
        """Apply one complete batch's statistics, then revive unused clusters.

        The caller supplies matching sums, counts, objective and row count
        for the recipe's next logical batch. Shapes, dtypes, values and
        sequencing are caller responsibilities. Cost-based revival also
        needs the removal statistics that only this model's ``accumulate``
        collects.
        """
        self._require_running()
        if self._unused_threshold is None and stats.get("removal") is not self._batch_removal:
            raise ValueError("unused_threshold=None needs statistics from this model's accumulate")
        expected_n = self._logical_batch_size()
        ids, sums, counts, objective = self._prepare_statistics(
            stats, expected_n
        )
        alpha = _scheduled_alpha(
            self.recipe["alpha0"], self._step, self.recipe["total_steps"]
        )
        try:
            self._commit_batch(
                ids, sums, counts, objective, alpha, 1.0 - alpha, alpha == 1,
            )
            self._finish_step(expected_n)
        except BaseException:
            self._failed = True
            self.assignments = None
            raise

    def _commit_batch(self, ids, sums, counts, objective, alpha, decay,
                      replace, context=None):
        """Commit collected statistics, retaining each algorithm's arithmetic."""
        context = self._before_update(counts, context)
        self._apply_batch_statistics(ids, sums, counts, objective, alpha, decay, replace, context)

    def _apply_batch_statistics(self, ids, sums, counts, objective, alpha, decay, replace, context):
        self._apply_statistics(ids, sums, counts, objective, alpha, decay, replace)

    def _before_update(self, counts, context):
        # Ordinary revival follows EMA in _finish_step. Balanced updates its
        # bias and revives against the assignment state before EMA instead.
        return context

    def _finish_step(self, expected_n):
        if not self._revival_before_update and (self._step + 1) % _CHECK_UNUSED_EVERY == 0:
            self._revive_unused(self._split_rng)
        self._invalidate_readout()
        self._step += 1
        self._epoch_steps += 1
        self._epoch_rows += expected_n
        self._pending_stats = None
        self._batch_accumulation = self._batch_objective = None
        self._batch_centroids = None

    def _run_epochs(self, x, state):
        """Resident orchestration shared by both arrays and both algorithms."""
        batch_size = self.recipe["batch_size"]
        try:
            for epoch, rows in enumerate(self.recipe["epoch_rows"]):
                order = self._begin_resident_epoch(x, epoch, rows, state)
                for position, begin in enumerate(range(0, rows, batch_size)):
                    batch = order[begin:min(begin + batch_size, rows)]
                    self._execute_resident_batch(x, batch, position, state)
                self.end_epoch()
            self._finish_resident(x, order, rows, state)
        finally:
            order = batch = None

    def _initialize_algorithm(self):
        pass

    def _start_algorithm_epoch(self):
        pass

    def _finish_algorithm(self):
        pass

    def _epoch_objective(self):
        return self._objective

    def _resolve_run_recipe(self, n):
        """Build ``self.recipe``, the resolved training plan for this run.

        ``begin`` turns constructor options and the dataset size into this
        dictionary. It records the statistical batch size B, initial EMA step
        alpha0, rows and update counts per epoch, and total updates. The shared
        lifecycle uses these to size each update, end epochs and anneal alpha.

        The recipe also records revival settings, the seed and execution
        metadata. Assignment chunks subdivide a statistical batch without
        changing its update schedule. Implementations add backend-specific
        fields, such as the device or represented dtype.

        ``batch_law="auto"`` is resolved here, from the dimension. The recipe
        records the resolved law and why, and the revival threshold the
        constructor resolved from ``unused_threshold`` and the dimension, or
        None for cost-based revival.
        """
        batch_law, batch_law_reason = _resolve_batch_law(
            self.batch_law, self.d
        )
        self._batch_law_resolved = batch_law
        batch_size, alpha0 = _resolve_recipe(
            n,
            self.k,
            self.nepochs,
            batch_law,
            self.batch_size,
            self.alpha0,
        )
        steps_per_pass = (n + batch_size - 1) // batch_size
        epoch_rows = _epoch_rows(n, self.nepochs)
        epoch_steps = [
            (rows + batch_size - 1) // batch_size for rows in epoch_rows
        ]
        batch_given = self.batch_size is not None
        alpha_given = self.alpha0 is not None
        self.recipe = {
            "name": (("manual" if alpha_given else "manual_batch")
                     if batch_given else "canonical_v1"),
            "batch_law": None if batch_given else batch_law,
            "batch_law_requested": None if batch_given else self.batch_law,
            "batch_law_reason": None if batch_given else batch_law_reason,
            "batch_size": batch_size,
            "batch_size_requested": (int(self.batch_size) if batch_given
                                     else None),
            "alpha0": alpha0,
            "alpha0_source": "given" if alpha_given else "step_law",
            "nepochs": self.nepochs,
            "steps_per_pass": steps_per_pass,
            "total_steps": sum(epoch_steps),
            "epoch_rows": epoch_rows,
            "epoch_steps": epoch_steps,
            "tail_policy": "keep",
            "alpha_min_factor": _ALPHA_MIN_FACTOR,
            "check_unused_every": _CHECK_UNUSED_EVERY,
            "unused_threshold": self._unused_threshold,
            "init_usage": _INIT_USAGE,
            "seed": self.seed,
            "backend": self._backend,
            "assignment_chunk_size": self._get_assignment_chunk_size(),
        }

    def _reports(self):
        """Whether this process prints verbose output (one rank per group)."""
        return self.verbose

    def _say(self, text):
        # Like faiss's printf, a closed stdout (e.g. piped into head) never
        # stops training: printing just stops for the rest of the run.
        if getattr(self, "_quiet", False):
            return
        try:
            print(text, flush=True)
        except (OSError, ValueError):  # broken pipe, or a closed file object
            self._quiet = True

    def _describe_assignment(self):
        recipe = self.recipe
        if recipe["backend"] == "faiss":
            return "faiss on CPU"
        backend = recipe.get("assignment_backend")
        name = {"native": "PyTorch", "triton": "Triton", "cute": "CuTe"}.get(backend, str(backend))
        representation = recipe.get("representation")
        return "%s%s on %s" % (name, " " + representation if representation else "",
                               recipe.get("device"))

    def _describe_parallel(self):
        """The devices and class of a multi-process run, or None."""
        return None

    def _report_header(self):
        recipe = self.recipe
        law = recipe["batch_law"]
        if law is None:
            extras = ["batch given"]
        elif recipe.get("batch_law_requested") == "auto":
            extras = ["%s batch law, auto for %s"
                      % (law, recipe["batch_law_reason"])]
        else:
            extras = ["%s batch law" % law]
        if self.spherical:
            extras.append("spherical")
        if "index_factory" in recipe:
            extras.append("IVF assignment, %d lists, %d probed"
                          % (self.nlist, recipe["nprobe"]))
        self._say(_CITATION)
        parallel = self._describe_parallel()
        if parallel:
            self._say(parallel)
        self._say(
            "Clustering %d points in %dD to %d clusters, %s epochs "
            "(batch %d, alpha0 %.3g, %s)"
            % (self._n, self.d, getattr(self, "global_k", self.k),
               _format_passes(sum(recipe["epoch_rows"]) / self._n),
               recipe["batch_size"], recipe["alpha0"], ", ".join(extras))
        )

    def _report_header_once(self):
        # After begin(), once subclasses have finished the recipe (sharded runs
        # re-derive it for the global k), and only for runs that really start.
        if getattr(self, "_header_due", False):
            self._header_due = False
            if self._reports():
                self._report_header()

    def _report_preprocessing(self, start, given_init, n):
        # Up to the start of the epoch clock, so no second is counted twice.
        self._say("  Preprocessing in %.2f s (%s; assignment: %s)" % (
            self._start_time - start,
            "initial centroids given" if given_init
            else "every row used as an initial centroid" if n == self.k
            else "random initialization from the data, seed %d" % self.seed,
            self._describe_assignment()))

    def _report_epoch(self, stat, epoch):
        recipe = self.recipe
        rows = recipe["epoch_rows"][epoch]
        partial = "" if rows == self._n else " (%d of %d rows)" % (rows, self._n)
        self._say(
            "  Epoch %s / %s%s, iteration %d / %d (%.2f s): "
            "objective=%g"
            % (_format_passes(sum(recipe["epoch_rows"][:epoch + 1]) / self._n),
               _format_passes(sum(recipe["epoch_rows"]) / self._n), partial,
               sum(recipe["epoch_steps"][:epoch + 1]), recipe["total_steps"],
               stat["time"], stat["obj"])
        )

    def end_epoch(self):
        """Finish one complete pass and record its moving-pass objective."""
        self._require_running()
        self._validate_epoch()
        rows = self.recipe["epoch_rows"][self._epoch]
        self._failed = True
        objective, count_square = self._epoch_totals()
        stat = {
            "obj": objective,
            "time": time.perf_counter() - self._start_time,
            "imbalance_factor": self.k * count_square / (rows * rows),
            "nsplit": self.n_splits - self._splits_before,
        }
        self._complete_epoch(stat, self._epoch)
        self.iteration_stats.append(stat)
        self._epoch += 1
        if self._epoch < len(self.recipe["epoch_rows"]):
            self._start_epoch()
        self._failed = False
        if self._reports():
            self._report_epoch(stat, self._epoch - 1)

    def _complete_epoch(self, stat, epoch):
        """Add algorithm-specific epoch fields before the single report."""
        pass

    def _validate_epoch(self):
        pass
