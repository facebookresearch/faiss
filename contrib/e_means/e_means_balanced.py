# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Balanced (auxiliary-loss-free) E-means on PyTorch tensors, CPU and CUDA.

Each centroid j carries a bias b_j, and a row goes to the centroid that
minimises ||x - c_j||^2 - b_j. After every batch the bias moves every cluster
toward an equal share of the batch, so the clusters come out balanced without
an extra loss term. The bias rides in the centroid norms the assignment
kernels already take (||c_j||^2 - b_j), so the Torch, Triton and CuTe kernels
of ``Emeans`` are reused unchanged.

The defaults are the recipe of the e-means paper's balanced variant: the
bias at rate u = 0.02, a capacity cap of twice the fair share with two repair
rounds, in training and in the polish, 15 training passes and 10 polish passes
at the quality batch law. Two rules complete it: in-place revival of dead
clusters whose bias is below the live median, and the polish's bias rate capped
at 0.02 (inactive at the default u).

The recipe math that does not depend on how rows are assigned (the bias step,
the cap's ranking, the in-place selection, the donor choice and the split) lives in
module-level functions on plain tensors. The NumPy class implements the same
definitions without importing PyTorch.
"""

import math
import json
import time
import sys
from functools import partial

import torch

from .base import _CHECK_UNUSED_EVERY, _epoch_seed, _wide_statistics
from .balanced_recipe import (
    _DISTANCE_SCALE_RATE, _POLISH_U_CAP, _SPLIT_EPS,
    _balanced_run_recipe, _balanced_schedule, _validate_balanced_options,
    _check_balanced_batch, _check_balanced_epoch,
    cosine_scale, cap_rows, resolve_balanced_recipe, split_epochs,
)
from .e_means_torch import Emeans, _torch_generator


_FIRST_PLAN_STEP = 5
_EXACT_ROUNDS_WORK = 2**38


def _get_balanced_cuda_helpers():
    try:
        from . import balanced_triton
    except ImportError as error:
        raise ImportError("Balanced CUDA training requires Triton (FusedCap/FusedBias/gather_rows)") from error
    return balanced_triton


def _device_workspace(model, device, *, batch_size=None, fused_cap=True):
    helpers = _get_balanced_cuda_helpers()

    recipe = model.recipe
    batch = recipe["batch_size"] if batch_size is None else batch_size
    if not 0 < batch <= torch.iinfo(torch.int32).max:
        raise ValueError("balanced device row positions require 0 < local batch <= INT32_MAX; got %d" % batch)
    steps = [model._schedule(s) for s in range(recipe["total_steps"])]
    table = torch.tensor([[s, a, 1.0 - a] for _, s, a, _ in steps], dtype=torch.float32,
                         device=device)
    caps = torch.tensor([min(c, recipe["batch_size"]) for _, _, _, c in steps], dtype=torch.int64, device=device)
    model._inplace_device = torch.zeros((), dtype=torch.int64, device=device)
    model._check_splits = torch.zeros((), dtype=torch.int64, device=device)
    step = torch.zeros(1, dtype=torch.int64, device=device)
    model._cap_plan = dict(first="pair", round=["pair"] * model.cap_rounds,
                           bucket=[0] * model.cap_rounds, second="labels")
    model._cap_plans = [(0, model._cap_plan)]
    return dict(
        rows=torch.empty((batch, model.d), dtype=model._input_dtype, device=device),
        row_norm=torch.empty(batch, dtype=torch.float32, device=device),
        codes=torch.empty(batch, dtype=torch.int64, device=device),
        dist=torch.empty(batch, dtype=torch.float32, device=device),
        second_d=torch.empty(batch, dtype=torch.float32, device=device),
        second_l=torch.empty(batch, dtype=torch.int32, device=device),
        fused=helpers.FusedCap(batch, model.k, device, recipe["total_steps"], step) if fused_cap else None,
        cap_stats=(None if fused_cap else torch.zeros(recipe["total_steps"], 6, dtype=torch.float64, device=device)),
        bias=helpers.FusedBias(batch, model.k, device, lower_factor=recipe["lower_factor"],
                               upper_factor=recipe["upper_factor"], logical_batch_size=recipe["batch_size"]),
        table=table, caps=caps[:, None],
        step=step,
        position=torch.zeros(1, dtype=torch.int64, device=device),
        index=torch.empty(batch, dtype=torch.int64, device=device),
    )


def _launch(model, source, batches, training, revive, state):
    if batches is not None:  # Resident: exactly the original fused gather/norm.
        helpers = _get_balanced_cuda_helpers()

        torch.index_select(batches, 0, state["position"], out=state["index"].unsqueeze(0))
        helpers.gather_rows(source, state["index"], state["rows"], state["row_norm"])
    row = state["table"].index_select(0, state["step"])[0]
    state["decay"] = row[2]
    cap = state["caps"].index_select(0, state["step"])[0]
    codes = model._train_step(state["rows"], training, row[0], row[1], cap, revive, state)
    state["position"].add_(1)
    state["step"].add_(1)
    return codes



__all__ = [
    "EmeansBalanced",
    "cosine_scale",
    "cap_rows",
    "cap_first_pass",
    "cap_round_evict",
    "band_step",
    "select_inplace",
    "draw_donors",
    "largest_donors",
    "split_rows",
    "resolve_balanced_recipe",
    "split_epochs",
    "select_inplace_fixed",
    "draw_donors_fixed",
    "largest_donors_fixed",
]


# Padded row counts for the repair rounds' masked assignment: powers of two
# from this size up, so a run compiles and binds a handful of shapes.
_REPAIR_MIN_ROWS = 1024

# Device path, chosen per epoch from the last steps' statistics (speed only;
# every choice gives the same decisions): rank with the pairwise kernels while
# the mean pairwise work per step (sum of squared candidate counts over the
# over-full clusters) stays below this, else radix-sort the batch. On H100 the
# two cost the same near 2**26 comparisons per step, at 32k and 262k rows.
_PAIR_WORK_LIMIT = 2**26
# Score the first evicted rows of a repair round with CuTe, as many as this
# quantile of the last steps' evicted counts (rounded up to 2^j or 1.5 * 2^j),
# when that is at least _BUCKET_MIN_ROWS; Triton scores the rest. Triton costs
# about 1.6-1.9x CuTe per row at 8k+ rows (and less below ~4k rows, where CuTe's
# floor is ~90 us), so the best quantile is about 1 - 1/1.8.
_BUCKET_QUANTILE = 0.5
_BUCKET_MIN_ROWS = 8192
# The first pass needs each moved row's runner-up. While the last steps moved
# more than this fraction of the batch on average, the assignment returns
# every row's runner-up label (about 10% dearer than the second distance alone
# with CuTe on H100, k = 16k-65k); below it, the assignment returns only the
# second distance and the moved rows' runner-ups are searched afterwards
# (Triton, about 1.8x CuTe per row). Late in training and in the polish the
# cap rarely moves a row, so this second way is the common one.
_LAZY_MOVED_FRACTION = 0.03


# --------------------------------------------------------------------------
# Recipe math on tensors; the NumPy class implements the same definitions.
# --------------------------------------------------------------------------

def _sortable(values):
    """int64 keys ordered like the FP32 ``values`` (NaN sorts last)."""
    bits = values.float().contiguous().view(torch.int32).long()  # (n,)
    # Negative floats: flip the magnitude bits so larger magnitude sorts lower.
    return torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits)


def _ranks_in_cluster(codes, key, k):
    """Sort rows by (cluster, key) stably, ties by position.

    ``key`` is a non-negative int64 below 2**34. Returns the visiting order,
    each sorted row's rank inside its cluster and the per-cluster counts.
    No host synchronization.
    """
    codes = codes.long()
    composite = codes * (1 << 34) + key  # (n,)
    order = torch.sort(composite, stable=True)[1]  # (n,)
    counts = torch.zeros(k, dtype=torch.int64, device=codes.device)
    counts.index_add_(0, codes, torch.ones_like(codes))
    start = torch.cumsum(counts, 0) - counts  # (k,)
    rank = torch.arange(len(codes), device=codes.device) - start[codes[order]]
    return order, rank, counts


def cap_first_pass(codes, margin, second, cap, k):
    """One-pass capacity cap: over-full clusters send their weakest rows to the runner-up.

    ``codes`` (n,) are the biased first choices, ``margin`` (n,) FP32 the
    biased runner-up score minus the best score and ``second`` (n,) the
    runner-up index. A cluster keeps its ``cap`` rows of largest margin (ties
    by lower batch position); the others take their runner-up. Returns the new
    codes (int64) and a bool mask of the moved rows. A runner-up may end above
    the cap; the repair rounds handle that. No host synchronization.
    """
    # Descending margin: negate the ordered key, offset into [0, 2**33).
    key = (1 << 31) - _sortable(margin)
    order, rank, _ = _ranks_in_cluster(codes, key, k)
    moved_sorted = rank >= cap
    codes = codes.long()
    new = torch.where(moved_sorted, second.long()[order], codes[order])
    out = torch.empty_like(codes).scatter_(0, order, new)
    moved = torch.zeros_like(moved_sorted).scatter_(0, order, moved_sorted)
    return out, moved


def cap_round_evict(codes, arrived, score, cap, k):
    """One repair round's eviction: which rows leave clusters above the cap.

    ``arrived`` (n,) bool marks rows that reached their cluster by a move;
    the cluster's own first-choice rows keep priority, then arrivals by lowest
    ``score`` (FP32, the kernel score at the current cluster, ties by lower
    batch position). Rows ranked at or past ``cap`` are evicted. Returns the
    eviction mask (n,) and the mask (k,) of full clusters (holding at least
    ``cap`` kept rows), which the evicted rows must avoid. No host
    synchronization.
    """
    key = arrived.long() * (1 << 33) + (_sortable(score) + (1 << 31))
    order, rank, counts = _ranks_in_cluster(codes, key, k)
    evict = torch.zeros(len(codes), dtype=torch.bool, device=codes.device)
    evict.scatter_(0, order, rank >= cap)
    return evict, counts >= cap


def band_step(lam, mu, bias, counts, eta, lower_factor=1.0, upper_factor=1.0, *, wide=False):
    """B.3 projected bias update with bounds lower*Q and upper*Q, in place.

    The default [1, 1] retains the existing equal-share arithmetic.
    ``eta`` is a float or a 0-dim tensor (u * D * schedule).
    """
    counts = counts.double() if wide else counts.float()
    share = counts.mean()
    if wide:
        lower_factor = torch.tensor(lower_factor, dtype=torch.float32, device=counts.device).double()
        upper_factor = torch.tensor(upper_factor, dtype=torch.float32, device=counts.device).double()
    # At [1, 1], hi == -lo, so lam/mu equal the exact-band update.
    lower = lower_factor * share
    upper = torch.where(share == 0, 0.0, upper_factor * share)
    hi = (counts - upper) / upper.clamp_min(1e-6)
    hi = torch.where(upper.isinf(), -1.0, hi)  # finite factor rounded beyond FP32
    lo = (lower - counts) / lower.clamp_min(1e-6)
    lam.add_(eta * hi.float()).clamp_(min=0.0)
    mu.add_(eta * lo.float()).clamp_(min=0.0)
    torch.sub(mu, lam, out=bias)


def select_inplace(dead, bias, quantile=0.5):
    """Split the dead clusters into in-place and split revivals.

    A dead cluster whose bias is below the live median (``quantile`` 0.5,
    the lower median as ``torch.median`` gives it) is revived in place.
    Returns (in-place mask, reference bias as a 0-dim tensor).
    """
    live = ~dead
    if bool(live.any()):
        values = bias[live]
        reference = values.kthvalue(int((len(values) - 1) * quantile) + 1).values
    else:
        reference = bias.new_zeros(())
    return dead & (bias < reference), reference


def draw_donors(weights, receivers, generator):
    """Donors drawn in proportion to ``weights``, without replacement.

    ``receivers`` (k,) bool marks the clusters to revive; they cannot donate.
    Gumbel-top-k over log-weights (the same distribution as
    ``torch.multinomial(replacement=False)``). The receivers are the first
    ones in index order. Returns (source, target) int64 tensors or
    (None, None) when nothing can be split.
    """
    w = weights.clone().clamp_(min=0.0)
    w[receivers] = 0.0
    nsplit = int(torch.minimum(receivers.sum(), (w > 0).sum()))
    if nsplit == 0:
        return None, None
    uniform = torch.rand(len(w), dtype=w.dtype, device=w.device, generator=generator)
    gumbel = -torch.log(-torch.log(uniform.clamp_min(torch.finfo(w.dtype).tiny)))
    keys = torch.where(w > 0, w.log() + gumbel, float("-inf"))
    source = torch.topk(keys, nsplit).indices
    target = receivers.nonzero().flatten()[:nsplit]
    return source, target


def _largest_keys(weights, receivers, dead):
    """Donor keys of the largest rule: the weight, -inf where a cluster cannot donate."""
    blocked = receivers if dead is None else receivers | dead
    w = torch.where(blocked, 0.0, weights.clamp(min=0.0))
    eligible = w > 0
    return torch.where(eligible, w, float("-inf")), eligible


def largest_donors(weights, receivers, dead=None):
    """Donors with the largest ``weights``, one receiver each, no draw.

    ``receivers`` (k,) bool marks the clusters to revive; they cannot
    donate, nor can the clusters in ``dead`` (every cluster found dead,
    including those revived in place). Each receiver, in index order, takes
    a distinct live donor, largest weight first, ties to the lower index.
    Returns (source, target) int64 tensors or (None, None) when nothing can
    be split.
    """
    keys, eligible = _largest_keys(weights, receivers, dead)
    nsplit = int(torch.minimum(receivers.sum(), eligible.sum()))
    if nsplit == 0:
        return None, None
    source = torch.sort(keys, descending=True, stable=True).indices[:nsplit]
    target = receivers.nonzero().flatten()[:nsplit]
    return source, target


def split_rows(rows, eps=_SPLIT_EPS):
    """faiss split_clusters' multiplicative split: (donor, child) rows."""
    sign = torch.ones(rows.shape[1], dtype=rows.dtype, device=rows.device)
    sign[1::2] = -1.0
    return rows * (1.0 - eps * sign), rows * (1.0 + eps * sign)


def select_inplace_fixed(dead, bias, quantile=0.5):
    """``select_inplace`` with fixed shapes and no host synchronization (CUDA graphs)."""
    live = (~dead).sum()
    ordered = torch.where(dead, float("inf"), bias).sort().values  # (k,) live ascending first
    index = ((live - 1).clamp(min=0).double() * quantile).floor().long()
    reference = torch.where(live > 0, ordered.gather(0, index.reshape(1))[0], 0.0)
    return dead & (bias < reference), reference


def draw_donors_fixed(weights, receivers, generator):
    """``draw_donors`` with fixed shapes: (source (k,), target (k,), count).

    The first ``count`` (a device int) entries of ``source`` and ``target``
    are the pairs ``draw_donors`` returns; the rest are other indices, in an
    order that keeps every write a permutation. No host synchronization.
    """
    w = torch.where(receivers, 0.0, weights.clamp(min=0.0))
    eligible = w > 0
    count = torch.minimum(receivers.sum(), eligible.sum())
    uniform = torch.rand(len(w), dtype=w.dtype, device=w.device, generator=generator)
    gumbel = -torch.log(-torch.log(uniform.clamp_min(torch.finfo(w.dtype).tiny)))
    keys = torch.where(eligible, w.log() + gumbel, float("-inf"))
    source = torch.sort(keys, descending=True).indices
    target = torch.sort(receivers.to(torch.int8), descending=True, stable=True).indices
    return source, target, count


def largest_donors_fixed(weights, receivers, dead=None):
    """``largest_donors`` with fixed shapes: (source (k,), target (k,), count).

    Same convention as ``draw_donors_fixed``: the first ``count`` entries
    are the pairs ``largest_donors`` returns. No host synchronization.
    """
    keys, eligible = _largest_keys(weights, receivers, dead)
    count = torch.minimum(receivers.sum(), eligible.sum())
    source = torch.sort(keys, descending=True, stable=True).indices
    target = torch.sort(receivers.to(torch.int8), descending=True, stable=True).indices
    return source, target, count


# --------------------------------------------------------------------------
# The tensor class.
# --------------------------------------------------------------------------

class EmeansBalanced(Emeans):
    """Balanced E-means on tensors: ``Emeans`` plus a per-centroid bias.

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
    cluster keeps its rows of largest biased margin over their runner-up
    (ties by batch position); the others move to their runner-up. Then
    ``cap_rounds`` repair rounds: clusters still over the cap evict their
    arrivals (own rows keep priority, then lowest kernel score
    ||c||^2 - b - 2 x.c), and the evicted rows are assigned again with every
    full cluster masked out. ``cap_mode=None`` turns the cap off.
    ``cap_phase`` is "both" (training and polish), "train" or "polish".

    ``cap_stats`` reports completed batches with an active cap phase and
    cap < B (``steps``), first-pass relocations (``moved``), and repair
    evictions (``evicted``). CUDA totals are read once when training returns.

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

    CUDA training requires Triton for the balanced operations, including with
    assignment_backend="native"; that option selects assignment only.
    On CUDA with 16-bit operands a step never waits for the GPU (the repair
    rounds read their row count on the device), and ``cuda_graphs=True``
    replays each kind of step (training, training with the revival check,
    polish) as one CUDA graph.

    Training returns the last pass's capped, biased labels; dropped tail rows
    take the final biased routing, and rows outside a training subset keep -1.

    ``assign(x, biased=True)`` returns the deployed routing (bias kept) and
    the true squared distances to the chosen centroids; ``biased=False`` is
    plain nearest-centroid assignment. ``bias`` holds b after training.
    Caller-driven training uses begin/step_batch/end_epoch/finalize with complete
    row batches; callers own loading, ordering and persistent label custody.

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
        centroid_chunk_size=4096,
        *,
        assignment_backend="auto",
        capture_assignments=True,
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
        cuda_graphs=True,
        max_points_per_centroid=None,
        spherical=False,
        perfect_balance=False,
    ):
        if perfect_balance and self._rows_split_across_processes:
            raise ValueError(
                "%s cannot use perfect_balance=True: each process holds only part "
                "of the rows; gather them on one process and call exact_balance(x)"
                % type(self).__name__)
        if spherical:
            raise ValueError("EmeansBalanced supports Euclidean clustering only")
        train_epochs, polish_epochs, lower_factor, upper_factor = _validate_balanced_options(
            nepochs, polish_epochs, cap_mode, cap_phase, donor_rule, u,
            alpha_min_factor, unused_threshold, inplace_quantile, batch_law,
            lower_factor, upper_factor)
        super().__init__(
            d, k, train_epochs, batch_size, alpha0, batch_law, seed, verbose,
            assignment_chunk_size, centroid_chunk_size,
            assignment_backend=assignment_backend,
            capture_assignments=capture_assignments,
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
        self.cuda_graphs = bool(cuda_graphs)
        self.bias = None
        self.cap_stats = None
        self._cap_moved = None
        self._lam = self._mu = None
        self._distance_scale = None
        self._device_mode = False
        self._batch_state = None
        self._batch_source_dtype = None
        self._exact_rounds = False
        self._inplace_host = 0
        self._inplace_device = None

    # ------------------------------------------------------------- recipe

    def _resolve_run_recipe(self, n):
        self.recipe = _balanced_run_recipe(self, n)

    def _schedule(self, step):
        """(training?, bias schedule s, EMA step alpha, cap rows) at a global step."""
        training, scale, alpha = _balanced_schedule(self.recipe, step, self.alpha_min_factor)
        cap = cap_rows(self.recipe["batch_size"], self.k, self.cap_factor * self.recipe["upper_factor"], scale, self.cap_anneal)
        return training, scale, alpha, cap

    def _cap_active(self, training):
        if self.cap_mode is None:
            return False
        return self.cap_phase == "both" or self.cap_phase == ("train" if training else "polish")

    def _revives(self, step):
        return (step < self.recipe["train_steps"] and self._unused_threshold > 0
                and (step + 1) % _CHECK_UNUSED_EVERY == 0)

    # -------------------------------------------------------------- state

    @property
    def n_inplace(self):
        """In-place revivals so far; device counts are read (synchronizing) on access."""
        device = 0 if self._inplace_device is None else int(self._inplace_device)
        return self._inplace_host + device

    def _check_input_representation(self, rows):
        if rows.device.type != "cpu" and rows.dtype not in (torch.float32, torch.float16, torch.bfloat16):
            raise ValueError(f"EmeansBalanced GPU input requires FP32, FP16 or BF16; got {rows.dtype}")

    def _initialize_algorithm(self):
        if _wide_statistics(self.recipe["batch_size"]):
            self._batch_stats = self._batch_stats.new_empty(self._batch_stats.shape, dtype=torch.float64)
        zeros = self._usage.new_zeros(self.k)
        self.bias, self._lam, self._mu = zeros.clone(), zeros.clone(), zeros.clone()
        self._distance_scale = None
        self._execution_backend.invalidate_assignment()
        self.cap_stats = dict(steps=0, moved=0, evicted=0)
        self._cap_moved = None
        self._batch_state = None
        self._batch_source_dtype = None


    def _start_algorithm_epoch(self):
        self._inplace_before = self.n_inplace

    def _needs_closing_sums(self):
        return False


    # ---------------------------------------------------------- assignment

    def _assign_chunk(self, rows, view, second=True, out=None):
        """Biased distances, labels and (optionally) runner-up distances and labels.

        ``out`` (distance, labels, second distance or None, second label or None)
        receives the results instead of new tensors.
        """
        n = len(rows)
        if out is None:
            distance = torch.empty(n, dtype=torch.float32, device=rows.device)
            labels = torch.empty(n, dtype=torch.int64, device=rows.device)
            second_d = second_l = None
            if second:
                second_d = torch.empty(n, dtype=torch.float32, device=rows.device)
                second_l = torch.empty(n, dtype=torch.int32, device=rows.device)
        else:
            distance, labels, second_d, second_l = out
        result = self._execution_backend.assign(
            rows, view.prepared, view.norm_argument, False, distance, labels, second_d,
            **({} if second_l is None else {"second_labels_out": second_l}))
        if not self._execution_backend.writes_outputs:
            if out is None:
                distance, labels = result
            else:
                distance.copy_(result[0])
                labels.copy_(result[1])
        return distance, labels, second_d, second_l

    def _row_norms(self, rows):
        """Squared row norms summed in FP32 (on CUDA without a copy of the rows)."""
        if rows.is_cuda:
            helpers = _get_balanced_cuda_helpers()

            norms = torch.empty(len(rows), dtype=torch.float32, device=rows.device)
            helpers.row_norms(rows, norms)
            return norms
        return rows.float().square().sum(dim=1)

    # --------------------------------------------------------------- step

    def _train_step(self, rows_all, training, scale, alpha, cap, revive, state):
        """One complete represented batch, in algorithm order; returns capped codes.

        ``scale``, ``alpha`` and ``cap`` are host numbers, or 0-dim device
        tensors on the device path (``state`` holds its persistent buffers).
        """
        _ = len(rows_all)
        bias = self.bias
        shift = bias.max()
        view = self._execution_backend.prepare_assignment(
            self._centroids, self._input_dtype, shift - bias, frozen=not training)
        capping = self._cap_active(training)
        if state is not None:
            codes, dist, second_d, second_l, row_norm = self._assign_batch_device(
                rows_all, view, capping, state)
        else:
            codes, dist, second_d, second_l, row_norm = self._assign_batch(
                rows_all, view, capping)
        # The cap ranks the complete statistical batch.
        if capping and (state is not None or cap < self._logical_batch_size()):
            codes, dist = self._cap_rounds_step(
                rows_all, codes, dist, second_d, second_l, row_norm, cap, view, state)
        # Statistics from the capped codes, against the centroids the
        # assignment used. D reads the kernel's distances without the bias.
        if state is None:
            true_dist = dist - (shift - bias[codes])
            stats, counts, objective, batch_mean = self._batch_statistics(
                rows_all, codes, true_dist, training)
            self._objective += objective
        else:
            stats, counts = self._batch_statistics_device(
                rows_all, codes, dist, shift, training, state)
            objective = state["bias"].batch_sum
        stats, counts, complete_objective = self._complete_balanced_statistics(stats, counts, objective)
        if complete_objective is not objective:
            if state is None:
                batch_mean = complete_objective / self._logical_batch_size()
            else:
                state["bias"].batch_sum.copy_(complete_objective)
        self._pass_counts += counts
        self._commit_batch(None, None if stats is None else stats[:, :-1], counts,
                           None, alpha, 1.0 - alpha if state is None else state["decay"],
                           state is None and alpha == 1,
                           (training, scale, revive, state, batch_mean if state is None else None))
        return codes

    def _complete_balanced_statistics(self, stats, counts, objective):
        return stats, counts, objective

    def _before_update(self, counts, context):
        training, scale, revive, state, batch_mean = context
        if revive:
            self._revive_step(state)
        if state is None:
            self._bias_step(counts, batch_mean, scale, training)
        else:
            self._bias_step_device(counts, scale, training, state)
        return context

    def _revive_step(self, state):
        self._revive_fixed() if state is not None else self._revive()

    def _apply_batch_statistics(self, ids, sums, counts, objective, alpha, decay, replace, context):
        if context[0]:
            self._execution_backend.update(
                self._centroids, self._usage, None, sums, counts, alpha, decay, replace,
                **({"wide": True} if _wide_statistics(self._logical_batch_size()) else {}))
            self._execution_backend.invalidate_assignment()

    def _assign_batch(self, rows_all, view, second):
        """Biased assignment of the batch, chunk by chunk: (codes, dist, second_d, second_l,
        row_norm); the last three are None without ``second``."""
        n, device = len(rows_all), self._centroids.device
        chunk = self.recipe["assignment_chunk_size"]
        codes = torch.empty(n, dtype=torch.int64, device=device)
        dist = torch.empty(n, dtype=torch.float32, device=device)
        second_d = second_l = row_norm = None
        if second:
            second_d = torch.empty(n, dtype=torch.float32, device=device)
            second_l = torch.empty(n, dtype=torch.int64, device=device)
            row_norm = torch.empty(n, dtype=torch.float32, device=device)
        for begin in range(0, n, chunk):
            end = min(begin + chunk, n)
            rows = rows_all[begin:end]
            d1, l1, d2, l2 = self._assign_chunk(rows, view, second)
            dist[begin:end], codes[begin:end] = d1, l1
            if second:
                second_d[begin:end], second_l[begin:end] = d2, l2
                row_norm[begin:end] = self._row_norms(rows)
        return codes, dist, second_d, second_l, row_norm

    def _assign_batch_device(self, rows_all, view, second, state):
        """Device path of ``_assign_batch``, into the persistent buffers of ``state``.

        The row norms were computed with the gather. The runner-up labels are
        returned only when the cap plan asks for them (``"second": "labels"``).
        """
        n = len(rows_all)
        chunk = self.recipe["assignment_chunk_size"]
        labels = second and self._cap_plan["second"] == "labels"
        codes, dist = state["codes"], state["dist"]
        second_d = state["second_d"] if second else None
        second_l = state["second_l"] if labels else None
        for begin in range(0, n, chunk):
            end = min(begin + chunk, n)
            self._assign_chunk(rows_all[begin:end], view, out=(
                dist[begin:end], codes[begin:end],
                None if second_d is None else second_d[begin:end],
                None if second_l is None else second_l[begin:end]))
        return codes, dist, second_d, second_l, state["row_norm"]

    def _training_statistics(self, rows_all, codes):
        """Accumulate a complete batch's capped codes into the existing scratch."""
        n = len(rows_all)
        chunk = self.recipe["assignment_chunk_size"]
        stats = self._batch_stats.zero_()
        self._execution_backend.begin_batch(stats, min(chunk, n))
        for begin in range(0, n, chunk):
            end = min(begin + chunk, n)
            rows = rows_all[begin:end]
            self._execution_backend.accumulate(rows, codes[begin:end], stats, self._logical_batch_size())
        return stats, stats[:, -1]

    def _batch_statistics(self, rows_all, codes, true_dist, training):
        """(stats (k, d+1) or None, counts (k,), FP64 objective, mean distance) of a batch.

        Training accumulates the sums and counts of the capped codes; the
        polish only counts. ``true_dist`` is the distance without the bias.
        """
        k, n = self.k, len(rows_all)
        objective = true_dist.sum(dtype=torch.float64)
        stats = None
        if training:
            stats, counts = self._training_statistics(rows_all, codes)
        else:
            if _wide_statistics(self._logical_batch_size()):
                counts = torch.bincount(codes, minlength=k)
            else:
                counts = torch.zeros(k, dtype=torch.float32, device=codes.device)
                counts.index_add_(0, codes, torch.ones(n, dtype=torch.float32, device=codes.device))
        return stats, counts, objective, objective / n

    def _batch_statistics_device(self, rows_all, codes, dist, shift, training, state):
        """Device path of ``_batch_statistics``: (stats or None, counts). The batch's distance
        sum (bias removed) stays on the device for the bias step (``state["bias"]``) and is
        added to the epoch objective in the same launch."""
        fused = state["bias"]
        fused.distances(dist, codes, self.bias, shift, None, not training)
        if training:
            stats, counts = self._training_statistics(rows_all, codes)
        else:
            stats, counts = None, fused.counts
        self._objective += fused.batch_sum
        return stats, counts

    def _bias_step_device(self, counts, scale, training, state):
        first = self._distance_scale is None
        if first:
            self._distance_scale = torch.zeros((), dtype=torch.float32, device=counts.device)
        u = self.u if training else self.recipe["polish_u"]
        state["bias"].band(counts, self._lam, self._mu, self.bias, self._distance_scale, scale,
                           u, first, _DISTANCE_SCALE_RATE)

    def _cap_rounds_step(self, rows_all, codes, dist, second_d, second_l, row_norm,
                         cap, view, state):
        """The one-pass cap, then ``cap_rounds`` masked repair rounds."""
        if state is not None and state["fused"] is not None:
            fused = state["fused"]
            plan = self._cap_plan
            mirror = view.represented_rows[:, :self.d]
            fused.first_pass(codes, dist, second_d, second_l, row_norm, cap, plan["first"],
                             state["rows"], mirror, view.ranking_norms)
            search = None
            if self._execution_backend.name == "cute":
                method = self._exact_search if -1 in plan["bucket"] else self._bucket_search
                search = partial(method, view)
            for r in range(self.cap_rounds):
                fused.round(codes, dist, row_norm, cap, state["rows"], mirror, view.ranking_norms, r,
                            plan["round"][r], plan["bucket"][r], search)
            return codes, dist
        codes, moved, _, total = self._select_cap_rows("first", codes, second_d - dist, None, cap, second_l)
        if second_l is None:
            ids = moved.nonzero().flatten()
            if len(ids):
                helpers = _get_balanced_cuda_helpers()
                packed = torch.full_like(ids, torch.iinfo(torch.int64).max)
                count = ids.new_tensor([len(ids)])
                helpers._masked_search(rows_all, ids, count, view.represented_rows[:, :self.d],
                                       view.ranking_norms, None, packed, len(rows_all), exclude=codes)
                codes[ids] = packed & 0xFFFFFFFF
        dist = torch.where(moved, second_d, dist)
        # The kernel score at the current cluster (row norm dropped), which
        # ranks the arrivals: the runner-up's for every row.
        score = second_d - row_norm
        arrived = moved
        if self._cap_moved is None:
            self._cap_moved = codes.new_zeros(())
        self._cap_moved.add_(moved.sum(dtype=torch.int64) if total is None else total)
        for round_ in range(self.cap_rounds):
            _, evict, full, total = self._select_cap_rows("round", codes, score, arrived, cap, round_=round_)
            ids = evict.nonzero().flatten()  # One host synchronization per round.
            moved_count = len(ids) if total is None else int(total)
            if moved_count == 0:
                break
            self.cap_stats["evicted"] += moved_count
            bucket = self._repair_bucket_quota(state, round_, len(ids)) if state is not None else 0
            if len(ids) == 0:
                continue
            if state is not None:
                self._host_device_search(rows_all, ids, codes, dist, score, arrived, row_norm,
                                         full, cap, view, bucket)
                continue
            masked = self._execution_backend.mask_assignment(view, full)
            width = max(_REPAIR_MIN_ROWS, 1 << (len(ids) - 1).bit_length())
            padded = torch.cat((ids, ids[-1:].expand(width - len(ids))))
            rows = rows_all[padded]
            d1, l1, _, _ = self._assign_chunk(rows, masked,
                                              second=False)
            d1, l1 = d1[:len(ids)], l1[:len(ids)]
            codes[ids] = l1
            dist[ids] = d1
            score[ids] = d1 - self._row_norms(rows[:len(ids)])
            arrived[ids] = True
        return codes, dist

    def _select_cap_rows(self, phase, codes, values, arrived, cap, second=None, *, round_=0):
        if phase == "first":
            updated, moved = cap_first_pass(codes, values, second, cap, self.k)
            return updated, moved, None, None
        evicted, full = cap_round_evict(codes, arrived, values, cap, self.k)
        return codes, evicted, full, None

    def _repair_bucket_quota(self, state, round_, rows):
        return self._cap_plan["bucket"][round_]

    def _host_device_search(self, rows, ids, codes, dist, score, arrived, row_norm,
                            full, cap, view, bucket):
        """The current CuTe/Triton searches, scheduled by the host round."""
        helpers = _get_balanced_cuda_helpers()
        count = len(ids)
        begin = 0
        if self._execution_backend.name == "cute" and bucket:
            if bucket < 0:
                width = max(1024, 1 << (count - 1).bit_length())
                width = min(len(rows), max(1024, -(-count // (width // 4)) * (width // 4)))
            else:
                low = 1 << (bucket - 1).bit_length()
                half = low // 2
                width = max(1024, half if bucket <= half else 3 * half // 2 if bucket <= 3 * half // 2 else low)
                width = min(width, len(rows))
            applied = count if bucket < 0 else min(count, bucket)
            chosen = ids[:applied]
            if len(chosen) < width:
                chosen = torch.cat((chosen, chosen[-1:].expand(width - len(chosen))))
            distance = torch.empty(width, dtype=torch.float32, device=rows.device)
            labels = torch.empty(width, dtype=torch.int64, device=rows.device)
            masked = self._execution_backend.mask_assignment(view, full)
            self._execution_backend.assign(rows[chosen], masked.prepared, masked.norm_argument,
                                           False, distance, labels)
            begin = applied
            picked = ids[:begin]
            codes[picked], dist[picked] = labels[:begin], distance[:begin]
            score[picked] = distance[:begin] - row_norm[picked]
        if begin < count:
            rest = ids[begin:]
            packed = torch.full_like(rest, torch.iinfo(torch.int64).max)
            remaining = rest.new_tensor([len(rest)])
            helpers._masked_search(rows, rest, remaining, view.represented_rows[:, :self.d],
                                   view.ranking_norms, full, packed, len(rows))
            bits = (packed >> 32).to(torch.int32)
            values = torch.where(bits < 0, bits ^ 0x7FFFFFFF, bits).view(torch.float32)
            codes[rest] = packed & 0xFFFFFFFF
            dist[rest] = values + row_norm[rest]
            score[rest] = values
        arrived[ids] = True

    def _bucket_search(self, view, rows, counts, cap, distances, labels):
        """CuTe top-1 of ``rows`` with the clusters holding >= cap rows masked out."""
        masked = self._execution_backend.mask_assignment(view, counts >= cap)
        self._execution_backend.assign(rows, masked.prepared, masked.norm_argument, False, distances, labels)

    def _exact_search(self, view, rows, positions, evicted, counts, cap, distances, labels, buffer):
        """CuTe top-1 of the evicted rows, with full clusters masked out.

        Pad the row count to a quarter of a power of two, with a minimum
        width of 1024, to bound the number of bound CuTe shapes.
        """
        masked = self._execution_backend.mask_assignment(view, counts >= cap)
        n = len(positions)
        width = max(1024, 1 << (evicted - 1).bit_length())
        width = min(n, max(1024, -(-evicted // (width // 4)) * (width // 4)))
        torch.index_select(rows, 0, positions[:width], out=buffer[:width])
        self._execution_backend.assign(buffer[:width], masked.prepared, masked.norm_argument, False,
                                       distances[:width], labels[:width])

    def _update_cap_plan(self, state, begin, end):
        """Choose ranking methods, CuTe buckets and the runner-up source from the steps
        [begin, end) (synchronizes).

        Both rankings give identical decisions; the choice is speed only. The bucket moves
        rows between two searches (CuTe and Triton), and so does the runner-up source, so
        they change only here, at fixed steps.
        """
        if end <= begin or not self._device_mode:
            return
        work = state["fused"].stats if state["fused"] is not None else state["cap_stats"]
        stats = work[begin:end].double().cpu()
        n = self.recipe["batch_size"]
        cute = getattr(self._execution_backend, "name", None) == "cute"
        # The cap's work drifts within a pass (it grows early in training, then
        # fades): the last quarter of the steps predicts the next pass best.
        recent = stats[-max(1, len(stats) // 4):]
        work = recent[:, :3].mean(dim=0)
        moved = float(recent[:, 5].mean())
        plan = dict(first="pair" if work[0] <= _PAIR_WORK_LIMIT else "sort",
                    round=[], bucket=[],
                    second="labels" if moved > _LAZY_MOVED_FRACTION * n else "lazy")
        for r in range(self.cap_rounds):
            plan["round"].append("pair" if work[1 + min(r, 1)] <= _PAIR_WORK_LIMIT else "sort")
            evicted = float(stats[:, 3 + min(r, 1)].quantile(_BUCKET_QUANTILE))
            bucket = 0
            if cute and self._exact_rounds and evicted >= _BUCKET_MIN_ROWS:
                bucket = -1
            elif cute and evicted >= _BUCKET_MIN_ROWS:
                # 2^j or 1.5 * 2^j rows: a few CuTe shapes, at most 1.5x the quantile.
                low = 1 << int(math.floor(math.log2(evicted)))
                bucket = min(n, low if evicted <= low else 3 * low // 2 if evicted <= 3 * low // 2
                             else 2 * low)
            plan["bucket"].append(bucket)
        self._cap_plan = plan
        self._cap_plans.append((end, plan))

    # -------------------------------------------------------- bias, revival

    def _bias_step(self, counts, batch_mean, scale, training):
        if self._distance_scale is None:
            self._distance_scale = batch_mean.float().clone()
        else:
            self._distance_scale.mul_(1.0 - _DISTANCE_SCALE_RATE).add_(
                batch_mean.float(), alpha=_DISTANCE_SCALE_RATE)
        u = self.u if training else self.recipe["polish_u"]
        eta = u * self._distance_scale * scale
        band_step(self._lam, self._mu, self.bias, counts, eta, self.recipe["lower_factor"], self.recipe["upper_factor"],
                  wide=_wide_statistics(self._logical_batch_size()))

    def _select_donors(self, usage, receivers, dead):
        """(source, target) of the splits that revive ``receivers``, by ``donor_rule``."""
        if self.donor_rule == "largest":
            return largest_donors(usage, receivers, dead)
        return draw_donors(usage, receivers, self._split_rng)

    def _revival_plan(self, fixed=False):
        """Select current mass-policy actions without mutating replica state."""
        usage = self._usage
        dead = usage < usage.sum() * self._unused_threshold / self.k
        if not fixed and not bool(dead.any()):
            return None
        if self.inplace_quantile is not None:
            select = select_inplace_fixed if fixed else select_inplace
            inplace, reference = select(dead, self.bias, self.inplace_quantile)
            mean = usage.mean()
            weights = torch.where(inplace, mean, usage)
            rest = dead & ~inplace
        else:
            inplace = reference = mean = None
            weights, rest = usage, dead
        if fixed:
            choose = largest_donors_fixed if self.donor_rule == "largest" else draw_donors_fixed
            source, target, count = (choose(weights, rest, dead) if self.donor_rule == "largest"
                                     else choose(weights, rest, self._split_rng))
        else:
            source, target = self._select_donors(weights, rest, dead)
            count = 0 if source is None else len(source)
        return dict(inplace=inplace, reference=reference, mean=mean, weights=weights,
                    source=source, target=target, count=count)

    def _apply_revival_plan(self, plan, fixed=False):
        if plan is None:
            return
        usage = self._usage
        inplace, reference = plan["inplace"], plan["reference"]
        if inplace is not None:
            if fixed:
                usage.copy_(plan["weights"])
                self._lam.copy_(torch.where(inplace, (-reference).clamp(min=0.0), self._lam))
                self._mu.copy_(torch.where(inplace, reference.clamp(min=0.0), self._mu))
                self.bias.copy_(torch.where(inplace, reference, self.bias))
                self._inplace_device += inplace.sum()
            else:
                count = int(inplace.sum())
                if count:
                    usage[inplace] = plan["mean"]
                    self._lam[inplace] = (-reference).clamp(min=0.0)
                    self._mu[inplace] = reference.clamp(min=0.0)
                    self.bias[inplace] = reference
                    self._inplace_host += count
        source, target = plan["source"], plan["target"]
        if source is None:
            return
        donor, child = split_rows(self._centroids[source], self.split_eps)
        half = usage[source] / 2
        if fixed:
            valid = torch.arange(len(source), device=usage.device) < plan["count"]
            self._centroids.index_copy_(0, source, torch.where(valid[:, None], donor, self._centroids[source]))
            usage.index_copy_(0, source, torch.where(valid, half, usage[source]))
            self._centroids.index_copy_(0, target, torch.where(valid[:, None], child, self._centroids[target]))
            usage.index_copy_(0, target, torch.where(valid, half, usage[target]))
            for state in (self.bias, self._lam, self._mu):
                state.index_copy_(0, target, torch.where(valid, state[source], state[target]))
            self._check_splits.add_(plan["count"])
        else:
            self._centroids[source], self._centroids[target] = donor, child
            usage[source], usage[target] = half, half
            for state in (self.bias, self._lam, self._mu):
                state[target] = state[source]
            self._n_splits += len(source)
        torch.autograd.graph.increment_version((self._centroids, self._usage))

    def _revive(self):
        self._apply_revival_plan(self._revival_plan())

    def _revive_fixed(self):
        self._apply_revival_plan(self._revival_plan(fixed=True), fixed=True)

    # ------------------------------------------------------------ training



    def _prepare_training_input(self, x):
        self._check_input_representation(x)
        if x.is_cuda:
            _get_balanced_cuda_helpers()

    def _prepare_resident(self, x):
        assignments = (torch.full((len(x),), -1, dtype=torch.int64, device=x.device)
                       if self.capture_assignments else None)
        return dict(assignments=assignments, order=None, batches=None, last=False)

    def _begin_resident_epoch(self, x, epoch, rows, state):
        shuffled = torch.randperm(
            len(x), generator=_torch_generator(x.device, _epoch_seed(self.seed, epoch)),
            device=x.device)
        if state["order"] is None:
            state["order"] = shuffled
        else:
            state["order"].copy_(shuffled)
        state["batches"] = state["order"][:rows].view(-1, self.recipe["batch_size"])
        state["last"] = epoch == len(self.recipe["epoch_rows"]) - 1
        return state["order"]

    def _execute_resident_batch(self, x, batch, position, state):
        codes, index = self._run_batch(x, state["batches"], position)
        if state["assignments"] is not None and state["last"]:
            state["assignments"][index] = codes

    def _finish_resident(self, x, order, rows, state):
        if state["assignments"] is not None and rows < len(x):
            tail = order[rows:]
            _, labels = self._assign_biased(x[tail])
            state["assignments"][tail] = labels

    def _abort_resident(self, x, state):
        self._retire_batches(release=True)

    def _retire_resident(self, state):
        # Captured balanced state also serves caller batches; finalize retires it.
        pass


    def _retire_batches(self, *, release=False):
        if self._retirement_failed:
            return
        primary = sys.exc_info()[1] if self._failed else None
        super()._retire_batches(release=release)
        execution = self._batch_state
        workspace = None if execution is None else execution["workspace"]
        try:
            if self._failed and workspace is not None:
                torch.cuda.current_stream(self._centroids.device).synchronize()
            self._execution_backend.invalidate_assignment(release=release)
        except BaseException as error:  # noqa: B036 - _raise_cleanup_error re-raises
            self._retirement_failed = self._failed = True
            self.assignments = None
            self._raise_cleanup_error(primary, error)
        if execution is not None:
            execution["graphs"].clear()
            if release:
                self._batch_state = None
        return workspace

    def _read_cap_stats(self, fused=None):
        """Publish counters at a reporting boundary, with no per-batch CUDA read."""
        if fused is None:
            if self._cap_moved is not None:
                self.cap_stats["moved"] = int(self._cap_moved)
        else:
            moved, evicted = torch.stack((fused.totals[0], fused.stats[:, 3:5].sum())).cpu().tolist()
            self.cap_stats.update(moved=moved, evicted=evicted)

    def _execute_balanced_batch(self, rows, batches=None, position=0):
        """One shared eager/capture/replay decision; rows are acquired before algorithm work."""
        step = self._step
        training, scale, alpha, cap = self._schedule(step)
        revive = self._revives(step)
        if self._batch_state is None:
            self._device_mode = (rows.device.type == "cuda" and
                                 self._input_dtype in (torch.bfloat16, torch.float16))
            state = self._make_batch_workspace(rows) if self._device_mode else None
            starts, used = set(), 0
            for count in self.recipe["epoch_rows"]:
                starts.add(used // self.recipe["batch_size"])
                used += count
            self._batch_state = dict(workspace=state, graphs={}, signature=None,
                                     pass_starts=starts, plan_from=0, identity=False)
            self._exact_rounds = (self._device_mode and self._execution_backend.name == "cute" and
                                  self.cap_mode == "rounds" and
                                  self.recipe["batch_size"] * self.k * self.d >= _EXACT_ROUNDS_WORK)
            if self._exact_rounds:
                self._cap_plan = dict(self._cap_plan, bucket=[-1] * self.cap_rounds)
                self._cap_plans = [(0, self._cap_plan)]
        execution = self._batch_state
        state, _ = execution["workspace"], execution["graphs"]
        if state is None:
            index = None if batches is None else batches[position]
            prepared = self._prepare_rows(rows if index is None else rows[index])
            codes = self._train_step(prepared, training, scale, alpha, cap, revive, None)
        else:
            codes, index = self._run_device_batch(rows, batches, position, step, training, revive)
        if self._cap_active(training) and cap < self.recipe["batch_size"]:
            self.cap_stats["steps"] += 1
        return codes, index


    def _make_batch_workspace(self, rows):
        return _device_workspace(self, rows.device)

    def _run_device_batch(self, rows, batches, position, step, training, revive):
        execution = self._batch_state
        state, graphs = execution["workspace"], execution["graphs"]
        # Caller: one fused conversion/gather/norm into final graph-bound workspace.
        # Graph replay does not read or retain the caller's changing allocation.
        if batches is None:
            helpers = _get_balanced_cuda_helpers()

            if not execution["identity"]:
                torch.arange(len(rows), out=state["index"])
                execution["identity"] = True
            helpers.gather_rows(rows, state["index"], state["rows"], state["row_norm"])
            rows.record_stream(torch.cuda.current_stream(rows.device))
            source, signature = None, None
        else:
            source = rows
            signature = (rows.data_ptr(), rows.dtype, rows.shape, rows.stride(),
                         batches.data_ptr(), batches.shape, batches.stride())
        if signature != execution["signature"]:
            self._retire_batches()
            execution["signature"] = signature
        if position == 0:
            state["position"].zero_()
        if step == _FIRST_PLAN_STEP or (step > 0 and step in execution["pass_starts"]):
            before = self._cap_plan
            self._update_cap_plan(state, execution["plan_from"], step)
            execution["plan_from"] = step
            if self._cap_plan != before:
                self._retire_batches()
        kind = (training, revive, json.dumps(self._cap_plan, sort_keys=True))
        first_polish = step == self.recipe["train_steps"]
        exact = -1 in self._cap_plan["bucket"]
        if (not self.cuda_graphs or exact or step == 0 or first_polish or kind not in graphs):
            if self.cuda_graphs and step > 0 and not first_polish and not exact:
                graphs[kind] = None
            codes = _launch(self, source, batches, training, revive, state)
        else:
            capture = arguments = None
            if graphs[kind] is None:
                capture = self._capture_balanced_batch
                arguments = (source, batches, training, revive, state)
            try:
                entry = self._capture_or_replay(graphs, kind, capture, arguments, validate=training)
            finally:
                capture = arguments = None
            torch.autograd.graph.increment_version((self._centroids, self._usage))
            codes = entry["result"]
        return codes, state["index"]


    def _capture_balanced_batch(self, source, batches, training, revive, state):
        if training:
            self._execution_backend.invalidate_assignment()
        entry = self._capture_graph(
            _launch, (self, source, batches, training, revive, state), frozen=not training)
        if training:
            self._execution_backend.invalidate_assignment()
        return entry

    def _run_batch(self, x, batches, position):
        codes, index = self._execute_balanced_batch(x, batches, position)
        self._finish_step(self.recipe["batch_size"])
        return codes, index


    def _validate_row_batch(self, n):
        _check_balanced_batch(self, n)

    def _validate_batch_rows(self, rows):
        self._check_input_representation(rows)
        super()._validate_batch_rows(rows)
        if rows.is_cuda and rows.stride(1) != 1:
            raise ValueError("GPU step_batch requires unit stride along d")
        if self._batch_source_dtype is not None and rows.dtype != self._batch_source_dtype:
            raise ValueError("rows must match the source dtype bound by the first step_batch")
        if rows.is_cuda:
            _get_balanced_cuda_helpers()

    def _prepare_batch_rows(self, rows):
        rows = super()._prepare_batch_rows(rows)
        self._batch_source_dtype = rows.dtype
        return rows

    def _execute_row_batch(self, rows):
        codes, _ = self._run_batch(rows, None, 0)
        return codes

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

    def _validate_epoch(self):
        if self._batch_state is not None:
            _check_balanced_epoch(self)

    def _complete_epoch(self, stat, epoch):
        stat["ninplace"] = self.n_inplace - self._inplace_before
        stat["phase"] = "train" if epoch < self.train_epochs else "polish"

    def _report_epoch(self, stat, epoch):
        super()._report_epoch(stat, epoch)
        self._say("    %s pass, imbalance %.4f, %d splits, %d in place"
                  % (stat["phase"], stat["imbalance_factor"], stat["nsplit"], stat["ninplace"]))

    def _keeps_removal_stats(self):
        return False  # Mass-based revival: no removal costs or axes.

    def accumulate(self, x):
        raise NotImplementedError(
            "EmeansBalanced needs whole row batches for the capacity cap; use step_batch()")

    def update(self, stats):
        raise NotImplementedError(
            "EmeansBalanced needs whole row batches for the capacity cap; use step_batch()")

    def _final_centroid_values(self, final_state=None):
        self._read_cap_stats(None if final_state is None else final_state["fused"])
        return self._centroids.clone()

    def _finish_algorithm(self):
        self._inplace_host, self._inplace_device = self.n_inplace, None
        self._cap_moved = None


    # ------------------------------------------------------------ queries

    def assign(self, x, biased=True):
        """Distances and labels with the bias (deployed routing) or without.

        Distances are the true squared distances to the chosen centroids
        (bias not included), in the assignment representation.
        """
        self._check_input_representation(x)
        evaluation = self._assignment_evaluation()
        evaluation._query_biased = bool(biased)
        result = evaluation._assign(x)
        self._publish_assignment(evaluation, x)
        return result

    def exact_balance(self, x, labels=None, **kwargs):
        """Exactly balanced labels: every cluster gets floor(n / k) or ceil(n / k) rows of x.

        A post-processing step after training (module ``e_means_balanced_perfect``):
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
        from .e_means_balanced_perfect import exact_balance

        if self.bias is None:
            raise RuntimeError("exact_balance needs a trained model")
        if labels is None:
            labels = self.assign(x)[1]
        distances, labels, self.exact_balance_stats = exact_balance(
            x, self.centroids, self.bias, anchors=labels, **kwargs)
        return distances, labels

    def _assign_biased(self, x):
        """Biased assignment against the live training state (used for the tail)."""
        shift = self.bias.max()
        view = self._execution_backend.prepare_assignment(
            self._centroids, self._input_dtype, shift - self.bias)
        chunk = self._get_assignment_chunk_size()
        distance = torch.empty(len(x), dtype=torch.float32, device=x.device)
        labels = torch.empty(len(x), dtype=torch.int64, device=x.device)
        for begin in range(0, len(x), chunk):
            rows = self._prepare_rows(x[begin:begin + chunk])
            d1, l1, _, _ = self._assign_chunk(rows, view, second=False)
            distance[begin:begin + len(rows)] = d1 - (shift - self.bias[l1])
            labels[begin:begin + len(rows)] = l1
        return distance, labels

    def _prepare_assignment_query(self, centroids):
        self._query_shift = (self.bias.max() if getattr(self, "_query_biased", True)
                             and self.bias is not None else None)
        offset = None if self._query_shift is None else self._query_shift - self.bias
        view = self._execution_backend.prepare_assignment(centroids, self._input_dtype, offset)
        return view.prepared, view.norm_argument

    def _assign(self, x):
        distance, labels = super()._assign(x)
        shift = getattr(self, "_query_shift", None)
        if shift is not None:
            distance -= shift - self.bias[labels]
        return distance, labels

    def _report_header(self):
        super()._report_header()
        recipe = self.recipe
        self._say("  Balanced: u %g, %d + %d passes, cap %s, revival %s, %s donor"
                  % (recipe["u"], recipe["train_epochs"], recipe["polish_epochs"],
                     "off" if recipe["cap_mode"] is None else "%s x%g (%s)" % (
                         recipe["cap_mode"], recipe["cap_factor"], recipe["cap_phase"]),
                     recipe["revival"], recipe["donor_rule"]))
