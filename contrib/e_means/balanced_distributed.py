# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Exact global capacity selection, with bounded collective scratch.

Only keys and positions communicate. Local row/search ownership remains with
the balanced model. Gather and radix choose the same lexicographic boundary.
"""

import torch
import torch.distributed as dist

from .e_means_balanced import _sortable


_RECORD_BYTES = 3 * 8
_GATHER_SCRATCH_BYTES = 1 << 25
_RADIX_SCRATCH_BYTES = 1 << 25
_MAX_KEY = 2**63 - 1


def _order(records):
    """Stable (cluster, ordered score/arrival, global position) order."""
    order = torch.arange(len(records), device=records.device)
    for field in (2, 1, 0):
        order = order[torch.argsort(records[order, field], stable=True)]
    return order


def _histogram(records, clusters, active, key_prefix, position_prefix, field, shift):
    """One bounded clusters-by-256 INT64 tile, accumulated in row chunks."""
    histogram = torch.zeros(len(clusters), 256, dtype=torch.int64, device=records.device)
    chunk = max(1, _RADIX_SCRATCH_BYTES // (8 * _RECORD_BYTES))
    for begin in range(0, len(records), chunk):
        rows = records[begin:begin + chunk]
        owner = torch.searchsorted(clusters, rows[:, 0].contiguous())
        safe = owner.clamp_max(len(clusters) - 1)
        valid = (owner < len(clusters)) & (clusters[safe] == rows[:, 0]) & active[safe]
        prefix = key_prefix if field == 1 else position_prefix
        if shift + 8 < 64:
            valid &= (rows[:, field] >> (shift + 8)) == (prefix[safe] >> (shift + 8))
        if field == 2:
            valid &= rows[:, 1] == key_prefix[safe]
        digit = (rows[:, field] >> shift) & 255
        slots = safe[valid] * 256 + digit[valid]
        histogram.view(-1).scatter_add_(0, slots, torch.ones_like(slots))
    return histogram


def _radix_boundaries(records, counts, cap, group, agree, boundary):
    """Vectorized exact boundary quotas; every digit/early stop is global."""
    overflowing = (counts > cap).nonzero().flatten()
    # Account for histogram, cumulative counts, masks and index scratch.
    width = max(1, _RADIX_SCRATCH_BYTES // (8 * 256 * 8))
    for begin in range(0, len(overflowing), width):
        clusters = overflowing[begin:begin + width]
        error = None
        try:
            active = torch.ones(len(clusters), dtype=torch.bool, device=records.device)
            quota = torch.full_like(clusters, cap)
            key_prefix, position_prefix = torch.zeros_like(clusters), torch.zeros_like(clusters)
        except Exception as exc:
            error = exc
        agree(error)
        for field, shifts in ((1, range(32, -1, -8)), (2, range(56, -1, -8))):
            for shift in shifts:
                if not bool(active.any()):
                    break
                error = None
                try:
                    histogram = _histogram(records, clusters, active, key_prefix, position_prefix, field, shift)
                except Exception as exc:
                    error = exc
                agree(error)
                dist.all_reduce(histogram, group=group)
                cumulative = histogram.cumsum(1)
                if bool((active & (cumulative[:, -1] < quota)).any()):
                    raise RuntimeError("global cap radix lost its boundary candidates")
                digit = (cumulative < quota[:, None]).sum(1).clamp_max(255)
                before = cumulative.gather(1, (digit - 1).clamp_min(0)[:, None]).flatten()
                before = torch.where(digit > 0, before, 0)
                quota = torch.where(active, quota - before, quota)
                prefix = key_prefix if field == 1 else position_prefix
                prefix.copy_(torch.where(active, prefix | (digit << shift), prefix))
                chosen = histogram.gather(1, digit[:, None]).flatten()
                settled = active & (chosen == quota)
                upper = prefix | ((1 << shift) - 1)
                if field == 1:
                    boundary[clusters[settled], 0] = upper[settled]
                else:
                    boundary[clusters[settled], 0] = key_prefix[settled]
                    boundary[clusters[settled], 1] = upper[settled]
                active &= ~settled
        if bool(active.any()):
            raise RuntimeError("global positions did not uniquely settle the cap boundary")
    return boundary


def _boundaries(records, counts, cap, group, root, agree):
    """Gather only under a global scratch bound; otherwise tiled radix."""
    ranks = dist.get_world_size(group)
    error = None
    try:
        sizes = [torch.empty(1, dtype=torch.int64, device=records.device) for _ in range(ranks)]
        boundary = torch.full((len(counts), 2), _MAX_KEY, dtype=torch.int64, device=records.device)
    except Exception as exc:
        error = exc
    agree(error)
    dist.all_gather(sizes, torch.tensor([len(records)], dtype=torch.int64, device=records.device), group=group)
    lengths = [int(value.item()) for value in sizes]
    capacity = max(lengths)
    # Include received, joined, sorted and index/sort scratch, not just wire bytes.
    if 8 * ranks * capacity * _RECORD_BYTES <= _GATHER_SCRATCH_BYTES:
        error = None
        try:
            padded = records.new_zeros((capacity, 3))
            padded[:len(records)] = records
            parts = ([torch.empty_like(padded) for _ in range(ranks)]
                     if dist.get_rank() == root else None)
        except Exception as exc:
            error = exc
        agree(error)
        dist.gather(padded, gather_list=parts, dst=root, group=group)
        error = None
        if parts is not None:
            try:
                joined = torch.cat([part[:n] for part, n in zip(parts, lengths)])
                joined = joined[_order(joined)]
                local_counts = torch.bincount(joined[:, 0], minlength=len(counts))
                starts = local_counts.cumsum(0) - local_counts
                ids = (counts > cap).nonzero().flatten()
                if bool((local_counts[ids] < cap).any()):
                    raise RuntimeError("global cap gathering lost locally pruned keepers")
                boundary[ids] = joined[starts[ids] + cap - 1, 1:]
            except Exception as exc:
                error = exc
        agree(error)
        dist.broadcast(boundary, src=root, group=group)
    else:
        boundary = _radix_boundaries(records, counts, cap, group, agree, boundary)
    return boundary


def select_cap_rows(codes, values, arrived, cap, k, group, root, agree):
    """Owner-local rejection mask, global counts/moves and global pair work.

    ``arrived=None`` is the descending-margin first pass. Otherwise own rows
    precede arrivals, whose lower ordered scores win. Public shares are equal.
    """
    cap = int(cap)
    codes = codes.long()
    rank = dist.get_rank(group)
    counts = torch.bincount(codes, minlength=k)
    dist.all_reduce(counts, group=group)
    over = counts > cap
    rejected = torch.zeros(len(codes), dtype=torch.bool, device=codes.device)
    if not bool(over.any()):
        return rejected, counts, counts.new_zeros(()), counts.new_zeros((), dtype=torch.float64)
    values = _sortable(values)
    key = (1 << 31) - values if arrived is None else arrived.long() * (1 << 33) + values + (1 << 31)
    position = torch.arange(len(codes), device=codes.device, dtype=torch.int64) + rank * len(codes)
    rows = over[codes].nonzero().flatten()
    records = torch.stack((codes[rows], key[rows], position[rows]), dim=1)
    order = _order(records)
    local_counts = torch.bincount(records[:, 0], minlength=k)
    starts = local_counts.cumsum(0) - local_counts
    local_rank = torch.arange(len(records), device=codes.device) - starts[records[order, 0]]
    sent = rows[order[local_rank < cap]]
    records = torch.stack((codes[sent], key[sent], position[sent]), dim=1)
    boundary = _boundaries(records, counts, cap, group, root, agree)
    kept = (key[sent] < boundary[codes[sent], 0]) | (
        (key[sent] == boundary[codes[sent], 0]) & (position[sent] <= boundary[codes[sent], 1]))
    rejected[rows] = True
    rejected[sent[kept]] = False
    moved = rejected.sum(dtype=torch.int64)
    dist.all_reduce(moved, group=group)
    if arrived is None:
        candidates = counts
    else:
        candidates = torch.bincount(codes[arrived], minlength=k)
        dist.all_reduce(candidates, group=group)
    # Work is telemetry, not a count/offset: FP64 avoids integer-square overflow.
    work = torch.where(over, candidates.double().square(), 0).sum()
    return rejected, counts, moved, work
