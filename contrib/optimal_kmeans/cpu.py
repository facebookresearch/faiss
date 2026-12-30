# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""CPU versions (``"C"`` and its flags): the C++ code of
faiss/impl/optimal_kmeans, called through SWIG."""

import math
import threading

import numpy as np

import faiss

from . import blocks


def make_params(struct, options):
    """Copy the options (a dict) to the fields of a SWIG struct.

    Only existing fields may be set, and the Python type must match the type of
    the default value (bool, int or float).
    """
    for key, value in options.items():
        if not hasattr(struct, key):
            raise ValueError(f"{type(struct).__name__} has no field {key!r}")
        default = getattr(struct, key)
        if isinstance(default, bool):
            value = bool(value)
        elif isinstance(default, int):
            value = int(value)
        elif isinstance(default, float):
            value = float(value)
        setattr(struct, key, value)
    return struct


def stats_to_dict(st):
    """Fields of an OptimalKMeansStats as a dict."""
    return {k: getattr(st, k) for k in dir(st)
            if not k.startswith("_") and k != "thisown"
            and isinstance(getattr(st, k), int)}


def ptr(a):
    return faiss.swig_ptr(a)


def copy_params(params):
    """Copy of a SWIG parameter struct (field by field)."""
    out = type(params)()
    for k in dir(params):
        if not k.startswith("_") and k != "thisown":
            v = getattr(params, k)
            if isinstance(v, (bool, int, float)):
                setattr(out, k, v)
    return out


class CBackend:
    """Version ``"C"``: C++ kernels.
    Flag ``pruned``: skip the candidates that cannot win (chapter 3).
    The kernels follow the SIMD level of Faiss (chapter 4).
    Flag ``threads``: blocks computed by several threads (chapter 5)."""

    def __init__(self, flags, options):
        options = dict(options)
        self.threads = "threads" in flags
        self.nthreads = int(options.pop("nthreads", 0)) or blocks.default_nthreads()
        self.block_bits = int(options.pop("block_bits", 20))
        if self.threads:
            # outputs of a block processed by regions of 2^region_level
            self.region_level = int(options.pop("region_level", 12))
        if not self.threads:
            self.nthreads = 1
        self.params = make_params(faiss.OptimalKMeansCombineParams(), options)
        self.params.pruned = "pruned" in flags

    def cost1(self, xt):
        n, d = xt.shape
        gen = faiss.OptimalKMeansCost1(n, d, ptr(xt))
        T1 = np.empty(1 << n, dtype="float32")
        chunk = 1 << min(n, 20)

        def task(lo):
            return lambda add: gen.range(lo, lo + chunk, ptr(T1[lo:lo + chunk]))

        blocks.run_tasks(self.nthreads, [task(lo) for lo in range(0, 1 << n, chunk)])
        return T1

    def combine(self, A, B, sym):
        if not self.threads:
            st = faiss.OptimalKMeansStats()
            C, split = faiss.optimal_kmeans_combine(A, B, sym, self.params, st)
            return C, split, stats_to_dict(st)
        return self.combine_blocks(A, B, sym)

    def combine_blocks(self, A, B, sym):
        """The combination block by block. A block starts when the blocks it
        reads its context guesses from are finished (blocks.block_deps); the
        work items of a block run in parallel when few blocks have its
        number of context points."""
        n = len(A).bit_length() - 1
        L = min(self.block_bits, n)
        nctx = n - L
        # initialized by the block tasks, in parallel
        C = np.empty(1 << n, dtype="float32")
        split = np.empty(1 << n, dtype="uint64")
        total = faiss.OptimalKMeansStats()
        lock = threading.Lock()

        # per number of context points: parameters and whether items are split
        level_params = []
        for c in range(nctx + 1):
            nblocks = math.comb(nctx, c)
            hint = -(-2 * self.nthreads // nblocks)
            split_items = hint > 1 and self.nthreads > 1
            params = copy_params(self.params)
            params.nthreads_hint = hint
            params.region_level = self.region_level
            level_params.append((params, split_items))
        waiting = blocks.block_deps(n, L)   # number of unfinished predecessors

        def params_hint(s_hi):
            return level_params[bin(s_hi).count("1")][0].nthreads_hint

        def add_stats(st):
            with lock:
                total.add(st)

        def block_task(s_hi):
            def run(add):
                sl = slice(s_hi << L, (s_hi + 1) << L)
                C[sl] = np.inf
                split[sl] = 0
                params, split_items = level_params[bin(s_hi).count("1")]
                bc = faiss.optimal_kmeans_block_combiner(
                    n, L, s_hi, ptr(A), ptr(B), sym,
                    ptr(C[sl]), ptr(split[sl]), params)
                bc.set_context(ptr(split))
                bc.setup()
                next_phase(s_hi, bc, split_items, add)
            return run

        def block_done(s_hi, add):
            ready = []
            with lock:
                for j in range(nctx):
                    t = s_hi | (1 << j)
                    if t != s_hi:
                        waiting[t] -= 1
                        if waiting[t] == 0:
                            ready.append(t)
            for t in ready:
                add(block_task(t))

        def next_phase(s_hi, bc, split_items, add):
            while True:
                ni = bc.next_phase()
                if ni == 0:
                    st = faiss.OptimalKMeansStats()
                    bc.finish(st)
                    add_stats(st)
                    block_done(s_hi, add)
                    return
                ntasks = min(ni, params_hint(s_hi)) if split_items else 1
                if ntasks == 1:
                    st = faiss.OptimalKMeansStats()
                    bc.run_items(0, ni, st)
                    add_stats(st)
                    continue
                # ntasks tasks share the items (claimed one by one in C++);
                # the last one to finish starts the next phase
                left = [ntasks]

                def item_task(add, left=left):
                    st = faiss.OptimalKMeansStats()
                    bc.run_pending_items(st)
                    add_stats(st)
                    with lock:
                        left[0] -= 1
                        last = left[0] == 0
                    if last:
                        next_phase(s_hi, bc, split_items, add)

                for _ in range(ntasks):
                    add(item_task)
                return

        blocks.run_tasks(self.nthreads, [block_task(0)])
        return C, split, dict(stats_to_dict(total), block_bits=L)

    def combine_full_set(self, A, B):
        return self.full_set_row(B, lambda lo, hi: A[lo:hi])

    def combine_full_set_cost1(self, xt, B):
        """The row with T1 generated by chunks, in the tasks."""
        n, d = xt.shape
        gen = faiss.OptimalKMeansCost1(n, d, ptr(xt))

        def t1_chunk(lo, hi):
            A = np.empty(hi - lo, dtype="float32")
            gen.range(lo, hi, ptr(A))
            return A

        return self.full_set_row(B, t1_chunk)

    def full_set_row(self, B, get_A):
        """The row of the full set by chunks of 2^20 entries, one task per
        chunk. get_A(lo, hi) gives the entries lo..hi-1 of the first table."""
        n = len(B).bit_length() - 1
        chunk = 1 << min(n, 20)
        los = list(range(0, 1 << n, chunk))
        cost = np.full(len(los), np.inf, dtype="float32")
        split = np.zeros(len(los), dtype="uint64")

        def task(i):
            def run(add):
                lo = los[i]
                A = get_A(lo, lo + chunk)
                faiss.optimal_kmeans_full_set_row(
                    n, ptr(A), ptr(B), lo, lo + chunk, ptr(cost[i:]), ptr(split[i:]))
            return run

        blocks.run_tasks(self.nthreads, [task(i) for i in range(len(los))])
        # lexicographic minimum of the chunk results
        i = min(range(len(los)), key=lambda i: (float(cost[i]), int(split[i])))
        return cost[i], int(split[i]), {}
