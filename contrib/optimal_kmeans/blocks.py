# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Blocks and threads (chapter 5): the order in which the blocks of a
combination are computed, and the Python threads that run the C++ work
(SWIG releases the GIL during the C++ calls). Also the orders of the blocks of
the compressed levels and the fit of their offset model (chapters 7 - 10),
which need neither torch nor a GPU."""

import collections
import concurrent.futures
import os
import threading

import numpy as np


def default_nthreads():
    """Number of CPU cores available to this process."""
    try:
        return len(os.sched_getaffinity(0))
    except AttributeError:
        return os.cpu_count() or 1


def block_deps(n, L):
    """For each block of a combination (blocks of 2^L groups): the number of
    blocks it depends on. Block s_hi reads its context guesses from the
    blocks s_hi ^ (1 << j) for the bits j of s_hi (one context point less),
    so it can start when they are finished."""
    return [bin(s_hi).count("1") for s_hi in range(1 << (n - L))]


def run_tasks(nthreads, tasks):
    """Run the tasks in a ThreadPoolExecutor of nthreads threads; return when
    all are done, including the ones added while running.

    A task is called as ``task(add)``; it can add more tasks with
    ``add(task)``. The first exception raised by a task is raised again here
    (the tasks not started yet are skipped).
    """
    if nthreads <= 1:
        queue = collections.deque(tasks)
        while queue:
            queue.popleft()(queue.append)
        return
    tasks = list(tasks)
    if not tasks:
        return
    lock = threading.Lock()
    all_done = threading.Event()
    # pending: tasks added and not finished. A task counts the tasks it adds
    # before it finishes, so pending reaches 0 only at the end.
    state = {"pending": len(tasks), "error": None}

    with concurrent.futures.ThreadPoolExecutor(nthreads) as pool:

        def run(task):
            try:
                if state["error"] is None:
                    task(add)
            except BaseException as e:  # noqa: B036
                with lock:
                    if state["error"] is None:
                        state["error"] = e
            finally:
                with lock:
                    state["pending"] -= 1
                    if state["pending"] == 0:
                        all_done.set()

        def add(task):
            with lock:
                state["pending"] += 1
            pool.submit(run, task)

        for task in tasks:
            pool.submit(run, task)
        all_done.wait()
    if state["error"] is not None:
        raise state["error"]


def block_pairs(s, sym):
    """Upper divisions (l, r) of block s in increasing l; sym: only l < r,
    plus (0, 0)."""
    out = []
    sub = s
    while True:
        l, r = sub, s ^ sub
        if not sym or l < r or l == r:     # l == r only for s == 0
            out.append((l, r))
        if sub == 0:
            break
        sub = (sub - 1) & s
    return out[::-1]


def bitrev_order(m):
    """0 .. 2^m - 1 in bit-reversed order (the first ones are spread over
    the table)."""
    return sorted(range(1 << m),
                  key=lambda s: int(format(s, f"0{m}b")[::-1] or "0", 2))


def block_order(m, kfit):
    """Order of the output blocks of a combination: first the kfit blocks
    used to fit the offsets (spread over the table), then by decreasing
    popcount (neighbor blocks share their input blocks)."""
    first = bitrev_order(m)[:kfit]
    rest = sorted(set(range(1 << m)) - set(first),
                  key=lambda s: (-bin(s).count("1"), s))
    return first + rest


def paired_order(m, kfit):
    """block_order, with each block s followed by its complement M ^ s (the
    two blocks of the final candidates of a combination c + c)."""
    M = (1 << m) - 1
    out, seen = [], set()
    for s in block_order(m, kfit):
        for t in (s, M ^ s):
            if t not in seen:
                out.append(t)
                seen.add(t)
    return out


def rank_orders(order, m, kfit, world, paired, chunk=8):
    """Distributed run (chapter 10): the output blocks of each rank, in
    processing order. Rank 0 starts with the kfit blocks of the offsets fit;
    the other blocks are dealt in chunks of `chunk` consecutive units (a
    block, or a block followed by its complement when paired), round robin:
    neighbor blocks share their input blocks."""
    M = (1 << m) - 1
    units, i = [], 0
    while i < len(order):
        n_ = 2 if paired and order[i] != M ^ order[i] else 1
        units.append(order[i:i + n_])
        i += n_
    own = [[] for _ in range(world)]
    u = nfit = 0
    while nfit < kfit:
        own[0] += units[u]
        nfit += len(units[u])
        u += 1
    for j, i in enumerate(range(u, len(units), chunk)):
        for un in units[i:i + chunk]:
            own[j % world] += un
    return own


def fit_offsets(L, costs, nsample=1 << 16):
    """Point offsets o (L values) of a level, fitted by least squares on
    samples of the blocks in costs: cost[z] ~ C[popcount(z)] + sum of o[j]
    over the bits j of z (the finite costs only)."""
    S = 1 << L
    z = np.arange(S, dtype=np.int64)
    if S > nsample:
        z = np.sort(np.random.default_rng(12345).choice(S, nsample, replace=False))
    pc = np.bitwise_count(z)
    bits = ((z[:, None] >> np.arange(L)) & 1).astype(np.float64)
    X, Y = [], []
    for y in costs:
        y = y[z].astype(np.float64)
        fin = np.isfinite(y)
        # class means on the sample
        cnt = np.bincount(pc[fin], minlength=L + 1)
        c0 = np.bincount(pc[fin], weights=y[fin], minlength=L + 1) / np.maximum(cnt, 1)
        X.append(bits[fin])
        Y.append(y[fin] - c0[pc[fin]])
    X, Y = np.concatenate(X), np.concatenate(Y)
    if len(Y) == 0:
        return np.zeros(L)
    return np.linalg.lstsq(X - X.mean(0), Y - Y.mean(), rcond=None)[0]
