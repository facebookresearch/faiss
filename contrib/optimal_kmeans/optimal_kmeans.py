# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Entry point of the exact (globally optimal) k-means.

``optimal_kmeans(xt, k)`` returns the clustering of the n points ``xt`` into k
non-empty clusters with the smallest sum of squared distances to the cluster
centroids. See ``README.md`` for the documentation index.
"""

import time

import numpy as np

from . import reference

# version string -> backend; the flags of a version are its comma-separated words
_BASES = ("py", "C", "GPU", "multigpu")
_FLAGS = {"py": (), "C": ("pruned", "threads"), "GPU": ("compressed",),
          "multigpu": ("disk_cache", "distributed")}


def chain_schedule(k):
    """Combinations ``(a, b)`` that build the k-cluster table from T1.

    ``k`` is decomposed recursively into ``k/2 + k/2`` (k even) or
    ``1 + (k - 1)`` (k odd), i.e. a chain of doublings ``(c, c)`` and additions
    of one cluster ``(1, c)``. Example: k = 7 gives (1, 1), (1, 2), (3, 3),
    (1, 6): the tables of 2, 3, 6 and 7 clusters.
    """
    if k < 1:
        raise ValueError("k must be >= 1")
    ops = []
    c = 1
    for bit in bin(k)[3:]:
        ops.append((c, c))
        c *= 2
        if bit == "1":
            ops.append((1, c))
            c += 1
    return ops


def parse_version(version):
    """Split a version string such as ``"C,pruned"`` into (base, set of flags)."""
    words = [w.strip() for w in version.split(",") if w.strip()]
    if not words or words[0] not in _BASES:
        raise ValueError(f"unknown version {version!r}: must start with one of {_BASES}")
    base, flags = words[0], set(words[1:])
    bad = flags - set(_FLAGS[base])
    if bad:
        raise ValueError(f"version {version!r}: unknown flags {sorted(bad)} for {base!r} "
                         f"(allowed: {list(_FLAGS[base])})")
    return base, flags


def _check_options(options, allowed, version):
    options = dict(options or {})
    bad = set(options) - set(allowed)
    if bad:
        raise ValueError(f"version {version!r}: unknown options {sorted(bad)} "
                         f"(allowed: {sorted(allowed)})")
    return options


def _check_input(xt, k):
    xt = np.ascontiguousarray(xt, dtype="float32")
    if xt.ndim != 2:
        raise ValueError("xt must be a 2D array (n, d)")
    n = xt.shape[0]
    if not 1 <= k <= n:
        raise ValueError(f"need 1 <= k <= n (k={k}, n={n})")
    if n > 40:
        raise ValueError(f"n = {n} points: at most 40 are supported")
    if np.unique(xt, axis=0).shape[0] != n:
        raise ValueError(
            "duplicate rows after float32 conversion are not supported")
    return xt


class _Backend:
    """What a version provides: T1 and the two kinds of combinations."""

    def cost1(self, xt):
        raise NotImplementedError

    def combine(self, A, B, sym):
        """Full combination: returns (cost table, split table, stats dict)."""
        raise NotImplementedError

    def combine_full_set(self, A, B):
        """Last combination, full set only: returns (cost, split, stats dict)."""
        raise NotImplementedError

    def combine_full_set_cost1(self, xt, B):
        """combine_full_set(T1, B). A version can generate T1 by chunks
        instead of storing the whole table."""
        return self.combine_full_set(self.cost1(xt), B)

    # a backend that does not store whole tables implements instead
    # run(xt, k, stats, verbose) -> (cost, assign)


class _PyBackend(_Backend):
    options = ()

    def __init__(self, flags, options):
        pass

    def cost1(self, xt):
        return reference.cost1_table(xt)

    def combine(self, A, B, sym):
        C, split = reference.combine(A, B)
        return C, split, {}

    def combine_full_set(self, A, B):
        cost, split = reference.combine_full_set(A, B)
        return cost, split, {}


def _c_backend(flags, options):
    from .cpu import CBackend
    return CBackend(flags, options)


# fields of OptimalKMeansCombineParams that can be set in options
_c_backend.options = ("guess_bits", "guess_bits_ctx", "dense_rate", "samples",
                      "rebuild_shift", "region_level",
                      # options of the "threads" driver
                      "nthreads", "block_bits")

def _gpu_backend(flags, options):
    if "compressed" in flags:
        from .compressed import CompressedGpuBackend
        return CompressedGpuBackend(flags, options)
    from .gpu import GpuBackend
    return GpuBackend(flags, options)


# fields of GpuOptimalKMeansParams and options of the driver
_gpu_backend.options = ("mode", "dense_rate", "dense_work_log2", "guess_low",
                        "guess_bits_ctx", "offset_scale", "root9", "group_bits",
                        "device", "block_bits",
                        # options of the "compressed" driver
                        "g", "q", "f", "sub_bits", "fit_blocks", "cache_blocks",
                        "batch", "nthreads", "max_candidates",
                        "engine_cache_bytes", "max_pending_bytes")


def _multigpu_backend(flags, options):
    from .compressed import CompressedGpuBackend
    return CompressedGpuBackend(flags, options, multi=True)


# the options of "GPU,compressed", with the list of GPUs instead of one, and
# the options of the flag "disk_cache"
_multigpu_backend.options = tuple(
    o for o in _gpu_backend.options if o != "device") + (
        "devices", "cache_dir", "disk_cache_bytes", "keep_cache")

_BACKENDS = {"py": _PyBackend, "C": _c_backend, "GPU": _gpu_backend,
             "multigpu": _multigpu_backend}


def optimal_kmeans(xt, k, verbose=False, return_what="cost,assign", version="py",
                   options=None):
    """Exact k-means: the partition of the points into k non-empty clusters with
    the smallest sum of squared errors (SSE).

    Args:
        xt: ``(n, d)`` float32 array of n points (n <= 40; the practical limit
            depends on the version, see ``README.md``).
        k: number of clusters, ``1 <= k <= n``.
        verbose: print the progress of the combinations.
        return_what: comma-separated list of the returned values, among
            ``cost`` (the optimal SSE, float32), ``assign`` (cluster number of
            each point, int64 array of size n) and ``stats`` (dict of timings and
            counters). Default ``"cost,assign"``.
        version: implementation and its flags, e.g. ``"py"``, ``"C"`` or
            ``"C,pruned"``, ``"C,pruned,threads"``, ``"GPU"``,
            ``"GPU,compressed"``, ``"multigpu"``, ``"multigpu,disk_cache"``,
            ``"multigpu,distributed"``.
        options: dict of parameters of the chosen version (see the chapter of
            the version in the documentation). Unknown keys raise an error.

    Returns:
        a tuple with the items of ``return_what`` (a single value if there is
        only one item).
    """
    base, flags = parse_version(version)
    backend_cls = _BACKENDS[base]
    options = _check_options(options, backend_cls.options, version)
    xt = _check_input(xt, k)
    items = [w.strip() for w in return_what.split(",") if w.strip()]
    for w in items:
        if w not in ("cost", "assign", "stats"):
            raise ValueError(f"unknown return_what item {w!r}")

    n = xt.shape[0]
    t_start = time.time()
    backend = backend_cls(flags, options)
    stats = {"version": version, "n": n, "k": k, "combinations": []}

    if hasattr(backend, "run"):
        cost, assign = backend.run(xt, k, stats, verbose)
        stats["time_s"] = time.time() - t_start
        out = {"cost": cost, "assign": assign, "stats": stats}
        res = tuple(out[w] for w in items)
        return res[0] if len(res) == 1 else res

    ops = chain_schedule(k)
    stats["schedule"] = ops
    stats["cost1_time_s"] = 0.0
    tables = {}

    def need_cost1():
        # T1 is computed again for each combination that reads it, rather
        # than kept in memory from one to the next
        if 1 not in tables:
            t0 = time.time()
            tables[1] = backend.cost1(xt)
            stats["cost1_time_s"] += time.time() - t0
            if verbose:
                print(f"T1: {time.time() - t0:.3f} s")

    splits = {}
    made = {}
    U = (1 << n) - 1
    full_split = None
    for i, (a, b) in enumerate(ops):
        c = a + b
        cost1_by_chunks = (i == len(ops) - 1 and a == 1 and b != 1
                           and 1 not in tables)
        if a == 1 and not cost1_by_chunks:
            need_cost1()
        t0 = time.time()
        if cost1_by_chunks:
            # only C^k[U] is needed: the last combination is a single row,
            # here with T1 generated by chunks
            cost, full_split, st = backend.combine_full_set_cost1(xt, tables[b])
        elif i == len(ops) - 1:
            # the same, with the tables in memory
            cost, full_split, st = backend.combine_full_set(tables[a], tables[b])
        else:
            cost, split, st = backend.combine(tables[a], tables[b], sym=a == b)
            tables[c] = cost
            splits[c] = split
        made[c] = (a, b)
        st = dict(st, a=a, b=b, time_s=time.time() - t0)
        stats["combinations"].append(st)
        if verbose:
            print(f"combine {a}+{b} -> {c}: {st['time_s']:.3f} s")
        # free the tables that the next combination does not read
        nxt = ops[i + 1] if i + 1 < len(ops) else ()
        for x in list(tables):
            if x not in nxt:
                del tables[x]

    if k == 1:
        need_cost1()
        cost = tables[1][U]
        full_split = None
    cost = np.float32(float(cost))

    assign = -np.ones(n, dtype=np.int64)

    def backtrack(c, mask, label):
        if c == 1:
            for j in range(n):
                if (mask >> j) & 1:
                    assign[j] = label
            return
        a, b = made[c]
        s = full_split if mask == U and c == k else int(splits[c][mask])
        backtrack(a, mask & s, label)
        backtrack(b, mask & ~s, label + a)

    if k == 1:
        assign[:] = 0
    else:
        backtrack(k, U, 0)
    # backtrack is a recursive closure (a reference cycle): free the tables
    # now rather than at the next garbage collection (GPU memory)
    splits.clear()
    tables.clear()
    stats["time_s"] = time.time() - t_start
    if verbose:
        print(f"cost {cost}, total {stats['time_s']:.3f} s")
    out = {"cost": cost, "assign": assign, "stats": stats}
    res = tuple(out[w] for w in items)
    return res[0] if len(res) == 1 else res
