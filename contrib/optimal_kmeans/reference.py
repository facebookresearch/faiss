# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""NumPy reference implementation (version ``"py"``).

The other versions return the same cost tables.
The functions here are the executable specification of the three building
blocks (see ``01_reference.md``):

* ``cost1_table``: the cost of every subset of points as one cluster (T1);
* ``combine``: the min-plus combination of two cost tables, with splits;
* ``combine_full_set``: the same, for the full set only (last combination).
"""

import numpy as np

# number of low points whose 3**L disjoint pairs are enumerated at once
_LOW_BITS = 12


def gram_matrix(xt):
    """Gram matrix of the points in double precision.

    ``G[a, b] = sum_l x[a, l] * x[b, l]``, accumulated over ``l`` in increasing
    order (one rounding per product and per addition, as in the C++ code).
    """
    xd = np.ascontiguousarray(xt, dtype="float64")
    n, d = xd.shape
    G = np.zeros((n, n))
    for l in range(d):
        G += np.outer(xd[:, l], xd[:, l])
    return G


def cost1_table(xt):
    """Cost of every subset of the ``n`` points as a single cluster (T1).

    Subset ``S`` is the n-bit integer whose bit ``b`` is set if point ``b`` is
    in ``S``. With ``s2 = sum_b |x_b|^2`` and ``sg = |sum_b x_b|^2`` over the
    points of ``S``, ``T1[S] = float32(s2 - sg / |S|)`` and ``T1[0] = 0``.

    Both sums are computed in double, adding the points of ``S`` from the
    highest to the lowest::

        sg = (sg + G[b, b]) + 2 * cross_b,      s2 = s2 + G[b, b]

    where ``cross_b`` is the sum of ``G[b, k]`` over the points ``k > b`` of
    ``S``, added in decreasing ``k`` starting from 0. The C++ and CUDA versions
    run the same sequence of double operations, so they give the same tables.
    """
    xt = np.asarray(xt, dtype="float32")
    n = xt.shape[0]
    N = 1 << n
    G = gram_matrix(xt)
    S = np.arange(N, dtype=np.int64)
    s2 = np.zeros(N)
    sg = np.zeros(N)
    ns = np.zeros(N, dtype=np.int64)
    # cross[j][S] = sum of G[j, k] over the points k of S already added
    cross = np.zeros((n, N))
    for b in range(n - 1, -1, -1):
        sel = ((S >> b) & 1).astype(bool)
        sg[sel] = (sg[sel] + G[b, b]) + 2.0 * cross[b, sel]
        s2[sel] = s2[sel] + G[b, b]
        ns[sel] += 1
        for j in range(b):
            cross[j, sel] = cross[j, sel] + G[j, b]
    T1 = np.zeros(N, dtype="float32")
    nz = ns > 0
    T1[nz] = (s2[nz] - sg[nz] / ns[nz]).astype("float32")
    return T1


def ordered_bits(cost):
    """Map float32 costs to uint64 integers with the same order.

    ``-0`` and ``+0`` map to the same value, as the float comparison treats
    them as equal. Used to compare (cost, split) pairs as single integers.
    """
    c = np.asarray(cost, dtype="float32") + np.float32(0)    # -0 -> +0
    bits = c.view(np.uint32).astype(np.uint64)
    neg = (bits >> np.uint64(31)) == 1
    return np.where(neg, bits ^ np.uint64(0xFFFFFFFF), bits ^ np.uint64(0x80000000))


def _disjoint_pairs(nbits):
    """All ``3**nbits`` pairs ``(l, r)`` of disjoint nbits-bit integers."""
    l = np.zeros(1, dtype=np.int64)
    r = np.zeros(1, dtype=np.int64)
    for b in range(nbits):
        bit = np.int64(1 << b)
        l = np.concatenate([l, l | bit, l])
        r = np.concatenate([r, r, r | bit])
    return l, r


def combine(A, B):
    """Min-plus combination of two cost tables.

    For every subset ``S``::

        C[S], split[S] = min over L subset of S of (A[L] + B[S ^ L], L)

    The sum is a float32 addition (rounded to nearest) and the minimum is
    lexicographic: smallest cost, then smallest ``L``. ``split[S]`` is the A
    part of the best division. There are ``3**n`` candidates ``(L, S ^ L)``.

    Returns ``C`` (float32) and ``split`` (int64).
    """
    A = np.asarray(A, dtype="float32")
    B = np.asarray(B, dtype="float32")
    N = len(A)
    assert len(B) == N and N & (N - 1) == 0
    n = N.bit_length() - 1
    lo = min(n, _LOW_BITS)
    l_lo, r_lo = _disjoint_pairs(lo)
    l_hi, r_hi = _disjoint_pairs(n - lo)
    best = np.full(N, np.iinfo(np.uint64).max, dtype=np.uint64)
    for lh, rh in zip(l_hi, r_hi):
        L = (lh << lo) | l_lo
        R = (rh << lo) | r_lo
        key = (ordered_bits(A[L] + B[R]) << np.uint64(32)) | L.astype(np.uint64)
        np.minimum.at(best, L | R, key)
    split = (best & np.uint64(0xFFFFFFFF)).astype(np.int64)
    S = np.arange(N, dtype=np.int64)
    # recompute the cost from the split: bitwise the winning sum (also its -0)
    C = A[split] + B[S ^ split]
    return C, split


def combine_full_set(A, B):
    """``combine`` for the full set ``U = 2**n - 1`` only: returns (cost, split)."""
    A = np.asarray(A, dtype="float32")
    B = np.asarray(B, dtype="float32")
    N = len(A)
    L = np.arange(N, dtype=np.int64)
    key = (ordered_bits(A + B[::-1]) << np.uint64(32)) | L.astype(np.uint64)
    split = int(np.argmin(key))
    return A[split] + B[(N - 1) ^ split], split
