# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""GPU version (``"GPU"``, chapter 6): all the tables are torch tensors in
the memory of one GPU, the combination runs block by block in the CUDA code
of faiss/gpu/impl/optimal_kmeans."""

import contextlib

import torch

import faiss

from .cpu import make_params, stats_to_dict


def fptr(t):
    """float* of a float32 tensor (on CPU or GPU)"""
    assert t.is_contiguous() and t.dtype == torch.float32
    return faiss.cast_integer_to_float_ptr(
        t.untyped_storage().data_ptr() + t.storage_offset() * 4)


def u64ptr(t):
    """uint64_t* of an int64 tensor (splits are < 2^40, the bits are the same)"""
    assert t.is_contiguous() and t.dtype == torch.int64
    return faiss.cast_integer_to_uint64_ptr(
        t.untyped_storage().data_ptr() + t.storage_offset() * 8)


@contextlib.contextmanager
def using_stream(res):
    """The GPU work of the Faiss resources res goes to the current torch
    stream of the current device. Same as faiss.contrib.torch_utils.
    using_stream, which is not imported: importing torch_utils replaces the
    methods of the Faiss classes for torch tensors, in the whole process."""
    dev = torch.cuda.current_device()
    prior = res.getDefaultStream(dev)
    res.setDefaultStream(dev, faiss.cast_integer_to_cudastream_t(
        torch.cuda.current_stream().cuda_stream))
    try:
        yield
    finally:
        res.setDefaultStream(dev, prior)


class SplitTable:
    """Split table of a combination, on the GPU or in RAM. The driver only
    reads a few entries for the backtracking (``split[mask]``)."""

    def __init__(self, t):
        self.t = t

    def __getitem__(self, i):
        return int(self.t[i])

    def to_host(self):
        if self.t.is_cuda:
            self.t = self.t.cpu()


class GpuBackend:
    """Version ``"GPU"``: tables on one GPU, blocks of 2^block_bits groups
    combined by GpuOptimalKMeansCombiner."""

    # options of the driver, the others are fields of GpuOptimalKMeansParams
    driver_options = ("device", "block_bits")

    def __init__(self, flags, options):
        options = dict(options)
        self.device = int(options.pop("device", torch.cuda.current_device()))
        self.block_bits = int(options.pop("block_bits", 24))
        self.params = make_params(faiss.GpuOptimalKMeansParams(), options)
        self.res = faiss.StandardGpuResources()
        self.combiner = None
        self.combiner_size = (0, 0)
        self.splits = []   # SplitTables returned so far, oldest first

    def get_combiner(self, n, L):
        if self.combiner is None or self.combiner_size < (L, n):
            self.combiner = None
            self.combiner = faiss.GpuOptimalKMeansCombiner(
                self.res, self.device, L, n, self.params)
            self.combiner_size = (L, n)
        return self.combiner

    def empty(self, N, dtype):
        return torch.empty(N, dtype=dtype, device=torch.device("cuda", self.device))

    def cost1(self, xt):
        n, d = xt.shape
        gen = faiss.OptimalKMeansCost1(n, d, faiss.swig_ptr(xt))
        T1 = self.empty(1 << n, torch.float32)
        L = min(n, 26)
        with torch.cuda.device(self.device), using_stream(self.res):
            for blk in range(1 << (n - L)):
                faiss.gpu_optimal_kmeans_cost1(
                    self.res, self.device, gen, L, blk,
                    fptr(T1[blk << L:(blk + 1) << L]))
        return T1

    def make_room(self, nbytes):
        """Move the oldest split tables to RAM until nbytes of GPU memory are
        free. The memory cached by torch is released first: it may be too
        fragmented for the large tables."""
        torch.cuda.empty_cache()
        for sp in self.splits:
            if torch.cuda.mem_get_info(self.device)[0] >= nbytes:
                return
            sp.to_host()
            torch.cuda.empty_cache()

    def combine(self, A, B, sym):
        """Blocks in order of increasing number of context points: a block
        reads its context guesses from finished blocks (chapter 5)."""
        n = len(A).bit_length() - 1
        L = min(self.block_bits, n)
        comb = self.get_combiner(n, L)
        # output costs and splits, plus 10% for the workspace
        self.make_room(int(1.1 * (12 << n)))
        with torch.cuda.device(self.device), using_stream(self.res):
            C = torch.full((1 << n,), float("inf"), dtype=torch.float32,
                           device=A.device)
            split = torch.zeros(1 << n, dtype=torch.int64, device=A.device)
            order = sorted(range(1 << (n - L)), key=lambda s: bin(s).count("1"))
            for s_hi in order:
                sl = slice(s_hi << L, (s_hi + 1) << L)
                comb.combine_block(n, L, s_hi, fptr(A), fptr(B), sym, u64ptr(split),
                                   fptr(C[sl]), u64ptr(split[sl]))
            st = faiss.OptimalKMeansStats()
            comb.get_stats(st, True)
        split = SplitTable(split)
        self.splits.append(split)
        return C, split, dict(stats_to_dict(st), block_bits=L)

    def combine_full_set(self, A, B):
        return self.full_set_row(B, lambda lo, hi: A[lo:hi])

    def combine_full_set_cost1(self, xt, B):
        """The row with T1 generated on the GPU, chunk by chunk."""
        n, d = xt.shape
        gen = faiss.OptimalKMeansCost1(n, d, faiss.swig_ptr(xt))
        L = min(n, 24)
        A = self.empty(1 << L, torch.float32)

        def t1_chunk(lo, hi):
            faiss.gpu_optimal_kmeans_cost1(self.res, self.device, gen, L, lo >> L,
                                           fptr(A))
            return A

        return self.full_set_row(B, t1_chunk, L)

    def full_set_row(self, B, get_A, L=24):
        """min over L of (A[L] + B[U ^ L], L), by chunks of 2^L candidates;
        get_A(lo, hi) gives the entries lo..hi-1 of A (torch additions are
        float32 rounded to nearest, as in the C++ code)."""
        n = len(B).bit_length() - 1
        U = (1 << n) - 1
        best = None
        chunk = 1 << min(n, L)
        with torch.cuda.device(self.device), using_stream(self.res):
            for lo in range(0, 1 << n, chunk):
                hi = lo + chunk
                # B[U ^ L] for L in [lo, hi) is B[U - L]: B[U-hi+1 .. U-lo] reversed
                c = get_A(lo, hi) + torch.flip(B[U - hi + 1:U - lo + 1], [0])
                m = c.min()
                i = int(torch.nonzero(c == m)[0, 0])   # smallest split on ties
                cand = (float(m), lo + i)
                if best is None or cand < best:
                    best = cand
        return best[0], best[1], {}
