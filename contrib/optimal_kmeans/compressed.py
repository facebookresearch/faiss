# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Compressed intermediate tables (``"GPU,compressed"``, chapter 7).

T1 is never stored: its blocks are generated on the GPU when a combination
needs them. The intermediate tables are compressed block by block in RAM
(OptimalKMeansCompressedLevel). A combination streams the input blocks of
each output block through a cache of blocks on the GPU (generated or
decoded there) and the output blocks are compressed by CPU threads. The last
combination (one row) and the splits of the backtracking are computed
exactly on the CPU by OptimalKMeansExactEngine.
"""

import concurrent.futures
import threading
import time

import numpy as np
import torch

import faiss

from . import blocks
from .blocks import block_order, block_pairs, fit_offsets, paired_order
from .cpu import make_params, stats_to_dict
from .gpu import fptr, u64ptr, using_stream


class BlockCache:
    """Blocks of 2^L floats on the GPU, by (level, block). T1 blocks are
    generated, the blocks of the compressed levels decoded (by the
    loader, on the stream of the combinations). A block l of a level is read
    by the output blocks that contain l, so eviction takes the highest
    popcount first (LRU among equal popcounts)."""

    def __init__(self, loader, levels, nslots, L, device):
        self.loader, self.levels = loader, levels
        self.nslots, self.L = nslots, L
        self.slots = torch.empty((nslots, 1 << L), dtype=torch.float32,
                                 device=torch.device("cuda", device))
        self.free = list(range(nslots))[::-1]
        self.where = {}         # (level, block) -> slot
        self.lru = {}           # popcount -> {slot: key}, oldest first
        self.hits = self.misses = 0

    def get(self, c, blk, busy):
        """Slot of block blk of level c (1: T1), loaded if needed; the slots
        in busy (used by the batch being assembled) are not evicted."""
        key = (c, blk)
        pc = bin(blk).count("1")
        slot = self.where.get(key)
        if slot is not None:
            self.hits += 1
            od = self.lru[pc]
            od[slot] = od.pop(slot)      # most recent last
            return slot
        self.misses += 1
        slot = self.free.pop() if self.free else self.evict(busy)
        out = fptr(self.slots[slot])
        if c == 1:
            self.loader.cost1_block(blk, out)
        else:
            self.loader.decode_block(self.levels[c], blk, out)
        self.where[key] = slot
        self.lru.setdefault(pc, {})[slot] = key
        return slot

    def evict(self, busy):
        for pc in sorted(self.lru, reverse=True):
            od = self.lru[pc]
            for slot, key in od.items():
                if slot not in busy:
                    del od[slot]
                    del self.where[key]
                    return slot
        raise RuntimeError("block cache too small for one batch")


class CompressedGpuBackend:
    """Version ``"GPU,compressed"``: see the module docstring."""

    # options of the driver, the others are fields of GpuOptimalKMeansParams
    driver_options = ("device", "block_bits", "g", "q", "f", "sub_bits",
                      "fit_blocks", "cache_blocks", "batch", "nthreads",
                      "max_candidates", "engine_cache_bytes",
                      "max_pending_bytes")

    def __init__(self, flags, options):
        o = dict(options)
        self.device = int(o.pop("device", torch.cuda.current_device()))
        self.block_bits = int(o.pop("block_bits", 24))
        self.g = int(o.pop("g", 64))
        self.q = int(o.pop("q", 4))
        self.f = float(o.pop("f", 0.1))
        self.sub_bits = int(o.pop("sub_bits", 16))
        self.fit_blocks = int(o.pop("fit_blocks", 8))
        self.cache_blocks = o.pop("cache_blocks", None)
        self.batch = int(o.pop("batch", 16))
        self.nthreads = int(o.pop("nthreads", blocks.default_nthreads()))
        self.max_pending_bytes = int(o.pop("max_pending_bytes", 32 << 30))
        ep = faiss.OptimalKMeansExactEngineParams()
        ep.max_candidates = int(o.pop("max_candidates", ep.max_candidates))
        ep.cache_bytes = int(o.pop("engine_cache_bytes", ep.cache_bytes))
        ep.nthreads = self.nthreads
        self.engine_params = ep
        self.params = make_params(faiss.GpuOptimalKMeansParams(), o)
        self.res = faiss.StandardGpuResources()
        self.host_bufs = []      # free pinned (cost, split) buffers of 2^L

    def host_buffer(self, L):
        """Pinned host buffers for an output block (fast copies from the
        GPU), reused once the block is encoded."""
        if self.host_bufs and len(self.host_bufs[-1][0]) == 1 << L:
            return self.host_bufs.pop()
        return (torch.empty(1 << L, dtype=torch.float32, pin_memory=True),
                torch.empty(1 << L, dtype=torch.int64, pin_memory=True))

    def run(self, xt, k, stats, verbose=False):
        """Returns cost, assign; fills stats."""
        n, d = xt.shape
        U = (1 << n) - 1
        gen = faiss.OptimalKMeansCost1(n, d, faiss.swig_ptr(xt))
        if k == 1:
            return np.float32(gen.entry(U)), np.zeros(n, dtype=np.int64)
        from .optimal_kmeans import chain_schedule
        ops = chain_schedule(k)
        stats["schedule"] = ops
        L = min(self.block_bits, n)
        m = n - L
        dev = self.device
        levels = {}
        made = {}
        eng = faiss.OptimalKMeansExactEngine(gen, n, L, self.engine_params)
        with torch.cuda.device(dev), using_stream(self.res):
            if len(ops) > 1:
                codec = faiss.OptimalKMeansCodec(L, self.g, self.q, self.sub_bits)
                comb = faiss.GpuOptimalKMeansCombiner(self.res, dev, L, n, self.params)
                loader = faiss.GpuOptimalKMeansBlockLoader(self.res, dev, gen, L)
                nslots = self.cache_blocks
                if nslots is None:
                    # all the free memory but 4 GB for the workspace, at most
                    # the blocks of two tables
                    free = torch.cuda.mem_get_info(dev)[0]
                    nslots = min(int((free - (4 << 30)) // (4 << L)), 2 << m)
                cache = BlockCache(loader, levels, max(4, int(nslots)), L, dev)
            for i, (a, b) in enumerate(ops[:-1]):
                c = a + b
                t0 = time.time()
                lv = faiss.OptimalKMeansCompressedLevel(c, a, b, n, codec)
                # last stored level: its exact entries are chosen by their
                # value in the final combination, 1 + c or c + c
                final = None
                if i == len(ops) - 2:
                    final = "t1" if ops[-1] == (1, c) else "pair"
                st = self.combine(comb, cache, lv, levels.get(a), levels.get(b),
                                  final, n, L, verbose)
                levels[c] = lv
                made[c] = (a, b)
                eng.add_level(lv)
                N = 1 << n
                st.update(a=a, b=b, time_s=time.time() - t0,
                          level_bytes=lv.nbytes(), bytes_per_entry=lv.nbytes() / N,
                          exact_fraction=lv.nexact() / N,
                          certified_fraction=lv.ncert() / N)
                stats["combinations"].append(st)
                if verbose:
                    print(f"combine {a}+{b} -> {c}: {st['time_s']:.3f} s, "
                          f"{st['bytes_per_entry']:.3f} B/entry, exact "
                          f"{st['exact_fraction']:.2%}, certified "
                          f"{st['certified_fraction']:.2%}, block cache hits "
                          f"{st['cache_hits']} misses {st['cache_misses']}")
            if len(ops) > 1:
                del cache, comb, loader

        # last combination and backtracking: exact values on the CPU
        fa, fb = ops[-1]
        made[k] = (fa, fb)
        t0 = time.time()
        cost = np.zeros(1, dtype=np.float32)
        split = np.zeros(1, dtype=np.uint64)
        eng.row(U, fa, fb, faiss.swig_ptr(cost), faiss.swig_ptr(split))
        t_row = time.time() - t0
        assign = -np.ones(n, dtype=np.int64)

        def backtrack(c, mask, label):
            if c == 1:
                for j in range(n):
                    if (mask >> j) & 1:
                        assign[j] = label
                return
            a, b = made[c]
            if c == k:
                s = int(split[0])
            else:
                vc = np.zeros(1, dtype=np.float32)
                vs = np.zeros(1, dtype=np.uint64)
                eng.value(c, mask, faiss.swig_ptr(vc), faiss.swig_ptr(vs))
                s = int(vs[0])
            backtrack(a, mask & s, label)
            backtrack(b, mask & ~s, label + a)

        backtrack(k, U, 0)
        rows = {c: eng.rows(c) for c in levels}
        stats["combinations"].append(dict(
            a=fa, b=fb, time_s=time.time() - t0, row_time_s=t_row,
            recomputed_rows=rows))
        if verbose:
            print(f"combine {fa}+{fb} (full set): {time.time() - t0:.3f} s, "
                  f"recomputed rows {rows}")
        stats["levels_bytes"] = sum(lv.nbytes() for lv in levels.values())
        return np.float32(cost[0]), assign

    def combine(self, comb, cache, lv, in_a, in_b, final, n, L, verbose=False):
        """Combination a + b -> c: the output blocks on the GPU, compressed
        into lv by CPU threads. final: None, or the final combination when
        lv is the last stored level, "t1" (1 + c) or "pair" (c + c)."""
        a, b, c = lv.a, lv.b, lv.c
        sym = a == b
        m = n - L
        M = (1 << m) - 1
        dev = torch.device("cuda", self.device)
        kfit = min(self.fit_blocks, 1 << m)
        order = paired_order(m, kfit) if final == "pair" else block_order(m, kfit)
        t1_tmp = torch.empty(1 << L, dtype=torch.float32, device=dev) \
            if final == "t1" else None
        held = {}       # final == "pair": blocks waiting for their complement
        acc_c = torch.empty(1 << L, dtype=torch.float32, device=dev)
        acc_s = torch.empty(1 << L, dtype=torch.int64, device=dev)
        bsize = max(1, min(max(self.batch, cache.nslots // 4), cache.nslots // 2))
        h0, m0 = cache.hits, cache.misses
        comb.get_stats(None, True)
        # output blocks waiting for the encoder: at most max_pending (and at
        # least the blocks that wait for the fit, plus a held complement)
        max_pending = max(kfit + 2, self.max_pending_bytes // (12 << L))
        room = threading.Semaphore(max_pending)
        pool = concurrent.futures.ThreadPoolExecutor(self.nthreads)
        futures = []
        fit = []
        t_enc = [0.0]
        lock = threading.Lock()
        tm = dict(wait_encoder=0.0, gpu_and_copy=0.0, fit=0.0)
        t0 = t_print = time.time()

        def encode(s, buf, other):
            t = time.time()
            try:
                hc, hs = buf[0].numpy(), buf[1].numpy()
                faiss.optimal_kmeans_encode_block(
                    lv, s, faiss.swig_ptr(hc), faiss.swig_ptr(hs.view(np.uint64)),
                    in_a, in_b, self.f,
                    None if other is None else faiss.swig_ptr(other))
            finally:
                with lock:
                    self.host_bufs.append(buf)
                room.release()
            with lock:
                t_enc[0] += time.time() - t
        try:
            for i, s in enumerate(order):
                if verbose and time.time() - t_print > 10:
                    t_print = time.time()
                    print(f"  combine {a}+{b} -> {c}: {i}/{len(order)} blocks, "
                          f"{t_print - t0:.0f} s", flush=True)
                acc_c.fill_(float("inf"))
                acc_s.zero_()
                comb.block_begin(n, L, s, sym, fptr(acc_c), u64ptr(acc_s))
                prs = block_pairs(s, sym)
                for j in range(0, len(prs), bsize):
                    ch = prs[j:j + bsize]
                    busy = set()
                    aslots, bslots = [], []
                    for l, r in ch:
                        sa = cache.get(a, l, busy)
                        busy.add(sa)
                        sb = cache.get(b, r, busy)
                        busy.add(sb)
                        aslots.append(sa)
                        bslots.append(sb)
                    # (the arrays must outlive the call)
                    lh = np.array([p[0] for p in ch], dtype=np.uint64)
                    rh = np.array([p[1] for p in ch], dtype=np.uint64)
                    asl = np.array(aslots, dtype=np.int32)
                    bsl = np.array(bslots, dtype=np.int32)
                    comb.block_pairs(len(ch), faiss.swig_ptr(lh), faiss.swig_ptr(rh),
                                     fptr(cache.slots), faiss.swig_ptr(asl),
                                     faiss.swig_ptr(bsl))
                comb.block_end()
                t = time.time()
                room.acquire()
                tm["wait_encoder"] += time.time() - t
                t = time.time()
                with lock:
                    buf = self.host_buffer(L)
                buf[0].copy_(acc_c, non_blocking=True)
                buf[1].copy_(acc_s, non_blocking=True)
                torch.cuda.current_stream().synchronize()
                hc = buf[0].numpy()
                tm["gpu_and_copy"] += time.time() - t
                # the other term of the final candidates, reversed: entry z of
                # block s pairs with entry mask ^ z of block M ^ s
                if final == "t1":
                    cache.loader.cost1_block(M ^ s, fptr(t1_tmp))
                    items = [(s, buf, t1_tmp.flip(0).cpu().numpy())]
                elif final == "pair":
                    if M ^ s == s:
                        items = [(s, buf, hc[::-1].copy())]
                    elif M ^ s in held:
                        buf2 = held.pop(M ^ s)
                        items = [(s, buf, buf2[0].numpy()[::-1].copy()),
                                 (M ^ s, buf2, hc[::-1].copy())]
                    else:
                        held[s] = buf
                        continue
                else:
                    items = [(s, buf, None)]
                if lv.o.size() == 0:
                    # the first kfit blocks wait for the offsets of the level
                    fit += items
                    if len(fit) < kfit:
                        continue
                    t = time.time()
                    o = fit_offsets(L, [it[1][0].numpy() for it in fit])
                    tm["fit"] += time.time() - t
                    lv.set_offsets(faiss.swig_ptr(np.ascontiguousarray(o)))
                    items, fit = fit, []
                futures += [pool.submit(encode, *it) for it in items]
            tm["loop"] = time.time() - t0
            for fu in futures:
                fu.result()
            tm["tail"] = time.time() - t0 - tm["loop"]
        finally:
            pool.shutdown(wait=True)
        st = faiss.OptimalKMeansStats()
        comb.get_stats(st, True)
        return dict(stats_to_dict(st), block_bits=L, encode_time_s=t_enc[0],
                    timings_s=tm,
                    cache_hits=cache.hits - h0, cache_misses=cache.misses - m0)
