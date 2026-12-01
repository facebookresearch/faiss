# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Compressed intermediate tables (``"GPU,compressed"``, chapter 7), on one
or several GPUs (``"multigpu"``, chapter 8).

T1 is never stored: its blocks are generated on the GPU when a combination
needs them. The intermediate tables are compressed block by block in RAM
(OptimalKMeansCompressedLevel). A combination streams the input blocks of
each output block through a cache of blocks on the GPU (generated or
decoded there) and the output blocks are compressed by CPU threads. The last
combination (one row) and the splits of the backtracking are computed
exactly on the CPU by OptimalKMeansExactEngine. With several GPUs, one
thread per GPU takes the output blocks from a shared queue.
"""

import concurrent.futures
import contextlib
import os
import shutil
import tempfile
import threading
import time

import numpy as np
import torch

import faiss

from . import blocks
from .blocks import (block_order, block_pairs, fit_offsets, paired_order,
                     rank_orders)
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


class GpuWorker:
    """The objects of one GPU: Faiss resources, combiner, block loader,
    block cache, accumulators. Used by one thread at a time, on the torch
    stream of its device (``ctx``)."""

    def __init__(self, dev, gen, levels, n, L, params, cache_blocks):
        self.dev = dev
        self.L = L
        self.res = faiss.StandardGpuResources()
        with self.ctx():
            self.comb = faiss.GpuOptimalKMeansCombiner(self.res, dev, L, n, params)
            self.loader = faiss.GpuOptimalKMeansBlockLoader(self.res, dev, gen, L)
            nslots = cache_blocks
            if nslots is None:
                # all the free memory but 4 GB for the workspace, at most the
                # blocks of two tables
                free = torch.cuda.mem_get_info(dev)[0]
                nslots = min(int((free - (4 << 30)) // (4 << L)), 2 << (n - L))
            self.cache = BlockCache(self.loader, levels, max(4, int(nslots)), L, dev)
            d = torch.device("cuda", dev)
            self.acc_c = torch.empty(1 << L, dtype=torch.float32, device=d)
            self.acc_s = torch.empty(1 << L, dtype=torch.int64, device=d)
            self.t1_tmp = torch.empty(1 << L, dtype=torch.float32, device=d)

    @contextlib.contextmanager
    def ctx(self):
        with torch.cuda.device(self.dev), using_stream(self.res):
            yield

    def combine_block(self, s, a, b, n, batch):
        """Output block s of the combination a + b into (acc_c, acc_s)."""
        L, cache = self.L, self.cache
        sym = a == b
        self.acc_c.fill_(float("inf"))
        self.acc_s.zero_()
        self.comb.block_begin(n, L, s, sym, fptr(self.acc_c), u64ptr(self.acc_s))
        prs = block_pairs(s, sym)
        # a batch pins at most 2 slots per pair
        bsize = max(1, min(max(batch, cache.nslots // 4), cache.nslots // 2))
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
            self.comb.block_pairs(len(ch), faiss.swig_ptr(lh), faiss.swig_ptr(rh),
                                  fptr(cache.slots), faiss.swig_ptr(asl),
                                  faiss.swig_ptr(bsl))
        self.comb.block_end()


class CompressedGpuBackend:
    """Versions ``"GPU,compressed"`` (one GPU) and ``"multigpu"`` (several
    GPUs, chapter 8; flags ``disk_cache``: chapter 9, ``distributed``:
    chapter 10): see the module docstring."""

    # options of the driver, the others are fields of GpuOptimalKMeansParams
    driver_options = ("device", "devices", "block_bits", "g", "q", "f",
                      "sub_bits", "fit_blocks", "cache_blocks", "batch",
                      "nthreads", "max_candidates", "engine_cache_bytes",
                      "max_pending_bytes",
                      "cache_dir", "disk_cache_bytes", "keep_cache")

    def __init__(self, flags, options, multi=False):
        o = dict(options)
        self.disk = "disk_cache" in flags
        self.distributed = "distributed" in flags
        self.cache_dir = o.pop("cache_dir", None)
        self.disk_cache_bytes = o.pop("disk_cache_bytes", None)
        self.keep_cache = bool(o.pop("keep_cache", False))
        if not self.disk and (self.cache_dir or self.disk_cache_bytes or self.keep_cache):
            raise ValueError("the options cache_dir, disk_cache_bytes and "
                             "keep_cache need the flag disk_cache")
        if multi:
            if "device" in o:
                raise ValueError("multigpu: use the option devices")
            self.devices = [int(d) for d in o.pop(
                "devices", range(torch.cuda.device_count()))]
        else:
            if "devices" in o:
                raise ValueError("GPU,compressed: use the option device")
            self.devices = [int(o.pop("device", torch.cuda.current_device()))]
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
        stats["devices"] = self.devices
        comm = None
        if self.distributed:
            from .distributed import Comm
            comm = Comm()
            stats["ranks"] = comm.world
        L = min(self.block_bits, n)
        run_dir = None
        if self.disk and len(ops) > 1:
            # one directory per run, deleted at the end unless keep_cache
            run_dir = tempfile.mkdtemp(prefix="optimal_kmeans_",
                                       dir=self.cache_dir or tempfile.gettempdir())
            stats["cache_dir"] = run_dir
            budget = self.disk_cache_bytes
            if budget is None:      # half of the available memory
                budget = os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") // 2
            disk_cache = faiss.OptimalKMeansDiskCache(int(budget))
        try:
            return self.run_levels(gen, n, k, ops, L, run_dir,
                                   disk_cache if run_dir else None, comm, stats,
                                   verbose and (comm is None or comm.rank == 0))
        finally:
            if run_dir and not self.keep_cache:
                shutil.rmtree(run_dir, ignore_errors=True)

    def run_levels(self, gen, n, k, ops, L, run_dir, disk_cache, comm, stats,
                   verbose):
        U = (1 << n) - 1
        levels = {}
        made = {}
        eng = faiss.OptimalKMeansExactEngine(gen, n, L, self.engine_params)
        workers = []
        if len(ops) > 1:
            codec = faiss.OptimalKMeansCodec(L, self.g, self.q, self.sub_bits)
            workers = [GpuWorker(dev, gen, levels, n, L, self.params, self.cache_blocks)
                       for dev in self.devices]
        for i, (a, b) in enumerate(ops[:-1]):
            c = a + b
            t0 = time.time()
            lv = faiss.OptimalKMeansCompressedLevel(c, a, b, n, codec)
            if run_dir:
                d = os.path.join(run_dir, f"L{c}")
                os.makedirs(d)
                lv.set_disk_cache(d, disk_cache)
            # last stored level: its exact entries are chosen by their value
            # in the final combination, 1 + c or c + c
            final = None
            if i == len(ops) - 2:
                final = "t1" if ops[-1] == (1, c) else "pair"
            # disk mode: the input levels that no later combination reads
            # are released block by block during this one
            later = {x for op in ops[i + 1:-1] for x in op}
            release = [levels[x] for x in {a, b}
                       if run_dir and x != 1 and x not in later]
            st = self.combine(workers, lv, levels.get(a), levels.get(b), final,
                              n, L, release, comm, verbose)
            levels[c] = lv
            made[c] = (a, b)
            eng.add_level(lv)
            N = 1 << n
            st.update(a=a, b=b, time_s=time.time() - t0,
                      level_bytes=lv.nbytes(), bytes_per_entry=lv.nbytes() / N,
                      exact_fraction=lv.nexact() / N,
                      certified_fraction=lv.ncert() / N)
            if run_dir:
                st["disk_bytes"] = sum(e.stat().st_size for e in os.scandir(lv.dir))
                st["disk_cache_bytes"] = disk_cache.bytes()
            stats["combinations"].append(st)
            if verbose:
                print(f"combine {a}+{b} -> {c}: {st['time_s']:.3f} s, "
                      f"{st['bytes_per_entry']:.3f} B/entry, exact "
                      f"{st['exact_fraction']:.2%}, certified "
                      f"{st['certified_fraction']:.2%}, block cache hits "
                      f"{st['cache_hits']} misses {st['cache_misses']}")
        del workers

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
        if disk_cache is not None:
            stats.update(disk_cache_peak_bytes=disk_cache.peak_bytes(),
                         disk_cache_loads=disk_cache.loads())
        return np.float32(cost[0]), assign

    def combine(self, workers, lv, in_a, in_b, final, n, L, release=(),
                comm=None, verbose=False):
        """Combination a + b -> c: the output blocks are combined by the GPU
        workers (one thread per GPU, taking the blocks from a shared queue)
        and compressed into lv by a pool of CPU threads. final: None, or the
        final combination when lv is the last stored level, "t1" (1 + c) or
        "pair" (c + c). release: input levels whose blocks are dropped from
        memory as soon as no remaining output block of this rank reads
        them. comm: distributed run, this rank computes its share of the
        blocks and receives the others."""
        a, b, c = lv.a, lv.b, lv.c
        m = n - L
        M = (1 << m) - 1
        kfit = min(self.fit_blocks, 1 << m)
        order = paired_order(m, kfit) if final == "pair" else block_order(m, kfit)
        rank, world = (comm.rank, comm.world) if comm else (0, 1)
        own = rank_orders(order, m, kfit, world, final == "pair")
        queue = own[rank][::-1]             # popped from the end
        nblocks = len(own[rank])
        ready = []          # encoded blocks not sent to the other ranks yet
        o_ready = threading.Event()
        held = {}       # final == "pair": blocks waiting for their complement
        fit = []        # blocks waiting for the offsets of the level
        hm0 = [(w.cache.hits, w.cache.misses) for w in workers]
        for w in workers:
            w.comb.get_stats(None, True)
        # output blocks waiting for the encoder: at most max_pending (and at
        # least the blocks that wait for the fit, plus held complements)
        max_pending = max(kfit + 2 * len(workers),
                          self.max_pending_bytes // (12 << L))
        room = threading.Semaphore(max_pending)
        pool = concurrent.futures.ThreadPoolExecutor(self.nthreads)
        futures = []
        errors = []
        lock = threading.Lock()
        tm = dict(wait_encoder=0.0, gpu_and_copy=0.0, fit=0.0, encode=0.0,
                  exchanged_bytes=0, x_header_s=0.0, x_concat_s=0.0,
                  x_bcast_s=0.0, x_idle_s=0.0, x_store_wait_s=0.0)
        state = dict(done=0)
        t0 = time.time()
        # output block s reads the input blocks l contained in s: the input
        # layer of popcount p is dead once the output blocks of popcount >= p
        # of this rank are encoded (they are processed by decreasing popcount)
        popc = np.bitwise_count(np.arange(1 << m))
        layer_size = np.bincount(popc[own[rank]], minlength=m + 1)
        layer_done = np.zeros(m + 1, dtype=int)
        next_layer = [m]

        def block_encoded(s):
            if not release:
                return
            dead = []
            with lock:
                layer_done[popc[s]] += 1
                p = next_layer[0]
                while p >= 0 and layer_done[p] == layer_size[p]:
                    dead.append(p)
                    p -= 1
                next_layer[0] = p
            for p in dead:
                for l in np.flatnonzero(popc == p):
                    for lv_in in release:
                        lv_in.drop_block(int(l))

        def encode(s, buf, other):
            t = time.time()
            try:
                hc, hs = buf[0].numpy(), buf[1].numpy()
                faiss.optimal_kmeans_encode_block(
                    lv, s, faiss.swig_ptr(hc), faiss.swig_ptr(hs.view(np.uint64)),
                    in_a, in_b, self.f,
                    None if other is None else faiss.swig_ptr(other))
                block_encoded(s)
                if comm:
                    # serialized here, in parallel, for the exchange thread
                    v = faiss.UInt8Vector()
                    lv.serialize_block(s, v)
                    data = faiss.vector_to_array(v)
                    del v
                    with lock:
                        ready.append((s, data))
            finally:
                with lock:
                    self.host_bufs.append(buf)
                    tm["encode"] += time.time() - t
                room.release()

        def post(items):
            """Encode the items (s, buf, other) once the offsets are known
            (called with lock held)."""
            nonlocal fit
            if lv.o.size() == 0:
                fit += items
                # (the other ranks receive the offsets of rank 0)
                if len(fit) < kfit or rank > 0:
                    return
                # by block number (not completion order): the same offsets in
                # every run
                fit.sort(key=lambda it: it[0])
                t = time.time()
                o = fit_offsets(L, [it[1][0].numpy() for it in fit])
                tm["fit"] += time.time() - t
                lv.set_offsets(faiss.swig_ptr(np.ascontiguousarray(o)))
                o_ready.set()
                items, fit = fit, []
            futures.extend(pool.submit(encode, *it) for it in items)

        def store_remote(s, data):
            lv.store_serialized_block(s, len(data), faiss.swig_ptr(data))

        def exchange(min_blocks=32, batch_bytes=1 << 30, idle_s=1.0):
            """Distributed run: the only thread of this rank that issues
            collectives during the combination. The offsets of rank 0 are
            broadcast, then the encoded blocks, in rounds: in each round,
            every rank in turn broadcasts the blocks it encoded since its last
            turn (at most batch_bytes, at least min_blocks or all its
            remaining ones, else nothing)."""
            nonlocal fit
            try:
                comm.thread_setup()
                if rank == 0:
                    while not o_ready.wait(0.5):
                        if errors:
                            raise RuntimeError("rank 0 failed")
                    comm.broadcast_bytes(faiss.vector_to_array(lv.o).copy(), 0)
                else:
                    o = comm.broadcast_bytes(np.empty(L), 0)
                    with lock:
                        lv.set_offsets(faiss.swig_ptr(o))
                        items, fit = fit, []
                        futures.extend(pool.submit(encode, *it) for it in items)
                sent = [0] * world
                total = [len(ow) for ow in own]
                received = []
                while any(sent[r] < total[r] for r in range(world)):
                    moved = False
                    for src in range(world):
                        if sent[src] == total[src]:
                            continue
                        hdr = None
                        if src == rank:
                            with lock:
                                cand = list(ready)
                            if len(cand) < min(min_blocks, total[rank] - sent[rank]):
                                cand = []
                            datas, tot = [], 0
                            for s_, arr in cand:
                                if datas and tot + len(arr) > batch_bytes:
                                    break
                                datas.append((s_, arr))
                                tot += len(arr)
                            with lock:
                                del ready[:len(datas)]
                            hdr = [(s_, len(arr)) for s_, arr in datas]
                        t = time.time()
                        hdr = comm.broadcast_object(hdr, src)
                        tm["x_header_s"] += time.time() - t
                        if not hdr:
                            continue
                        moved = True
                        t = time.time()
                        if src == rank:
                            raw = np.concatenate([arr for _, arr in datas])
                            del datas
                        else:
                            raw = np.empty(sum(nb for _, nb in hdr), dtype=np.uint8)
                        tm["x_concat_s"] += time.time() - t
                        t = time.time()
                        comm.broadcast_bytes(raw, src)
                        tm["x_bcast_s"] += time.time() - t
                        sent[src] += len(hdr)
                        tm["exchanged_bytes"] += len(raw)
                        if src != rank:
                            off = 0
                            for s_, nb in hdr:
                                received.append(pool.submit(store_remote, s_,
                                                            raw[off:off + nb]))
                                off += nb
                    if not moved:
                        tm["x_idle_s"] += idle_s
                        time.sleep(idle_s)
                t = time.time()
                for fu in received:
                    fu.result()
                tm["x_store_wait_s"] += time.time() - t
                tm["x_end_s"] = time.time() - t0
                comm.release()
            except BaseException as e:      # noqa: BLE001
                with lock:
                    errors.append(e)

        def worker(w):
            try:
                with w.ctx():
                    while True:
                        with lock:
                            if not queue or errors:
                                return
                            s = queue.pop()
                        t = time.time()
                        room.acquire()
                        with lock:
                            tm["wait_encoder"] += time.time() - t
                            buf = self.host_buffer(L)
                        t = time.time()
                        w.combine_block(s, a, b, n, self.batch)
                        buf[0].copy_(w.acc_c, non_blocking=True)
                        buf[1].copy_(w.acc_s, non_blocking=True)
                        torch.cuda.current_stream().synchronize()
                        hc = buf[0].numpy()
                        # the other term of the final candidates, reversed:
                        # entry z of block s pairs with entry mask ^ z of
                        # block M ^ s
                        other = None
                        if final == "t1":
                            w.loader.cost1_block(M ^ s, fptr(w.t1_tmp))
                            other = w.t1_tmp.flip(0).cpu().numpy()
                        with lock:
                            tm["gpu_and_copy"] += time.time() - t
                            state["done"] += 1
                            if final == "pair":
                                if M ^ s == s:
                                    items = [(s, buf, hc[::-1].copy())]
                                elif M ^ s in held:
                                    buf2 = held.pop(M ^ s)
                                    items = [(s, buf, buf2[0].numpy()[::-1].copy()),
                                             (M ^ s, buf2, hc[::-1].copy())]
                                else:
                                    held[s] = buf
                                    items = []
                            else:
                                items = [(s, buf, other)]
                            post(items)
            except BaseException as e:      # noqa: BLE001
                with lock:
                    errors.append(e)

        try:
            threads = [threading.Thread(target=worker, args=(w,)) for w in workers]
            if comm:
                threads.append(threading.Thread(target=exchange))
            for t in threads:
                t.start()
            t_print = time.time()
            for t in threads[:len(workers)]:
                while t.is_alive():
                    t.join(1)
                    if verbose and time.time() - t_print > 10:
                        t_print = time.time()
                        print(f"  combine {a}+{b} -> {c}: {state['done']}/{nblocks} "
                              f"blocks, {t_print - t0:.0f} s", flush=True)
            tm["gpu_done_s"] = time.time() - t0
            for t in threads[len(workers):]:
                while t.is_alive():
                    t.join(1)
                    if verbose and time.time() - t_print > 10:
                        t_print = time.time()
                        print(f"  combine {a}+{b} -> {c}: {state['done']}/{nblocks} "
                              f"blocks, {t_print - t0:.0f} s", flush=True)
            tm["loop"] = time.time() - t0
            if errors:
                raise errors[0]
            for fu in futures:
                fu.result()
            tm["tail"] = time.time() - t0 - tm["loop"]
        finally:
            pool.shutdown(wait=True)
        st = faiss.OptimalKMeansStats()
        for w in workers:
            with w.ctx():
                w.comb.get_stats(st, True)
        out = dict(stats_to_dict(st), block_bits=L, encode_time_s=tm["encode"],
                   timings_s=tm,
                   cache_hits=sum(w.cache.hits - h for w, (h, _) in zip(workers, hm0)),
                   cache_misses=sum(w.cache.misses - mm for w, (_, mm) in zip(workers, hm0)))
        if comm:
            # counters summed over the ranks, timings per rank
            allr = comm.all_gather_object(out)
            out = {kk: (sum(r[kk] for r in allr)
                        if isinstance(vv, (int, float)) and kk != "block_bits"
                        else vv) for kk, vv in out.items()}
            out["timings_s"] = [r["timings_s"] for r in allr]
        return out
