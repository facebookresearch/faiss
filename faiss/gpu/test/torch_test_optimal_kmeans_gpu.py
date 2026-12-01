# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Tests of the GPU version of contrib/optimal_kmeans (version "GPU")."""

import functools
import os
import tempfile
import unittest

import numpy as np
import torch

import faiss
from faiss.contrib.optimal_kmeans import optimal_kmeans, reference
from faiss.contrib.optimal_kmeans.gpu import (
    GpuBackend, fptr, u64ptr, using_stream)
from faiss.contrib.optimal_kmeans.blocks import block_pairs, fit_offsets

if not hasattr(faiss, "GpuOptimalKMeansCombiner"):
    # ROCm builds: the GPU code of the optimal k-means is CUDA only
    raise unittest.SkipTest("the optimal k-means GPU code is CUDA only")


def random_points(n, d=6, seed=0, clusters=4):
    rs = np.random.RandomState(seed)
    centers = rs.randn(clusters, d) * 4
    return (centers[rs.randint(clusters, size=n)] + rs.randn(n, d)).astype("float32")


def random_table(N, kind, rs):
    if kind == "ties":
        t = rs.choice(np.array([-1, -0.0, 0.0, 0.5, 1, 2], dtype="float32"), N)
    elif kind == "monotone":
        t = np.array([bin(i).count("1") for i in range(N)], dtype="float32")
        t += rs.rand(N).astype("float32")
    elif kind == "positive":       # non-negative: integer min path of the dense engine
        t = np.array([bin(i).count("1") for i in range(N)], dtype="float32")
        t += rs.randint(4, size=N).astype("float32") / 4
    else:
        t = rs.randn(N).astype("float32")
    return t.astype("float32")


def same_bits(a, b):
    return np.array_equal(np.asarray(a, dtype="float32").view(np.uint32),
                          np.asarray(b, dtype="float32").view(np.uint32))


def add_test(cls, name, method, *args):
    """Add the test cls.test_<name> that calls cls.<method>(*args), so that
    each variant is a separate test."""
    setattr(cls, "test_" + name, lambda self: getattr(self, method)(*args))


def gpu_combine(A, B, sym, L, params, acc0=None):
    """Whole combination with GpuOptimalKMeansCombiner, block by block, with
    context guesses."""
    N = len(A)
    n = N.bit_length() - 1
    dev = torch.device("cuda", 0)
    tA = torch.from_numpy(A).to(dev)
    tB = tA if sym else torch.from_numpy(B).to(dev)
    C = torch.full((N,), float("inf"), dtype=torch.float32, device=dev)
    split = torch.zeros(N, dtype=torch.int64, device=dev)
    if acc0 is not None:
        C[:] = torch.from_numpy(acc0[0])
        split[:] = torch.from_numpy(acc0[1].astype("int64"))
    res = faiss.StandardGpuResources()
    comb = faiss.GpuOptimalKMeansCombiner(res, 0, L, n, params)
    order = sorted(range(1 << (n - L)), key=lambda s: bin(s).count("1"))
    for s_hi in order:
        sl = slice(s_hi << L, (s_hi + 1) << L)
        comb.combine_block(n, L, s_hi, fptr(tA), fptr(tB), sym, u64ptr(split),
                           fptr(C[sl]), u64ptr(split[sl]))
    st = faiss.OptimalKMeansStats()
    comb.get_stats(st, True)
    return C.cpu().numpy(), split.cpu().numpy(), st


def gpu_params(**kw):
    p = faiss.GpuOptimalKMeansParams()
    for k, v in kw.items():
        setattr(p, k, v)
    return p


# the combination kernels need a GPU of compute capability >= 8.0 (not the
# T4 of the CI); T1, the block loader and the last row run on any GPU
KERNELS_OK = faiss.gpu_optimal_kmeans_supported(0)


def needs_kernels(f):
    @functools.wraps(f)
    def wrapper(self, *args):
        if not KERNELS_OK:
            self.skipTest("the combination kernels need more shared memory")
        return f(self, *args)
    return wrapper


# parameters of the engine: every pair dense / pruned forced / automatic with
# little dense work, the same without the root shortcuts / never dense
gpu_variants = {
    "dense": {"mode": 1},
    "pruned": {"mode": 2, "dense_work_log2": 0},
    "auto": {"mode": 0, "dense_work_log2": 0},
    "auto_no_root9": {"mode": 0, "dense_work_log2": 0, "root9": False,
                      "guess_low": False},
    "pruned_never_dense": {"mode": 2, "dense_work_log2": 0, "dense_rate": 2.0},
}


@unittest.skipUnless(KERNELS_OK, "the combination kernels need more shared memory")
class TestGpuCombine(unittest.TestCase):

    def setUp(self):
        self.errstate = np.errstate(over="ignore")
        self.errstate.__enter__()

    def tearDown(self):
        self.errstate.__exit__(None, None, None)

    def check(self, n, L, kind, sym, rs, kw, **extra):
        A = random_table(1 << n, kind, rs)
        B = A if sym else random_table(1 << n, kind, rs)
        C0, s0 = reference.combine(A, B)
        C1, s1, _ = gpu_combine(A, B, sym, L, gpu_params(**kw, **extra))
        msg = (n, L, kind, sym, extra)
        self.assertTrue(same_bits(C0, C1), msg)
        self.assertTrue(np.array_equal(s0, s1), msg)

    def subtest_small_blocks(self, kw):
        """L < 10: small dense kernel, no pruned engine"""
        rs = np.random.RandomState(1)
        for n, L in ((5, 5), (8, 3), (9, 9), (10, 6)):
            for kind in ("ties", "positive", "normal"):
                self.check(n, L, kind, rs.rand() < 0.5, rs, kw)

    def subtest_dense_and_pruned(self, kw):
        """L >= 11: dense register kernel and pruned engine"""
        rs = np.random.RandomState(2)
        for n, L in ((12, 12), (13, 11), (14, 12), (15, 12)):
            for kind in ("ties", "monotone", "positive", "normal"):
                self.check(n, L, kind, rs.rand() < 0.5, rs, kw)

    def subtest_symmetric(self, kw):
        rs = np.random.RandomState(3)
        for n, L in ((12, 11), (14, 11), (14, 14)):
            for kind in ("monotone", "ties"):
                self.check(n, L, kind, True, rs, kw)

    def subtest_split_groups(self, kw):
        """n > group_bits: keys hold the low split bits only, the pairs are
        processed by groups of equal high bits"""
        rs = np.random.RandomState(4)
        for n, L, G in ((13, 11, 12), (14, 11, 12), (14, 12, 13)):
            for kind in ("monotone", "ties"):
                self.check(n, L, kind, rs.rand() < 0.5, rs, kw, group_bits=G)

    def subtest_initial_acc(self, kw):
        """accumulators that start at the optimum with wrong splits or below"""
        rs = np.random.RandomState(5)
        n, L = 13, 11
        N = 1 << n
        for kind in ("ties", "monotone"):
            A = random_table(N, kind, rs)
            B = random_table(N, kind, rs)
            C0, s0 = reference.combine(A, B)
            acc_c = np.full(N, np.inf, dtype="float32")
            acc_s = np.zeros(N, dtype="int64")
            sel = rs.rand(N) < 0.5
            acc_c[sel] = C0[sel]
            acc_s[sel] = rs.randint(N, size=sel.sum())
            low = rs.rand(N) < 0.05
            acc_c[low] = C0[low] - 1
            ref_c, ref_s = C0.copy(), s0.copy()
            better = (acc_c < C0) | ((acc_c == C0) & (acc_s < ref_s))
            ref_c[better], ref_s[better] = acc_c[better], acc_s[better]
            C1, s1, _ = gpu_combine(A, B, False, L, gpu_params(**kw),
                                    acc0=(acc_c, acc_s))
            self.assertTrue(same_bits(C1, ref_c), kind)
            self.assertTrue(np.array_equal(s1, ref_s), kind)


for name, kw in gpu_variants.items():
    for t in ("small_blocks", "dense_and_pruned", "symmetric", "split_groups",
              "initial_acc"):
        add_test(TestGpuCombine, f"{t}_{name}", "subtest_" + t, kw)


class TestGpuOptimalKMeans(unittest.TestCase):

    def subtest_cost1(self, n):
        x = random_points(n, d=7, seed=n)
        be = GpuBackend(set(), {})
        T1 = be.cost1(x).cpu().numpy()
        self.assertTrue(same_bits(T1, reference.cost1_table(x)))

    def test_full_set_cost1(self):
        # last combination (1, c) with T1 generated by chunks of 2^24
        x = random_points(26, seed=26)
        rs = np.random.RandomState(26)
        B = torch.from_numpy(rs.rand(1 << 26).astype("float32") * 100).cuda()
        be = GpuBackend(set(), {})
        c0, s0, _ = be.combine_full_set(be.cost1(x), B)
        c1, s1, _ = be.combine_full_set_cost1(x, B)
        self.assertTrue(same_bits(np.float32(c0), np.float32(c1)))
        self.assertEqual(s0, s1)

    @needs_kernels
    def subtest_vs_cpu(self, n, k, seed, options):
        x = random_points(n, seed=seed)
        c0, a0 = optimal_kmeans(x, k, version="C,pruned")
        c1, a1 = optimal_kmeans(x, k, version="GPU", options=options)
        self.assertTrue(same_bits(c0, c1))
        self.assertTrue(np.array_equal(a0, a1))

    @needs_kernels
    def subtest_vs_cpu_duplicates(self, k):
        x = random_points(12, seed=5)
        x[6:] = x[:6]
        c0, a0 = optimal_kmeans(x, k, version="C")
        c1, a1 = optimal_kmeans(x, k, version="GPU",
                                options={"block_bits": 11, "dense_work_log2": 0})
        self.assertTrue(same_bits(c0, c1))
        self.assertTrue(np.array_equal(a0, a1))


for n in (5, 13, 16):
    add_test(TestGpuOptimalKMeans, f"cost1_n{n}", "subtest_cost1", n)
for n, k, seed, bb in ((9, 2, 0, 9), (12, 3, 1, 11), (14, 5, 2, 12),
                       (16, 4, 3, 13), (13, 7, 4, 13)):
    add_test(TestGpuOptimalKMeans, f"vs_cpu_n{n}_k{k}", "subtest_vs_cpu",
             n, k, seed, {"block_bits": bb})
    add_test(TestGpuOptimalKMeans, f"vs_cpu_n{n}_k{k}_pruned", "subtest_vs_cpu",
             n, k, seed, {"block_bits": bb, "dense_work_log2": 0})
for k in (2, 5, 7):
    add_test(TestGpuOptimalKMeans, f"vs_cpu_duplicates_k{k}",
             "subtest_vs_cpu_duplicates", k)


def stream_combine(A, B, sym, L, params, nbatch=3):
    """Whole combination with the streaming API: the blocks of A and B are
    slots of one device array, the pairs of a block in nbatch batches."""
    N = len(A)
    n = N.bit_length() - 1
    m = n - L
    dev = torch.device("cuda", 0)
    res = faiss.StandardGpuResources()
    with using_stream(res):
        slots = torch.from_numpy(np.concatenate(
            [A.reshape(-1, 1 << L), B.reshape(-1, 1 << L)])).to(dev)
        comb = faiss.GpuOptimalKMeansCombiner(res, 0, L, n, params)
        C = torch.full((N,), float("inf"), device=dev)
        split = torch.zeros(N, dtype=torch.int64, device=dev)
        for s in range(1 << m):
            sl = slice(s << L, (s + 1) << L)
            comb.block_begin(n, L, s, sym, fptr(C[sl]), u64ptr(split[sl]))
            prs = block_pairs(s, sym)
            bs = max(1, len(prs) // nbatch)
            for j in range(0, len(prs), bs):
                lh = np.array([p[0] for p in prs[j:j + bs]], dtype="uint64")
                rh = np.array([p[1] for p in prs[j:j + bs]], dtype="uint64")
                asl = lh.astype("int32")
                bsl = (rh + (1 << m)).astype("int32")
                comb.block_pairs(len(lh), faiss.swig_ptr(lh), faiss.swig_ptr(rh),
                                 fptr(slots), faiss.swig_ptr(asl),
                                 faiss.swig_ptr(bsl))
            comb.block_end()
        return C.cpu().numpy(), split.cpu().numpy()


def distributed_worker(rank, world, init_file, x, k, options, out_file):
    """one rank of a distributed run (chapter 10), in its own process"""
    import torch.distributed as dist
    dist.init_process_group("gloo", init_method="file://" + init_file,
                            rank=rank, world_size=world)
    try:
        version = "multigpu,distributed" + (
            ",disk_cache" if "cache_dir" in options else "")
        c, a = optimal_kmeans(x, k, version=version, options=options)
        np.savez(out_file, cost=c, assign=a)
    finally:
        dist.destroy_process_group()


def two_devices():
    """two GPU workers: on two GPUs, or both on the same one"""
    return [0, 1] if torch.cuda.device_count() >= 2 else [0, 0]


class TestGpuCompressed(unittest.TestCase):
    """Chapter 7: streaming combination, block loader, "GPU,compressed"."""

    def setUp(self):
        self.errstate = np.errstate(all="ignore")
        self.errstate.__enter__()

    def tearDown(self):
        self.errstate.__exit__(None, None, None)

    @needs_kernels
    def check_vs_cpu(self, n, k, version, options):
        x = random_points(n, seed=n)
        c0, a0 = optimal_kmeans(x, k, version="C,pruned")
        c1, a1, st = optimal_kmeans(x, k, version=version, options=options,
                                    return_what="cost,assign,stats")
        self.assertTrue(same_bits(c0, c1))
        self.assertTrue(np.array_equal(a0, a1))
        return st

    @needs_kernels
    def subtest_streaming(self, kw):
        rs = np.random.RandomState(6)
        for n, L in ((8, 4), (12, 11), (14, 12), (15, 11)):
            for kind in ("ties", "monotone"):
                sym = rs.rand() < 0.5
                A = random_table(1 << n, kind, rs)
                B = A if sym else random_table(1 << n, kind, rs)
                C0, s0 = reference.combine(A, B)
                C1, s1 = stream_combine(A, B, sym, L, gpu_params(**kw))
                self.assertTrue(same_bits(C0, C1), (n, L, kind))
                self.assertTrue(np.array_equal(s0, s1), (n, L, kind))

    @needs_kernels
    def test_streaming_split_groups(self):
        rs = np.random.RandomState(7)
        A = random_table(1 << 14, "monotone", rs)
        C0, s0 = reference.combine(A, A)
        C1, s1 = stream_combine(A, A, True, 11,
                                gpu_params(group_bits=12, dense_work_log2=0))
        self.assertTrue(same_bits(C0, C1))
        self.assertTrue(np.array_equal(s0, s1))

    def loader_setup(self):
        n, L = 14, 11
        x = random_points(n, d=5, seed=7)
        gen = faiss.OptimalKMeansCost1(n, 5, faiss.swig_ptr(x))
        res = faiss.StandardGpuResources()
        return n, L, x, gen, res

    def test_loader_cost1(self):
        """T1 blocks generated on the GPU, the same as on the CPU"""
        n, L, x, gen, res = self.loader_setup()
        T1 = reference.cost1_table(x)
        with using_stream(res):
            loader = faiss.GpuOptimalKMeansBlockLoader(res, 0, gen, L)
            out = torch.empty(1 << L, dtype=torch.float32, device="cuda:0")
            for blk in range(1 << (n - L)):
                loader.cost1_block(blk, fptr(out))
                self.assertTrue(same_bits(out.cpu().numpy(),
                                          T1[blk << L:(blk + 1) << L]))

    def subtest_loader_decode(self, q, g, sb):
        """blocks decoded on the GPU, the same as on the CPU"""
        n, L, x, gen, res = self.loader_setup()
        T1 = reference.cost1_table(x)
        C2, sp2 = reference.combine(T1, T1)
        with using_stream(res):
            loader = faiss.GpuOptimalKMeansBlockLoader(res, 0, gen, L)
            out = torch.empty(1 << L, dtype=torch.float32, device="cuda:0")
            codec = faiss.OptimalKMeansCodec(L, g, q, sb)
            lv = faiss.OptimalKMeansCompressedLevel(2, 1, 1, n, codec)
            lv.set_offsets(faiss.swig_ptr(fit_offsets(L, [C2[:1 << L]])))
            for s in range(1 << (n - L)):
                sl = slice(s << L, (s + 1) << L)
                cc = np.ascontiguousarray(C2[sl])
                ss = sp2[sl].astype("uint64")
                faiss.optimal_kmeans_encode_block(
                    lv, s, faiss.swig_ptr(cc), faiss.swig_ptr(ss), None,
                    None, 0.1, None)
                ref = np.empty(1 << L, dtype="float32")
                faiss.optimal_kmeans_decode_block(lv, s, faiss.swig_ptr(ref),
                                                  None)
                loader.decode_block(lv, s, fptr(out))
                self.assertTrue(same_bits(out.cpu().numpy(), ref), s)

    def subtest_vs_cpu(self, n, k, bb, f):
        self.check_vs_cpu(n, k, "GPU,compressed",
                          {"block_bits": bb, "dense_work_log2": 0, "f": f,
                           "fit_blocks": 3})

    def subtest_multigpu(self, n, k, bb, f):
        """chapter 8: several GPU workers"""
        self.check_vs_cpu(n, k, "multigpu",
                          {"devices": two_devices(), "block_bits": bb,
                           "dense_work_log2": 0, "f": f, "fit_blocks": 3})

    def subtest_disk_cache(self, n, k, bb):
        """chapter 9: levels in files, a budget smaller than the levels"""
        with tempfile.TemporaryDirectory() as tmp:
            st = self.check_vs_cpu(
                n, k, "multigpu,disk_cache",
                {"devices": two_devices(), "block_bits": bb,
                 "dense_work_log2": 0, "fit_blocks": 3,
                 "cache_dir": tmp, "disk_cache_bytes": 1 << 13})
            self.assertGreater(st["disk_cache_loads"], 0)
            self.assertFalse(os.path.exists(st["cache_dir"]))

    def subtest_disk_release(self, n, k, bb):
        """chapter 9: with a budget larger than the levels, the dead input
        blocks are released anyway: after each combination, only the new
        level is in memory"""
        with tempfile.TemporaryDirectory() as tmp:
            st = self.check_vs_cpu(
                n, k, "multigpu,disk_cache",
                {"devices": two_devices(), "block_bits": bb,
                 "dense_work_log2": 0, "fit_blocks": 3,
                 "cache_dir": tmp, "disk_cache_bytes": 1 << 40})
            for cc in st["combinations"][:-1]:
                self.assertEqual(cc["disk_cache_bytes"], cc["level_bytes"])

    @needs_kernels
    def subtest_distributed(self, n, k, bb, disk):
        """chapter 10: two processes (one GPU each, or the same GPU)"""
        ngpu = torch.cuda.device_count()
        ctx = torch.multiprocessing.get_context("spawn")
        with tempfile.TemporaryDirectory() as tmp:
            x = random_points(n, seed=n)
            c0, a0 = optimal_kmeans(x, k, version="C,pruned")
            procs = []
            for r in range(2):
                opts = {"devices": [r % ngpu], "block_bits": bb,
                        "dense_work_log2": 0, "fit_blocks": 3}
                if disk:
                    opts.update(cache_dir=tmp, disk_cache_bytes=1 << 13)
                procs.append(ctx.Process(target=distributed_worker, args=(
                    r, 2, f"{tmp}/init", x, k, opts, f"{tmp}/out_{r}.npz")))
            for p in procs:
                p.start()
            for p in procs:
                p.join(600)
                self.assertEqual(p.exitcode, 0)
            for r in range(2):
                res = np.load(f"{tmp}/out_{r}.npz")
                self.assertTrue(same_bits(c0, res["cost"]), r)
                self.assertTrue(np.array_equal(a0, res["assign"]), r)


for name in ("dense", "pruned", "auto"):
    add_test(TestGpuCompressed, f"streaming_{name}", "subtest_streaming",
             gpu_variants[name])
for q, g, sb in ((4, 64, 16), (0, 16, 8), (2, 7, 5), (8, 64, 9), (1, 3, 11)):
    add_test(TestGpuCompressed, f"loader_decode_q{q}_g{g}_sb{sb}",
             "subtest_loader_decode", q, g, sb)
for n, k, bb, f in ((12, 3, 8, 0.1), (14, 5, 11, 0.1), (16, 4, 12, 0.02),
                    (16, 7, 11, 0.1), (17, 8, 12, 0.05),
                    (15, 6, 11, 0.0), (13, 9, 11, 1.0)):
    add_test(TestGpuCompressed, f"vs_cpu_n{n}_k{k}", "subtest_vs_cpu", n, k, bb, f)
for n, k, bb, f in ((14, 5, 11, 0.1), (16, 7, 11, 0.1), (17, 8, 12, 0.05),
                    (15, 6, 11, 0.0)):
    add_test(TestGpuCompressed, f"multigpu_n{n}_k{k}", "subtest_multigpu",
             n, k, bb, f)
for n, k, bb in ((14, 5, 11), (16, 8, 12), (15, 6, 11)):
    add_test(TestGpuCompressed, f"disk_cache_n{n}_k{k}", "subtest_disk_cache",
             n, k, bb)
for n, k, bb in ((16, 8, 11), (15, 5, 11)):
    add_test(TestGpuCompressed, f"disk_release_n{n}_k{k}", "subtest_disk_release",
             n, k, bb)
for n, k, bb, disk in ((14, 5, 11, False), (16, 8, 11, True),
                       (15, 6, 11, False), (13, 9, 11, False)):
    add_test(TestGpuCompressed, f"distributed_n{n}_k{k}", "subtest_distributed",
             n, k, bb, disk)


if __name__ == "__main__":
    unittest.main()
