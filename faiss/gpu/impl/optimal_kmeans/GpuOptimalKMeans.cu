/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// GPU combination of one block (contrib/optimal_kmeans/06_gpu.md).
// Compiled with --fmad=false (faiss/gpu/CMakeLists.txt): the bound
// computations round in a chosen direction and the T1 formulas must not be
// contracted.

#include <faiss/gpu/impl/optimal_kmeans/GpuOptimalKMeans.h>

#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/gpu/impl/optimal_kmeans/OptimalKMeansCommon.cuh>
#include <faiss/gpu/impl/optimal_kmeans/OptimalKMeansDense.cuh>
#include <faiss/gpu/impl/optimal_kmeans/OptimalKMeansPruned.cuh>

#include <cooperative_groups.h>
#include <cub/device/device_radix_sort.cuh>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <vector>

namespace faiss {
namespace gpu {
namespace optimal_kmeans {

namespace cg = cooperative_groups;

/*********************************************************
 * Per-block kernels: guess passes, offsets, scan of the input blocks,
 * keys, pair classification, decoding of the keys
 *********************************************************/

__constant__ unsigned c_binom[32][32];

// ---------------------------------------------------------------------------
// Guess passes (upper bounds): real candidates merged into the accumulator
// with the full lexicographic comparison.
// ---------------------------------------------------------------------------

// Streaming mode: the blocks of the current batch, found by their high part l
// (sorted l values sl[], pair indices si[]). desc == nullptr: global tables.
struct Lookup {
    const PairDesc* desc;
    const u64* sl;
    const unsigned* si;
    int np;
};
__device__ __forceinline__ int lookup_pair(const Lookup& lk, u64 l) {
    int lo = 0, hi = lk.np - 1;
    while (lo <= hi) {
        const int mid = (lo + hi) >> 1;
        const u64 v = lk.sl[mid];
        if (v == l)
            return int(lk.si[mid]);
        if (v < l)
            lo = mid + 1;
        else
            hi = mid - 1;
    }
    return -1;
}

__device__ __forceinline__ void mark_changed(unsigned* changed, unsigned z) {
    atomicOr(changed + (z >> 5), 1u << (z & 31));
}

// Leave-one-out over the context bits: S ^ (1 << (L + p)) lies in the final
// strict sub-block s_hi ^ (1 << p); put p back on either side of its split.
template <class SP>
__global__ void guess_context(
        const float* __restrict__ A,
        const float* __restrict__ B,
        int L,
        u64 s_hi,
        int maxbits,
        const SP* __restrict__ prev_split,
        float* acc_cost,
        SP* acc_split,
        unsigned* changed,
        unsigned long long* stats) {
    const unsigned z = blockIdx.x * blockDim.x + threadIdx.x;
    bool imp = false;
    if (z < (1u << L)) {
        const u64 S = (s_hi << L) | z;
        float bc = acc_cost[z];
        u64 bs = acc_split[z];
        u64 rem = s_hi;
        for (int cnt = 0; rem && cnt < maxbits; ++cnt) {
            const int p = 63 - __clzll((long long)rem);
            rem ^= 1ull << p;
            const u64 bit = 1ull << (p + L), T = S ^ bit;
            const u64 sp = u64(prev_split[T]) & T, R = T ^ sp;
            const float c1 = __fadd_rn(A[sp | bit], B[R]);
            if (lex_less(c1, sp | bit, bc, bs)) {
                bc = c1;
                bs = sp | bit;
                imp = true;
            }
            const float c2 = __fadd_rn(A[sp], B[R | bit]);
            if (lex_less(c2, sp, bc, bs)) {
                bc = c2;
                bs = sp;
                imp = true;
            }
        }
        if (imp) {
            acc_cost[z] = bc;
            acc_split[z] = SP(bs);
            mark_changed(changed, z);
        }
    }
    const unsigned ballot = __ballot_sync(0xffffffffu, imp);
    if ((threadIdx.x & 31) == 0 && ballot)
        atomicAdd(
                stats + ST_GUESS_IMPROVED, (unsigned long long)__popc(ballot));
}

// Leave-one-out over the low bits, for the entries z with popcount(z) == k
// (their one-point-smaller neighbours were updated by the pass k - 1).
template <class SP>
__global__ void guess_low(
        const float* __restrict__ A,
        const float* __restrict__ B,
        int L,
        int k,
        u64 s_hi,
        unsigned count,
        float* acc_cost,
        SP* acc_split,
        unsigned* changed,
        unsigned long long* stats) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    bool imp = false;
    if (i < count) {
        unsigned z = 0, r = i;
        int c = L;
        for (int j = k; j >= 1; --j) { // colex unranking
            --c;
            while (c_binom[c][j] > r)
                --c;
            z |= 1u << c;
            r -= c_binom[c][j];
        }
        const u64 hi = s_hi << L, S = hi | z;
        float bc = acc_cost[z];
        u64 bs = acc_split[z];
        unsigned rem = z;
        for (int cnt = 0; rem && cnt < 8; ++cnt) {
            const int q = 31 - __clz(rem);
            rem ^= 1u << q;
            const unsigned tz = z ^ (1u << q);
            const u64 T = hi | tz, bit = 1ull << q;
            const u64 sp = u64(acc_split[tz]) & T, R = T ^ sp;
            const float c1 = __fadd_rn(A[sp | bit], B[R]);
            if (lex_less(c1, sp | bit, bc, bs)) {
                bc = c1;
                bs = sp | bit;
                imp = true;
            }
            const float c2 = __fadd_rn(A[sp], B[R | bit]);
            if (lex_less(c2, sp, bc, bs)) {
                bc = c2;
                bs = sp;
                imp = true;
            }
        }
        (void)S;
        if (imp) {
            acc_cost[z] = bc;
            acc_split[z] = SP(bs);
            mark_changed(changed, z);
        }
    }
    const unsigned ballot = __ballot_sync(0xffffffffu, imp);
    if ((threadIdx.x & 31) == 0 && ballot)
        atomicAdd(
                stats + ST_GUESS_IMPROVED, (unsigned long long)__popc(ballot));
}

// All the low-bit passes in one cooperative launch (grid-wide barrier between
// popcount levels): saves L - 1 launches per call.
template <class SP>
__global__ void guess_low_coop(
        const float* __restrict__ A,
        const float* __restrict__ B,
        int L,
        u64 s_hi,
        float* acc_cost,
        SP* acc_split,
        unsigned* changed,
        unsigned long long* stats,
        Lookup lk) {
    cg::grid_group grid = cg::this_grid();
    unsigned nimp = 0;
    for (int k = 1; k <= L; ++k) {
        const unsigned count = c_binom[L][k];
        for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < count;
             i += gridDim.x * blockDim.x) {
            unsigned z = 0, r = i;
            int c = L;
            for (int j = k; j >= 1; --j) {
                --c;
                while (c_binom[c][j] > r)
                    --c;
                z |= 1u << c;
                r -= c_binom[c][j];
            }
            const u64 hi = s_hi << L;
            float bc = acc_cost[z];
            u64 bs = acc_split[z];
            bool imp = false;
            unsigned rem = z;
            for (int cnt = 0; rem && cnt < 8; ++cnt) {
                const int q = 31 - __clz(rem);
                rem ^= 1u << q;
                const unsigned tz = z ^ (1u << q);
                const u64 T = hi | tz, bit = 1ull << q;
                const u64 sp = u64(acc_split[tz]) & T, R = T ^ sp;
                const float *pa = A, *pb = B;
                u64 msk = ~0ull;
                if (lk.desc) { // streaming: only candidates of the batch's
                               // pairs
                    const int pi = lookup_pair(lk, sp >> L);
                    if (pi < 0)
                        continue;
                    pa = lk.desc[pi].a;
                    pb = lk.desc[pi].b;
                    msk = (1ull << L) - 1;
                }
                const float c1 = __fadd_rn(pa[(sp | bit) & msk], pb[R & msk]);
                if (lex_less(c1, sp | bit, bc, bs)) {
                    bc = c1;
                    bs = sp | bit;
                    imp = true;
                }
                const float c2 = __fadd_rn(pa[sp & msk], pb[(R | bit) & msk]);
                if (lex_less(c2, sp, bc, bs)) {
                    bc = c2;
                    bs = sp;
                    imp = true;
                }
            }
            if (imp) {
                acc_cost[z] = bc;
                acc_split[z] = SP(bs);
                mark_changed(changed, z);
                ++nimp;
            }
        }
        __threadfence();
        grid.sync();
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        nimp += __shfl_xor_sync(0xffffffffu, nimp, o);
    if ((threadIdx.x & 31) == 0 && nimp)
        atomicAdd(stats + ST_GUESS_IMPROVED, (unsigned long long)nimp);
}

// ---------------------------------------------------------------------------
// Global offsets: mean increment of the block's upper bounds per low point.
// ---------------------------------------------------------------------------
__global__ void fit_sums(
        const float* __restrict__ cost,
        int L,
        unsigned nsamp,
        u64 seed,
        double* sums) {
    __shared__ double ssum[32][8];
    __shared__ unsigned scnt[32][8];
    const unsigned lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float acc[32];
    unsigned cnt[32];
#pragma unroll
    for (int b = 0; b < 32; ++b) {
        acc[b] = 0.f;
        cnt[b] = 0;
    }
    for (unsigned s = blockIdx.x * blockDim.x + threadIdx.x; s < nsamp;
         s += gridDim.x * blockDim.x) {
        const unsigned z = unsigned(mix64(seed + s)) & ((1u << L) - 1);
#pragma unroll
        for (int b = 0; b < 32; ++b) {
            if (b < L) {
                const unsigned z0 = z & ~(1u << b);
                const float c0 = cost[z0], c1 = cost[z0 | (1u << b)];
                if (isfinite(c0) && isfinite(c1)) {
                    const float d = c1 - c0;
                    if (isfinite(d)) {
                        acc[b] += d;
                        ++cnt[b];
                    }
                }
            }
        }
    }
#pragma unroll
    for (int b = 0; b < 32; ++b) {
        double v = acc[b];
        unsigned c = cnt[b];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            v += __shfl_xor_sync(0xffffffffu, v, o);
            c += __shfl_xor_sync(0xffffffffu, c, o);
        }
        if (lane == 0) {
            ssum[b][warp] = v;
            scnt[b][warp] = c;
        }
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        double v = 0;
        unsigned c = 0;
        for (int w = 0; w < 8; ++w) {
            v += ssum[threadIdx.x][w];
            c += scnt[threadIdx.x][w];
        }
        if (c) {
            atomicAdd(sums + threadIdx.x, v);
            atomicAdd(sums + 32 + threadIdx.x, double(c));
        }
    }
}

__global__ void quantize_offsets(
        const double* sums,
        int L,
        float scale,
        float* w) {
    const unsigned lane = threadIdx.x;
    float x = 0.f;
    if (int(lane) < L && sums[32 + lane] > 0)
        x = float(sums[lane] / sums[32 + lane]) * scale;
    if (!isfinite(x))
        x = 0.f;
    float m = fabsf(x);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        m += __shfl_xor_sync(0xffffffffu, m, o);
    const bool ok = m > 1e-30f && m < 1e30f;
    int e = 0;
    frexpf(m, &e);
    const float q = ldexpf(1.f, e - 21);
    w[lane] = ok ? rintf(x / q) * q : 0.f;
}

// ---------------------------------------------------------------------------
// Scan of the input blocks: level-M minima of rd(X - Wg) per (rank, tile),
// block minimum per rank, sign flags per rank (bit 0 negative, bit 1 -0).
// ---------------------------------------------------------------------------
__global__ void scan_kernel(
        const float* __restrict__ X,
        int L,
        u64 s_hi,
        u64 rank0,
        int want_pyr,
        const float* __restrict__ wg,
        float* P,
        unsigned* minr,
        unsigned* sflags,
        unsigned* sflag_all,
        float* P9,
        const PairDesc* desc,
        int side) {
    __shared__ float red[8];
    const int tbits = L > pruned::M ? L - pruned::M : 0;
    const unsigned TS = 1u << (L - tbits);
    const u64 idx = blockIdx.x;
    const u64 rank = rank0 + (idx >> tbits);
    const unsigned tile = unsigned(idx & ((1u << tbits) - 1));
    const float* x;
    if (desc)
        x = (side ? desc[rank].b : desc[rank].a) + (size_t(tile) << pruned::M);
    else
        x = X +
                ((size_t(deposit64(rank, s_hi)) << L) |
                 (size_t(tile) << pruned::M));
    const unsigned tid = threadIdx.x;
    float wbase = 0.f;
    if (want_pyr) {
        wbase = wsum(wg, u64(tile) << pruned::M);
#pragma unroll
        for (int b = 0; b < 8; ++b)
            wbase += (tid >> b) & 1 ? wg[b] : 0.f;
    }
    float mn = CUDART_INF_F,
          m9[4] = {CUDART_INF_F, CUDART_INF_F, CUDART_INF_F, CUDART_INF_F};
    unsigned f = 0;
    for (unsigned e = tid, i = 0; e < TS; e += THREADS, ++i) {
        const float v = x[e];
        f |= (v < 0.f ? 1u : 0u) |
                (__float_as_uint(v) == 0x80000000u ? 2u : 0u);
        if (want_pyr) {
            const float wi = (i & 1 ? wg[8] : 0.f) + (i & 2 ? wg[9] : 0.f) +
                    (i & 4 ? wg[10] : 0.f);
            const float d = __fsub_rd(v, wbase + wi);
            mn = fminf(mn, d);
            m9[(i >> 1) & 3] =
                    fminf(m9[(i >> 1) & 3], d); // 512-entry sub-tile e >> 9
        }
    }
#if __CUDA_ARCH__ >= 800
    f = __reduce_or_sync(0xffffffffu, f);
#else
    for (int o = 16; o > 0; o >>= 1) {
        f |= __shfl_xor_sync(0xffffffffu, f, o);
    }
#endif
    if ((tid & 31) == 0 && f) {
        atomicOr(sflags + rank, f);
        atomicOr(sflag_all, f);
    }
    if (want_pyr) {
        mn = block_min(mn, red);
        if (tid == 0) {
            P[(rank << tbits) | tile] = mn;
            atomicMin(minr + rank, ordered_bits(mn));
        }
        if (P9) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float v = block_min(m9[q], red);
                if (tid == 0)
                    P9[(((rank << tbits) | tile) << 2) | q] = v;
            }
        }
    }
}

// keys of the block for split group g, and the maximum of C'_global =
// ru(nextup(thr) - Wg)
template <class SP>
__global__ void init_keys(
        int L,
        const float* __restrict__ acc_cost,
        const SP* __restrict__ acc_split,
        unsigned g,
        int gm,
        int G,
        Key* keys,
        const float* __restrict__ wg,
        int want_c,
        unsigned* maxc) {
    __shared__ float red[8];
    __shared__ float swb;
    const unsigned z = blockIdx.x * blockDim.x +
            threadIdx.x; // gridDim * 256 == 2^L or less
    const bool in = z < (1u << L);
    Key k = 0;
    if (in) {
        k = init_key(acc_cost[z], u64(acc_split[z]), g, gm, G);
        keys[z] = k;
    }
    if (want_c) {
        if (threadIdx.x == 0)
            swb = wsum(wg, u64(z));
        __syncthreads();
        float c = -CUDART_INF_F;
        if (in) {
            float w = swb;
#pragma unroll
            for (int b = 0; b < 8; ++b)
                w += (threadIdx.x >> b) & 1 ? wg[b] : 0.f;
            c = __fsub_ru(nextup_ub(key_thr(k)), w);
        }
        c = block_max(c, red);
        if (threadIdx.x == 0)
            atomicMax(maxc, ordered_bits(c));
    }
}

// ---------------------------------------------------------------------------
// Pair classification: pair-level test, survival sample, priority.
// sortkey = class << 32 | ordered(lower bound); class 0 dense, 1 pruned,
// 2 skipped, 3 not a pair (sym filter).
// ---------------------------------------------------------------------------
constexpr int SAMPLES_PER_THREAD = 4;

struct ClassifyArgs {
    const float *A, *B;
    int L, sym, mode, can_prune, gm;
    u64 s_hi, rank_mask;
    u64 enum_mask; // submask enumeration: rank = deposit(j, enum_mask) |
                   // enum_fixed
    u64 enum_fixed;
    const unsigned *minA, *minB;
    const unsigned* maxc;
    const Key* keys;
    const float* wg;
    float p_dense; // dense if the sampled survival exceeds this
    u64 seed;
    u64 *sortkey, *vals;
    unsigned* counts;
    unsigned long long* stats;
    unsigned long long cand_per_pair;
    const PairDesc* desc; // streaming: pair j of the batch
};

__global__ void classify(ClassifyArgs c) {
    __shared__ unsigned red[8];
    const u64 j = blockIdx.x;
    const unsigned tid = threadIdx.x;
    u64 rank, l, r, rb;
    const float *ablk, *bblk;
    bool valid;
    if (c.desc) {
        const PairDesc pd = c.desc[j];
        rank = j;
        rb = j;
        l = pd.l;
        r = pd.r;
        ablk = pd.a;
        bblk = pd.b;
        valid = true;
    } else {
        rank = deposit64(j, c.enum_mask) | c.enum_fixed;
        rb = rank ^ c.rank_mask;
        l = deposit64(rank, c.s_hi);
        r = c.s_hi ^ l;
        ablk = c.A + (size_t(l) << c.L);
        bblk = c.B + (size_t(r) << c.L);
        valid = !c.sym || l < r || (l == 0 && r == 0);
    }
    if (!valid) {
        if (tid == 0) {
            c.sortkey[j] = 3ull << 32;
            c.vals[j] = rank;
        }
        return;
    }
    unsigned cls = 0;
    float lower = -CUDART_INF_F;
    if (c.mode != 1) {
        lower = __fadd_rd(
                ordered_float(c.minA[rank]), ordered_float(c.minB[rb]));
        const float maxc = ordered_float(*c.maxc);
        if (lower > maxc)
            cls = 2;
        else if (!c.can_prune)
            cls = 0;
        else if (c.mode == 2)
            cls = 1;
        else {
            // survival of random level-3 nodes against the global pyramid test
            const int L = c.L;
            unsigned surv = 0;
            for (int sidx = 0; sidx < SAMPLES_PER_THREAD; ++sidx) {
                u64 h =
                        mix64(c.seed ^ (j * 0x9e3779b97f4a7c15ull) ^
                              (u64(tid * SAMPLES_PER_THREAD + sidx) << 40));
                unsigned x = 0, y = 0;
                for (int i = 0; i < L - 3; ++i) {
                    const unsigned d = unsigned(h % 3);
                    h /= 3;
                    x |= (d == 1 ? 1u : 0u) << i;
                    y |= (d == 2 ? 1u : 0u) << i;
                }
                const float wx = wsum(c.wg, u64(x) << 3),
                            wy = wsum(c.wg, u64(y) << 3),
                            wz = wsum(c.wg, u64(x | y) << 3);
                const float* pa = ablk + (size_t(x) << 3);
                const float* pb = bblk + (size_t(y) << 3);
                const Key* pk = c.keys + (size_t(x | y) << 3);
                float ma = CUDART_INF_F, mb = CUDART_INF_F, mc = -CUDART_INF_F;
#pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const float wi = (i & 1 ? c.wg[0] : 0.f) +
                            (i & 2 ? c.wg[1] : 0.f) + (i & 4 ? c.wg[2] : 0.f);
                    ma = fminf(ma, __fsub_rd(pa[i], wx + wi));
                    mb = fminf(mb, __fsub_rd(pb[i], wy + wi));
                    mc = fmaxf(
                            mc, __fsub_ru(nextup_ub(key_thr(pk[i])), wz + wi));
                }
                surv += __fadd_rd(ma, mb) > mc ? 0u : 1u;
            }
            const unsigned ns = block_sum_u(surv, red);
            cls = float(ns) > c.p_dense * (THREADS * SAMPLES_PER_THREAD) ? 0
                                                                         : 1;
            if (tid == 0) {
                atomicAdd(
                        c.stats + ST_SAMPLES,
                        (unsigned long long)(THREADS * SAMPLES_PER_THREAD));
                atomicAdd(c.stats + ST_SAMPLES_KEPT, (unsigned long long)ns);
            }
        }
    }
    if (tid == 0) {
        c.sortkey[j] = (u64(cls) << 32) | ordered_bits(lower);
        c.vals[j] = rank;
        atomicAdd(c.counts + cls, 1u);
        atomicAdd(c.stats + ST_PAIRS, 1ull);
        atomicAdd(c.stats + ST_CAND_TOTAL, c.cand_per_pair);
        if (c.mode != 1) {
            atomicAdd(c.stats + ST_NODES_TESTED, 1ull);
            if (cls != 2)
                atomicAdd(c.stats + ST_NODES_KEPT, 1ull);
        }
        if (cls == 0) {
            atomicAdd(c.stats + ST_DENSE, 1ull);
            atomicAdd(c.stats + ST_CAND_EVAL, c.cand_per_pair);
        } else if (cls == 1)
            atomicAdd(c.stats + ST_PRUNED, 1ull);
        else
            atomicAdd(c.stats + ST_SKIPPED, 1ull);
    }
}

// keys -> accumulator (cost recomputed from the split: bitwise the candidate's
// sum)
template <class SP>
__global__ void decode(
        const float* __restrict__ A,
        const float* __restrict__ B,
        int L,
        u64 s_hi,
        unsigned g,
        int gm,
        int G,
        const Key* __restrict__ keys,
        float* acc_cost,
        SP* acc_split,
        unsigned* changed,
        Lookup lk = Lookup{nullptr, nullptr, nullptr, 0},
        int keyonly = 0) {
    const unsigned z = blockIdx.x * blockDim.x + threadIdx.x;
    if (z >= (1u << L))
        return;
    const Key k = keys[z];
    const float c0 = acc_cost[z];
    const u64 s0 = acc_split[z];
    if (k != init_key(c0, s0, g, gm, G)) {
        const u64 split = gm ? ((u64(g) << G) | unsigned(k)) : u64(unsigned(k));
        const u64 S = (s_hi << L) | z;
        if (keyonly) { // non-negative inputs without -0: the key holds the
                       // exact cost
            acc_cost[z] = ordered_float(unsigned(k >> 32));
        } else if (lk.desc) {
            const int pi = lookup_pair(lk, split >> L);
            const u64 msk = (1ull << L) - 1;
            acc_cost[z] = pi >= 0 ? __fadd_rn(
                                            lk.desc[pi].a[split & msk],
                                            lk.desc[pi].b[(S ^ split) & msk])
                                  : ordered_float(unsigned(k >> 32));
        } else {
            acc_cost[z] = __fadd_rn(A[split], B[S ^ split]);
        }
        acc_split[z] = SP(split);
        mark_changed(changed, z);
    }
}

__global__ void count_changed(
        const unsigned* changed,
        unsigned nwords,
        unsigned long long* stats) {
    unsigned c = 0;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < nwords;
         i += gridDim.x * blockDim.x)
        c += __popc(changed[i]);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        c += __shfl_xor_sync(0xffffffffu, c, o);
    if ((threadIdx.x & 31) == 0 && c)
        atomicAdd(stats + ST_IMPROVED, (unsigned long long)c);
}

/*********************************************************
 * T1 on the GPU: the operations of OptimalKMeansCost1::entry, with explicit
 * round-to-nearest double operations
 *********************************************************/

// out[z] = T1((blk << L) | z); the Gram matrix G (n x n) is staged in shared
// memory
__global__ void cost1_kernel(
        const double* G,
        int n,
        int L,
        u64 blk,
        float* out) {
    extern __shared__ double sG[];
    for (auto t = threadIdx.x; t < unsigned(n * n); t += blockDim.x) {
        sG[t] = G[t];
    }
    __syncthreads();
    const u64 z = u64(blockIdx.x) * blockDim.x + threadIdx.x;
    if (z >= (u64(1) << L)) {
        return;
    }
    u64 S = (blk << L) | z;
    double s2 = 0, sg = 0;
    int ns = 0;
    u64 above = 0; // points of S already processed (> b)
    while (S) {
        const int b = 63 - __clzll(S);
        S ^= u64(1) << b;
        double cross = 0;
        u64 m = above;
        while (m) { // k > b in S, decreasing
            const int k = 63 - __clzll(m);
            m ^= u64(1) << k;
            cross = __dadd_rn(cross, sG[b * n + k]);
        }
        const double nb = sG[b * n + b];
        sg = __dadd_rn(__dadd_rn(sg, nb), __dmul_rn(2.0, cross));
        s2 = __dadd_rn(s2, nb);
        ns++;
        above |= u64(1) << b;
    }
    out[z] = ns ? __double2float_rn(__dsub_rn(s2, __ddiv_rn(sg, double(ns))))
                : 0.f;
}

} // namespace optimal_kmeans

using namespace optimal_kmeans;

/*********************************************************
 * State of a combiner: workspace on the device
 *********************************************************/

namespace {

void check_small_work(size_t pair_bound, int L, int sms) {
    // The final grid-stride advance must fit, as well as the work count.
    const uint64_t stride = uint64_t(sms) * 8 * THREADS;
    const uint64_t limit = std::numeric_limits<unsigned>::max() - stride + 1;
    FAISS_THROW_IF_NOT_FMT(
            pair_bound <= (limit >> L),
            "small-kernel pair upper bound %zu with L=%d exceeds the safe "
            "32-bit work range",
            pair_bound,
            L);
}

/// device buffer that grows on demand
struct Buffer {
    GpuMemoryReservation mem;

    void ensure(
            GpuResources* res,
            int device,
            cudaStream_t stream,
            size_t bytes) {
        if (mem.data && mem.size >= bytes) {
            return;
        }
        if (mem.data && mem.stream != stream) {
            streamWait({mem.stream}, {stream});
        }
        mem = res->allocMemoryHandle(AllocRequest(
                AllocType::Other,
                device,
                MemorySpace::Device,
                stream,
                std::max<size_t>(bytes, 256)));
    }

    template <class T>
    T* as() {
        return static_cast<T*>(mem.data);
    }
};

void ternary_orders(int bits, std::vector<unsigned>& out, int shift) {
    for (int k = bits; k >= 0; --k) {
        for (unsigned m = 0; m < (1u << bits); ++m) {
            if (__builtin_popcount(m) == k) {
                out.push_back(m << shift);
            }
        }
    }
}

} // namespace

struct GpuOptimalKMeansState {
    std::shared_ptr<GpuResources> res;
    int device = 0, L_max = 0, n_max = 0, sms = 0;
    int dense_blocks_per_sm = 2, pruned_blocks_per_sm = 2;
    int coop_grid = 0; // co-resident CTAs of guess_low_coop (0: no coop launch)
    // fixed workspace
    Buffer keys, changed, wg, sums, counters, dstats, morder, uorder;
    std::vector<size_t> morder_off, uorder_off;
    // growable workspace
    Buffer pyr_a, pyr_b, pyr9_a, pyr9_b, minr, sflags, sort_in, sort_out,
            cub_tmp;
    unsigned long long host_stats[16] = {0};

    // streaming: pair descriptors staged in pinned host buffers (reused once
    // their copy is done), then copied to s_desc
    struct HostSlot {
        void* host = nullptr;
        size_t cap = 0;
        cudaEvent_t ev = nullptr;
    };
    HostSlot ring[8];
    int ring_pos = 0;
    Buffer s_desc;
    struct Stream {
        bool active = false;
        int n = 0, L = 0, mode = 0;
        bool sym = false, guessed = false;
        u64 s_hi = 0;
        float* acc_cost = nullptr;
        unsigned long long* acc_split = nullptr;
    } st;

    ~GpuOptimalKMeansState() {
        for (auto& sl : ring) {
            if (sl.host) {
                cudaFreeHost(sl.host);
            }
            if (sl.ev) {
                cudaEventDestroy(sl.ev);
            }
        }
    }
};

/*********************************************************
 * GpuOptimalKMeansCombiner
 *********************************************************/

GpuOptimalKMeansCombiner::GpuOptimalKMeansCombiner(
        GpuResourcesProvider* prov,
        int device,
        int L_max,
        int n_max,
        const GpuOptimalKMeansParams& params)
        : params(params), device(device) {
    FAISS_THROW_IF_NOT_FMT(
            L_max >= 1 && L_max <= 30 && n_max >= L_max && n_max <= 40,
            "L_max = %d, n_max = %d out of range",
            L_max,
            n_max);
    FAISS_THROW_IF_NOT(params.group_bits >= 1 && params.group_bits <= 32);
    FAISS_THROW_IF_NOT_FMT(
            gpu_optimal_kmeans_supported(device),
            "the optimal k-means kernels need %zd bytes of shared memory per "
            "block, more than GPU %d has (compute capability 8.0 or later)",
            gpu_optimal_kmeans_shared_bytes(),
            device);
    DeviceScope scope(device);
    state = std::make_shared<GpuOptimalKMeansState>();
    GpuOptimalKMeansState& c = *state;
    c.res = prov->getResources();
    c.device = device;
    c.L_max = L_max;
    c.n_max = n_max;
    GpuResources* res = c.res.get();
    cudaStream_t stream = res->getDefaultStream(device);
    CUDA_VERIFY(cudaDeviceGetAttribute(
            &c.sms, cudaDevAttrMultiProcessorCount, device));
    const size_t size = size_t(1) << L_max;
    c.keys.ensure(res, device, stream, size * sizeof(Key));
    c.changed.ensure(res, device, stream, std::max<size_t>(size / 32, 1) * 4);
    c.wg.ensure(res, device, stream, 32 * sizeof(float));
    c.sums.ensure(res, device, stream, 64 * sizeof(double));
    c.counters.ensure(res, device, stream, 16 * sizeof(unsigned));
    c.dstats.ensure(res, device, stream, 16 * sizeof(unsigned long long));
    CUDA_VERIFY(cudaMemsetAsync(
            c.dstats.as<void>(), 0, 16 * sizeof(unsigned long long), stream));
    // heavy-first orders of the dense middles (L - 10 bits) and of the
    // pruned sub-blocks (L - M bits)
    std::vector<unsigned> mo, uo;
    c.morder_off.assign(31, 0);
    c.uorder_off.assign(31, 0);
    for (int L = 0; L <= L_max; ++L) {
        c.morder_off[L] = mo.size();
        if (L >= dense::TB) {
            ternary_orders(L - dense::TB, mo, dense::TB);
        }
        c.uorder_off[L] = uo.size();
        if (L >= pruned::M) {
            ternary_orders(L - pruned::M, uo, 0);
        }
    }
    mo.push_back(0);
    uo.push_back(0);
    c.morder.ensure(res, device, stream, mo.size() * 4);
    c.uorder.ensure(res, device, stream, uo.size() * 4);
    CUDA_VERIFY(cudaMemcpyAsync(
            c.morder.as<void>(),
            mo.data(),
            mo.size() * 4,
            cudaMemcpyHostToDevice,
            stream));
    CUDA_VERIFY(cudaMemcpyAsync(
            c.uorder.as<void>(),
            uo.data(),
            uo.size() * 4,
            cudaMemcpyHostToDevice,
            stream));
    unsigned binom[32][32];
    for (int i = 0; i < 32; ++i) {
        for (int j = 0; j < 32; ++j) {
            binom[i][j] = j == 0
                    ? 1u
                    : (i == 0 ? 0u : binom[i - 1][j - 1] + binom[i - 1][j]);
        }
    }
    CUDA_VERIFY(cudaMemcpyToSymbol(c_binom, binom, sizeof(binom)));
    // kernel attributes, occupancy
    using DL = dense::Layout<2, 2>;
    CUDA_VERIFY(cudaFuncSetAttribute(
            dense::kernel<2, 2>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            DL::total));
    CUDA_VERIFY(cudaFuncSetAttribute(
            pruned::kernel,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            pruned::shared_bytes));
    CUDA_VERIFY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &c.dense_blocks_per_sm, dense::kernel<2, 2>, THREADS, DL::total));
    CUDA_VERIFY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &c.pruned_blocks_per_sm,
            pruned::kernel,
            THREADS,
            pruned::shared_bytes));
    c.dense_blocks_per_sm = std::max(1, c.dense_blocks_per_sm);
    c.pruned_blocks_per_sm = std::max(1, c.pruned_blocks_per_sm);
    int coop = 0;
    CUDA_VERIFY(cudaDeviceGetAttribute(
            &coop, cudaDevAttrCooperativeLaunch, device));
    if (coop) {
        int b64 = 0;
        CUDA_VERIFY(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
                &b64, guess_low_coop<unsigned long long>, THREADS, 0));
        c.coop_grid = std::min(b64, 4) * c.sms;
    }
    CUDA_VERIFY(cudaStreamSynchronize(stream));
}

GpuOptimalKMeansCombiner::~GpuOptimalKMeansCombiner() {
    DeviceScope scope(device);
    CUDA_VERIFY(cudaStreamSynchronize(state->res->getDefaultStream(device)));
    state.reset();
}

void GpuOptimalKMeansCombiner::synchronize() {
    DeviceScope scope(device);
    CUDA_VERIFY(cudaStreamSynchronize(state->res->getDefaultStream(device)));
}

void GpuOptimalKMeansCombiner::get_stats(
        OptimalKMeansStats* stats,
        bool reset) {
    DeviceScope scope(device);
    GpuOptimalKMeansState& c = *state;
    cudaStream_t stream = c.res->getDefaultStream(device);
    unsigned long long d[16];
    CUDA_VERIFY(cudaMemcpyAsync(
            d, c.dstats.as<void>(), sizeof(d), cudaMemcpyDeviceToHost, stream));
    CUDA_VERIFY(cudaStreamSynchronize(stream));
    for (int i = 0; i < 16; ++i) {
        d[i] += c.host_stats[i];
    }
    if (stats) {
        OptimalKMeansStats st;
        st.pairs_total = d[ST_PAIRS];
        st.pairs_skipped = d[ST_SKIPPED];
        st.pairs_dense = d[ST_DENSE];
        st.pairs_pruned = d[ST_PRUNED];
        st.candidates_total = d[ST_CAND_TOTAL];
        st.candidates_evaluated = d[ST_CAND_EVAL];
        st.nodes_tested = d[ST_NODES_TESTED];
        st.nodes_kept = d[ST_NODES_KEPT];
        st.entries_improved = d[ST_IMPROVED];
        st.guess_candidates = d[ST_GUESS_CAND];
        st.guess_improved = d[ST_GUESS_IMPROVED];
        st.roots_tested = d[ST_ROOTS_TESTED];
        st.roots_kept = d[ST_ROOTS_KEPT];
        st.leaf_hits = d[ST_LEAF_HITS];
        st.samples = d[ST_SAMPLES];
        st.samples_kept = d[ST_SAMPLES_KEPT];
        stats->add(st);
    }
    if (reset) {
        CUDA_VERIFY(cudaMemsetAsync(c.dstats.as<void>(), 0, sizeof(d), stream));
        memset(c.host_stats, 0, sizeof(c.host_stats));
    }
}

void GpuOptimalKMeansCombiner::combine_block(
        int n,
        int L,
        uint64_t s_hi,
        const float* A,
        const float* B,
        bool sym,
        const uint64_t* ctx_split,
        float* acc_cost,
        uint64_t* acc_split) {
    using SP = unsigned long long;
    GpuOptimalKMeansState& c = *state;
    FAISS_THROW_IF_NOT(A && B && acc_cost && acc_split);
    FAISS_THROW_IF_NOT_FMT(
            n >= 1 && n <= c.n_max && L >= 1 && L <= c.L_max && L <= n,
            "n = %d, L = %d out of range (n_max = %d, L_max = %d)",
            n,
            L,
            c.n_max,
            c.L_max);
    FAISS_THROW_IF_NOT_FMT(
            (s_hi >> (n - L)) == 0, "s_hi = %zd out of range", size_t(s_hi));
    FAISS_THROW_IF_NOT(params.mode >= 0 && params.mode <= 2);
    const int G = params.group_bits;
    const bool gm = n > G;
    FAISS_THROW_IF_NOT_MSG(
            !gm || L <= G, "with n > group_bits, L must be <= group_bits");
    DeviceScope scope(device);
    GpuResources* res = c.res.get();
    cudaStream_t stream = res->getDefaultStream(device);
    const SP* prev_split = reinterpret_cast<const SP*>(ctx_split);
    SP* acc_s = reinterpret_cast<SP*>(acc_split);
    int mode = params.mode;

    const unsigned size = 1u << L;
    const int k = __builtin_popcountll(s_hi);
    const u64 rank_mask = (1ull << k) - 1;
    const unsigned lowmask = gm ? unsigned((1ull << G) - 1) : 0xffffffffu;
    const bool can_prune = L >= pruned::M;
    const bool dense_ok = L >= dense::TB;
    const unsigned gblocks = (size + THREADS - 1) / THREADS;
    unsigned long long* stats = c.dstats.as<unsigned long long>();
    unsigned* changed = c.changed.as<unsigned>();
    float* wg = c.wg.as<float>();
    double* sums = c.sums.as<double>();
    unsigned* counters = c.counters.as<unsigned>();
    Key* keys = c.keys.as<Key>();
    CUDA_VERIFY(cudaMemsetAsync(
            changed, 0, std::max<size_t>(size / 32, 1) * 4, stream));
    if (mode == 0) {
        // small blocks: the pruning machinery (guess passes, scans,
        // classification, small pruned launches) costs more than dense
        // evaluation
        const double pairs =
                (sym && k > 0) ? std::ldexp(1.0, k - 1) : std::ldexp(1.0, k);
        if (pairs * std::pow(3.0, L) <
            std::ldexp(1.0, params.dense_work_log2)) {
            mode = 1;
        }
    }

    // --- guess passes (upper bounds) ---
    if (mode != 1) {
        if (prev_split && s_hi) {
            const int nb = std::min(k, params.guess_bits_ctx);
            guess_context<SP><<<gblocks, THREADS, 0, stream>>>(
                    A,
                    B,
                    L,
                    s_hi,
                    nb,
                    prev_split,
                    acc_cost,
                    acc_s,
                    changed,
                    stats);
            c.host_stats[ST_GUESS_CAND] += 2ull * nb * size;
        }
        if (params.guess_low && c.coop_grid > 0) {
            const unsigned need = unsigned(std::min<size_t>(
                    c.coop_grid,
                    (size_t(size) / 2 + THREADS - 1) / THREADS + 1));
            Lookup nolk{nullptr, nullptr, nullptr, 0};
            void* kargs[] = {
                    (void*)&A,
                    (void*)&B,
                    (void*)&L,
                    (void*)&s_hi,
                    (void*)&acc_cost,
                    (void*)&acc_s,
                    (void*)&changed,
                    (void*)&stats,
                    (void*)&nolk};
            CUDA_VERIFY(cudaLaunchCooperativeKernel(
                    (const void*)guess_low_coop<SP>,
                    dim3(need),
                    dim3(THREADS),
                    kargs,
                    0,
                    stream));
            unsigned long long binom = 1;
            for (int kk = 1; kk <= L; ++kk) {
                binom = binom * (L - kk + 1) / kk;
                c.host_stats[ST_GUESS_CAND] += 2ull * std::min(kk, 8) * binom;
            }
        } else if (params.guess_low) {
            unsigned long long binom = 1;
            for (int kk = 1; kk <= L; ++kk) {
                binom = binom * (L - kk + 1) / kk;
                const unsigned cnt = unsigned(binom);
                guess_low<SP>
                        <<<(cnt + THREADS - 1) / THREADS, THREADS, 0, stream>>>(
                                A,
                                B,
                                L,
                                kk,
                                s_hi,
                                cnt,
                                acc_cost,
                                acc_s,
                                changed,
                                stats);
                c.host_stats[ST_GUESS_CAND] += 2ull * std::min(kk, 8) * cnt;
            }
        }
        CUDA_TEST_ERROR();
        // global offsets
        CUDA_VERIFY(cudaMemsetAsync(sums, 0, 64 * sizeof(double), stream));
        const unsigned nsamp = std::min<unsigned>(16384, size);
        fit_sums<<<std::max(1u, nsamp / THREADS / 2), THREADS, 0, stream>>>(
                acc_cost, L, nsamp, 0x1234567ull ^ s_hi, sums);
        quantize_offsets<<<1, 32, 0, stream>>>(
                sums, L, params.offset_scale, wg);
        CUDA_TEST_ERROR();
    }

    // --- scan of the input blocks: pyramids, block minima, sign flags ---
    const int tbits = L > pruned::M ? L - pruned::M : 0;
    const size_t nranks = size_t(1) << k;
    const bool want_pyr = mode != 1;
    const bool want_sign = dense_ok;
    // ranks of A blocks [a0, a0 + na), of B blocks [b0, b0 + nb)
    u64 a0 = 0, na = nranks, b0 = 0, nb = nranks;
    if (sym && k > 0 && !gm) {
        na = nranks / 2;
        b0 = nranks / 2;
        nb = nranks / 2;
    }
    if (want_pyr) {
        c.pyr_a.ensure(res, device, stream, (nranks << tbits) * sizeof(float));
        c.pyr_b.ensure(res, device, stream, (nranks << tbits) * sizeof(float));
        c.pyr9_a.ensure(
                res, device, stream, (nranks << tbits) * 4 * sizeof(float));
        c.pyr9_b.ensure(
                res, device, stream, (nranks << tbits) * 4 * sizeof(float));
    }
    c.minr.ensure(res, device, stream, 2 * nranks * sizeof(unsigned));
    c.sflags.ensure(res, device, stream, (2 * nranks + 2) * sizeof(unsigned));
    unsigned *minA = c.minr.as<unsigned>(), *minB = minA + nranks;
    unsigned *sfA = c.sflags.as<unsigned>(), *sfB = sfA + nranks;
    if (want_pyr || want_sign) {
        if (want_pyr) {
            CUDA_VERIFY(cudaMemsetAsync(
                    minA, 0xff, 2 * nranks * sizeof(unsigned), stream));
        }
        if (want_sign) {
            CUDA_VERIFY(cudaMemsetAsync(
                    sfA, 0, (2 * nranks + 2) * sizeof(unsigned), stream));
        }
        scan_kernel<<<unsigned(na << tbits), THREADS, 0, stream>>>(
                A,
                L,
                s_hi,
                a0,
                want_pyr,
                wg,
                want_pyr ? c.pyr_a.as<float>() : nullptr,
                minA,
                sfA,
                sfA + 2 * nranks,
                want_pyr && can_prune ? c.pyr9_a.as<float>() : nullptr,
                nullptr,
                0);
        scan_kernel<<<unsigned(nb << tbits), THREADS, 0, stream>>>(
                B,
                L,
                s_hi,
                b0,
                want_pyr,
                wg,
                want_pyr ? c.pyr_b.as<float>() : nullptr,
                minB,
                sfB,
                sfA + 2 * nranks + 1,
                want_pyr && can_prune ? c.pyr9_b.as<float>() : nullptr,
                nullptr,
                1);
        CUDA_TEST_ERROR();
    }

    // --- pairs, by split group ---
    const int hs = G - L; // group = l_hi >> hs (n > G)
    const u64 gmask = gm ? (s_hi >> hs) : 0;
    const u64 low_mask = gm ? (s_hi & ((1ull << hs) - 1)) : s_hi;
    const int k_low = __builtin_popcountll(low_mask);
    const u64 rank_low_mask = (1ull << k_low) - 1;
    std::vector<u64> groups;
    for (u64 gsub = 0;;) {
        groups.push_back(gsub);
        if (gsub == gmask) {
            break;
        }
        gsub = (gsub - gmask) & gmask;
    }
    unsigned long long cand = 1;
    for (int i = 0; i < L; ++i) {
        cand *= 3;
    }
    const unsigned P = can_prune
            ? unsigned(std::max(
                      1.0,
                      std::min(
                              4096.0,
                              std::ceil(128.0 / std::pow(1.5, L - pruned::M)))))
            : 1;

    for (u64 g : groups) {
        // enumeration of the pairs of this group
        u64 enum_mask, enum_fixed = 0;
        size_t npairs;
        if (!gm) {
            if (sym && k > 0) {
                enum_mask = rank_mask >> 1;
                npairs = nranks / 2;
            } else {
                enum_mask = rank_mask;
                npairs = nranks;
            }
        } else {
            enum_mask = rank_low_mask;
            // rank bits above k_low hold the group bits (in order)
            u64 gr = 0, gg = gmask;
            int pos = k_low;
            while (gg) {
                const u64 bit = gg & (0ull - gg);
                if (g & bit) {
                    gr |= 1ull << pos;
                }
                ++pos;
                gg ^= bit;
            }
            enum_fixed = gr;
            npairs = size_t(1) << k_low;
        }
        if (!dense_ok) {
            check_small_work(npairs, L, c.sms);
        }
        c.sort_in.ensure(res, device, stream, 2 * npairs * sizeof(u64));
        c.sort_out.ensure(res, device, stream, 2 * npairs * sizeof(u64));
        u64 *sk_in = c.sort_in.as<u64>(), *sv_in = sk_in + npairs;
        u64 *sk_out = c.sort_out.as<u64>(), *sv_out = sk_out + npairs;
        CUDA_VERIFY(
                cudaMemsetAsync(counters, 0, 16 * sizeof(unsigned), stream));
        const bool want_c = mode != 1;
        init_keys<SP><<<gblocks, THREADS, 0, stream>>>(
                L,
                acc_cost,
                acc_s,
                unsigned(g),
                gm,
                G,
                keys,
                wg,
                want_c,
                counters + 4);
        ClassifyArgs ca;
        ca.A = A;
        ca.B = B;
        ca.L = L;
        ca.sym = sym;
        ca.mode = mode;
        ca.can_prune = can_prune;
        ca.gm = gm;
        ca.s_hi = s_hi;
        ca.rank_mask = rank_mask;
        ca.enum_mask = enum_mask;
        ca.enum_fixed = enum_fixed;
        ca.minA = minA;
        ca.minB = minB;
        ca.maxc = counters + 4;
        ca.keys = keys;
        ca.wg = wg;
        ca.p_dense = params.dense_rate;
        ca.seed = 0x5eed ^ (s_hi * 0x9e3779b97f4a7c15ull) ^ g;
        ca.sortkey = sk_in;
        ca.vals = sv_in;
        ca.counts = counters;
        ca.stats = stats;
        ca.cand_per_pair = cand;
        ca.desc = nullptr;
        classify<<<unsigned(npairs), THREADS, 0, stream>>>(ca);
        CUDA_TEST_ERROR();
        const u64* list = sv_in;
        if (npairs > 1) {
            size_t tmp = 0;
            CUDA_VERIFY(
                    cub::DeviceRadixSort::SortPairs(
                            nullptr,
                            tmp,
                            sk_in,
                            sk_out,
                            sv_in,
                            sv_out,
                            int(npairs),
                            0,
                            34,
                            stream));
            c.cub_tmp.ensure(res, device, stream, tmp);
            CUDA_VERIFY(
                    cub::DeviceRadixSort::SortPairs(
                            c.cub_tmp.as<void>(),
                            tmp,
                            sk_in,
                            sk_out,
                            sv_in,
                            sv_out,
                            int(npairs),
                            0,
                            34,
                            stream));
            list = sv_out;
        }
        // --- dense pairs ---
        dense::Args da;
        memset(&da, 0, sizeof(da));
        da.A = A;
        da.B = B;
        da.L = L;
        da.tbits = dense_ok ? L - dense::TB : 0;
        da.s_hi = s_hi;
        da.rank_mask = rank_mask;
        da.list = list;
        da.counts = counters;
        da.morder = c.morder.as<unsigned>() + c.morder_off[dense_ok ? L : 0];
        da.sflags_a = sfA;
        da.sflags_b = sfB;
        da.force = 0;
        da.sym00 = sym && s_hi == 0;
        da.sflags_all = sfA + 2 * nranks;
        da.full_ok = dense_ok && !gm && n <= 32;
        {
            // fixed context bits: the top f bits of s_hi, f such that there
            // are >= ~4 x (resident CTAs) tasks; with sym the top bit goes
            // to B
            const int target = 4 * c.sms * c.dense_blocks_per_sm;
            int f = 0;
            while (f < k &&
                   (1ll << (f - (sym && f > 0 ? 1 : 0) + da.tbits)) < target) {
                ++f;
            }
            u64 fmask = 0, rem = s_hi;
            for (int i = 0; i < f; ++i) {
                const u64 top = 1ull << (63 - __builtin_clzll(rem));
                fmask |= top;
                rem ^= top;
            }
            u64 fenum = fmask, forced = 0;
            if (sym && f > 0) {
                forced = 1ull << (63 - __builtin_clzll(fmask));
                fenum ^= forced;
            }
            da.fmask = fmask;
            da.fenum_mask = fenum;
            da.fbits = __builtin_popcountll(fenum);
            da.free_ctx = unsigned((s_hi & ~fmask) << L);
            da.drop_top_full = sym && f == 0;
        }
        da.keys = keys;
        da.work = counters + 8;
        da.lowmask = lowmask;
        da.desc = nullptr;
        if (dense_ok) {
            const size_t maxt = std::max(
                    npairs << da.tbits, size_t(1) << (da.fbits + da.tbits));
            const unsigned grid = unsigned(std::min<size_t>(
                    maxt, size_t(c.sms) * c.dense_blocks_per_sm));
            dense::kernel<2, 2>
                    <<<grid, THREADS, dense::Layout<2, 2>::total, stream>>>(da);
        } else {
            const size_t maxt = npairs << L;
            const unsigned grid = unsigned(std::min<size_t>(
                    (maxt + THREADS - 1) / THREADS, size_t(c.sms) * 8));
            dense::small_kernel<<<grid, THREADS, 0, stream>>>(da);
        }
        CUDA_TEST_ERROR();
        // --- pruned pairs ---
        if (can_prune && mode != 1) {
            pruned::Args pa;
            memset(&pa, 0, sizeof(pa));
            pa.A = A;
            pa.B = B;
            pa.L = L;
            pa.sym00 = sym && s_hi == 0;
            pa.s_hi = s_hi;
            pa.rank_mask = rank_mask;
            pa.list = list;
            pa.counts = counters;
            pa.P = P;
            pa.uorder = c.uorder.as<unsigned>() + c.uorder_off[L];
            pa.keys = keys;
            pa.PA = c.pyr_a.as<float>();
            pa.PB = c.pyr_b.as<float>();
            pa.wg = wg;
            pa.PA9 = c.pyr9_a.as<float>();
            pa.PB9 = c.pyr9_b.as<float>();
            pa.root9 = params.root9;
            pa.work = counters + 9;
            pa.stats = stats;
            pa.lowmask = lowmask;
            pa.desc = nullptr;
            const size_t maxt = ((npairs + P - 1) / P) << (L - pruned::M);
            const unsigned grid = unsigned(std::min<size_t>(
                    maxt, size_t(c.sms) * c.pruned_blocks_per_sm));
            pruned::kernel<<<grid, THREADS, pruned::shared_bytes, stream>>>(pa);
            CUDA_TEST_ERROR();
        }
        decode<SP><<<gblocks, THREADS, 0, stream>>>(
                A,
                B,
                L,
                s_hi,
                unsigned(g),
                gm,
                G,
                keys,
                acc_cost,
                acc_s,
                changed);
        CUDA_TEST_ERROR();
    }
    const unsigned nwords = std::max(1u, size / 32);
    count_changed<<<
            std::min(1024u, (nwords + THREADS - 1) / THREADS),
            THREADS,
            0,
            stream>>>(changed, nwords, stats);
    CUDA_TEST_ERROR();
}

/*********************************************************
 * Streaming: the input blocks given per pair
 *********************************************************/

void GpuOptimalKMeansCombiner::block_begin(
        int n,
        int L,
        uint64_t s_hi,
        bool sym,
        float* acc_cost,
        uint64_t* acc_split) {
    GpuOptimalKMeansState& c = *state;
    FAISS_THROW_IF_NOT(acc_cost && acc_split);
    FAISS_THROW_IF_NOT_FMT(
            n >= 1 && n <= c.n_max && L >= 1 && L <= c.L_max && L <= n,
            "n = %d, L = %d out of range (n_max = %d, L_max = %d)",
            n,
            L,
            c.n_max,
            c.L_max);
    FAISS_THROW_IF_NOT_FMT(
            (s_hi >> (n - L)) == 0, "s_hi = %zd out of range", size_t(s_hi));
    FAISS_THROW_IF_NOT(params.mode >= 0 && params.mode <= 2);
    FAISS_THROW_IF_NOT_MSG(
            n <= params.group_bits || L <= params.group_bits,
            "with n > group_bits, L must be <= group_bits");
    DeviceScope scope(device);
    cudaStream_t stream = c.res->getDefaultStream(device);
    auto& s = c.st;
    s = GpuOptimalKMeansState::Stream();
    s.active = true;
    s.n = n;
    s.L = L;
    s.s_hi = s_hi;
    s.sym = sym;
    s.mode = params.mode;
    s.acc_cost = acc_cost;
    s.acc_split = reinterpret_cast<unsigned long long*>(acc_split);
    if (s.mode == 0) { // small-block rule of combine_block
        const int k = __builtin_popcountll(s_hi);
        const double pairs =
                (sym && k > 0) ? std::ldexp(1.0, k - 1) : std::ldexp(1.0, k);
        if (pairs * std::pow(3.0, L) <
            std::ldexp(1.0, params.dense_work_log2)) {
            s.mode = 1;
        }
    }
    CUDA_VERIFY(cudaMemsetAsync(
            c.changed.as<void>(),
            0,
            std::max<size_t>((size_t(1) << L) / 32, 1) * 4,
            stream));
}

void GpuOptimalKMeansCombiner::block_pairs(
        size_t np,
        const uint64_t* lh,
        const uint64_t* rh,
        const float* slots,
        const int32_t* a_slot,
        const int32_t* b_slot) {
    using SP = unsigned long long;
    GpuOptimalKMeansState& c = *state;
    auto& s = c.st;
    FAISS_THROW_IF_NOT_MSG(s.active, "block_begin was not called");
    if (np == 0) {
        return;
    }
    FAISS_THROW_IF_NOT(lh && rh && slots && a_slot && b_slot);
    for (size_t i = 0; i < np; ++i) {
        FAISS_THROW_IF_NOT_FMT(
                (lh[i] & rh[i]) == 0 && (lh[i] | rh[i]) == s.s_hi &&
                        a_slot[i] >= 0 && b_slot[i] >= 0,
                "invalid pair %zd",
                i);
    }
    DeviceScope scope(device);
    GpuResources* res = c.res.get();
    cudaStream_t stream = res->getDefaultStream(device);
    const int n = s.n, L = s.L, mode = s.mode;
    const bool sym = s.sym;
    const u64 s_hi = s.s_hi;
    const unsigned size = 1u << L;
    const int G = params.group_bits;
    const bool gm = n > G;
    const unsigned lowmask = gm ? unsigned((1ull << G) - 1) : 0xffffffffu;
    const bool can_prune = L >= pruned::M;
    const bool dense_ok = L >= dense::TB;
    const unsigned gblocks = (size + THREADS - 1) / THREADS;
    const int tbits = L > pruned::M ? L - pruned::M : 0;
    float* acc_cost = s.acc_cost;
    SP* acc_split = s.acc_split;
    unsigned long long* stats = c.dstats.as<unsigned long long>();
    unsigned* changed = c.changed.as<unsigned>();
    float* wg = c.wg.as<float>();
    unsigned* counters = c.counters.as<unsigned>();
    Key* keys = c.keys.as<Key>();
    unsigned long long cand = 1;
    for (int i = 0; i < L; ++i) {
        cand *= 3;
    }
    // runs of equal split group, in order of first appearance
    std::vector<std::vector<size_t>> runs;
    std::vector<u64> run_g;
    for (size_t i = 0; i < np; ++i) {
        const u64 gg = gm ? (lh[i] >> (G - L)) : 0;
        size_t k = 0;
        while (k < run_g.size() && run_g[k] != gg) {
            ++k;
        }
        if (k == run_g.size()) {
            run_g.push_back(gg);
            runs.emplace_back();
        }
        runs[k].push_back(i);
    }
    for (size_t ri = 0; ri < runs.size(); ++ri) {
        const std::vector<size_t>& idx = runs[ri];
        const size_t m = idx.size();
        const unsigned gg = unsigned(run_g[ri]);
        // --- descriptors: PairDesc[m], sorted l (u64[m]), pair index
        // (u32[m]), staged in a pinned buffer then copied to the device ---
        const size_t bytes = m * (sizeof(PairDesc) + 8 + 4);
        auto& sl = c.ring[c.ring_pos];
        c.ring_pos = (c.ring_pos + 1) % 8;
        if (!sl.ev) {
            CUDA_VERIFY(
                    cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
        } else { // the copy that last used this buffer is done
            CUDA_VERIFY(cudaEventSynchronize(sl.ev));
        }
        if (sl.cap < bytes) {
            if (sl.host) {
                CUDA_VERIFY(cudaFreeHost(sl.host));
            }
            sl.cap = std::max<size_t>(bytes, 4096);
            CUDA_VERIFY(cudaHostAlloc(&sl.host, sl.cap, cudaHostAllocDefault));
        }
        PairDesc* hd = static_cast<PairDesc*>(sl.host);
        u64* hsl = reinterpret_cast<u64*>(hd + m);
        unsigned* hsi = reinterpret_cast<unsigned*>(hsl + m);
        std::vector<std::pair<u64, unsigned>> order(m);
        for (size_t i = 0; i < m; ++i) {
            const size_t q = idx[i];
            hd[i] = PairDesc{
                    slots + (size_t(a_slot[q]) << L),
                    slots + (size_t(b_slot[q]) << L),
                    lh[q],
                    rh[q]};
            order[i] = {lh[q], unsigned(i)};
        }
        std::sort(order.begin(), order.end());
        for (size_t i = 0; i < m; ++i) {
            hsl[i] = order[i].first;
            hsi[i] = order[i].second;
        }
        c.s_desc.ensure(res, device, stream, bytes);
        PairDesc* dd = c.s_desc.as<PairDesc>();
        u64* dsl = reinterpret_cast<u64*>(dd + m);
        unsigned* dsi = reinterpret_cast<unsigned*>(dsl + m);
        CUDA_VERIFY(
                cudaMemcpyAsync(dd, hd, bytes, cudaMemcpyHostToDevice, stream));
        CUDA_VERIFY(cudaEventRecord(sl.ev, stream));
        const Lookup lk{dd, dsl, dsi, int(m)};

        // --- guesses (on the first run of the block) and global offsets ---
        if (!s.guessed) {
            s.guessed = true;
            if (mode != 1) {
                if (params.guess_low && c.coop_grid > 0) {
                    const unsigned need = unsigned(std::min<size_t>(
                            c.coop_grid,
                            (size_t(size) / 2 + THREADS - 1) / THREADS + 1));
                    const float *nA = nullptr, *nB = nullptr;
                    int Lv = L;
                    u64 sv = s_hi;
                    void* kargs[] = {
                            (void*)&nA,
                            (void*)&nB,
                            (void*)&Lv,
                            (void*)&sv,
                            (void*)&acc_cost,
                            (void*)&acc_split,
                            (void*)&changed,
                            (void*)&stats,
                            (void*)&lk};
                    CUDA_VERIFY(cudaLaunchCooperativeKernel(
                            (const void*)guess_low_coop<SP>,
                            dim3(need),
                            dim3(THREADS),
                            kargs,
                            0,
                            stream));
                    unsigned long long binom = 1;
                    for (int kk = 1; kk <= L; ++kk) {
                        binom = binom * (L - kk + 1) / kk;
                        c.host_stats[ST_GUESS_CAND] +=
                                2ull * std::min(kk, 8) * binom;
                    }
                }
                double* sums = c.sums.as<double>();
                CUDA_VERIFY(
                        cudaMemsetAsync(sums, 0, 64 * sizeof(double), stream));
                const unsigned nsamp = std::min<unsigned>(16384, size);
                fit_sums<<<
                        std::max(1u, nsamp / THREADS / 2),
                        THREADS,
                        0,
                        stream>>>(
                        acc_cost, L, nsamp, 0x1234567ull ^ s_hi, sums);
                quantize_offsets<<<1, 32, 0, stream>>>(
                        sums, L, params.offset_scale, wg);
                CUDA_TEST_ERROR();
            }
        }

        // --- keys of the run's group ---
        CUDA_VERIFY(
                cudaMemsetAsync(counters, 0, 16 * sizeof(unsigned), stream));
        const bool want_c = mode != 1;
        init_keys<SP><<<gblocks, THREADS, 0, stream>>>(
                L,
                acc_cost,
                acc_split,
                gg,
                gm,
                G,
                keys,
                wg,
                want_c,
                counters + 4);

        // --- scan of the run's blocks ---
        const bool want_pyr = mode != 1;
        const bool want_sign = dense_ok;
        const size_t nr = m;
        if (!dense_ok) {
            check_small_work(nr, L, c.sms);
        }
        if (want_pyr) {
            c.pyr_a.ensure(res, device, stream, (nr << tbits) * sizeof(float));
            c.pyr_b.ensure(res, device, stream, (nr << tbits) * sizeof(float));
            c.pyr9_a.ensure(
                    res, device, stream, (nr << tbits) * 4 * sizeof(float));
            c.pyr9_b.ensure(
                    res, device, stream, (nr << tbits) * 4 * sizeof(float));
        }
        c.minr.ensure(res, device, stream, 2 * nr * sizeof(unsigned));
        c.sflags.ensure(res, device, stream, (2 * nr + 2) * sizeof(unsigned));
        unsigned *minA = c.minr.as<unsigned>(), *minB = minA + nr;
        unsigned *sfA = c.sflags.as<unsigned>(), *sfB = sfA + nr;
        if (want_pyr || want_sign) {
            if (want_pyr) {
                CUDA_VERIFY(cudaMemsetAsync(
                        minA, 0xff, 2 * nr * sizeof(unsigned), stream));
            }
            if (want_sign) {
                CUDA_VERIFY(cudaMemsetAsync(
                        sfA, 0, (2 * nr + 2) * sizeof(unsigned), stream));
            }
            scan_kernel<<<unsigned(nr << tbits), THREADS, 0, stream>>>(
                    nullptr,
                    L,
                    s_hi,
                    0,
                    want_pyr,
                    wg,
                    want_pyr ? c.pyr_a.as<float>() : nullptr,
                    minA,
                    sfA,
                    sfA + 2 * nr,
                    want_pyr && can_prune ? c.pyr9_a.as<float>() : nullptr,
                    dd,
                    0);
            scan_kernel<<<unsigned(nr << tbits), THREADS, 0, stream>>>(
                    nullptr,
                    L,
                    s_hi,
                    0,
                    want_pyr,
                    wg,
                    want_pyr ? c.pyr_b.as<float>() : nullptr,
                    minB,
                    sfB,
                    sfA + 2 * nr + 1,
                    want_pyr && can_prune ? c.pyr9_b.as<float>() : nullptr,
                    dd,
                    1);
            CUDA_TEST_ERROR();
        }

        // --- classification, ordering ---
        c.sort_in.ensure(res, device, stream, 2 * nr * sizeof(u64));
        c.sort_out.ensure(res, device, stream, 2 * nr * sizeof(u64));
        u64 *sk_in = c.sort_in.as<u64>(), *sv_in = sk_in + nr;
        u64 *sk_out = c.sort_out.as<u64>(), *sv_out = sk_out + nr;
        ClassifyArgs ca;
        memset(&ca, 0, sizeof(ca));
        ca.L = L;
        ca.sym = sym;
        ca.mode = mode;
        ca.can_prune = can_prune;
        ca.gm = gm;
        ca.s_hi = s_hi;
        ca.minA = minA;
        ca.minB = minB;
        ca.maxc = counters + 4;
        ca.keys = keys;
        ca.wg = wg;
        ca.p_dense = params.dense_rate;
        ca.seed = 0x5eed ^ (s_hi * 0x9e3779b97f4a7c15ull) ^ lh[idx[0]];
        ca.sortkey = sk_in;
        ca.vals = sv_in;
        ca.counts = counters;
        ca.stats = stats;
        ca.cand_per_pair = cand;
        ca.desc = dd;
        classify<<<unsigned(nr), THREADS, 0, stream>>>(ca);
        CUDA_TEST_ERROR();
        const u64* list = sv_in;
        if (nr > 1) {
            size_t tmp = 0;
            CUDA_VERIFY(
                    cub::DeviceRadixSort::SortPairs(
                            nullptr,
                            tmp,
                            sk_in,
                            sk_out,
                            sv_in,
                            sv_out,
                            int(nr),
                            0,
                            34,
                            stream));
            c.cub_tmp.ensure(res, device, stream, tmp);
            CUDA_VERIFY(
                    cub::DeviceRadixSort::SortPairs(
                            c.cub_tmp.as<void>(),
                            tmp,
                            sk_in,
                            sk_out,
                            sv_in,
                            sv_out,
                            int(nr),
                            0,
                            34,
                            stream));
            list = sv_out;
        }

        // --- engines ---
        dense::Args da;
        memset(&da, 0, sizeof(da));
        da.L = L;
        da.tbits = dense_ok ? L - dense::TB : 0;
        da.s_hi = s_hi;
        da.list = list;
        da.counts = counters;
        da.morder = c.morder.as<unsigned>() + c.morder_off[dense_ok ? L : 0];
        da.sflags_a = sfA;
        da.sflags_b = sfB;
        da.force = 0;
        da.sym00 = sym && s_hi == 0;
        da.full_ok = 0;
        da.keys = keys;
        da.work = counters + 8;
        da.lowmask = lowmask;
        da.desc = dd;
        if (dense_ok) {
            const unsigned grid = unsigned(std::min<size_t>(
                    nr << da.tbits, size_t(c.sms) * c.dense_blocks_per_sm));
            dense::kernel<2, 2>
                    <<<grid, THREADS, dense::Layout<2, 2>::total, stream>>>(da);
        } else {
            const unsigned grid = unsigned(std::min<size_t>(
                    ((nr << L) + THREADS - 1) / THREADS, size_t(c.sms) * 8));
            dense::small_kernel<<<grid, THREADS, 0, stream>>>(da);
        }
        CUDA_TEST_ERROR();
        if (can_prune && mode != 1) {
            const unsigned P = unsigned(std::max(
                    1.0,
                    std::min(
                            4096.0,
                            std::ceil(128.0 / std::pow(1.5, L - pruned::M)))));
            pruned::Args pa;
            memset(&pa, 0, sizeof(pa));
            pa.L = L;
            pa.sym00 = sym && s_hi == 0;
            pa.s_hi = s_hi;
            pa.list = list;
            pa.counts = counters;
            pa.P = P;
            pa.uorder = c.uorder.as<unsigned>() + c.uorder_off[L];
            pa.keys = keys;
            pa.PA = c.pyr_a.as<float>();
            pa.PB = c.pyr_b.as<float>();
            pa.wg = wg;
            pa.PA9 = c.pyr9_a.as<float>();
            pa.PB9 = c.pyr9_b.as<float>();
            pa.root9 = params.root9;
            pa.work = counters + 9;
            pa.stats = stats;
            pa.lowmask = lowmask;
            pa.desc = dd;
            const size_t maxt = ((nr + P - 1) / P) << (L - pruned::M);
            const unsigned grid = unsigned(std::min<size_t>(
                    maxt, size_t(c.sms) * c.pruned_blocks_per_sm));
            pruned::kernel<<<grid, THREADS, pruned::shared_bytes, stream>>>(pa);
            CUDA_TEST_ERROR();
        }
        // --- keys -> accumulator ---
        decode<SP><<<gblocks, THREADS, 0, stream>>>(
                nullptr,
                nullptr,
                L,
                s_hi,
                gg,
                gm,
                G,
                keys,
                acc_cost,
                acc_split,
                changed,
                lk,
                0);
        CUDA_TEST_ERROR();
    }
}

void GpuOptimalKMeansCombiner::block_end() {
    GpuOptimalKMeansState& c = *state;
    auto& s = c.st;
    FAISS_THROW_IF_NOT_MSG(s.active, "block_begin was not called");
    DeviceScope scope(device);
    cudaStream_t stream = c.res->getDefaultStream(device);
    const unsigned nwords = std::max(1u, (1u << s.L) / 32);
    count_changed<<<
            std::min(1024u, (nwords + THREADS - 1) / THREADS),
            THREADS,
            0,
            stream>>>(
            c.changed.as<unsigned>(),
            nwords,
            c.dstats.as<unsigned long long>());
    CUDA_TEST_ERROR();
    s.active = false;
}

/*********************************************************
 * T1
 *********************************************************/

void optimal_kmeans::launch_cost1_kernel(
        const double* G,
        int n,
        int L,
        uint64_t blk,
        float* out,
        cudaStream_t stream) {
    const u64 nb = ((u64(1) << L) + 255) / 256;
    cost1_kernel<<<unsigned(nb), 256, sizeof(double) * n * n, stream>>>(
            G, n, L, blk, out);
    CUDA_TEST_ERROR();
}

size_t gpu_optimal_kmeans_shared_bytes() {
    return std::max<size_t>(dense::Layout<2, 2>::total, pruned::shared_bytes);
}

bool gpu_optimal_kmeans_supported(int device) {
    int smem = 0;
    CUDA_VERIFY(cudaDeviceGetAttribute(
            &smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    return size_t(smem) >= gpu_optimal_kmeans_shared_bytes();
}

void gpu_optimal_kmeans_cost1(
        GpuResourcesProvider* prov,
        int device,
        const OptimalKMeansCost1& gen,
        int L,
        uint64_t blk,
        float* out) {
    const int n = gen.n;
    FAISS_THROW_IF_NOT_FMT(n >= 1 && n <= 40, "n = %d out of range", n);
    FAISS_THROW_IF_NOT_FMT(L >= 0 && L <= n, "L = %d out of range", L);
    FAISS_THROW_IF_NOT((blk >> (n - L)) == 0);
    DeviceScope scope(device);
    auto res = prov->getResources();
    cudaStream_t stream = res->getDefaultStream(device);
    const size_t gbytes = sizeof(double) * n * n;
    auto G = res->allocMemoryHandle(AllocRequest(
            AllocType::Other, device, MemorySpace::Temporary, stream, gbytes));
    CUDA_VERIFY(cudaMemcpyAsync(
            G.get(), gen.gram.data(), gbytes, cudaMemcpyHostToDevice, stream));
    launch_cost1_kernel(
            static_cast<const double*>(G.get()), n, L, blk, out, stream);
    // G is released when the copy and the kernel are done (stream order)
}

} // namespace gpu
} // namespace faiss
