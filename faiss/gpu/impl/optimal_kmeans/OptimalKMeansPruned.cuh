/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Pruned engine of the GPU combination (06_gpu.md).
//
// Task = (chunk of P pruned pairs, output sub-block u of the L - M upper low
// bits). A CTA owns the 2^M outputs (u << M) | z of the block during a task:
//   * loads their current keys into shared memory (thresholds = key costs),
//   * fits local per-point offsets (M low points) to the thresholds and builds
//     the max pyramid C' = ru(nextup(thr) - W) (levels 3 .. M-1),
//   * enumerates the roots (l_hi lu, r_hi ru) of its pairs (lu | ru == u) and
//     tests them with the global level-M pyramids (global offsets, computed per
//     call by scan_kernel) against the current max of C'_global over the tile,
//   * for every surviving root: A/B tiles (cp.async double buffer), min
//     pyramids A', B', level-by-level branch and bound down to level 3 in
//     shared memory, and evaluation of the 27 candidates of the surviving
//     level-3 nodes; improvements go to the shared key tile (64-bit shared
//     atomicMin, exact lexicographic order within the split group), which also
//     tightens the thresholds of the following roots (C' rebuilt when dirty);
//   * flushes the improved keys to global memory (atomicMin).
// The tests are exact for any finite inputs (directed rounding, offsets
// quantized so that every subset sum is exact, prune only on strict >).

#include <faiss/gpu/impl/optimal_kmeans/OptimalKMeansCommon.cuh>

namespace faiss {
namespace gpu {
namespace optimal_kmeans {

namespace pruned {

// CTAs per SM targeted by the register allocation (74 KB of shared memory per
// CTA): 3 on sm_90 / sm_100 (228 KB), 2 on sm_80 (164 KB), 1 on the 100 KB
// parts (sm_86, sm_89, sm_120)
#ifndef PRUNED_MINB
#if defined(__CUDA_ARCH__) &&                             \
        (__CUDA_ARCH__ == 900 || __CUDA_ARCH__ == 1000 || \
         __CUDA_ARCH__ == 1030)
#define PRUNED_MINB 3
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 800
#define PRUNED_MINB 2
#else
#define PRUNED_MINB 1
#endif
#endif

constexpr int M = 11, S = 1 << M, PYR = (1 << (M - 2)) - 2;
constexpr int NX = power3(M - 4), CAP3 = 2048,
              NY = CAP3 > power3(M - 5) ? CAP3 : power3(M - 5);
constexpr int NROOT = THREADS;
// shared layout (4-byte words)
constexpr int o_ta = 0, o_tb = S, o_ta2 = 2 * S, o_tb2 = 3 * S, o_tt = 4 * S,
              o_kt = 5 * S;
constexpr int o_pa = 7 * S, o_pb = o_pa + PYR, o_pc = o_pb + PYR;
constexpr int o_lx = o_pc + PYR, o_ly = o_lx + (NX + 1) / 2,
              o_lr = o_ly + (NY + 1) / 2;
constexpr int o_mask = o_lr + NROOT, o_end = o_mask + S / 32;
constexpr int shared_bytes = (o_end * 4 + 15) / 16 * 16;

__device__ __forceinline__ int poff(int k) {
    return (1 << (M - 2)) - (1 << (M - k + 1));
}

__device__ __forceinline__ bool keep_lo(
        const float* sh,
        int k,
        unsigned x,
        unsigned y) {
    const int o = poff(k);
    return !(
            __fadd_rd(sh[o_pa + o + x], sh[o_pb + o + y]) >
            sh[o_pc + o + (x | y)]);
}
// levels M-2, M-1: A', B' reduced on the fly from level M-3
__device__ __forceinline__ bool keep_hi(
        const float* sh,
        int k,
        unsigned x,
        unsigned y) {
    if (k <= M - 3)
        return keep_lo(sh, k, x, y);
    const int o = poff(M - 3), d = k - (M - 3), w = 1 << d;
    float pa = CUDART_INF_F, pb = CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j < w) {
            pa = fminf(pa, sh[o_pa + o + (x << d) + j]);
            pb = fminf(pb, sh[o_pb + o + (y << d) + j]);
        }
    }
    return !(__fadd_rd(pa, pb) > sh[o_pc + poff(k) + (x | y)]);
}

template <class T>
__device__ __forceinline__ void append(
        bool keep,
        T value,
        T* list,
        unsigned* count) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned ballot = __ballot_sync(0xffffffffu, keep);
    if (!ballot)
        return;
    const int leader = __ffs(ballot) - 1;
    unsigned base = 0;
    if (int(lane) == leader)
        base = atomicAdd(count, __popc(ballot));
    base = __shfl_sync(0xffffffffu, base, leader);
    if (keep)
        list[base + __popc(ballot & ((1u << lane) - 1))] = value;
}

// Pyramid levels 3 .. M-3 of one tile (8 consecutive entries per thread, warp
// shuffles); IS_C: max of ru(nextup(thr) - W), else min of rd(X - W).
template <bool IS_C>
__device__ __forceinline__ void pyramid(
        float* sh,
        int src,
        int dst,
        const float* sw,
        float* wv) {
    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float wt = 0.f;
#pragma unroll
    for (int b = 3; b < M; ++b)
        wt += (tid >> (b - 3)) & 1 ? sw[b] : 0.f;
    float wl[8];
    wl[0] = 0.f;
#pragma unroll
    for (int i = 1; i < 8; ++i)
        wl[i] = wl[i & (i - 1)] + sw[__ffs(i) - 1];
    float x = IS_C ? -CUDART_INF_F : CUDART_INF_F;
    const unsigned e0 = tid * 8;
#pragma unroll
    for (int i = 0; i < 8; i += 4) {
        float4 u = *reinterpret_cast<const float4*>(sh + src + e0 + i);
        float ua[4] = {u.x, u.y, u.z, u.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            float wx = wt + wl[i + k];
            if constexpr (IS_C)
                x = fmaxf(x, __fsub_ru(nextup_ub(ua[k]), wx));
            else
                x = fminf(x, __fsub_rd(ua[k], wx));
        }
    }
    sh[dst + tid] = x; // level 3
#pragma unroll
    for (int j = 0; j < 5; ++j) {
        float y = __shfl_xor_sync(0xffffffffu, x, 1 << j);
        x = IS_C ? fmaxf(x, y) : fminf(x, y);
        const int k = 4 + j;
        if ((lane & ((2u << j) - 1)) == 0)
            sh[dst + poff(k) + (tid >> (j + 1))] = x;
    }
    if (lane == 0)
        wv[warp] = x;
}

// C' levels M-2, M-1 from the 8 warp values (warp 0)
__device__ __forceinline__ void pyramid_top(
        float* sh,
        int dst,
        const float* wv) {
    const unsigned lane = threadIdx.x & 31;
    float x = lane < 8 ? wv[lane] : -CUDART_INF_F;
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        float y = __shfl_xor_sync(0xffffffffu, x, 1 << j);
        x = fmaxf(x, y);
        if (lane < 8 && (lane & ((2u << j) - 1)) == 0)
            sh[dst + poff(M - 2 + j) + (lane >> (j + 1))] = x;
    }
}

// root (level M) -> level 6: 3^(M-6) items, chain tests at levels M-1 .. 6
__device__ __forceinline__ void stage_root(
        const float* sh,
        unsigned short* out,
        unsigned* count,
        unsigned long long& tested,
        unsigned long long& kept) {
    constexpr int ND = power3(M - 6), D = M - 6;
    for (unsigned i = threadIdx.x; i < unsigned((ND + 31) & ~31);
         i += THREADS) {
        bool keep = false;
        unsigned x = 0, y = 0;
        if (i < unsigned(ND)) {
            unsigned r = i;
#pragma unroll
            for (int b = 0; b < D; ++b) {
                unsigned q = r / 3u, digit = r - 3u * q;
                r = q;
                x |= (digit == 1 ? 1u : 0u) << b;
                y |= (digit == 2 ? 1u : 0u) << b;
            }
            keep = true;
#pragma unroll
            for (int b = D - 1; b >= 0; --b) {
                if (keep) {
                    keep = keep_hi(sh, 6 + b, x >> b, y >> b);
                    ++tested;
                }
            }
            kept += keep;
        }
        append<unsigned short>(
                keep, (unsigned short)(x | (y << 8)), out, count);
    }
}

// one level: each thread takes one parent (level hi) and tests its 3 children
__device__ __forceinline__ void stage1(
        const float* sh,
        int hi,
        const unsigned short* in,
        unsigned nin,
        unsigned short* out,
        unsigned* count,
        unsigned long long& tested,
        unsigned long long& kept) {
    const unsigned lane = threadIdx.x & 31;
    const int o = poff(hi - 1);
    const float *pa = sh + o_pa + o, *pb = sh + o_pb + o, *pc = sh + o_pc + o;
    const unsigned rounded = (nin + 31u) & ~31u;
    for (unsigned i = threadIdx.x; i < rounded; i += THREADS) {
        unsigned keep = 0, x = 0, y = 0;
        if (i < nin) {
            unsigned p = in[i];
            x = 2 * (p & 0xffu);
            y = 2 * (p >> 8);
            float2 xa = *reinterpret_cast<const float2*>(pa + x);
            float2 xb = *reinterpret_cast<const float2*>(pb + y);
            float2 xc = *reinterpret_cast<const float2*>(pc + (x | y));
            keep = (__fadd_rd(xa.x, xb.x) > xc.x ? 0u : 1u) |
                    (__fadd_rd(xa.y, xb.x) > xc.y ? 0u : 2u) |
                    (__fadd_rd(xa.x, xb.y) > xc.y ? 0u : 4u);
            tested += 3;
            kept += __popc(keep);
        }
        unsigned b0 = __ballot_sync(0xffffffffu, keep & 1);
        unsigned b1 = __ballot_sync(0xffffffffu, keep & 2);
        unsigned b2 = __ballot_sync(0xffffffffu, keep & 4);
        unsigned c0 = __popc(b0), c1 = __popc(b1), total = c0 + c1 + __popc(b2);
        if (total == 0)
            continue;
        unsigned base = 0;
        if (lane == 0)
            base = atomicAdd(count, total);
        base = __shfl_sync(0xffffffffu, base, 0);
        unsigned lt = (1u << lane) - 1;
        unsigned v = x | (y << 8);
        if (keep & 1)
            out[base + __popc(b0 & lt)] = (unsigned short)v;
        if (keep & 2)
            out[base + c0 + __popc(b1 & lt)] = (unsigned short)(v + 1);
        if (keep & 4)
            out[base + c0 + c1 + __popc(b2 & lt)] = (unsigned short)(v + 256);
    }
}

__device__ __forceinline__ void row8(const float* p, float (&v)[8]) {
    const unsigned h = threadIdx.x & 1;
    float4 u0 = *reinterpret_cast<const float4*>(p + 4 * h);
    float4 u1 = *reinterpret_cast<const float4*>(p + 4 * (h ^ 1));
    float4 lo = h ? u1 : u0, hi = h ? u0 : u1;
    v[0] = lo.x;
    v[1] = lo.y;
    v[2] = lo.z;
    v[3] = lo.w;
    v[4] = hi.x;
    v[5] = hi.y;
    v[6] = hi.z;
    v[7] = hi.w;
}

// 27 candidates of a level-3 node: per output the smallest (cost, split) of
// the node; if it does not exceed the threshold, shared atomicMin of its key.
__device__ __forceinline__ void leaves(
        float* sh,
        int ota,
        int otb,
        unsigned node,
        unsigned sbase,
        unsigned long long& hits,
        int* sdirty) {
    const unsigned x = (node & 0xffu) << 3, y = (node >> 8) << 3, z = x | y;
    float va[8], vb[8], vt[8];
    row8(sh + ota + x, va);
    row8(sh + otb + y, vb);
    row8(sh + o_tt + z, vt);
    Key* kt = reinterpret_cast<Key*>(sh + o_kt);
    unsigned* mask = reinterpret_cast<unsigned*>(sh + o_mask);
#pragma unroll
    for (int o = 0; o < 8; ++o) {
        float m = __fadd_rn(va[0], vb[o]);
        unsigned arg = 0;
#pragma unroll
        for (int i = 1; i < 8; ++i) {
            if ((i & ~o) == 0) {
                float c = __fadd_rn(va[i], vb[o ^ i]);
                bool better = c < m;
                m = better ? c : m;
                arg = better ? unsigned(i) : arg;
            }
        }
        if (m <= vt[o]) {
            const Key k = pack_key(m, sbase | x | arg);
            if (k <
                kt[z | o]) { // most hits are exact ties that lose on the split
                const Key old = atomicMin(kt + (z | o), k);
                ++hits;
                if (k < old) {
                    atomicOr(mask + ((z | o) >> 5), 1u << ((z | o) & 31));
                    *sdirty = 1;
                }
            }
        }
    }
}

// Local offsets fitted to the thresholds of the tile (mean increment per
// point over the finite entries), quantized so that all subset sums are exact.
__device__ __forceinline__ void fit_local(
        const float* tt,
        float* sw,
        float (*red)[24]) {
    const unsigned tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float v[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
        v[i] = tt[tid * 8 + i];
    float tot = 0.f, ctot = 0.f, s[3] = {0.f, 0.f, 0.f}, c[3] = {0.f, 0.f, 0.f};
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool f = isfinite(v[i]);
        const float x = f ? v[i] : 0.f, cx = f ? 1.f : 0.f;
        tot += x;
        ctot += cx;
#pragma unroll
        for (int b = 0; b < 3; ++b)
            if (i >> b & 1) {
                s[b] += x;
                c[b] += cx;
            }
    }
#pragma unroll
    for (int q = 0; q < 24; ++q) {
        float val;
        const int b = q >> 1;
        if (q == 22)
            val = tot;
        else if (q == 23)
            val = ctot;
        else if (b < 3)
            val = (q & 1) ? c[b] : s[b];
        else
            val = ((tid >> (b - 3)) & 1) ? ((q & 1) ? ctot : tot) : 0.f;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            val += __shfl_xor_sync(0xffffffffu, val, o);
        if (lane == 0)
            red[warp][q] = val;
    }
    __syncthreads();
    if (warp == 0) {
        float w = 0.f;
        if (lane < M) {
            float ss = 0.f, cs = 0.f, st = 0.f, ct = 0.f;
#pragma unroll
            for (int k = 0; k < THREADS / 32; ++k) {
                ss += red[k][2 * lane];
                cs += red[k][2 * lane + 1];
                st += red[k][22];
                ct += red[k][23];
            }
            const float sc = st - ss, cc = ct - cs;
            if (cs > 0.f && cc > 0.f)
                w = ss / cs - sc / cc;
            if (!isfinite(w))
                w = 0.f;
        }
        float m = fabsf(w);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            m += __shfl_xor_sync(0xffffffffu, m, o);
        const bool ok = m > 1e-30f && m < 1e30f;
        int e = 0;
        frexpf(m, &e);
        const float q = ldexpf(1.f, e - 21);
        if (lane < 16)
            sw[lane] = ok && lane < M ? rintf(w / q) * q : 0.f;
    }
    __syncthreads();
}

struct Args {
    const float *A, *B;
    int L, sym00;
    u64 s_hi, rank_mask;
    const u64* list; // sorted ranks: dense pairs first, then pruned pairs
    const unsigned* counts; // [0] dense, [1] pruned
    unsigned P;             // pairs per task
    const unsigned* uorder; // 2^(L-M) sub-blocks, heavy first
    Key* keys;
    const float *PA, *PB; // [rank * nU + lu]: level-M min of rd(X - Wg)
    const float *PA9,
            *PB9; // [(rank * nU + lu) * 4 + q]: level-9 minima (sub-tile q)
    int root9;    // test the 9 level-9 descendants of a root before loading it
    const float* wg; // global offsets (32)
    unsigned* work;
    unsigned long long* stats;
    unsigned lowmask;
    const PairDesc* desc; // streaming: list entries are batch pair indices
                          // (PA/PB per pair)
};

__global__ __launch_bounds__(THREADS, PRUNED_MINB) void kernel(Args p) {
    extern __shared__ __align__(16) float sh[];
    __shared__ float sw[16], sg[32], wv[3][8], red[8][24];
    __shared__ unsigned scnt[8], stask;
    __shared__ int sdirty;
    __shared__ float spcg, swhi, spc9[4];
    unsigned short* lx = reinterpret_cast<unsigned short*>(sh + o_lx);
    unsigned short* ly = reinterpret_cast<unsigned short*>(sh + o_ly);
    unsigned* lr = reinterpret_cast<unsigned*>(sh + o_lr);
    unsigned* mask = reinterpret_cast<unsigned*>(sh + o_mask);
    Key* kt = reinterpret_cast<Key*>(sh + o_kt);
    const unsigned tid = threadIdx.x, lane = tid & 31;
    const int L = p.L, ub = L - M;
    const unsigned nU = 1u << ub;
    unsigned long long tested = 0, kept = 0, rtested = 0, rkept = 0,
                       leaves_ev = 0, hits = 0, ltested = 0, lkept = 0;
    if (tid < 32)
        sg[tid] = p.wg[tid];
    while (true) {
        if (tid == 0)
            stask = atomicAdd(p.work, 1u);
        __syncthreads();
        const unsigned task = stask;
        const unsigned ndense = p.counts[0], npr = p.counts[1];
        const unsigned nch = (npr + p.P - 1) / p.P;
        if (task >= (nch << ub))
            break;
        const unsigned c = task >> ub, u = p.uorder[task & (nU - 1)];
        const unsigned pbeg = c * p.P, pend = min(pbeg + p.P, npr);
        // ---- key tile, thresholds ----
        {
            const ulonglong2* gk = reinterpret_cast<const ulonglong2*>(
                    p.keys + (size_t(u) << M));
            ulonglong2* dk = reinterpret_cast<ulonglong2*>(kt);
#pragma unroll
            for (int j = 0; j < S / 2 / THREADS; ++j) {
                const unsigned f = tid + THREADS * j;
                const ulonglong2 k = gk[f];
                dk[f] = k;
                sh[o_tt + 2 * f] = key_thr(k.x);
                sh[o_tt + 2 * f + 1] = key_thr(k.y);
            }
            if (tid < S / 32)
                mask[tid] = 0;
            if (tid == 0) {
                swhi = wsum(sg, u64(u) << M);
                sdirty = 0;
            }
        }
        __syncthreads();
        fit_local(sh + o_tt, sw, red);
        pyramid<true>(sh, o_tt, o_pc, sw, wv[2]);
        { // max of C'_global over the tile (root tests)
            float wt = swhi;
#pragma unroll
            for (int b = 3; b < M; ++b)
                wt += (tid >> (b - 3)) & 1 ? sg[b] : 0.f;
            float x = -CUDART_INF_F;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                float wl = (i & 1 ? sg[0] : 0.f) + (i & 2 ? sg[1] : 0.f) +
                        (i & 4 ? sg[2] : 0.f);
                x = fmaxf(
                        x,
                        __fsub_ru(nextup_ub(sh[o_tt + tid * 8 + i]), wt + wl));
            }
            // per 512-entry sub-tile (warps 2q, 2q + 1) for the level-9 root
            // tests
            float x9 = x;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1)
                x9 = fmaxf(x9, __shfl_xor_sync(0xffffffffu, x9, o));
            x = block_max(x, &red[0][0]); // contains barriers
            if (tid == 0)
                spcg = x;
            if (lane == 0)
                red[1][tid >> 5] = x9; // red[1] is not used by block_max
            __syncthreads();
            if (tid < 4)
                spc9[tid] = fmaxf(red[1][2 * tid], red[1][2 * tid + 1]);
        }
        if (tid < 32)
            pyramid_top(sh, o_pc, wv[2]);
        __syncthreads();
        const float pcg = spcg;
        const int pu = __popc(u);
        const unsigned nroots = (pend - pbeg) << pu;
        for (unsigned j0 = 0; j0 < nroots; j0 += THREADS) {
            if (tid == 0)
                scnt[5] = 0;
            __syncthreads();
            {
                const unsigned j = j0 + tid;
                bool keep = false;
                if (j < nroots) {
                    const u64 ra = p.list[ndense + pbeg + (j >> pu)],
                              rb = p.desc ? ra : ra ^ p.rank_mask;
                    const unsigned lu = deposit32(j & ((1u << pu) - 1), u),
                                   ru = u ^ lu;
                    if (!(p.sym00 && lu > ru)) {
                        keep =
                                !(__fadd_rd(
                                          p.PA[ra * nU + lu],
                                          p.PB[rb * nU + ru]) > pcg);
                        if (keep && p.root9) { // level-9 descendants (bits 9,
                                               // 10: out / A / B)
                            const float4 a9 = *reinterpret_cast<const float4*>(
                                    p.PA9 + ((ra * nU + lu) << 2));
                            const float4 b9 = *reinterpret_cast<const float4*>(
                                    p.PB9 + ((rb * nU + ru) << 2));
                            const float av[4] = {a9.x, a9.y, a9.z, a9.w},
                                        bv[4] = {b9.x, b9.y, b9.z, b9.w};
                            bool any = false;
#pragma unroll
                            for (int xq = 0; xq < 4; ++xq)
#pragma unroll
                                for (int yq = 0; yq < 4; ++yq)
                                    if ((xq & yq) == 0)
                                        any |=
                                                !(__fadd_rd(av[xq], bv[yq]) >
                                                  spc9[xq | yq]);
                            keep = any;
                        }
                        ++rtested;
                        rkept += keep;
                    }
                }
                append<unsigned>(keep, j, lr, scnt + 5);
            }
            __syncthreads();
            const unsigned nr = scnt[5];
            auto issue = [&](unsigned ri) {
                const unsigned j = lr[ri];
                const u64 ra = p.list[ndense + pbeg + (j >> pu)];
                const unsigned lu = deposit32(j & ((1u << pu) - 1), u),
                               ru = u ^ lu;
                const float *pa_blk, *pb_blk;
                if (p.desc) {
                    pa_blk = p.desc[ra].a;
                    pb_blk = p.desc[ra].b;
                } else {
                    const u64 l = deposit64(ra, p.s_hi);
                    pa_blk = p.A + (size_t(l) << L);
                    pb_blk = p.B + (size_t(p.s_hi ^ l) << L);
                }
                const float4* ga = reinterpret_cast<const float4*>(
                        pa_blk + (size_t(lu) << M));
                const float4* gb = reinterpret_cast<const float4*>(
                        pb_blk + (size_t(ru) << M));
                float4* da = reinterpret_cast<float4*>(
                        sh + ((ri & 1) ? o_ta2 : o_ta));
                float4* db = reinterpret_cast<float4*>(
                        sh + ((ri & 1) ? o_tb2 : o_tb));
#pragma unroll
                for (int k = 0; k < S / 4 / THREADS; ++k) {
                    const unsigned f = tid + THREADS * k;
                    cp_async16(da + f, ga + f);
                    cp_async16(db + f, gb + f);
                }
                cp_async_commit();
            };
            if (nr)
                issue(0);
            for (unsigned ri = 0; ri < nr; ++ri) {
                const unsigned j = lr[ri];
                const u64 ra = p.list[ndense + pbeg + (j >> pu)];
                const u64 l = p.desc ? p.desc[ra].l : deposit64(ra, p.s_hi);
                const unsigned lu = deposit32(j & ((1u << pu) - 1), u);
                const unsigned sbase =
                        (unsigned(l << L) & p.lowmask) | (lu << M);
                const int ota = (ri & 1) ? o_ta2 : o_ta,
                          otb = (ri & 1) ? o_tb2 : o_tb;
                if (tid == 0) {
                    scnt[1] = scnt[2] = scnt[3] = scnt[4] = scnt[6] = 0;
                }
                if (ri + 1 < nr) {
                    issue(ri + 1);
                    cp_async_wait<1>();
                } else
                    cp_async_wait<0>();
                __syncthreads();
                if (sdirty) { // thresholds tightened by the previous roots:
                              // rebuild C'
#pragma unroll
                    for (int i = 0; i < 8; ++i)
                        sh[o_tt + tid * 8 + i] = key_thr(kt[tid * 8 + i]);
                    __syncthreads();
                    if (tid == 0)
                        sdirty = 0;
                    pyramid<true>(sh, o_tt, o_pc, sw, wv[2]);
                    __syncthreads();
                    if (tid < 32)
                        pyramid_top(sh, o_pc, wv[2]);
                }
                pyramid<false>(sh, ota, o_pa, sw, wv[0]);
                pyramid<false>(sh, otb, o_pb, sw, wv[1]);
                __syncthreads();
                { // root test with the local offsets (level M): skip the stages
                  // of dead roots
                    float ma = wv[0][0], mb = wv[1][0];
#pragma unroll
                    for (int w = 1; w < 8; ++w) {
                        ma = fminf(ma, wv[0][w]);
                        mb = fminf(mb, wv[1][w]);
                    }
                    const float mc = fmaxf(
                            sh[o_pc + poff(M - 1)], sh[o_pc + poff(M - 1) + 1]);
                    ++ltested;
                    if (__fadd_rd(ma, mb) > mc)
                        continue; // uniform: same values in all threads
                    ++lkept;
                }
                stage_root(sh, lx, scnt + 1, tested, kept);
                __syncthreads();
                stage1(sh, 6, lx, scnt[1], ly, scnt + 2, tested, kept);
                __syncthreads();
                stage1(sh, 5, ly, scnt[2], lx, scnt + 3, tested, kept);
                __syncthreads();
                const unsigned n4 = scnt[3];
                unsigned par = 0;
                for (unsigned c0 = 0; c0 < n4; c0 += CAP3 / 3, par ^= 1) {
                    if (tid == 0)
                        scnt[6 - 2 * par] = 0;
                    stage1(sh,
                           4,
                           lx + c0,
                           min(unsigned(CAP3 / 3), n4 - c0),
                           ly,
                           scnt + 4 + 2 * par,
                           tested,
                           kept);
                    __syncthreads();
                    const unsigned n3 = scnt[4 + 2 * par];
                    for (unsigned i = tid; i < n3; i += THREADS) {
                        leaves(sh, ota, otb, ly[i], sbase, hits, &sdirty);
                        leaves_ev += 27;
                    }
                    __syncthreads();
                }
            }
            __syncthreads();
        }
        // ---- flush the improved keys ----
        for (unsigned z = tid; z < unsigned(S); z += THREADS)
            if ((mask[z >> 5] >> (z & 31)) & 1u)
                atomicMin(p.keys + ((size_t(u) << M) | z), kt[z]);
        __syncthreads();
    }
    // statistics
    unsigned long long v[6] = {
            tested + rtested + (tid == 0 ? ltested : 0),
            kept + rkept + (tid == 0 ? lkept : 0),
            leaves_ev,
            rtested,
            rkept + (tid == 0 ? lkept - ltested : 0),
            hits};
    const int slot[6] = {
            ST_NODES_TESTED,
            ST_NODES_KEPT,
            ST_CAND_EVAL,
            ST_ROOTS_TESTED,
            ST_ROOTS_KEPT,
            ST_LEAF_HITS};
#pragma unroll
    for (int i = 0; i < 6; ++i) {
        unsigned long long x = v[i];
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
            x += __shfl_xor_sync(0xffffffffu, x, o);
        if (lane == 0 && x)
            atomicAdd(p.stats + slot[i], x);
    }
}

} // namespace pruned

} // namespace optimal_kmeans
} // namespace gpu
} // namespace faiss
