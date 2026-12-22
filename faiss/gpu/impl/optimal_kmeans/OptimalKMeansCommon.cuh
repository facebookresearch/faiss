/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Device helpers of the GPU combination engine (06_gpu.md).

#include <cuda_runtime.h>
#include <math_constants.h>

#include <cstdint>

namespace faiss {
namespace gpu {
namespace optimal_kmeans {

typedef unsigned long long Key;
typedef unsigned long long u64;

constexpr int THREADS = 256;

// One upper division (pair) given by its blocks (streaming, chapter 7).
struct PairDesc {
    const float *a, *b; // device blocks: A block l (2^L floats), B block r
    u64 l, r;
};

__host__ __device__ constexpr int power3(int g) {
    return g == 0 ? 1 : 3 * power3(g - 1);
}

// Order-preserving map float -> uint32 (-0 and +0 map to the same value, as
// float comparison treats them as equal).
__device__ __forceinline__ unsigned ordered_bits(float c) {
    unsigned bits = c == 0.0f ? 0u : __float_as_uint(c);
    return (bits & 0x80000000u) ? ~bits : bits ^ 0x80000000u;
}
__device__ __forceinline__ float ordered_float(unsigned o) {
    unsigned bits = (o & 0x80000000u) ? o ^ 0x80000000u : ~o;
    return __uint_as_float(bits);
}
// key = ordered(cost) << 32 | split (low 32 bits of the full split)
__device__ __forceinline__ Key pack_key(float c, unsigned split) {
    return (Key(ordered_bits(c)) << 32) | split;
}
// threshold (upper bound of the entry) held by a key; the "+1" keys of the
// group mode map above +inf to NaN: return +inf for those.
__device__ __forceinline__ float key_thr(Key k) {
    float f = ordered_float(unsigned(k >> 32));
    return f != f ? CUDART_INF_F : f;
}

// u >= nextafterf(x, +inf) for any non-NaN x (u = x for x = +inf).
__device__ __forceinline__ float nextup_ub(float x) {
    unsigned u = __float_as_uint(x);
    unsigned v = x > 0.f ? u + 1u : (x == 0.f ? 1u : u - 1u);
    return x == CUDART_INF_F ? x : __uint_as_float(v);
}

__device__ __forceinline__ unsigned deposit32(unsigned index, unsigned mask) {
    unsigned result = 0;
    while (mask && index) {
        unsigned bit = mask & (0u - mask);
        if (index & 1u)
            result |= bit;
        index >>= 1;
        mask ^= bit;
    }
    return result;
}
__device__ __forceinline__ u64 deposit64(u64 index, u64 mask) {
    u64 result = 0;
    while (mask && index) {
        u64 bit = mask & (0ull - mask);
        if (index & 1ull)
            result |= bit;
        index >>= 1;
        mask ^= bit;
    }
    return result;
}

__device__ __forceinline__ u64 mix64(u64 x) {
    x += 0x9e3779b97f4a7c15ull;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ull;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

// Lexicographic (cost, split) comparison with float semantics (-0 == +0).
__device__ __forceinline__ bool lex_less(float c1, u64 s1, float c2, u64 s2) {
    return c1 < c2 || (c1 == c2 && s1 < s2);
}

// Initial key of an accumulator entry for split group g (n > G = 32: the keys
// hold the low G bits of the split, all candidates of one launch have
// split >> G == g). Keys only decrease, and a key differs from its initial
// value iff a candidate of group g beats the entry lexicographically.
__device__ __forceinline__ Key
init_key(float cost, u64 split, unsigned g, bool gm, int G) {
    if (!gm)
        return pack_key(cost, unsigned(split));
    const unsigned o = ordered_bits(cost);
    const u64 sh = split >> G;
    if (sh == g)
        return (Key(o) << 32) | unsigned(split & ((1ull << G) - 1));
    if (sh < g)
        return Key(o) << 32;  // equal-cost candidates lose
    return Key(o + 1u) << 32; // equal-cost candidates win
}

// Block-wide reductions (blockDim.x == THREADS).
__device__ __forceinline__ float block_min(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = fminf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (int i = 1; i < THREADS / 32; ++i)
        r = fminf(r, red[i]);
    return r;
}
__device__ __forceinline__ float block_max(float v, float* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = v;
    __syncthreads();
    float r = red[0];
#pragma unroll
    for (int i = 1; i < THREADS / 32; ++i)
        r = fmaxf(r, red[i]);
    return r;
}
__device__ __forceinline__ unsigned block_sum_u(unsigned v, unsigned* red) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1)
        v += __shfl_xor_sync(0xffffffffu, v, o);
    __syncthreads();
    if ((threadIdx.x & 31) == 0)
        red[threadIdx.x >> 5] = v;
    __syncthreads();
    unsigned r = 0;
#pragma unroll
    for (int i = 0; i < THREADS / 32; ++i)
        r += red[i];
    return r;
}

// Sum of the per-point offsets w over the set bits of z (exact: the offsets
// are quantized so that every subset sum is representable).
__device__ __forceinline__ float wsum(const float* w, u64 z) {
    float s = 0.f;
    while (z) {
        int b = __ffsll((long long)z) - 1;
        s += w[b];
        z &= z - 1;
    }
    return s;
}

// cp.async needs sm_80. The code is compiled for every architecture of the
// build, but the kernels that use it only run on the GPUs accepted by
// gpu_optimal_kmeans_supported (they are sm_80 or later): plain copies
// otherwise.
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
#if __CUDA_ARCH__ >= 800
    unsigned s = static_cast<unsigned>(__cvta_generic_to_shared(smem));
    asm volatile(
            "cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
#else
    *static_cast<uint4*>(smem) = *static_cast<const uint4*>(gmem);
#endif
}
__device__ __forceinline__ void cp_async_commit() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::);
#endif
}
template <int N>
__device__ __forceinline__ void cp_async_wait() {
#if __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
#endif
}

// statistics slots (mapped to OptimalKMeansStats by GpuOptimalKMeansCombiner)
enum {
    ST_PAIRS = 0,
    ST_SKIPPED,
    ST_DENSE,
    ST_PRUNED,
    ST_CAND_TOTAL,
    ST_CAND_EVAL,
    ST_NODES_TESTED,
    ST_NODES_KEPT,
    ST_IMPROVED,
    ST_GUESS_CAND,
    ST_ROOTS_TESTED = 10,
    ST_ROOTS_KEPT = 11,
    ST_LEAF_HITS = 12,
    ST_SAMPLES = 13,
    ST_SAMPLES_KEPT = 14,
    ST_GUESS_IMPROVED = 15
};

/// out[z] = T1((blk << L) | z), z < 2^L, from the Gram matrix G (device,
/// n x n doubles); defined in GpuOptimalKMeans.cu
void launch_cost1_kernel(
        const double* G,
        int n,
        int L,
        uint64_t blk,
        float* out,
        cudaStream_t stream);

} // namespace optimal_kmeans
} // namespace gpu
} // namespace faiss
