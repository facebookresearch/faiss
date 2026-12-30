/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Dense engine of the GPU combination (06_gpu.md): a register kernel (22 ms
// per 2^24 problem on H100), adapted to block-wise pairs:
//   * persistent grid; tasks (pair, middle) are taken from a device-side list
//     (dense pairs in priority order x heavy-first middles of the L - 10 upper
//     bits), so that the engine choice can be made on the device;
//   * per-pair table offsets (A block l_hi, B block r_hi), and results merged
//     with atomicMin of packed keys (cost, split_base | L-bit split) into the
//     block keys (initialized from the accumulator);
//   * cp.async staging (sm_80+); the integer 3-input min (__vimin3_u32) path is
//     used when the pair's blocks have no negative value (and not -0 in both),
//     known from the caller's flags or from a device sign scan.
//
// Structure (R = 5 register bits, T = 5 ternary-thread bits, TB = 10 tile
// bits): a CTA processes one task (pair, middle): outputs middle|tile,
// candidates L = Q | l10 for every Q subset of middle, l10 subset of tile. Each
// of the 3^5 = 243 active threads owns one ternary assignment (lt, mt) of the
// five tile bits above the register bits and keeps 32 running minima; per Q it
// contracts two 32-float rows (243 candidates). Splits are tracked lazily
// (epoch of the last improvement) and recovered exactly at the end (smallest
// split among equal costs).

#include <faiss/gpu/impl/optimal_kmeans/OptimalKMeansCommon.cuh>

namespace faiss {
namespace gpu {
namespace optimal_kmeans {

namespace dense {

constexpr int T = 5, CTX = 243, R = 5, NR = 32, TB = R + T;
constexpr int ROW4 = 9;                 // 8 data float4 + 1 pad: conflict-free
constexpr int HALF4 = 32 * ROW4;        // 288 float4 per operand per Q
constexpr int Q4 = 2 * HALF4;           // 576 float4 = 9216 B per Q
constexpr int SNAP4 = 8 * THREADS;      // uint4 [8][256]
constexpr int KEY_STRIDE = NR + 1;      // +1 pad avoids 16-way u64 store bank conflicts
constexpr int KEY_BYTES = CTX * KEY_STRIDE * 8;

__constant__ unsigned char recovery_order[128] = {
        0,  32, 64,  96,  1,   2,   4,   8,   16,  33,  34,  36,  40,
        48, 65, 66,  68,  72,  80,  97,  98,  100, 104, 112, 3,   5,
        6,  9,  10,  12,  17,  18,  20,  24,  35,  37,  38,  41,  42,
        44, 49, 50,  52,  56,  67,  69,  70,  73,  74,  76,  81,  82,
        84, 88, 99,  101, 102, 105, 106, 108, 113, 114, 116, 120, 7,
        11, 13, 14,  19,  21,  22,  25,  26,  28,  39,  43,  45,  46,
        51, 53, 54,  57,  58,  60,  71,  75,  77,  78,  83,  85,  86,
        89, 90, 92,  103, 107, 109, 110, 115, 117, 118, 121, 122, 124,
        15, 23, 27,  29,  30,  47,  55,  59,  61,  62,  79,  87,  91,
        93, 94, 111, 119, 123, 125, 126, 31,  63,  95,  127};

template <int U, int ST>
struct Layout {
    static constexpr int staging = ST * U * Q4 * 16;
    static constexpr int snap = staging;                // byte offset
    static constexpr int ids = snap + SNAP4 * 16;       // ushort [32][256]
    static constexpr int qtab = ids + NR * THREADS * 2; // uint [<= 256]
    static constexpr int total = qtab + 256 * 4;
    static_assert(ids >= KEY_BYTES, "keys must fit below the id table");
    static_assert(
            NR * THREADS * 2 >= 3 * 1024 * 4,
            "recovery records fit in the id table");
};

struct UKey { // non-negative sums: unsigned bit patterns, 3-input integer min
    using type = unsigned;
    static __device__ __forceinline__ type init() {
        return 0xffffffffu;
    }
    static __device__ __forceinline__ type cand(float x, float y) {
        return __float_as_uint(__fadd_rn(x, y));
    }
    static __device__ __forceinline__ type min2(type a, type b) {
        return min(a, b);
    }
    static __device__ __forceinline__ type min3(type a, type b, type c) {
        return __vimin3_u32(a, b, c);
    }
    static __device__ __forceinline__ bool changed(type a, type b) {
        return a != b;
    }
    static __device__ __forceinline__ float value(type a) {
        return __uint_as_float(a);
    }
};
struct FKey { // general signed floats: fminf chains (NaN = empty)
    using type = float;
    static __device__ __forceinline__ type init() {
        return CUDART_NAN_F;
    }
    static __device__ __forceinline__ type cand(float x, float y) {
        return __fadd_rn(x, y);
    }
    static __device__ __forceinline__ type min2(type a, type b) {
        return fminf(a, b);
    }
    static __device__ __forceinline__ type min3(type a, type b, type c) {
        return fminf(fminf(a, b), c);
    }
    static __device__ __forceinline__ bool changed(type a, type b) {
        return a != b;
    }
    static __device__ __forceinline__ float value(type a) {
        return a;
    }
};

__device__ __forceinline__ unsigned ternary_index(unsigned l, unsigned m) {
    unsigned t = 0, p = 1;
#pragma unroll
    for (int k = 0; k < T; ++k) {
        t += ((l >> k) & 1u) * p + ((m >> k) & 1u) * 2u * p;
        p *= 3u;
    }
    return t;
}

template <class K>
__device__ __forceinline__ void fold16(
        const float (&x)[16],
        const float (&y)[16],
        typename K::type (&c)[NR],
        int base) {
#pragma unroll
    for (int s = 0; s < 16; ++s) {
        typename K::type acc = c[base + s], pend = K::init();
        int count = 0;
#pragma unroll
        for (int l = 0; l < 16; ++l) {
            if ((l & ~s) == 0) {
                typename K::type v = K::cand(x[l], y[s ^ l]);
                if (count & 1)
                    acc = K::min3(acc, pend, v);
                else
                    pend = v;
                ++count;
            }
        }
        if (count & 1)
            acc = K::min2(acc, pend);
        c[base + s] = acc;
    }
}

__device__ __forceinline__ void load16(const float4* p, float (&x)[16]) {
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        float4 u = p[k];
        x[4 * k] = u.x;
        x[4 * k + 1] = u.y;
        x[4 * k + 2] = u.z;
        x[4 * k + 3] = u.w;
    }
}

// One task: outputs keys[middle | o], o < 2^10; candidates read from ab (A
// block of the pair) and bb (B block); found splits are OR-ed with split_base.
// The upper A parts Q enumerate the submasks of qm (qm = middle, or middle
// without its top bit for the symmetric pair (0, 0): the mirror of every
// candidate of such a Q has a smaller split and the same cost).
template <class K, int U, int ST>
__device__ __forceinline__ void body(
        const float* __restrict__ ab,
        const float* __restrict__ bb,
        unsigned middle,
        unsigned qm,
        unsigned split_base,
        unsigned outmask,
        Key* __restrict__ keys,
        unsigned char* shared) {
    using V = typename K::type;
    using Lay = Layout<U, ST>;
    float4* smem = reinterpret_cast<float4*>(shared);
    uint4* snap = reinterpret_cast<uint4*>(shared + Lay::snap);
    unsigned short* ids = reinterpret_cast<unsigned short*>(shared + Lay::ids);
    const unsigned t = threadIdx.x;
    unsigned lt = 0, mt = 0;
    {
        unsigned r = t < CTX ? t : 0;
#pragma unroll
        for (int k = 0; k < T; ++k) {
            unsigned digit = r % 3;
            r /= 3;
            lt |= (digit == 1 ? 1u : 0u) << k;
            mt |= (digit == 2 ? 1u : 0u) << k;
        }
    }
    const int nq = 1 << __popc(qm);
    const int nqe = nq > U ? nq : U;
    const int nstage = nqe / U;
    // epoch length tq = 2^(p/2 - 1), capped at 16 (dense2 default)
    const int p = __popc(qm);
    int e2 = (p >> 1) - 1;
    e2 = e2 < 0 ? 0 : e2;
    int tq = 1 << e2;
    tq = tq > nq ? nq : tq;
    tq = tq > 16 ? 16 : tq;
    tq = tq < U ? U : tq;
    tq = tq < (nq >> 16) ? (nq >> 16) : tq; // epoch ids are 16-bit
    const int stages_per_epoch = tq / U;
    unsigned* qtab = reinterpret_cast<unsigned*>(shared + Lay::qtab);
    for (int j = t; j < tq; j += THREADS)
        qtab[j] = deposit32(j, qm);

    const unsigned dst = (t >> 3) * ROW4 + (t & 7);
    const float* src_a = ab + 4 * t;
    const float* src_b = bb + 4 * t;
    unsigned lq = 0;
    auto issue_stage = [&](int slot) {
#pragma unroll
        for (int j = 0; j < U; ++j) {
            float4* d = smem + (slot * U + j) * Q4 + dst;
            cp_async16(d, src_a + lq);
            cp_async16(d + HALF4, src_b + (lq ^ middle));
            lq = (lq - qm) & qm;
        }
    };
#pragma unroll
    for (int s = 0; s < ST - 1; ++s) {
        if (s < nstage)
            issue_stage(s);
        cp_async_commit();
    }

    V c[NR];
#pragma unroll
    for (int s = 0; s < NR; ++s)
        c[s] = K::init();
    const float4* ra = smem + lt * ROW4;
    const float4* rb = smem + HALF4 + mt * ROW4;
    int g = 0, slot = 0, load_slot = ST - 1;
    unsigned epoch = 0;
    {
        const V init = K::init();
        const unsigned u = reinterpret_cast<const unsigned&>(init);
#pragma unroll
        for (int k = 0; k < 8; ++k)
            snap[k * THREADS + t] = make_uint4(u, u, u, u);
    }
    while (g < nstage) {
#pragma unroll 1
        for (int e = 0; e < stages_per_epoch; ++e, ++g) {
            cp_async_wait<ST - 2>();
            __syncthreads();
            if (g + ST - 1 < nstage)
                issue_stage(load_slot);
            cp_async_commit();
            load_slot = load_slot + 1 == ST ? 0 : load_slot + 1;
#pragma unroll
            for (int j = 0; j < U; ++j) {
                const int off = (slot * U + j) * Q4;
                float xl[16], yl[16];
                load16(ra + off, xl);
                load16(rb + off, yl);
                fold16<K>(xl, yl, c, 0);
                {
                    float xh[16];
                    load16(ra + off + 4, xh);
                    fold16<K>(xh, yl, c, 16);
                }
                {
                    float yh[16];
                    load16(rb + off + 4, yh);
                    fold16<K>(xl, yh, c, 16);
                }
            }
            slot = slot + 1 == ST ? 0 : slot + 1;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const uint4 v = snap[k * THREADS + t];
            const unsigned w[4] = {v.x, v.y, v.z, v.w};
            bool ch[4];
#pragma unroll
            for (int i = 0; i < 4; ++i)
                ch[i] = K::changed(
                        c[4 * k + i], reinterpret_cast<const V&>(w[i]));
            if (ch[0] || ch[1] || ch[2] || ch[3]) {
                uint4 nv;
                nv.x = reinterpret_cast<const unsigned&>(c[4 * k]);
                nv.y = reinterpret_cast<const unsigned&>(c[4 * k + 1]);
                nv.z = reinterpret_cast<const unsigned&>(c[4 * k + 2]);
                nv.w = reinterpret_cast<const unsigned&>(c[4 * k + 3]);
                snap[k * THREADS + t] = nv;
#pragma unroll
                for (int i = 0; i < 4; ++i)
                    if (ch[i])
                        ids[(4 * k + i) * THREADS + t] = (unsigned short)epoch;
            }
        }
        ++epoch;
    }
    cp_async_wait<0>();
    __syncthreads(); // keys alias the staging ring and the snapshots

    Key* ckeys = reinterpret_cast<Key*>(shared);
    if (t < CTX) {
#pragma unroll
        for (int s = 0; s < NR; ++s)
            ckeys[t * KEY_STRIDE + s] = pack_key(K::value(c[s]), ids[s * THREADS + t]);
    }
    __syncthreads();

    constexpr int NO = (1 << TB) / THREADS;
    float* res_t = reinterpret_cast<float*>(shared + Lay::ids); // [1024]
    unsigned* res_e = reinterpret_cast<unsigned*>(shared + Lay::ids) + 1024;
    unsigned* res_m = res_e + 1024;
    __syncthreads();
#pragma unroll 1
    for (int i = 0; i < NO; ++i) {
        const unsigned hi = (t >> 5) + 8u * i, lo = t & 31u;
        Key best = ~Key(0);
        unsigned l = hi;
        while (true) {
            best = min(best, ckeys[ternary_index(l, hi ^ l) * KEY_STRIDE + lo]);
            if (!l)
                break;
            l = (l - 1) & hi;
        }
        unsigned match = 0;
        l = hi;
        while (true) {
            if (ckeys[ternary_index(l, hi ^ l) * KEY_STRIDE + lo] == best)
                match |= 1u << l;
            if (!l)
                break;
            l = (l - 1) & hi;
        }
        const unsigned o = (hi << R) | lo;
        res_t[o] = ordered_float(unsigned(best >> 32));
        res_e[o] = unsigned(best);
        res_m[o] = match;
    }
    __syncthreads();
    unsigned hi_[NO], lo_[NO], match_[NO], qe_[NO], found_[NO];
    float target_[NO];
#pragma unroll
    for (int i = 0; i < NO; ++i) {
        const unsigned e = recovery_order[i * 32 + (t & 31u)];
        const unsigned hi = (t >> 5) + 8u * (e >> 5), lo = e & 31u;
        const unsigned o = (hi << R) | lo;
        hi_[i] = hi;
        lo_[i] = lo;
        match_[i] = res_m[o];
        target_[i] = res_t[o];
        qe_[i] = deposit32(res_e[o] * unsigned(tq), qm);
        found_[i] = ~0u;
    }
    for (int j = 0; j < tq; ++j) {
        bool pending = false;
#pragma unroll
        for (int i = 0; i < NO; ++i) {
            if (found_[i] != ~0u)
                continue;
            pending = true;
            const unsigned hi = hi_[i], lo = lo_[i];
            const unsigned q = qe_[i] | qtab[j], qb = middle ^ q;
            unsigned m = match_[i];
            while (m) {
                const unsigned lh = __ffs(m) - 1;
                m &= m - 1;
                const float* pa_row = ab + (q | (lh << R));
                const float* pb_row = bb + (qb | ((hi ^ lh) << R));
                unsigned hit = ~0u, ll = lo;
#pragma unroll 4
                for (int k = 0; k < (1 << __popc(lo));
                     ++k) { // decreasing ll, keep last hit
                    if (__fadd_rn(
                                __ldg(pa_row + ll),
                                __ldg(pb_row + (lo ^ ll))) == target_[i])
                        hit = ll;
                    ll = (ll - 1) & lo;
                }
                if (hit != ~0u) {
                    found_[i] = q | (lh << R) | hit;
                    break;
                }
            }
        }
        if (!pending)
            break;
    }
    __syncthreads(); // the shared memory is reused by the next task
#pragma unroll
    for (int i = 0; i < NO; ++i) {
        const unsigned output = (middle | (hi_[i] << R) | lo_[i]) & outmask;
        atomicMin(keys + output, pack_key(target_[i], split_base | found_[i]));
    }
}

struct Args {
    const float *A, *B;
    int L, tbits;        // tbits = L - 10
    u64 s_hi, rank_mask; // rank_mask = 2^popcount(s_hi) - 1
    const u64* list; // ranks (submask index of l_hi in s_hi) of the dense pairs
    const unsigned* counts; // counts[0] = number of dense pairs
    const unsigned* morder; // 2^tbits middles (shifted), heavy first
    const unsigned *sflags_a, *sflags_b; // per rank: bit 0 negative, bit 1 -0
                                         // (NULL: unsigned path)
    int force; // 0: from sflags, 1: float, 2: unsigned
    int sym00; // symmetric pair (0, 0): skip mirrored upper parts
    // full-block mode (n <= 32, used when every pair of the block is dense):
    // tasks (assignment of the fixed context bits, middle), the other context
    // bits are free upper bits of the task (dense2 subcube form)
    int full_ok, fbits, drop_top_full;
    u64 fenum_mask, fmask; // enumerated fixed bits; all fixed bits (incl. a bit
                           // forced to B)
    unsigned free_ctx;     // (s_hi & ~fmask) << L
    const unsigned* sflags_all; // [0] OR of the A flags, [1] OR of the B flags
    Key* keys;
    unsigned* work;
    unsigned lowmask;     // low split bits held by the keys (2^G - 1)
    const PairDesc* desc; // streaming: list entries are batch pair indices
                          // (sflags per pair)
};

template <int U, int ST>
__global__ __launch_bounds__(THREADS, 2) void kernel(Args d) {
    extern __shared__ __align__(128) unsigned char shared5[];
    __shared__ unsigned stask;
    const bool full = d.full_ok && d.counts[1] == 0 &&
            d.counts[2] == 0; // every valid pair is dense
    const unsigned total =
            full ? (1u << (d.fbits + d.tbits)) : (d.counts[0] << d.tbits);
    const unsigned outmask = (1u << d.L) - 1;
    while (true) {
        if (threadIdx.x == 0)
            stask = atomicAdd(d.work, 1u);
        __syncthreads();
        const unsigned task = stask;
        __syncthreads(); // stask is rewritten by the next iteration
        if (task >= total)
            break;
        const float *ab, *bb;
        unsigned middle, qm, split_base;
        bool use_float;
        if (full) {
            const u64 pa = deposit64(
                              task & ((1u << d.fbits) - 1), d.fenum_mask),
                      pb = d.fmask ^ pa;
            ab = d.A + (size_t(pa) << d.L);
            bb = d.B + (size_t(pb) << d.L);
            middle = d.free_ctx | d.morder[task >> d.fbits];
            qm = (d.drop_top_full && middle)
                    ? middle & ~(0x80000000u >> __clz(middle))
                    : middle;
            split_base = unsigned(pa << d.L);
            if (d.force)
                use_float = d.force == 1;
            else {
                const unsigned fa = d.sflags_all[0], fb = d.sflags_all[1];
                use_float = ((fa | fb) & 1u) || ((fa & fb) & 2u);
            }
        } else {
            const u64 rank = d.list[task >> d.tbits];
            middle = d.morder[task & ((1u << d.tbits) - 1)];
            u64 l, rb;
            if (d.desc) {
                const PairDesc pd = d.desc[rank];
                ab = pd.a;
                bb = pd.b;
                l = pd.l;
                rb = rank;
            } else {
                l = deposit64(rank, d.s_hi);
                ab = d.A + (size_t(l) << d.L);
                bb = d.B + (size_t(d.s_hi ^ l) << d.L);
                rb = rank ^ d.rank_mask;
            }
            split_base = unsigned(l << d.L) & d.lowmask;
            if (d.force)
                use_float = d.force == 1;
            else {
                const unsigned fa = d.sflags_a[rank], fb = d.sflags_b[rb];
                use_float = ((fa | fb) & 1u) || ((fa & fb) & 2u);
            }
            qm = (d.sym00 && middle) ? middle & ~(0x80000000u >> __clz(middle))
                                     : middle;
        }
        if (use_float)
            body<FKey, U, ST>(
                    ab, bb, middle, qm, split_base, outmask, d.keys, shared5);
        else
            body<UKey, U, ST>(
                    ab, bb, middle, qm, split_base, outmask, d.keys, shared5);
    }
}

// Small problems (L < 10): one thread per (dense pair, output), increasing
// split, strict improvement.
__global__ void small_kernel(Args d) {
    const unsigned total = d.counts[0] << d.L;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < total;
         i += gridDim.x * blockDim.x) {
        const unsigned z = i & ((1u << d.L) - 1);
        const u64 rank = d.list[i >> d.L];
        u64 l;
        const float *ab, *bb;
        if (d.desc) {
            const PairDesc pd = d.desc[rank];
            ab = pd.a;
            bb = pd.b;
            l = pd.l;
        } else {
            l = deposit64(rank, d.s_hi);
            ab = d.A + (size_t(l) << d.L);
            bb = d.B + (size_t(d.s_hi ^ l) << d.L);
        }
        float best = __fadd_rn(ab[0], bb[z]);
        unsigned arg = 0, x = 0;
        while (x != z) {
            x = (x - z) & z;
            const float v = __fadd_rn(ab[x], bb[z ^ x]);
            if (v < best) {
                best = v;
                arg = x;
            }
        }
        atomicMin(
                d.keys + z,
                pack_key(best, (unsigned(l << d.L) & d.lowmask) | arg));
    }
}

} // namespace dense

} // namespace optimal_kmeans
} // namespace gpu
} // namespace faiss
