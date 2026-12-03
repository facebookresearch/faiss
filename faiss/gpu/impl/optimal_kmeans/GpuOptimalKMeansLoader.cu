/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Input blocks of the streaming combination generated on the GPU
// (contrib/optimal_kmeans/07_compressed.md): T1, and the blocks of the
// compressed levels, decoded with the double operations of
// optimal_kmeans_decode_block (explicit round-to-nearest operations, so the
// result is the same as on the CPU).

#include <faiss/gpu/impl/optimal_kmeans/GpuOptimalKMeans.h>

#include <faiss/gpu/GpuResources.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/gpu/impl/optimal_kmeans/OptimalKMeansCommon.cuh>

#include <cub/device/device_scan.cuh>

#include <algorithm>
#include <cstring>

namespace faiss {
namespace gpu {

namespace {

using optimal_kmeans::u64;

/// one compressed block in device memory, and the codec constants
struct DecodeArgs {
    int L, L1, q, sb, g, lbits;
    int clamp;
    unsigned groups_per_sub;
    unsigned nwords; // words of ef_hi
    u64 k;
    const double* C;
    const double* o;
    const unsigned* class_off;
    const unsigned* binom; // 33 x 33
    const float* gmin;
    const float* step;
    const uint8_t* codes;
    const unsigned* ef_lo;
    const u64* ef_hi;
    const float* e_cost;
};

// lower bounds of all the entries (OptimalKMeansCompressedLevel::lower)
__global__ void bounds_kernel(DecodeArgs a, float* out) {
    const unsigned size = 1u << a.L;
    for (unsigned z = blockIdx.x * blockDim.x + threadIdx.x; z < size;
         z += gridDim.x * blockDim.x) {
        // sums of the point offsets over the bits of the two halves of z,
        // in increasing order
        double s1 = 0, s2 = 0;
        unsigned m = z & ((1u << a.L1) - 1);
        while (m) {
            const int j = __ffs(m) - 1;
            m &= m - 1;
            s1 = __dadd_rn(s1, a.o[j]);
        }
        m = z >> a.L1;
        while (m) {
            const int j = __ffs(m) - 1;
            m &= m - 1;
            s2 = __dadd_rn(s2, a.o[a.L1 + j]);
        }
        const double off = __dadd_rn(a.C[__popc(z)], __dadd_rn(s1, s2));
        // group (OptimalKMeansCodec::group)
        unsigned rank = 0, w = z & ((1u << a.sb) - 1);
        int j = 0;
        while (w) {
            const int p = __ffs(w) - 1;
            w &= w - 1;
            j++;
            rank += a.binom[p * 33 + j];
        }
        const unsigned g = (z >> a.sb) * a.groups_per_sub + a.class_off[j] +
                rank / unsigned(a.g);
        double lb = __dadd_rn(off, double(a.gmin[g]));
        if (a.q) {
            const int per = 8 / a.q;
            const int code =
                    (a.codes[z / per] >> (a.q * (z % per))) & ((1 << a.q) - 1);
            lb = __dadd_rn(lb, __dmul_rn(double(code), double(a.step[g])));
        }
        // rounded down (the CPU rounds to nearest, then steps down if above)
        float f = __double2float_rd(lb);
        if (a.clamp) {
            f = f > 0 ? f : 0.0f;
        }
        out[z] = f;
    }
}

__global__ void ef_count_kernel(DecodeArgs a, unsigned* cnt) {
    const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w < a.nwords) {
        cnt[w] = __popcll(a.ef_hi[w]);
    }
}

// exact entries: the i-th set bit of ef_hi at position p is the element i,
// of high part p - i
__global__ void ef_scatter_kernel(
        DecodeArgs a,
        const unsigned* first,
        float* out) {
    const unsigned w = blockIdx.x * blockDim.x + threadIdx.x;
    if (w >= a.nwords) {
        return;
    }
    u64 bits = a.ef_hi[w];
    u64 i = first[w];
    while (bits && i < a.k) {
        const int t = __ffsll((long long)bits) - 1;
        bits &= bits - 1;
        const u64 p = u64(w) * 64 + t;
        unsigned low = 0;
        if (a.lbits) {
            const u64 off = i * a.lbits, wi = off >> 5;
            const unsigned sh = unsigned(off & 31);
            u64 x = a.ef_lo[wi] >> sh;
            if (sh + a.lbits > 32) {
                x |= u64(a.ef_lo[wi + 1]) << (32 - sh);
            }
            low = unsigned(x) & ((1u << a.lbits) - 1);
        }
        out[((p - i) << a.lbits) | low] = a.e_cost[i];
        i++;
    }
}

/// device buffer that grows on demand
struct LoaderBuffer {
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

} // namespace

struct GpuOptimalKMeansBlockLoaderState {
    std::shared_ptr<GpuResources> res;
    int n = 0;
    LoaderBuffer gram, blob, scan, cub_tmp;
    // the compressed blocks are staged in pinned host buffers, reused once
    // their copy is done
    struct HostSlot {
        void* host = nullptr;
        size_t cap = 0;
        cudaEvent_t ev = nullptr;
    };
    HostSlot ring[3];
    int ring_pos = 0;

    ~GpuOptimalKMeansBlockLoaderState() {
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

GpuOptimalKMeansBlockLoader::GpuOptimalKMeansBlockLoader(
        GpuResourcesProvider* prov,
        int device,
        const OptimalKMeansCost1& t1,
        int L)
        : device(device), L(L) {
    FAISS_THROW_IF_NOT_FMT(
            t1.n >= 1 && t1.n <= 40 && L >= 1 && L <= t1.n && L <= 30,
            "n = %d, L = %d out of range",
            t1.n,
            L);
    DeviceScope scope(device);
    state = std::make_shared<GpuOptimalKMeansBlockLoaderState>();
    auto& st = *state;
    st.res = prov->getResources();
    st.n = t1.n;
    cudaStream_t stream = st.res->getDefaultStream(device);
    const size_t gbytes = sizeof(double) * t1.n * t1.n;
    st.gram.ensure(st.res.get(), device, stream, gbytes);
    CUDA_VERIFY(cudaMemcpyAsync(
            st.gram.as<void>(),
            t1.gram.data(),
            gbytes,
            cudaMemcpyHostToDevice,
            stream));
    CUDA_VERIFY(cudaStreamSynchronize(stream));
}

GpuOptimalKMeansBlockLoader::~GpuOptimalKMeansBlockLoader() {
    DeviceScope scope(device);
    CUDA_VERIFY(cudaStreamSynchronize(state->res->getDefaultStream(device)));
    state.reset();
}

void GpuOptimalKMeansBlockLoader::cost1_block(uint64_t blk, float* out) {
    auto& st = *state;
    FAISS_THROW_IF_NOT(out && (blk >> (st.n - L)) == 0);
    DeviceScope scope(device);
    optimal_kmeans::launch_cost1_kernel(
            st.gram.as<double>(),
            st.n,
            L,
            blk,
            out,
            st.res->getDefaultStream(device));
}

void GpuOptimalKMeansBlockLoader::decode_block(
        const OptimalKMeansCompressedLevel& level,
        uint64_t s,
        float* out) {
    auto& st = *state;
    const OptimalKMeansCodec& c = level.codec;
    FAISS_THROW_IF_NOT(out);
    FAISS_THROW_IF_NOT_FMT(
            c.L == L, "level in blocks of 2^%d, loader of 2^%d", c.L, L);
    FAISS_THROW_IF_NOT(s < level.block_k.size());
    // held until the block is staged (it may be released by a disk cache)
    const auto bp = level.get_block(s);
    const OptimalKMeansCompressedBlock& b = *bp;
    FAISS_THROW_IF_NOT_MSG(
            b.C.size() == size_t(L + 1) && level.o.size() == size_t(L),
            "block not encoded");
    DeviceScope scope(device);
    GpuResources* res = st.res.get();
    cudaStream_t stream = res->getDefaultStream(device);

    // layout of the staged arrays (8-byte aligned)
    struct Part {
        const void* src;
        size_t bytes;
        size_t off;
    };
    Part parts[] = {
            {b.C.data(), b.C.size() * 8, 0},
            {level.o.data(), level.o.size() * 8, 0},
            {c.class_off.data(), c.class_off.size() * 4, 0},
            {c.binom.data(), c.binom.size() * 4, 0},
            {b.gmin.data(), b.gmin.size() * 4, 0},
            {b.step.data(), b.step.size() * 4, 0},
            {b.codes.data(), b.codes.size(), 0},
            {b.ef_lo.data(), b.ef_lo.size() * 4, 0},
            {b.ef_hi.data(), b.ef_hi.size() * 8, 0},
            {b.e_cost.data(), b.e_cost.size() * 4, 0}};
    size_t total = 0;
    for (auto& p : parts) {
        p.off = total;
        total += (p.bytes + 7) & ~size_t(7);
    }
    auto& sl = st.ring[st.ring_pos];
    st.ring_pos = (st.ring_pos + 1) % 3;
    if (!sl.ev) {
        CUDA_VERIFY(cudaEventCreateWithFlags(&sl.ev, cudaEventDisableTiming));
    } else {
        CUDA_VERIFY(cudaEventSynchronize(sl.ev));
    }
    if (sl.cap < total) {
        if (sl.host) {
            CUDA_VERIFY(cudaFreeHost(sl.host));
        }
        sl.cap = std::max<size_t>(total, 4096);
        CUDA_VERIFY(cudaHostAlloc(&sl.host, sl.cap, cudaHostAllocDefault));
    }
    for (auto& p : parts) {
        if (p.bytes) {
            memcpy(static_cast<char*>(sl.host) + p.off, p.src, p.bytes);
        }
    }
    // the device copy is only read by the kernels below, in stream order
    st.blob.ensure(res, device, stream, total);
    char* d = st.blob.as<char>();
    CUDA_VERIFY(
            cudaMemcpyAsync(d, sl.host, total, cudaMemcpyHostToDevice, stream));
    CUDA_VERIFY(cudaEventRecord(sl.ev, stream));

    DecodeArgs a;
    a.L = L;
    a.L1 = c.L1;
    a.q = c.q;
    a.sb = c.sb;
    a.g = c.g;
    a.lbits = b.ef_lbits;
    a.clamp = b.clamp;
    a.groups_per_sub = unsigned(c.groups_per_sub);
    a.nwords = unsigned(b.ef_hi.size());
    a.k = b.k;
    a.C = reinterpret_cast<const double*>(d + parts[0].off);
    a.o = reinterpret_cast<const double*>(d + parts[1].off);
    a.class_off = reinterpret_cast<const unsigned*>(d + parts[2].off);
    a.binom = reinterpret_cast<const unsigned*>(d + parts[3].off);
    a.gmin = reinterpret_cast<const float*>(d + parts[4].off);
    a.step = reinterpret_cast<const float*>(d + parts[5].off);
    a.codes = reinterpret_cast<const uint8_t*>(d + parts[6].off);
    a.ef_lo = reinterpret_cast<const unsigned*>(d + parts[7].off);
    a.ef_hi = reinterpret_cast<const u64*>(d + parts[8].off);
    a.e_cost = reinterpret_cast<const float*>(d + parts[9].off);

    const unsigned size = 1u << L;
    const unsigned T = 256;
    bounds_kernel<<<std::min((size + T - 1) / T, 65536u), T, 0, stream>>>(
            a, out);
    CUDA_TEST_ERROR();
    if (b.k) {
        const unsigned nw = a.nwords;
        st.scan.ensure(res, device, stream, 2 * size_t(nw) * 4);
        unsigned* cnt = st.scan.as<unsigned>();
        unsigned* first = cnt + nw;
        ef_count_kernel<<<(nw + T - 1) / T, T, 0, stream>>>(a, cnt);
        size_t tmp = 0;
        CUDA_VERIFY(
                cub::DeviceScan::ExclusiveSum(
                        nullptr, tmp, cnt, first, int(nw), stream));
        st.cub_tmp.ensure(res, device, stream, tmp);
        CUDA_VERIFY(
                cub::DeviceScan::ExclusiveSum(
                        st.cub_tmp.as<void>(),
                        tmp,
                        cnt,
                        first,
                        int(nw),
                        stream));
        ef_scatter_kernel<<<(nw + T - 1) / T, T, 0, stream>>>(a, first, out);
        CUDA_TEST_ERROR();
    }
}

} // namespace gpu
} // namespace faiss
