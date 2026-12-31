/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/gpu/utils/StaticUtils.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/gpu/impl/L2Norm.cuh>
#include <faiss/gpu/utils/ConversionOperators.cuh>
#include <faiss/gpu/utils/DeviceDefs.cuh>
#include <faiss/gpu/utils/PtxUtils.cuh>
#include <faiss/gpu/utils/Reductions.cuh>

#include <algorithm>

namespace faiss {
namespace gpu {

namespace {

// 128-bit and 64-bit aligned vector load types for half and bfloat16.
// Explicit alignas ensures single LDG.E.128 / LDG.E.64 instructions on CUDA
// and equivalent wide vector loads on HIP/ROCm.
struct alignas(16) Half8Vec {
    half2 v[4];
};

struct alignas(8) Half4Vec {
    half2 v[2];
};

struct alignas(16) BFloat168Vec {
    __nv_bfloat162 v[4];
};

struct alignas(8) BFloat164Vec {
    __nv_bfloat162 v[2];
};

inline __device__ float2 bf162ToFloat2(__nv_bfloat162 v) {
#ifdef FAISS_USE_FULL_BFLOAT16
    return __bfloat1622float2(v);
#else
    return make_float2(__bfloat162float(v.x), __bfloat162float(v.y));
#endif
}

template <typename TVec>
inline __device__ float accumulateSq(float acc, TVec v);

template <>
inline __device__ float accumulateSq<float>(float acc, float v) {
    return fmaf(v, v, acc);
}

template <>
inline __device__ float accumulateSq<float2>(float acc, float2 v) {
    acc = fmaf(v.x, v.x, acc);
    acc = fmaf(v.y, v.y, acc);
    return acc;
}

template <>
inline __device__ float accumulateSq<float4>(float acc, float4 v) {
    acc = fmaf(v.x, v.x, acc);
    acc = fmaf(v.y, v.y, acc);
    acc = fmaf(v.z, v.z, acc);
    acc = fmaf(v.w, v.w, acc);
    return acc;
}

template <>
inline __device__ float accumulateSq<half>(float acc, half v) {
    float f = __half2float(v);
    return fmaf(f, f, acc);
}

template <>
inline __device__ float accumulateSq<half2>(float acc, half2 v) {
    float2 f = __half22float2(v);
    acc = fmaf(f.x, f.x, acc);
    acc = fmaf(f.y, f.y, acc);
    return acc;
}

template <>
inline __device__ float accumulateSq<Half4Vec>(float acc, Half4Vec x) {
    acc = accumulateSq<half2>(acc, x.v[0]);
    acc = accumulateSq<half2>(acc, x.v[1]);
    return acc;
}

template <>
inline __device__ float accumulateSq<Half8Vec>(float acc, Half8Vec x) {
    acc = accumulateSq<half2>(acc, x.v[0]);
    acc = accumulateSq<half2>(acc, x.v[1]);
    acc = accumulateSq<half2>(acc, x.v[2]);
    acc = accumulateSq<half2>(acc, x.v[3]);
    return acc;
}

template <>
inline __device__ float accumulateSq<__nv_bfloat16>(
        float acc,
        __nv_bfloat16 v) {
    float f = __bfloat162float(v);
    return fmaf(f, f, acc);
}

template <>
inline __device__ float accumulateSq<__nv_bfloat162>(
        float acc,
        __nv_bfloat162 v) {
    float2 f = bf162ToFloat2(v);
    acc = fmaf(f.x, f.x, acc);
    acc = fmaf(f.y, f.y, acc);
    return acc;
}

template <>
inline __device__ float accumulateSq<BFloat164Vec>(float acc, BFloat164Vec x) {
    acc = accumulateSq<__nv_bfloat162>(acc, x.v[0]);
    acc = accumulateSq<__nv_bfloat162>(acc, x.v[1]);
    return acc;
}

template <>
inline __device__ float accumulateSq<BFloat168Vec>(float acc, BFloat168Vec x) {
    acc = accumulateSq<__nv_bfloat162>(acc, x.v[0]);
    acc = accumulateSq<__nv_bfloat162>(acc, x.v[1]);
    acc = accumulateSq<__nv_bfloat162>(acc, x.v[2]);
    acc = accumulateSq<__nv_bfloat162>(acc, x.v[3]);
    return acc;
}

// Sub-warp / warp-per-row row-major L2 norm kernel.
// GroupSize must be a power of 2 <= kWarpSize (8, 16, or 32).
// Uses zero shared memory and zero block barriers.
template <typename TVec, int GroupSize, bool NormSquared>
__global__ void l2NormRowMajorWarp(
        Tensor<TVec, 2, true> input,
        Tensor<float, 1, true> output) {
    static_assert(
            GroupSize == 8 || GroupSize == 16 || GroupSize == 32,
            "GroupSize must be 8, 16, or 32");

    int groupsPerBlock = blockDim.x / GroupSize;
    int groupInBlock = threadIdx.x / GroupSize;
    int lane = threadIdx.x & (GroupSize - 1);

    idx_t numRows = input.getSize(0);
    idx_t dim = input.getSize(1);
    idx_t gridStride = idx_t(gridDim.x) * groupsPerBlock;

    for (idx_t rowBase = idx_t(blockIdx.x) * groupsPerBlock; rowBase < numRows;
         rowBase += gridStride) {
        idx_t row = rowBase + groupInBlock;
        float sum = 0.0f;

        if (row < numRows) {
            const TVec* __restrict__ rowPtr = input[row].data();

            if constexpr (GroupSize < 32) {
                // Dispatched only when dim <= GroupSize: at most one
                // load/thread.
                if (lane < dim) {
                    sum = accumulateSq<TVec>(sum, rowPtr[lane]);
                }
            } else {
                float sum1 = 0.0f;
                idx_t col = lane;
                for (; col + GroupSize < dim; col += 2 * GroupSize) {
                    TVec v0 = rowPtr[col];
                    TVec v1 = rowPtr[col + GroupSize];
                    sum = accumulateSq<TVec>(sum, v0);
                    sum1 = accumulateSq<TVec>(sum1, v1);
                }
                if (col < dim) {
                    sum = accumulateSq<TVec>(sum, rowPtr[col]);
                }
                sum += sum1;
            }
        }

        // All lanes in every warp execute warpReduceAllSum unconditionally
        // so full-mask warp shuffles remain converged for any numRows.
        sum = warpReduceAllSum<float, GroupSize>(sum);
        if (row < numRows && lane == 0) {
            output[row] = NormSquared ? sum : sqrtf(sum);
        }
    }
}

// Block-per-row row-major L2 norm kernel for large dimensions or small
// batch sizes where multiple warps cooperate on each row.
template <typename TVec, bool NormSquared>
__global__ void l2NormRowMajorBlock(
        Tensor<TVec, 2, true> input,
        Tensor<float, 1, true> output) {
    extern __shared__ float smem[];

    int numWarps = utils::divUp(blockDim.x, kWarpSize);
    int laneId = getLaneId();
    int warpId = threadIdx.x / kWarpSize;

    idx_t numRows = input.getSize(0);
    idx_t dim = input.getSize(1);

    for (idx_t row = idx_t(blockIdx.x); row < numRows; row += gridDim.x) {
        const TVec* __restrict__ rowPtr = input[row].data();
        float sum = 0.0f;

        for (idx_t col = threadIdx.x; col < dim; col += blockDim.x) {
            sum = accumulateSq<TVec>(sum, rowPtr[col]);
        }

        sum = warpReduceAllSum(sum);
        if (laneId == 0) {
            smem[warpId] = sum;
        }
        __syncthreads();

        if (warpId == 0) {
            float blockSum = laneId < numWarps ? smem[laneId] : 0.0f;
            blockSum = warpReduceAllSum(blockSum);
            if (laneId == 0) {
                output[row] = NormSquared ? blockSum : sqrtf(blockSum);
            }
        }
        if (row + gridDim.x < numRows) {
            __syncthreads();
        }
    }
}

template <typename TVec>
void launchL2NormRowMajor(
        Tensor<TVec, 2, true> input,
        Tensor<float, 1, true>& output,
        bool normSquared,
        cudaStream_t stream) {
    idx_t numRows = input.getSize(0);
    idx_t dim = input.getSize(1);
    if (numRows == 0) {
        return;
    }

    int warpSize = getWarpSizeCurrentDevice();
    idx_t maxGridX = 65535;

    // Choose sub-warp/warp-per-row for small/medium vector dims (zero smem,
    // zero barriers), and block-per-row when each row is wide enough to need
    // multi-warp cooperation (especially at small batch sizes).
    bool useBlock = (dim > 512) || (dim >= 128 && numRows < 256);

    if (useBlock) {
        int maxThreads = getMaxThreadsCurrentDevice();
        int numThreads = (dim >= 1024) ? std::min(512, maxThreads)
                                       : std::min(256, maxThreads);
        numThreads = utils::roundUp(numThreads, warpSize);
        int numWarps = utils::divUp(numThreads, warpSize);
        size_t smem = sizeof(float) * numWarps;
        dim3 grid((unsigned int)std::min(numRows, maxGridX));
        dim3 block((unsigned int)numThreads);

        if (normSquared) {
            l2NormRowMajorBlock<TVec, true>
                    <<<grid, block, smem, stream>>>(input, output);
        } else {
            l2NormRowMajorBlock<TVec, false>
                    <<<grid, block, smem, stream>>>(input, output);
        }
    } else if (dim <= 8) {
        constexpr int kGroupSize = 8;
        int numThreads = 256;
        int groupsPerBlock = numThreads / kGroupSize;
        dim3 grid((unsigned int)std::min(
                utils::divUp(numRows, (idx_t)groupsPerBlock), maxGridX));
        dim3 block((unsigned int)numThreads);

        if (normSquared) {
            l2NormRowMajorWarp<TVec, kGroupSize, true>
                    <<<grid, block, 0, stream>>>(input, output);
        } else {
            l2NormRowMajorWarp<TVec, kGroupSize, false>
                    <<<grid, block, 0, stream>>>(input, output);
        }
    } else if (dim <= 16) {
        constexpr int kGroupSize = 16;
        int numThreads = 256;
        int groupsPerBlock = numThreads / kGroupSize;
        dim3 grid((unsigned int)std::min(
                utils::divUp(numRows, (idx_t)groupsPerBlock), maxGridX));
        dim3 block((unsigned int)numThreads);

        if (normSquared) {
            l2NormRowMajorWarp<TVec, kGroupSize, true>
                    <<<grid, block, 0, stream>>>(input, output);
        } else {
            l2NormRowMajorWarp<TVec, kGroupSize, false>
                    <<<grid, block, 0, stream>>>(input, output);
        }
    } else {
        constexpr int kGroupSize = 32;
        int numThreads = 256;
        int groupsPerBlock = numThreads / kGroupSize;
        dim3 grid((unsigned int)std::min(
                utils::divUp(numRows, (idx_t)groupsPerBlock), maxGridX));
        dim3 block((unsigned int)numThreads);

        if (normSquared) {
            l2NormRowMajorWarp<TVec, kGroupSize, true>
                    <<<grid, block, 0, stream>>>(input, output);
        } else {
            l2NormRowMajorWarp<TVec, kGroupSize, false>
                    <<<grid, block, 0, stream>>>(input, output);
        }
    }
}

} // namespace

// Input: (dim x batch)
// Output: (batch norm)
// Handles the case where `input` is column major. A single thread calculates
// the norm of each vector instead of a block-wide reduction.
template <typename T, bool NormSquared>
__global__ void l2NormColMajor(
        Tensor<T, 2, true> input,
        Tensor<float, 1, true> output) {
    // grid-stride loop to handle all batch elements
    for (idx_t batch = idx_t(blockIdx.x) * blockDim.x + threadIdx.x;
         batch < input.getSize(1);
         batch += gridDim.x * blockDim.x) {
        float sum = 0;

        // This is still a coalesced load from the memory
        for (idx_t dim = 0; dim < input.getSize(0); ++dim) {
            // Just do the math in float32, even if the input is float16
            float v = ConvertTo<float>::to(input[dim][batch]);
            sum += v * v;
        }

        if (!NormSquared) {
            sum = sqrtf(sum);
        }

        output[batch] = ConvertTo<float>::to(sum);
    }
}

template <typename T>
void runL2NormColMajor(
        Tensor<T, 2, true>& input,
        Tensor<float, 1, true>& output,
        bool normSquared,
        cudaStream_t stream) {
    // Just use a fixed-sized block, since the kernel threads are fully
    // independent
    auto block = 128;

    // Cap the grid size at 2^16 since there is a grid-stride loop to handle
    // processing everything
    auto grid = (int)std::min(
            utils::divUp(input.getSize(1), (idx_t)block), (idx_t)65536);

    if (normSquared) {
        l2NormColMajor<T, true><<<grid, block, 0, stream>>>(input, output);
    } else {
        l2NormColMajor<T, false><<<grid, block, 0, stream>>>(input, output);
    }
}

void runL2Norm(
        Tensor<float, 2, true>& input,
        bool inputRowMajor,
        Tensor<float, 1, true>& output,
        bool normSquared,
        cudaStream_t stream) {
    if (inputRowMajor) {
        if (input.template canCastResize<float4>()) {
            launchL2NormRowMajor(
                    input.template castResize<float4>(),
                    output,
                    normSquared,
                    stream);
        } else if (input.template canCastResize<float2>()) {
            launchL2NormRowMajor(
                    input.template castResize<float2>(),
                    output,
                    normSquared,
                    stream);
        } else {
            launchL2NormRowMajor(input, output, normSquared, stream);
        }
    } else {
        runL2NormColMajor(input, output, normSquared, stream);
    }

    CUDA_TEST_ERROR();
}

void runL2Norm(
        Tensor<half, 2, true>& input,
        bool inputRowMajor,
        Tensor<float, 1, true>& output,
        bool normSquared,
        cudaStream_t stream) {
    if (inputRowMajor) {
        if (input.template canCastResize<Half8Vec>()) {
            launchL2NormRowMajor(
                    input.template castResize<Half8Vec>(),
                    output,
                    normSquared,
                    stream);
        } else if (input.template canCastResize<Half4Vec>()) {
            launchL2NormRowMajor(
                    input.template castResize<Half4Vec>(),
                    output,
                    normSquared,
                    stream);
        } else if (input.template canCastResize<half2>()) {
            launchL2NormRowMajor(
                    input.template castResize<half2>(),
                    output,
                    normSquared,
                    stream);
        } else {
            launchL2NormRowMajor(input, output, normSquared, stream);
        }
    } else {
        runL2NormColMajor(input, output, normSquared, stream);
    }

    CUDA_TEST_ERROR();
}

void runL2Norm(
        Tensor<__nv_bfloat16, 2, true>& input,
        bool inputRowMajor,
        Tensor<float, 1, true>& output,
        bool normSquared,
        cudaStream_t stream) {
    if (inputRowMajor) {
        if (input.template canCastResize<BFloat168Vec>()) {
            launchL2NormRowMajor(
                    input.template castResize<BFloat168Vec>(),
                    output,
                    normSquared,
                    stream);
        } else if (input.template canCastResize<BFloat164Vec>()) {
            launchL2NormRowMajor(
                    input.template castResize<BFloat164Vec>(),
                    output,
                    normSquared,
                    stream);
        } else if (input.template canCastResize<__nv_bfloat162>()) {
            launchL2NormRowMajor(
                    input.template castResize<__nv_bfloat162>(),
                    output,
                    normSquared,
                    stream);
        } else {
            launchL2NormRowMajor(input, output, normSquared, stream);
        }
    } else {
        runL2NormColMajor(input, output, normSquared, stream);
    }

    CUDA_TEST_ERROR();
}

} // namespace gpu
} // namespace faiss
