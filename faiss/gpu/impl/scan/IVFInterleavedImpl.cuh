/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/gpu/impl/IVFInterleaved.cuh>
#include <faiss/gpu/utils/DeviceDefs.cuh>
#include <faiss/gpu/utils/DeviceTensor.cuh>
#include <faiss/gpu/utils/DeviceVector.cuh>

namespace faiss {
namespace gpu {

template <
        typename CODEC_TYPE,
        typename METRIC_TYPE,
        int THREADS,
        int NUM_WARP_Q,
        int NUM_THREAD_Q>
void IVFINT_RUN(
        CODEC_TYPE& codec,
        Tensor<float, 2, true>& queries,
        Tensor<idx_t, 2, true>& listIds,
        DeviceVector<void*>& listData,
        DeviceVector<void*>& listIndices,
        IndicesOptions indicesOptions,
        DeviceVector<idx_t>& listLengths,
        const int k,
        METRIC_TYPE metric,
        const bool useResidual,
        const bool tieBreak,
        Tensor<float, 3, true>& residualBase,
        GpuScalarQuantizer* scalarQ,
        Tensor<float, 2, true>& outDistances,
        Tensor<idx_t, 2, true>& outIndices,
        GpuResources* res);

template <typename METRIC_TYPE, int THREADS, int NUM_WARP_Q, int NUM_THREAD_Q>
void IVFINT_CODECS(
        Tensor<float, 2, true>& queries,
        Tensor<idx_t, 2, true>& listIds,
        DeviceVector<void*>& listData,
        DeviceVector<void*>& listIndices,
        IndicesOptions indicesOptions,
        DeviceVector<idx_t>& listLengths,
        const int k,
        METRIC_TYPE metric,
        const bool useResidual,
        const bool tieBreak,
        Tensor<float, 3, true>& residualBase,
        GpuScalarQuantizer* scalarQ,
        Tensor<float, 2, true>& outDistances,
        Tensor<idx_t, 2, true>& outIndices,
        GpuResources* res) {
    const auto dim = queries.getSize(1);

    const auto call_ivfint_run = [&](const auto& func, auto& codec) {
        func(codec,
             queries,
             listIds,
             listData,
             listIndices,
             indicesOptions,
             listLengths,
             k,
             metric,
             useResidual,
             tieBreak,
             residualBase,
             scalarQ,
             outDistances,
             outIndices,
             res);
    };

    const auto run_codec = [&](auto codec) {
        call_ivfint_run(
                IVFINT_RUN<
                        decltype(codec),
                        METRIC_TYPE,
                        THREADS,
                        NUM_WARP_Q,
                        NUM_THREAD_Q>,
                codec);
    };

    // QT_8bit, QT_6bit and QT_4bit stage their per-dimension parameters in
    // shared memory only for k <= 512. For k > 512 the k-selection buffers fill
    // the default 48 KiB limit.
    constexpr bool kAllowSmem = NUM_WARP_Q <= 512;
    // The k-selection buffers use (THREADS / warp size) * NUM_WARP_Q entries
    // of float and idx_t. A warp size of 32 gives the largest buffers.
    static_assert(
            !kAllowSmem ||
                    kSQSmemMaxDim * 2 * sizeof(float) +
                                    (THREADS / 32) * NUM_WARP_Q *
                                            (sizeof(float) + sizeof(idx_t)) <=
                            48 * 1024,
            "kSQSmemMaxDim exceeds the default 48 KiB shared memory limit");

    if (!scalarQ) {
        using CodecT = CodecFloat;
        CodecT codec(dim * sizeof(float));
        call_ivfint_run(
                IVFINT_RUN<
                        CodecT,
                        METRIC_TYPE,
                        THREADS,
                        NUM_WARP_Q,
                        NUM_THREAD_Q>,
                codec);
    } else {
        switch (scalarQ->qtype) {
            case ScalarQuantizer::QuantizerType::QT_8bit:
                callPerDimCodec<
                        ScalarQuantizer::QuantizerType::QT_8bit,
                        kAllowSmem>(scalarQ, dim, run_codec);
                break;
            case ScalarQuantizer::QuantizerType::QT_8bit_uniform: {
                using CodecT =
                        Codec<ScalarQuantizer::QuantizerType::QT_8bit_uniform,
                              1>;
                CodecT codec(
                        scalarQ->code_size,
                        scalarQ->trained[0],
                        scalarQ->trained[1]);
                call_ivfint_run(
                        IVFINT_RUN<
                                CodecT,
                                METRIC_TYPE,
                                THREADS,
                                NUM_WARP_Q,
                                NUM_THREAD_Q>,
                        codec);
            } break;
            case ScalarQuantizer::QuantizerType::QT_fp16: {
                using CodecT =
                        Codec<ScalarQuantizer::QuantizerType::QT_fp16, 1>;
                CodecT codec(scalarQ->code_size);
                call_ivfint_run(
                        IVFINT_RUN<
                                CodecT,
                                METRIC_TYPE,
                                THREADS,
                                NUM_WARP_Q,
                                NUM_THREAD_Q>,
                        codec);
            } break;
            case ScalarQuantizer::QuantizerType::QT_8bit_direct: {
                using CodecT =
                        Codec<ScalarQuantizer::QuantizerType::QT_8bit_direct,
                              1>;
                Codec<ScalarQuantizer::QuantizerType::QT_8bit_direct, 1> codec(
                        scalarQ->code_size);
                call_ivfint_run(
                        IVFINT_RUN<
                                CodecT,
                                METRIC_TYPE,
                                THREADS,
                                NUM_WARP_Q,
                                NUM_THREAD_Q>,
                        codec);
            } break;
            case ScalarQuantizer::QuantizerType::QT_6bit:
                callPerDimCodec<
                        ScalarQuantizer::QuantizerType::QT_6bit,
                        kAllowSmem>(scalarQ, dim, run_codec);
                break;
            case ScalarQuantizer::QuantizerType::QT_4bit:
                callPerDimCodec<
                        ScalarQuantizer::QuantizerType::QT_4bit,
                        kAllowSmem>(scalarQ, dim, run_codec);
                break;
            case ScalarQuantizer::QuantizerType::QT_4bit_uniform: {
                using CodecT =
                        Codec<ScalarQuantizer::QuantizerType::QT_4bit_uniform,
                              1>;
                Codec<ScalarQuantizer::QuantizerType::QT_4bit_uniform, 1> codec(
                        scalarQ->code_size,
                        scalarQ->trained[0],
                        scalarQ->trained[1]);
                call_ivfint_run(
                        IVFINT_RUN<
                                CodecT,
                                METRIC_TYPE,
                                THREADS,
                                NUM_WARP_Q,
                                NUM_THREAD_Q>,
                        codec);
            } break;
            default:
                FAISS_ASSERT(false);
        }
    }
}

template <int THREADS, int NUM_WARP_Q, int NUM_THREAD_Q>
void ivfInterleavedScanImpl(
        Tensor<float, 2, true>& queries,
        Tensor<idx_t, 2, true>& listIds,
        DeviceVector<void*>& listData,
        DeviceVector<void*>& listIndices,
        IndicesOptions indicesOptions,
        DeviceVector<idx_t>& listLengths,
        const int k,
        faiss::MetricType metric_name,
        const bool useResidual,
        const bool tieBreak,
        Tensor<float, 3, true>& residualBase,
        GpuScalarQuantizer* scalarQ,
        Tensor<float, 2, true>& outDistances,
        Tensor<idx_t, 2, true>& outIndices,
        GpuResources* res) {
    FAISS_ASSERT(k <= NUM_WARP_Q);

    const auto call_codec = [&](const auto& func, const auto& metric) {
        func(queries,
             listIds,
             listData,
             listIndices,
             indicesOptions,
             listLengths,
             k,
             metric,
             useResidual,
             tieBreak,
             residualBase,
             scalarQ,
             outDistances,
             outIndices,
             res);
    };

    if (metric_name == MetricType::METRIC_L2) {
        L2Distance metric;
        call_codec(
                IVFINT_CODECS<L2Distance, THREADS, NUM_WARP_Q, NUM_THREAD_Q>,
                metric);
    } else if (metric_name == MetricType::METRIC_INNER_PRODUCT) {
        IPDistance metric;
        call_codec(
                IVFINT_CODECS<IPDistance, THREADS, NUM_WARP_Q, NUM_THREAD_Q>,
                metric);
    } else {
        FAISS_ASSERT(false);
    }

    CUDA_TEST_ERROR();
}

} // namespace gpu
} // namespace faiss
