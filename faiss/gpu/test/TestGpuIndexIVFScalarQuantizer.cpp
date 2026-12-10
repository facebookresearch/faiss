/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexFlat.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/gpu/GpuIndexIVFScalarQuantizer.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/test/TestUtils.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/impl/IDSelector.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <functional>
#include <limits> // IWYU pragma: keep
#include <memory>
#include <sstream>
#include <thread>
#include <vector>

constexpr float kF32MaxRelErr = 0.03f;

struct Options {
    Options() {
        numAdd = 2 * faiss::gpu::randVal(2000, 5000);
        dim = faiss::gpu::randVal(64, 200);

        numCentroids = std::sqrt((float)numAdd / 2);
        numTrain = numCentroids * 40;
        nprobe = faiss::gpu::randVal(std::min(10, numCentroids), numCentroids);
        numQuery = faiss::gpu::randVal(32, 100);

        // Due to the approximate nature of the query and of floating point
        // differences between GPU and CPU, to stay within our error bounds,
        // only use a small k
        k = std::min(faiss::gpu::randVal(10, 30), numAdd / 40);
        indicesOpt = faiss::gpu::randSelect(
                {faiss::gpu::INDICES_CPU,
                 faiss::gpu::INDICES_32_BIT,
                 faiss::gpu::INDICES_64_BIT});

        device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);
    }

    std::string toString() const {
        std::stringstream str;
        str << "IVFFlat device " << device << " numVecs " << numAdd << " dim "
            << dim << " numCentroids " << numCentroids << " nprobe " << nprobe
            << " numQuery " << numQuery << " k " << k << " indicesOpt "
            << indicesOpt;

        return str.str();
    }

    int numAdd;
    int dim;
    int numCentroids;
    int numTrain;
    int nprobe;
    int numQuery;
    int k;
    int device;
    faiss::gpu::IndicesOptions indicesOpt;
};

void runCopyToTest(faiss::ScalarQuantizer::QuantizerType qtype) {
    using namespace faiss;
    using namespace faiss::gpu;

    Options opt;
    std::vector<float> trainVecs = randVecs(opt.numTrain, opt.dim);
    std::vector<float> addVecs = randVecs(opt.numAdd, opt.dim);

    StandardGpuResources res;
    res.noTempMemory();

    auto config = GpuIndexIVFScalarQuantizerConfig();
    config.device = opt.device;
    config.use_cuvs = false;

    GpuIndexIVFScalarQuantizer gpuIndex(
            &res, opt.dim, opt.numCentroids, qtype, METRIC_L2, true, config);
    gpuIndex.train(opt.numTrain, trainVecs.data());
    gpuIndex.add(opt.numAdd, addVecs.data());
    gpuIndex.nprobe = opt.nprobe;

    // use garbage values to see if we overwrite then
    IndexFlatL2 cpuQuantizer(1);
    IndexIVFScalarQuantizer cpuIndex(
            &cpuQuantizer,
            1,
            1,
            ScalarQuantizer::QuantizerType::QT_6bit,
            METRIC_L2);
    cpuIndex.nprobe = 1;

    gpuIndex.copyTo(&cpuIndex);

    EXPECT_EQ(cpuIndex.ntotal, gpuIndex.ntotal);
    EXPECT_EQ(gpuIndex.ntotal, opt.numAdd);

    EXPECT_EQ(cpuIndex.d, gpuIndex.d);
    EXPECT_EQ(cpuIndex.quantizer->d, gpuIndex.quantizer->d);
    EXPECT_EQ(cpuIndex.d, opt.dim);
    EXPECT_EQ(cpuIndex.nlist, gpuIndex.getNumLists());
    EXPECT_EQ(cpuIndex.nprobe, gpuIndex.nprobe);

    testIVFEquality(cpuIndex, gpuIndex);

    // Query both objects; results should be equivalent
    compareIndices(
            cpuIndex,
            gpuIndex,
            opt.numQuery,
            opt.dim,
            opt.k,
            opt.toString(),
            kF32MaxRelErr,
            0.1f,
            0.015f);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyTo_fp16) {
    runCopyToTest(faiss::ScalarQuantizer::QuantizerType::QT_fp16);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyTo_8bit) {
    runCopyToTest(faiss::ScalarQuantizer::QuantizerType::QT_8bit);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyTo_8bit_uniform) {
    runCopyToTest(faiss::ScalarQuantizer::QuantizerType::QT_8bit_uniform);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyTo_6bit) {
    runCopyToTest(faiss::ScalarQuantizer::QuantizerType::QT_6bit);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyTo_4bit) {
    runCopyToTest(faiss::ScalarQuantizer::QuantizerType::QT_4bit);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyTo_4bit_uniform) {
    runCopyToTest(faiss::ScalarQuantizer::QuantizerType::QT_4bit_uniform);
}

void runCopyFromTest(faiss::ScalarQuantizer::QuantizerType qtype) {
    using namespace faiss;
    using namespace faiss::gpu;

    Options opt;
    std::vector<float> trainVecs = randVecs(opt.numTrain, opt.dim);
    std::vector<float> addVecs = randVecs(opt.numAdd, opt.dim);

    IndexFlatL2 cpuQuantizer(opt.dim);
    IndexIVFScalarQuantizer cpuIndex(
            &cpuQuantizer, opt.dim, opt.numCentroids, qtype, METRIC_L2);

    cpuIndex.nprobe = opt.nprobe;
    cpuIndex.train(opt.numTrain, trainVecs.data());
    cpuIndex.add(opt.numAdd, addVecs.data());

    // use garbage values to see if we overwrite then
    StandardGpuResources res;
    res.noTempMemory();

    auto config = GpuIndexIVFScalarQuantizerConfig();
    config.device = opt.device;
    config.use_cuvs = false;

    GpuIndexIVFScalarQuantizer gpuIndex(
            &res,
            1,
            1,
            ScalarQuantizer::QuantizerType::QT_4bit,
            METRIC_L2,
            false,
            config);
    gpuIndex.nprobe = 1;

    gpuIndex.copyFrom(&cpuIndex);

    EXPECT_EQ(cpuIndex.ntotal, gpuIndex.ntotal);
    EXPECT_EQ(gpuIndex.ntotal, opt.numAdd);

    EXPECT_EQ(cpuIndex.d, gpuIndex.d);
    EXPECT_EQ(cpuIndex.d, opt.dim);
    EXPECT_EQ(cpuIndex.nlist, gpuIndex.getNumLists());
    EXPECT_EQ(cpuIndex.nprobe, gpuIndex.nprobe);

    testIVFEquality(cpuIndex, gpuIndex);

    // Query both objects; results should be equivalent
    compareIndices(
            cpuIndex,
            gpuIndex,
            opt.numQuery,
            opt.dim,
            opt.k,
            opt.toString(),
            kF32MaxRelErr,
            0.1f,
            0.015f);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyFrom_fp16) {
    runCopyFromTest(faiss::ScalarQuantizer::QuantizerType::QT_fp16);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyFrom_8bit) {
    runCopyFromTest(faiss::ScalarQuantizer::QuantizerType::QT_8bit);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyFrom_8bit_uniform) {
    runCopyFromTest(faiss::ScalarQuantizer::QuantizerType::QT_8bit_uniform);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyFrom_6bit) {
    runCopyFromTest(faiss::ScalarQuantizer::QuantizerType::QT_6bit);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyFrom_4bit) {
    runCopyFromTest(faiss::ScalarQuantizer::QuantizerType::QT_4bit);
}

TEST(TestGpuIndexIVFScalarQuantizer, CopyFrom_4bit_uniform) {
    runCopyFromTest(faiss::ScalarQuantizer::QuantizerType::QT_4bit_uniform);
}

#if defined USE_NVIDIA_CUVS
void runCuvsSQ8Test(faiss::MetricType metricType) {
    using namespace faiss;
    using namespace faiss::gpu;

    Options opt;
    opt.indicesOpt = INDICES_64_BIT;

    std::vector<float> trainVecs = randVecs(opt.numTrain, opt.dim);
    std::vector<float> addVecs = randVecs(opt.numAdd, opt.dim);
    std::vector<float> queryVecs = randVecs(opt.numQuery, opt.dim);

    StandardGpuResources res;
    res.noTempMemory();

    auto config = GpuIndexIVFScalarQuantizerConfig();
    config.device = opt.device;
    config.indicesOptions = INDICES_64_BIT;
    config.use_cuvs = true;
    if (!should_use_cuvs(config)) {
        GTEST_SKIP() << "cuVS is not enabled for this GPU";
    }

    GpuIndexIVFScalarQuantizer gpuIndex(
            &res,
            opt.dim,
            opt.numCentroids,
            ScalarQuantizer::QT_8bit,
            metricType,
            true,
            config);
    gpuIndex.train(opt.numTrain, trainVecs.data());
    gpuIndex.add(opt.numAdd, addVecs.data());
    gpuIndex.nprobe = opt.nprobe;

    std::vector<float> distances(opt.numQuery * opt.k);
    std::vector<idx_t> labels(opt.numQuery * opt.k);
    gpuIndex.search(
            opt.numQuery,
            queryVecs.data(),
            opt.k,
            distances.data(),
            labels.data());
    EXPECT_EQ(gpuIndex.ntotal, opt.numAdd);
    EXPECT_NE(labels[0], idx_t(-1));

    IndexFlatL2 quantizerL2(opt.dim);
    IndexFlatIP quantizerIP(opt.dim);
    Index* quantizer = metricType == METRIC_L2 ? (Index*)&quantizerL2
                                               : (Index*)&quantizerIP;

    IndexIVFScalarQuantizer cpuCopy(
            quantizer,
            opt.dim,
            opt.numCentroids,
            ScalarQuantizer::QT_8bit,
            metricType,
            true);
    gpuIndex.copyTo(&cpuCopy);
    cpuCopy.nprobe = opt.nprobe;

    EXPECT_EQ(cpuCopy.ntotal, gpuIndex.ntotal);
    EXPECT_EQ(cpuCopy.d, gpuIndex.d);
    EXPECT_EQ(cpuCopy.nlist, gpuIndex.getNumLists());
    EXPECT_EQ(cpuCopy.sq.qtype, ScalarQuantizer::QT_8bit);
    EXPECT_EQ(cpuCopy.sq.trained.size(), 2 * opt.dim);
    EXPECT_TRUE(cpuCopy.by_residual);

    compareIndices(
            cpuCopy,
            gpuIndex,
            opt.numQuery,
            opt.dim,
            opt.k,
            opt.toString(),
            0.08f,
            0.2f,
            0.05f);

    GpuIndexIVFScalarQuantizer copiedGpuIndex(
            &res, 1, 1, ScalarQuantizer::QT_4bit, METRIC_L2, false, config);
    copiedGpuIndex.copyFrom(&cpuCopy);
    copiedGpuIndex.nprobe = opt.nprobe;
    EXPECT_EQ(copiedGpuIndex.ntotal, cpuCopy.ntotal);
    testIVFEquality(cpuCopy, copiedGpuIndex);

    compareIndices(
            cpuCopy,
            copiedGpuIndex,
            opt.numQuery,
            opt.dim,
            opt.k,
            opt.toString(),
            0.08f,
            0.2f,
            0.05f);

    SearchParametersIVF searchParams;
    searchParams.nprobe = opt.nprobe;
    TestIDSelectorStruct selectorStruct(opt.numAdd);
    for (auto& [selectorName, selector] : selectorStruct.selector_map) {
        searchParams.sel = selector.get();
        testIDSelectorSearch(
                &gpuIndex,
                &searchParams,
                queryVecs,
                opt.numQuery,
                opt.k,
                selectorName);
    }

    GpuIndexIVFScalarQuantizer shiftedGpuIndex(
            &res,
            opt.dim,
            opt.numCentroids,
            ScalarQuantizer::QT_8bit,
            metricType,
            true,
            config);
    shiftedGpuIndex.train(opt.numTrain, trainVecs.data());
    std::vector<idx_t> shiftedIds(opt.numAdd);
    idx_t shiftedIdBase = opt.numAdd * 4 + 123;
    for (int i = 0; i < opt.numAdd; ++i) {
        shiftedIds[i] = shiftedIdBase + i;
    }
    shiftedGpuIndex.add_with_ids(opt.numAdd, addVecs.data(), shiftedIds.data());
    shiftedGpuIndex.nprobe = opt.nprobe;

    SearchParametersIVF shiftedSearchParams;
    shiftedSearchParams.nprobe = opt.nprobe;
    IDSelectorRange shiftedSelector(shiftedIdBase, shiftedIdBase + opt.numAdd);
    shiftedSearchParams.sel = &shiftedSelector;
    std::vector<float> shiftedDistances(opt.numQuery * opt.k);
    std::vector<idx_t> shiftedLabels(opt.numQuery * opt.k, -1);
    shiftedGpuIndex.search(
            opt.numQuery,
            queryVecs.data(),
            opt.k,
            shiftedDistances.data(),
            shiftedLabels.data(),
            &shiftedSearchParams);

    bool foundShiftedLabel = false;
    for (idx_t label : shiftedLabels) {
        if (label >= 0) {
            foundShiftedLabel = true;
            EXPECT_TRUE(shiftedSelector.is_member(label));
        }
    }
    EXPECT_TRUE(foundShiftedLabel);

    auto nanQueries = queryVecs;
    nanQueries[opt.dim + 3] = std::numeric_limits<float>::quiet_NaN();
    gpuIndex.search(
            2, nanQueries.data(), opt.k, distances.data(), labels.data());
    for (int j = 0; j < opt.k; ++j) {
        EXPECT_EQ(labels[opt.k + j], idx_t(-1));
        EXPECT_EQ(distances[opt.k + j], std::numeric_limits<float>::max());
    }

    gpuIndex.reset();
    EXPECT_EQ(gpuIndex.ntotal, 0);
    for (int i = 0; i < opt.numCentroids; ++i) {
        EXPECT_EQ(gpuIndex.getListLength(i), 0);
    }
}

TEST(TestCuvsGpuIndexIVFScalarQuantizer, SQ8_L2) {
    runCuvsSQ8Test(faiss::METRIC_L2);
}

TEST(TestCuvsGpuIndexIVFScalarQuantizer, SQ8_IP) {
    runCuvsSQ8Test(faiss::METRIC_INNER_PRODUCT);
}
#endif

namespace {

size_t queryMaxOptinSmem(int device) {
#ifdef USE_AMD_ROCM
    return faiss::gpu::getMaxSharedMemPerBlock(device);
#else
    const auto& prop = faiss::gpu::getDeviceProperties(device);
    return std::max(prop.sharedMemPerBlock, prop.sharedMemPerBlockOptin);
#endif
}

void runIVFSQQueryTest(
        faiss::ScalarQuantizer::QuantizerType qtype,
        int dim,
        int k,
        faiss::MetricType metric,
        bool byResidual,
        bool interleavedLayout,
        int numAdd = 2560,
        int numQuery = 8,
        int nlist = 4,
        bool deterministicTieBreak = false) {
    using namespace faiss;
    using namespace faiss::gpu;

    setTestSeed(100 + dim * 7 + k * 3 + static_cast<int>(qtype));

    const int numTrain = nlist * 64;
    const int nprobe = nlist;

    std::vector<float> trainVecs = randVecs(numTrain, dim);
    std::vector<float> addVecs = randVecs(numAdd, dim);
    std::vector<float> queryVecs = randVecs(numQuery, dim);

    StandardGpuResources res;
    res.noTempMemory();

    GpuIndexIVFScalarQuantizerConfig config;
    config.device = 0;
    config.use_cuvs = false;
    config.interleavedLayout = interleavedLayout;
    config.deterministic_tie_break = deterministicTieBreak;

    GpuIndexIVFScalarQuantizer gpuIndex(
            &res, dim, nlist, qtype, metric, byResidual, config);
    gpuIndex.train(numTrain, trainVecs.data());
    gpuIndex.add(numAdd, addVecs.data());
    gpuIndex.nprobe = nprobe;

    std::unique_ptr<Index> cpuQuantizer(
            metric == METRIC_L2 ? static_cast<Index*>(new IndexFlatL2(dim))
                                : static_cast<Index*>(new IndexFlatIP(dim)));
    IndexIVFScalarQuantizer cpuIndex(
            cpuQuantizer.get(), dim, nlist, qtype, metric, byResidual);
    gpuIndex.copyTo(&cpuIndex);
    cpuIndex.nprobe = nprobe;

    std::stringstream msg;
    msg << "qtype=" << static_cast<int>(qtype) << " dim=" << dim << " k=" << k
        << " metric=" << static_cast<int>(metric)
        << " byResidual=" << byResidual << " interleaved=" << interleavedLayout;

    const float pctDiff1 = dim > 4096 ? 0.15f : 0.1f;
    const float pctDiffN = dim > 4096 ? 0.025f : 0.02f;

    compareIndices(
            queryVecs,
            cpuIndex,
            gpuIndex,
            numQuery,
            dim,
            k,
            msg.str(),
            kF32MaxRelErr,
            pctDiff1,
            pctDiffN);
}

} // namespace

TEST(TestGpuIndexIVFScalarQuantizer, InterleavedHighK) {
    using QT = faiss::ScalarQuantizer::QuantizerType;

    for (auto qtype : {QT::QT_8bit, QT::QT_6bit, QT::QT_4bit}) {
        runIVFSQQueryTest(
                qtype, 64, 513, faiss::METRIC_L2, true, true, 2560, 8, 4, true);
        runIVFSQQueryTest(
                qtype, 64, 1024, faiss::METRIC_INNER_PRODUCT, false, true);
        runIVFSQQueryTest(qtype, 512, 1024, faiss::METRIC_L2, true, true);
        runIVFSQQueryTest(qtype, 64, 2048, faiss::METRIC_L2, false, true);
        runIVFSQQueryTest(
                qtype, 512, 2048, faiss::METRIC_INNER_PRODUCT, true, true);
    }

    // k <= 512 where static (24 KiB) + dynamic (32 KiB) > 48 KiB default limit
    runIVFSQQueryTest(QT::QT_8bit, 4096, 512, faiss::METRIC_L2, true, true);
}

TEST(TestGpuIndexIVFScalarQuantizer, InterleavedHighKConcurrentStreams) {
    using namespace faiss;
    using namespace faiss::gpu;

    const int device = 0;
    DeviceScope scope(device);

    const int nlist = 4;
    const int nprobe = 4;
    const int numTrain = nlist * 64;
    const int numAdd = 2560;
    const int numQuery = 16;
    const int k = 1024;
    const int dimA = 64;
    const int dimB = 2048;

    setTestSeed(777);
    auto trainA = randVecs(numTrain, dimA);
    auto addA = randVecs(numAdd, dimA);
    auto queryA = randVecs(numQuery, dimA);

    auto trainB = randVecs(numTrain, dimB);
    auto addB = randVecs(numAdd, dimB);
    auto queryB = randVecs(numQuery, dimB);

    cudaStream_t streamA = nullptr;
    cudaStream_t streamB = nullptr;
    CUDA_VERIFY(cudaStreamCreateWithFlags(&streamA, cudaStreamNonBlocking));
    CUDA_VERIFY(cudaStreamCreateWithFlags(&streamB, cudaStreamNonBlocking));

    StandardGpuResources resA;
    StandardGpuResources resB;
    resA.setTempMemory(size_t(64) * 1024 * 1024);
    resB.setTempMemory(size_t(64) * 1024 * 1024);
    resA.setDefaultStream(device, streamA);
    resB.setDefaultStream(device, streamB);

    GpuIndexIVFScalarQuantizerConfig cfg;
    cfg.device = device;
    cfg.use_cuvs = false;
    cfg.interleavedLayout = true;
    cfg.indicesOptions = INDICES_64_BIT;
    cfg.deterministic_tie_break = true;

    GpuIndexIVFScalarQuantizer gpuA(
            &resA, dimA, nlist, ScalarQuantizer::QT_8bit, METRIC_L2, true, cfg);
    gpuA.train(numTrain, trainA.data());
    gpuA.add(numAdd, addA.data());
    gpuA.nprobe = nprobe;

    GpuIndexIVFScalarQuantizer gpuB(
            &resB, dimB, nlist, ScalarQuantizer::QT_8bit, METRIC_L2, true, cfg);
    gpuB.train(numTrain, trainB.data());
    gpuB.add(numAdd, addB.data());
    gpuB.nprobe = nprobe;

    IndexFlatL2 quantA(dimA);
    IndexIVFScalarQuantizer cpuA(
            &quantA, dimA, nlist, ScalarQuantizer::QT_8bit, METRIC_L2, true);
    gpuA.copyTo(&cpuA);
    cpuA.nprobe = nprobe;

    IndexFlatL2 quantB(dimB);
    IndexIVFScalarQuantizer cpuB(
            &quantB, dimB, nlist, ScalarQuantizer::QT_8bit, METRIC_L2, true);
    gpuB.copyTo(&cpuB);
    cpuB.nprobe = nprobe;

    std::vector<float> refDistA(numQuery * k);
    std::vector<idx_t> refIndA(numQuery * k);
    cpuA.search(numQuery, queryA.data(), k, refDistA.data(), refIndA.data());

    std::vector<float> refDistB(numQuery * k);
    std::vector<idx_t> refIndB(numQuery * k);
    cpuB.search(numQuery, queryB.data(), k, refDistB.data(), refIndB.data());

    float* dQueryA = nullptr;
    float* dDistA = nullptr;
    idx_t* dIndA = nullptr;
    float* dQueryB = nullptr;
    float* dDistB = nullptr;
    idx_t* dIndB = nullptr;

    CUDA_VERIFY(cudaMalloc(&dQueryA, queryA.size() * sizeof(float)));
    CUDA_VERIFY(cudaMalloc(&dDistA, refDistA.size() * sizeof(float)));
    CUDA_VERIFY(cudaMalloc(&dIndA, refIndA.size() * sizeof(idx_t)));
    CUDA_VERIFY(cudaMalloc(&dQueryB, queryB.size() * sizeof(float)));
    CUDA_VERIFY(cudaMalloc(&dDistB, refDistB.size() * sizeof(float)));
    CUDA_VERIFY(cudaMalloc(&dIndB, refIndB.size() * sizeof(idx_t)));

    CUDA_VERIFY(cudaMemcpyAsync(
            dQueryA,
            queryA.data(),
            queryA.size() * sizeof(float),
            cudaMemcpyHostToDevice,
            streamA));
    CUDA_VERIFY(cudaMemcpyAsync(
            dQueryB,
            queryB.data(),
            queryB.size() * sizeof(float),
            cudaMemcpyHostToDevice,
            streamB));
    CUDA_VERIFY(cudaStreamSynchronize(streamA));
    CUDA_VERIFY(cudaStreamSynchronize(streamB));

    std::atomic<int> ready{0};
    std::atomic<bool> go{false};

    auto worker = [&](GpuIndexIVFScalarQuantizer& idx,
                      const float* dQ,
                      float* dD,
                      idx_t* dI) {
        DeviceScope threadScope(device);
        ready.fetch_add(1);
        while (!go.load()) {
            std::this_thread::yield();
        }
        for (int iter = 0; iter < 6; ++iter) {
            idx.search(numQuery, dQ, k, dD, dI);
        }
    };

    std::thread tA(worker, std::ref(gpuA), dQueryA, dDistA, dIndA);
    std::thread tB(worker, std::ref(gpuB), dQueryB, dDistB, dIndB);
    while (ready.load() < 2) {
        std::this_thread::yield();
    }
    go.store(true);
    tA.join();
    tB.join();

    CUDA_VERIFY(cudaStreamSynchronize(streamA));
    CUDA_VERIFY(cudaStreamSynchronize(streamB));

    std::vector<float> testDistA(numQuery * k);
    std::vector<idx_t> testIndA(numQuery * k);
    std::vector<float> testDistB(numQuery * k);
    std::vector<idx_t> testIndB(numQuery * k);

    CUDA_VERIFY(cudaMemcpy(
            testDistA.data(),
            dDistA,
            testDistA.size() * sizeof(float),
            cudaMemcpyDeviceToHost));
    CUDA_VERIFY(cudaMemcpy(
            testIndA.data(),
            dIndA,
            testIndA.size() * sizeof(idx_t),
            cudaMemcpyDeviceToHost));
    CUDA_VERIFY(cudaMemcpy(
            testDistB.data(),
            dDistB,
            testDistB.size() * sizeof(float),
            cudaMemcpyDeviceToHost));
    CUDA_VERIFY(cudaMemcpy(
            testIndB.data(),
            dIndB,
            testIndB.size() * sizeof(idx_t),
            cudaMemcpyDeviceToHost));

    CUDA_VERIFY(cudaFree(dQueryA));
    CUDA_VERIFY(cudaFree(dDistA));
    CUDA_VERIFY(cudaFree(dIndA));
    CUDA_VERIFY(cudaFree(dQueryB));
    CUDA_VERIFY(cudaFree(dDistB));
    CUDA_VERIFY(cudaFree(dIndB));

    resA.revertDefaultStream(device);
    resB.revertDefaultStream(device);
    CUDA_VERIFY(cudaStreamDestroy(streamA));
    CUDA_VERIFY(cudaStreamDestroy(streamB));

    compareLists(
            refDistA.data(),
            refIndA.data(),
            testDistA.data(),
            testIndA.data(),
            numQuery,
            k,
            "ConcurrentStreamA dim=64 k=1024",
            true,
            false,
            true,
            kF32MaxRelErr,
            0.1f,
            0.02f);
    compareLists(
            refDistB.data(),
            refIndB.data(),
            testDistB.data(),
            testIndB.data(),
            numQuery,
            k,
            "ConcurrentStreamB dim=2048 k=1024",
            true,
            false,
            true,
            kF32MaxRelErr,
            0.1f,
            0.02f);
}

#ifndef USE_AMD_ROCM
TEST(TestGpuIndexIVFScalarQuantizer, InterleavedHighKContextReset) {
    using QT = faiss::ScalarQuantizer::QuantizerType;

    // First context: opts ivfInterleavedScan<QT_8bit, L2, 128, 1024, 8> in.
    runIVFSQQueryTest(
            QT::QT_8bit,
            64,
            1024,
            faiss::METRIC_L2,
            true,
            true,
            1200,
            4,
            4,
            true);

    // Resetting the device destroys the primary CUDA context and resets
    // per-context cudaFuncAttributeMaxDynamicSharedMemorySize back to 0.
    CUDA_VERIFY(cudaDeviceSynchronize());
    CUDA_VERIFY(cudaDeviceReset());
    CUDA_VERIFY(cudaSetDevice(0));

    // Fresh primary context on the same GPU must re-apply opt-in cleanly.
    runIVFSQQueryTest(
            QT::QT_8bit,
            64,
            1024,
            faiss::METRIC_L2,
            true,
            true,
            1200,
            4,
            4,
            true);
}
#endif

TEST(TestGpuIndexIVFScalarQuantizer, InterleavedFallbackExceedingOptinSmem) {
    using namespace faiss;
    using namespace faiss::gpu;

    const int device = 0;
    const size_t maxOptin = queryMaxOptinSmem(device);
    const size_t warps = 128 / static_cast<size_t>(getWarpSize(device));
    const size_t staticBytes = warps * 1024 * (sizeof(float) + sizeof(idx_t));
    const size_t availDyn = maxOptin > staticBytes ? maxOptin - staticBytes : 0;
    const int dimFallback =
            static_cast<int>(availDyn / (2 * sizeof(float))) + 67;

    // Put QT_6bit first so unmodified code reaches search() and fails with
    // cudaErrorInvalidValue even when dimFallback >= 6144 on L4/A100.
    for (auto qtype :
         {ScalarQuantizer::QT_6bit,
          ScalarQuantizer::QT_8bit,
          ScalarQuantizer::QT_4bit}) {
        runIVFSQQueryTest(
                qtype,
                dimFallback,
                1024,
                METRIC_L2,
                true,
                true,
                1200,
                4,
                4,
                true);
    }
}

TEST(TestGpuIndexIVFScalarQuantizer, LargeDimAndNonInterleavedSupported) {
    using namespace faiss;
    using namespace faiss::gpu;

    const int device = 0;
    const int oldMaxDim = static_cast<int>(
            getMaxSharedMemPerBlock(device) / (2 * sizeof(float)));
    const int dimLarge = oldMaxDim + 257;
    const int dimNonInterleavedFallback =
            static_cast<int>(queryMaxOptinSmem(device) / (2 * sizeof(float))) +
            65;

    for (auto qtype :
         {ScalarQuantizer::QT_8bit,
          ScalarQuantizer::QT_6bit,
          ScalarQuantizer::QT_4bit}) {
        runIVFSQQueryTest(
                qtype, dimLarge, 1024, METRIC_L2, true, true, 1200, 4, 4);
    }

    for (auto qtype : {ScalarQuantizer::QT_8bit, ScalarQuantizer::QT_4bit}) {
        runIVFSQQueryTest(qtype, 129, 1024, METRIC_L2, true, false, 1200, 4, 4);
        runIVFSQQueryTest(
                qtype, dimLarge, 128, METRIC_L2, true, false, 512, 4, 4);
        runIVFSQQueryTest(
                qtype,
                dimNonInterleavedFallback,
                128,
                METRIC_INNER_PRODUCT,
                false,
                false,
                512,
                4,
                4);
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);

    // just run with a fixed test seed
    faiss::gpu::setTestSeed(100);

    return RUN_ALL_TESTS();
}
