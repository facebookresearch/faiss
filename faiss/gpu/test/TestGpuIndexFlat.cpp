/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/gpu/GpuIndexFlat.h>
#include <faiss/gpu/GpuIndexIVFFlat.h>
#include <faiss/gpu/StandardGpuResources.h>
#include <faiss/gpu/impl/IndexUtils.h>
#include <faiss/gpu/test/TestUtils.h>
#include <faiss/gpu/utils/DeviceUtils.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/utils/fp16.h>
#include <gtest/gtest.h>
#include <algorithm>
#include <cstdint>
#include <sstream>
#include <unordered_map>
#include <vector>

// FIXME: figure out a better way to test fp16
constexpr float kF16MaxRelErr = 0.07f;
constexpr float kF32MaxRelErr = 6e-3f;

struct TestFlatOptions {
    TestFlatOptions()
            : metric(faiss::MetricType::METRIC_L2),
              metricArg(0),
              useFloat16(false),
              numVecsOverride(-1),
              numQueriesOverride(-1),
              kOverride(-1),
              dimOverride(-1),
              use_cuvs(false) {}

    faiss::MetricType metric;
    float metricArg;

    bool useFloat16;
    int numVecsOverride;
    int numQueriesOverride;
    int kOverride;
    int dimOverride;
    bool use_cuvs;
};

void testFlat(const TestFlatOptions& opt) {
    int numVecs = opt.numVecsOverride > 0 ? opt.numVecsOverride
                                          : faiss::gpu::randVal(1000, 5000);
    int dim = opt.dimOverride > 0 ? opt.dimOverride
                                  : faiss::gpu::randVal(50, 800);
    int numQuery = opt.numQueriesOverride > 0 ? opt.numQueriesOverride
                                              : faiss::gpu::randVal(1, 512);

    // Due to loss of precision in a float16 accumulator, for large k,
    // the number of differences is pretty huge. Restrict ourselves to a
    // fairly small `k` for float16
    int k = opt.useFloat16
            ? std::min(faiss::gpu::randVal(1, 50), numVecs)
            : std::min(
                      faiss::gpu::randVal(
                              1, faiss::gpu::getMaxKSelection(opt.use_cuvs)),
                      numVecs);
    if (opt.kOverride > 0) {
        k = opt.kOverride;
    }

    faiss::IndexFlat cpuIndex(dim, opt.metric);
    cpuIndex.metric_arg = opt.metricArg;

    // Construct on a random device to test multi-device, if we have
    // multiple devices
    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    faiss::gpu::GpuIndexFlatConfig config;
    config.device = device;
    config.useFloat16 = opt.useFloat16;
    config.use_cuvs = opt.use_cuvs;

    faiss::gpu::GpuIndexFlat gpuIndex(&res, dim, opt.metric, config);
    gpuIndex.metric_arg = opt.metricArg;

    std::vector<float> vecs = faiss::gpu::randVecs(numVecs, dim);
    cpuIndex.add(numVecs, vecs.data());
    gpuIndex.add(numVecs, vecs.data());

    std::stringstream str;
    str << "metric " << opt.metric << " marg " << opt.metricArg << " numVecs "
        << numVecs << " dim " << dim << " useFloat16 " << opt.useFloat16
        << " numQuery " << numQuery << " k " << k;

    // To some extent, we depend upon the relative error for the test
    // for float16
    faiss::gpu::compareIndices(
            cpuIndex,
            gpuIndex,
            numQuery,
            dim,
            k,
            str.str(),
            opt.useFloat16 ? kF16MaxRelErr : kF32MaxRelErr,
            // FIXME: the fp16 bounds are
            // useless when math (the accumulator) is
            // in fp16. Figure out another way to test
            opt.useFloat16 ? 0.99f : 0.1f,
            opt.useFloat16 ? 0.65f : 0.015f);
}

TEST(TestGpuIndexFlat, IP_Float32) {
    for (int tries = 0; tries < 3; ++tries) {
        TestFlatOptions opt;
        opt.metric = faiss::MetricType::METRIC_INNER_PRODUCT;
        opt.useFloat16 = false;

        testFlat(opt);

#if defined USE_NVIDIA_CUVS
        opt.use_cuvs = true;
        testFlat(opt);
#endif
    }
}

TEST(TestGpuIndexFlat, L1_Float32) {
    TestFlatOptions opt;
    opt.metric = faiss::MetricType::METRIC_L1;
    opt.useFloat16 = false;

    testFlat(opt);

#if defined USE_NVIDIA_CUVS
    opt.use_cuvs = true;
    testFlat(opt);
#endif
}

TEST(TestGpuIndexFlat, Lp_Float32) {
    TestFlatOptions opt;
    opt.metric = faiss::MetricType::METRIC_Lp;
    opt.metricArg = 5;
    opt.useFloat16 = false;

    testFlat(opt);
#if defined USE_NVIDIA_CUVS
    opt.use_cuvs = true;
    testFlat(opt);
#endif
}

TEST(TestGpuIndexFlat, L2_Float32) {
    for (int tries = 0; tries < 3; ++tries) {
        TestFlatOptions opt;
        opt.metric = faiss::MetricType::METRIC_L2;

        opt.useFloat16 = false;

        testFlat(opt);
#if defined USE_NVIDIA_CUVS
        opt.use_cuvs = true;
        testFlat(opt);
#endif
    }
}

// At least one test for the k > 1024 select
TEST(TestGpuIndexFlat, L2_k_2048) {
    if (faiss::gpu::getMaxKSelection(false) >= 2048) {
        TestFlatOptions opt;
        opt.metric = faiss::MetricType::METRIC_L2;
        opt.useFloat16 = false;
        opt.kOverride = 2048;
        opt.dimOverride = 128;
        opt.numVecsOverride = 10000;

        testFlat(opt);
#if defined USE_NVIDIA_CUVS
        opt.use_cuvs = true;
        testFlat(opt);
#endif
    }
}

// test specialized k == 1 codepath
TEST(TestGpuIndexFlat, L2_Float32_K1) {
    for (int tries = 0; tries < 3; ++tries) {
        TestFlatOptions opt;
        opt.metric = faiss::MetricType::METRIC_L2;
        opt.useFloat16 = false;
        opt.kOverride = 1;

        testFlat(opt);
#if defined USE_NVIDIA_CUVS
        opt.use_cuvs = true;
        testFlat(opt);
#endif
    }
}

TEST(TestGpuIndexFlat, IP_Float16) {
    for (int tries = 0; tries < 3; ++tries) {
        TestFlatOptions opt;
        opt.metric = faiss::MetricType::METRIC_INNER_PRODUCT;
        opt.useFloat16 = true;

        testFlat(opt);
#if defined USE_NVIDIA_CUVS
        opt.use_cuvs = true;
        testFlat(opt);
#endif
    }
}

TEST(TestGpuIndexFlat, L2_Float16) {
    for (int tries = 0; tries < 3; ++tries) {
        TestFlatOptions opt;
        opt.metric = faiss::MetricType::METRIC_L2;
        opt.useFloat16 = true;

        testFlat(opt);
#if defined USE_NVIDIA_CUVS
        opt.use_cuvs = true;
        testFlat(opt);
#endif
    }
}

// test specialized k == 1 codepath
TEST(TestGpuIndexFlat, L2_Float16_K1) {
    for (int tries = 0; tries < 3; ++tries) {
        TestFlatOptions opt;
        opt.metric = faiss::MetricType::METRIC_L2;
        opt.useFloat16 = true;
        opt.kOverride = 1;

        testFlat(opt);
#if defined USE_NVIDIA_CUVS
        opt.use_cuvs = true;
        testFlat(opt);
#endif
    }
}

// test tiling along a huge vector set
TEST(TestGpuIndexFlat, L2_Tiling) {
    for (int tries = 0; tries < 2; ++tries) {
        TestFlatOptions opt;
        opt.metric = faiss::MetricType::METRIC_L2;
        opt.useFloat16 = false;
        opt.numVecsOverride = 1000000;

        // keep the rest of the problem reasonably small
        opt.numQueriesOverride = 4;
        opt.dimOverride = 64;
        opt.kOverride = 64;

        testFlat(opt);
#if defined USE_NVIDIA_CUVS
        opt.use_cuvs = true;
        testFlat(opt);
#endif
    }
}

TEST(TestGpuIndexFlat, QueryEmpty) {
    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    faiss::gpu::GpuIndexFlatConfig config;
    config.device = 0;
    config.useFloat16 = false;
    config.use_cuvs = false;
    int dim = 128;
    int numQuery = 10;
    int k = 50;
    std::vector<float> queries(numQuery * dim, 1.0f);

    for (auto metric :
         {faiss::METRIC_L2,
          faiss::METRIC_INNER_PRODUCT,
          faiss::METRIC_L1,
          faiss::METRIC_Jaccard}) {
        SCOPED_TRACE(metric);
        faiss::gpu::GpuIndexFlat gpuIndex(&res, dim, metric, config);
        std::vector<float> dist(numQuery * k);
        std::vector<faiss::idx_t> ind(numQuery * k);
        gpuIndex.search(numQuery, queries.data(), k, dist.data(), ind.data());

        const float worst = faiss::is_similarity_metric(metric)
                ? std::numeric_limits<float>::lowest()
                : std::numeric_limits<float>::max();
        EXPECT_EQ(dist, std::vector<float>(numQuery * k, worst));
        EXPECT_EQ(ind, std::vector<faiss::idx_t>(numQuery * k, -1));
    }
}

void testCopyFrom(bool use_cuvs) {
    int numVecs = faiss::gpu::randVal(100, 200);
    int dim = faiss::gpu::randVal(1, 1000);

    std::vector<float> vecs = faiss::gpu::randVecs(numVecs, dim);

    faiss::IndexFlatL2 cpuIndex(dim);
    cpuIndex.add(numVecs, vecs.data());

    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    for (bool useFloat16 : {false, true}) {
        faiss::gpu::GpuIndexFlatConfig config;
        config.device = device;
        config.useFloat16 = useFloat16;
        config.use_cuvs = use_cuvs;

        // Fill with garbage values
        faiss::gpu::GpuIndexFlatL2 gpuIndex(&res, 2000, config);
        gpuIndex.copyFrom(&cpuIndex);

        EXPECT_EQ(cpuIndex.ntotal, gpuIndex.ntotal);
        EXPECT_EQ(gpuIndex.ntotal, numVecs);

        EXPECT_EQ(cpuIndex.d, gpuIndex.d);
        EXPECT_EQ(cpuIndex.d, dim);

        std::vector<float> gpuVals(numVecs * dim);
        gpuIndex.reconstruct_n(0, gpuIndex.ntotal, gpuVals.data());

        std::vector<float> cpuVals(numVecs * dim);
        cpuIndex.reconstruct_n(0, gpuIndex.ntotal, cpuVals.data());

        // The CPU is the source of (float32) truth here, while the GPU index
        // may be in float16 mode and thus was subject to rounding
        if (useFloat16) {
            EXPECT_EQ(gpuVals, faiss::gpu::roundToHalf(cpuVals));
        } else {
            // Should be exactly the same
            EXPECT_EQ(gpuVals, cpuVals);
        }
    }
}

TEST(TestGpuIndexFlat, CopyFrom) {
    testCopyFrom(false);
}

#if defined USE_NVIDIA_CUVS
TEST(TestCuvsGpuIndexFlat, CopyFrom) {
    testCopyFrom(true);
}
#endif

void testCopyTo(bool use_cuvs) {
    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    int numVecs = faiss::gpu::randVal(100, 200);
    int dim = faiss::gpu::randVal(1, 1000);

    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);
    std::vector<float> vecs = faiss::gpu::randVecs(numVecs, dim);

    for (bool useFloat16 : {false, true}) {
        faiss::gpu::GpuIndexFlatConfig config;
        config.device = device;
        config.useFloat16 = useFloat16;
        config.use_cuvs = use_cuvs;

        faiss::gpu::GpuIndexFlatL2 gpuIndex(&res, dim, config);
        gpuIndex.add(numVecs, vecs.data());

        // Fill with garbage values
        faiss::IndexFlatL2 cpuIndex(2000);
        gpuIndex.copyTo(&cpuIndex);

        EXPECT_EQ(cpuIndex.ntotal, gpuIndex.ntotal);
        EXPECT_EQ(gpuIndex.ntotal, numVecs);

        EXPECT_EQ(cpuIndex.d, gpuIndex.d);
        EXPECT_EQ(cpuIndex.d, dim);

        std::vector<float> gpuVals(numVecs * dim);
        gpuIndex.reconstruct_n(0, gpuIndex.ntotal, gpuVals.data());

        std::vector<float> cpuVals(numVecs * dim);
        cpuIndex.reconstruct_n(0, gpuIndex.ntotal, cpuVals.data());

        // The GPU is the source of truth here, so the float32 exact comparison
        // even if the index uses float16 is ok
        EXPECT_EQ(gpuVals, cpuVals);
    }
}

TEST(TestGpuIndexFlat, CopyTo) {
    testCopyTo(false);
}

#if defined USE_NVIDIA_CUVS
TEST(TestCuvsGpuIndexFlat, CopyTo) {
    testCopyTo(true);
}
#endif

void testUnifiedMemory(bool use_cuvs) {
    // Construct on a random device to test multi-device, if we have
    // multiple devices
    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    if (!faiss::gpu::getFullUnifiedMemSupport(device)) {
        return;
    }

    int dim = 256;

    // FIXME: GpuIndexFlat doesn't support > 2^31 (vecs * dims) due to
    // kernel indexing, so we can't test unified memory for memory
    // oversubscription.
    size_t numVecs = 50000;
    int numQuery = 10;
    int k = 10;

    faiss::IndexFlatL2 cpuIndexL2(dim);

    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    faiss::gpu::GpuIndexFlatConfig config;
    config.device = device;
    config.memorySpace = faiss::gpu::MemorySpace::Unified;
    config.use_cuvs = use_cuvs;

    faiss::gpu::GpuIndexFlatL2 gpuIndexL2(&res, dim, config);

    std::vector<float> vecs = faiss::gpu::randVecs(numVecs, dim);
    cpuIndexL2.add(numVecs, vecs.data());
    gpuIndexL2.add(numVecs, vecs.data());

    // To some extent, we depend upon the relative error for the test
    // for float16
    faiss::gpu::compareIndices(
            cpuIndexL2,
            gpuIndexL2,
            numQuery,
            dim,
            k,
            "Unified Memory",
            kF32MaxRelErr,
            0.1f,
            0.015f);
}

TEST(TestGpuIndexFlat, UnifiedMemory) {
    testUnifiedMemory(false);
}

#if defined USE_NVIDIA_CUVS
TEST(TestCuvsGpuIndexFlat, UnifiedMemory) {
    testUnifiedMemory(true);
}
#endif

void testLargeIndex(bool use_cuvs) {
    // Construct on a random device to test multi-device, if we have
    // multiple devices
    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    // Skip this device if we do not have sufficient memory
    constexpr size_t kMem = size_t(8) * 1024 * 1024 * 1024;

    if (faiss::gpu::getFreeMemory(device) < kMem) {
        std::cout << "TestGpuIndexFlat.LargeIndex: skipping due "
                     "to insufficient device memory\n";
        return;
    }

    std::cout << "Running LargeIndex test\n";

    size_t dim = 256; // each vec is sizeof(float) * 256 = 1 KiB in size
    size_t nb = 5000000;
    size_t nq = 10;

    auto xb = faiss::gpu::randVecs(nb, dim);

    int k = 10;

    faiss::IndexFlatL2 cpuIndexL2(dim);

    faiss::gpu::GpuIndexFlatConfig config;
    config.device = device;
    config.use_cuvs = use_cuvs;
    faiss::gpu::GpuIndexFlatL2 gpuIndexL2(&res, dim, config);

    cpuIndexL2.add(nb, xb.data());
    gpuIndexL2.add(nb, xb.data());

    // To some extent, we depend upon the relative error for the test
    // for float16
    faiss::gpu::compareIndices(
            cpuIndexL2,
            gpuIndexL2,
            nq,
            dim,
            k,
            "LargeIndex",
            kF32MaxRelErr,
            0.1f,
            0.015f);
}

TEST(TestGpuIndexFlat, LargeIndex) {
    testLargeIndex(false);
}

#if defined USE_NVIDIA_CUVS
TEST(TestCuvsGpuIndexFlat, LargeIndex) {
    testLargeIndex(true);
}
#endif

void testResidual(bool use_cuvs) {
    // Construct on a random device to test multi-device, if we have
    // multiple devices
    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    faiss::gpu::GpuIndexFlatConfig config;
    config.device = device;
    config.use_cuvs = use_cuvs;

    int dim = 32;
    faiss::IndexFlat cpuIndex(dim, faiss::MetricType::METRIC_L2);
    faiss::gpu::GpuIndexFlat gpuIndex(
            &res, dim, faiss::MetricType::METRIC_L2, config);

    int numVecs = 100;
    auto vecs = faiss::gpu::randVecs(numVecs, dim);
    cpuIndex.add(numVecs, vecs.data());
    gpuIndex.add(numVecs, vecs.data());

    auto indexVecs = std::vector<faiss::idx_t>{0, 2, 4, 6, 8};
    auto queryVecs = faiss::gpu::randVecs(indexVecs.size(), dim);

    auto residualsCpu = std::vector<float>(indexVecs.size() * dim);
    auto residualsGpu = std::vector<float>(indexVecs.size() * dim);

    cpuIndex.compute_residual_n(
            indexVecs.size(),
            queryVecs.data(),
            residualsCpu.data(),
            indexVecs.data());
    gpuIndex.compute_residual_n(
            indexVecs.size(),
            queryVecs.data(),
            residualsGpu.data(),
            indexVecs.data());

    // Should be exactly the same, as this is just a single float32 subtraction
    EXPECT_EQ(residualsCpu, residualsGpu);
}

TEST(TestGpuIndexFlat, Residual) {
    testResidual(false);
}

#if defined USE_NVIDIA_CUVS
TEST(TestCuvsGpuIndexFlat, Residual) {
    testResidual(true);
}
#endif

void testReconstruct(bool use_cuvs) {
    // Construct on a random device to test multi-device, if we have
    // multiple devices
    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    int dim = 32;
    int numVecs = 100;
    auto vecs = faiss::gpu::randVecs(numVecs, dim);
    auto vecs16 = faiss::gpu::roundToHalf(vecs);

    for (bool useFloat16 : {false, true}) {
        faiss::gpu::GpuIndexFlatConfig config;
        config.device = device;
        config.useFloat16 = useFloat16;
        config.use_cuvs = use_cuvs;

        faiss::gpu::GpuIndexFlat gpuIndex(
                &res, dim, faiss::MetricType::METRIC_L2, config);

        gpuIndex.add(numVecs, vecs.data());

        // Test reconstruct
        {
            auto reconstructVecs = std::vector<float>(dim);
            gpuIndex.reconstruct(15, reconstructVecs.data());

            auto& ref = useFloat16 ? vecs16 : vecs;

            for (int i = 0; i < dim; ++i) {
                EXPECT_EQ(reconstructVecs[i], ref[15 * dim + i]);
            }
        }

        // Test reconstruct_n
        if (false) {
            auto reconstructVecs = std::vector<float>((numVecs - 1) * dim);

            int startVec = 5;
            int endVec = numVecs - 1;
            int numReconstructVec = endVec - startVec + 1;

            gpuIndex.reconstruct_n(
                    startVec, numReconstructVec, reconstructVecs.data());

            auto& ref = useFloat16 ? vecs16 : vecs;

            for (int i = 0; i < numReconstructVec; ++i) {
                for (int j = 0; j < dim; ++j) {
                    EXPECT_EQ(
                            reconstructVecs[i * dim + j],
                            ref[(i + startVec) * dim + j]);
                }
            }
        }

        // Test reconstruct_batch
        if (false) {
            auto reconstructKeys = std::vector<faiss::idx_t>{1, 3, 5};
            auto reconstructVecs =
                    std::vector<float>(reconstructKeys.size() * dim);

            gpuIndex.reconstruct_batch(
                    reconstructKeys.size(),
                    reconstructKeys.data(),
                    reconstructVecs.data());

            auto& ref = useFloat16 ? vecs16 : vecs;

            for (int i = 0; i < reconstructKeys.size(); ++i) {
                for (int j = 0; j < dim; ++j) {
                    EXPECT_EQ(
                            reconstructVecs[i * dim + j],
                            ref[reconstructKeys[i] * dim + j]);
                }
            }
        }
    }
}

TEST(TestGpuIndexFlat, Reconstruct) {
    testReconstruct(false);
}
#if defined USE_NVIDIA_CUVS
TEST(TestCuvsGpuIndexFlat, Reconstruct) {
    testReconstruct(true);
}
#endif

void testSearchAndReconstruct(bool use_cuvs) {
    // Construct on a random device to test multi-device, if we have
    // multiple devices
    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    size_t dim = 32;
    size_t nb = 5000;
    size_t nq = 10;
    int k = 10;

    auto xb = faiss::gpu::randVecs(nb, dim);
    auto xq = faiss::gpu::randVecs(nq, dim);

    faiss::IndexFlatL2 cpuIndex(dim);

    faiss::gpu::GpuIndexFlatConfig config;
    config.device = device;
    config.use_cuvs = use_cuvs;
    faiss::gpu::GpuIndexFlatL2 gpuIndex(&res, dim, config);

    cpuIndex.add(nb, xb.data());
    gpuIndex.add(nb, xb.data());

    std::vector<float> refDistance(nq * k, 0);
    std::vector<faiss::idx_t> refIndices(nq * k, -1);
    std::vector<float> refReconstruct(nq * k * dim, 0);
    cpuIndex.search_and_reconstruct(
            nq,
            xq.data(),
            k,
            refDistance.data(),
            refIndices.data(),
            refReconstruct.data());

    std::vector<float> testDistance(nq * k, 0);
    std::vector<faiss::idx_t> testIndices(nq * k, -1);
    std::vector<float> testReconstruct(nq * k * dim, 0);
    gpuIndex.search_and_reconstruct(
            nq,
            xq.data(),
            k,
            testDistance.data(),
            testIndices.data(),
            testReconstruct.data());

    // This handles the search results
    faiss::gpu::compareLists(
            refDistance.data(),
            refIndices.data(),
            testDistance.data(),
            testIndices.data(),
            nq,
            k,
            "SearchAndReconstruct",
            true,
            false,
            true,
            kF32MaxRelErr,
            0.1f,
            0.015f);

    // As the search results may be slightly different (though compareLists
    // above will ensure a decent number of matches), reconstruction should be
    // the same for the vectors that do match
    for (int i = 0; i < nq; ++i) {
        std::unordered_map<faiss::idx_t, int> refLocation;

        for (int j = 0; j < k; ++j) {
            refLocation.insert(std::make_pair(refIndices[i * k + j], j));
        }

        for (int j = 0; j < k; ++j) {
            auto idx = testIndices[i * k + j];
            auto it = refLocation.find(idx);
            if (it != refLocation.end()) {
                for (int d = 0; d < dim; ++d) {
                    EXPECT_EQ(
                            refReconstruct[(i * k + it->second) * dim + d],
                            testReconstruct[(i * k + j) * dim + d]);
                }
            }
        }
    }
}
TEST(TestGpuIndexFlat, SearchAndReconstruct) {
    testSearchAndReconstruct(false);
}

#if defined USE_NVIDIA_CUVS
TEST(TestCuvsGpuIndexFlat, SearchAndReconstruct) {
    testSearchAndReconstruct(true);
}
#endif

void testIDSelectorFlat(faiss::MetricType metricType) {
    int numAdd = faiss::gpu::randVal(2000, 5000);
    int dim = faiss::gpu::randVal(64, 200);
    int numQuery = faiss::gpu::randVal(32, 100);
    int k = faiss::gpu::randVal(10, 30);
    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    auto queryVecs = faiss::gpu::randVecs(numQuery, dim);
    faiss::gpu::GpuIndexFlatConfig config;
    config.device = device;
    config.use_cuvs = true;
    for (bool useFloat16 : {false, true}) {
        config.useFloat16 = useFloat16;
        faiss::gpu::GpuIndexFlat gpuIndex(&res, dim, metricType, config);
        std::vector<float> addVecs = faiss::gpu::randVecs(numAdd, dim);
        gpuIndex.add(numAdd, addVecs.data());

        faiss::gpu::TestIDSelectorStruct selector_struct(numAdd);
        faiss::SearchParameters search_params;
        for (auto& [selectorName, selector] : selector_struct.selector_map) {
            search_params.sel = selector.get();
            faiss::gpu::testIDSelectorSearch(
                    &gpuIndex,
                    &search_params,
                    queryVecs,
                    numQuery,
                    k,
                    selectorName);
        }
    }
}

#if defined USE_NVIDIA_CUVS
TEST(TestCuvsGpuIndexFlat, IDSelector_L2) {
    testIDSelectorFlat(faiss::METRIC_L2);
}

TEST(TestCuvsGpuIndexFlat, IDSelector_IP) {
    testIDSelectorFlat(faiss::METRIC_INNER_PRODUCT);
}
#endif

// Packs float vectors as IEEE binary16, the Float16 input of search_ex
std::vector<uint16_t> toFp16(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    std::transform(v.begin(), v.end(), out.begin(), [](float f) {
        return faiss::encode_fp16(f);
    });
    return out;
}

std::vector<float> fromFp16(const std::vector<uint16_t>& v) {
    std::vector<float> out(v.size());
    std::transform(v.begin(), v.end(), out.begin(), [](uint16_t h) {
        return faiss::decode_fp16(h);
    });
    return out;
}

// A copy of host data on a GPU device
struct DeviceCopy {
    DeviceCopy(int device, const void* src, size_t bytes) {
        faiss::gpu::DeviceScope scope(device);
        CUDA_VERIFY(cudaMalloc(&data, bytes));
        CUDA_VERIFY(cudaMemcpy(data, src, bytes, cudaMemcpyHostToDevice));
    }

    DeviceCopy(const DeviceCopy&) = delete;
    DeviceCopy& operator=(const DeviceCopy&) = delete;

    ~DeviceCopy() {
        CUDA_VERIFY(cudaFree(data));
    }

    void* data = nullptr;
};

// search_ex on Float16 queries must return exactly what search returns on the
// float32 queries rounded to fp16, as the rounded values are what the index
// computes with, whether the queries are on the host (paged or not) or on the
// device
void testSearchExFloat16(faiss::gpu::GpuIndex& index) {
    int numQuery = faiss::gpu::randVal(1, 512);
    int k = std::min(faiss::gpu::randVal(1, 50), int(index.ntotal));

    auto queries = faiss::gpu::randVecs(numQuery, index.d);
    auto queries16 = toFp16(queries);
    auto roundedQueries = fromFp16(queries16);

    std::vector<float> refDistances(numQuery * k);
    std::vector<faiss::idx_t> refLabels(numQuery * k);
    index.search(
            numQuery,
            roundedQueries.data(),
            k,
            refDistances.data(),
            refLabels.data());

    auto expectSearchExMatches = [&](const void* x, const std::string& where) {
        std::vector<float> distances(numQuery * k, 0);
        std::vector<faiss::idx_t> labels(numQuery * k, -1);
        index.search_ex(
                numQuery,
                x,
                faiss::NumericType::Float16,
                k,
                distances.data(),
                labels.data());

        EXPECT_EQ(labels, refLabels) << where;
        EXPECT_EQ(distances, refDistances) << where;
    };

    expectSearchExMatches(queries16.data(), "host queries");

    auto minPagingSize = index.getMinPagingSize();
    index.setMinPagingSize(0);
    expectSearchExMatches(queries16.data(), "paged host queries");
    index.setMinPagingSize(minPagingSize);

    DeviceCopy queries16Device(
            index.getDevice(),
            queries16.data(),
            queries16.size() * sizeof(uint16_t));
    expectSearchExMatches(queries16Device.data, "device queries");
}

// Covers both float32 storage (queries widened on the device) and float16
// storage (queries searched natively)
template <typename GpuIndexFlatT>
void testFlatSearchExFloat16() {
    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    int dim = faiss::gpu::randVal(50, 400);
    int numVecs = faiss::gpu::randVal(1000, 5000);
    auto vecs = faiss::gpu::randVecs(numVecs, dim);

    for (bool useFloat16 : {false, true}) {
        faiss::gpu::GpuIndexFlatConfig config;
        config.device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);
        config.useFloat16 = useFloat16;

        GpuIndexFlatT gpuIndex(&res, dim, config);
        gpuIndex.add(numVecs, vecs.data());

        SCOPED_TRACE(useFloat16 ? "useFloat16" : "float32 storage");
        testSearchExFloat16(gpuIndex);
    }
}

TEST(TestGpuIndexFlat, SearchExFloat16_L2) {
    testFlatSearchExFloat16<faiss::gpu::GpuIndexFlatL2>();
}

TEST(TestGpuIndexFlat, SearchExFloat16_IP) {
    testFlatSearchExFloat16<faiss::gpu::GpuIndexFlatIP>();
}

// Indexes without a native fp16 search widen the queries on the device
TEST(TestGpuIndexFlat, SearchExFloat16_IVFFlatDefault) {
    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    int dim = 64;
    int numVecs = 5000;
    auto vecs = faiss::gpu::randVecs(numVecs, dim);

    faiss::gpu::GpuIndexIVFFlatConfig config;
    config.device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    int numLists = 32;
    faiss::gpu::GpuIndexIVFFlat gpuIndex(
            &res, dim, numLists, faiss::METRIC_L2, config);
    gpuIndex.nprobe = 4;
    gpuIndex.train(numVecs, vecs.data());
    gpuIndex.add(numVecs, vecs.data());

    testSearchExFloat16(gpuIndex);
}

// k-means on fp16 data with a GPU assignment index must match k-means on the
// float32 rounding of that data with the same kind of index
TEST(TestGpuIndexFlat, ClusteringTrainExFloat16) {
    faiss::gpu::StandardGpuResources res;
    res.noTempMemory();

    int dim = 32;
    int numCentroids = 20;
    // Fits in a single decode block, so that both runs search the same batches
    int numVecs = 2000;
    auto vecs = faiss::gpu::randVecs(numVecs, dim);
    auto vecs16 = toFp16(vecs);
    auto roundedVecs = fromFp16(vecs16);

    faiss::ClusteringParameters cp;
    cp.niter = 10;

    for (bool useFloat16 : {false, true}) {
        faiss::gpu::GpuIndexFlatConfig config;
        config.device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);
        config.useFloat16 = useFloat16;

        faiss::gpu::GpuIndexFlatL2 refIndex(&res, dim, config);
        faiss::Clustering refClustering(dim, numCentroids, cp);
        refClustering.train(numVecs, roundedVecs.data(), refIndex);

        faiss::gpu::GpuIndexFlatL2 gpuIndex(&res, dim, config);
        faiss::Clustering clustering(dim, numCentroids, cp);
        clustering.train_ex(
                numVecs, vecs16.data(), faiss::NumericType::Float16, gpuIndex);

        ASSERT_EQ(clustering.centroids.size(), refClustering.centroids.size());
        for (size_t i = 0; i < clustering.centroids.size(); ++i) {
            EXPECT_NEAR(
                    clustering.centroids[i], refClustering.centroids[i], 1e-5f)
                    << "useFloat16 " << useFloat16 << " element " << i;
        }
    }
}

// add and reconstruct_n copy the whole vector set between host and device in
// one copy. On ROCm, a pageable copy of more than 64 KiB goes through 16 MiB
// pinned chunks: 17 vectors take one chunk, and 10,500 vectors take two full
// chunks and a partial one. Each size has its own resources, so the second
// size reuses the pinned chunks after the streams of the first are destroyed.
TEST(TestGpuIndexFlat, LargeHostCopyRoundTrip) {
    int dim = 1000;
    int device = faiss::gpu::randVal(0, faiss::gpu::getNumDevices() - 1);

    for (int numVecs : {17, 10500}) {
        faiss::gpu::StandardGpuResources res;
        res.noTempMemory();

        faiss::gpu::GpuIndexFlatConfig config;
        config.device = device;

        faiss::gpu::GpuIndexFlatL2 gpuIndex(&res, dim, config);
        std::vector<float> vecs = faiss::gpu::randVecs(numVecs, dim);
        gpuIndex.add(numVecs, vecs.data());

        std::vector<float> out(vecs.size());
        gpuIndex.reconstruct_n(0, numVecs, out.data());

        // Report the first difference; printing millions of values is useless
        size_t firstDiff =
                std::mismatch(out.begin(), out.end(), vecs.begin()).first -
                out.begin();
        EXPECT_EQ(firstDiff, out.size()) << "numVecs " << numVecs;
    }
}

int main(int argc, char** argv) {
    testing::InitGoogleTest(&argc, argv);

    // just run with a fixed test seed
    faiss::gpu::setTestSeed(100);

    return RUN_ALL_TESTS();
}
