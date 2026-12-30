/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Each function at every available SIMD level vs SIMDLevel::NONE. Dims cover
// non-multiple-of-8/16 tails, which IndexFlat-level tests can mask.

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/impl/ClusteringHelpers.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/extra_distances.h>
#include <faiss/utils/fp16.h>
#include <faiss/utils/simd_levels.h>
#include <faiss/utils/utils.h>

using namespace faiss;

namespace {

class SIMDLevelGuard {
   public:
    SIMDLevelGuard() : prev_(SIMDConfig::get_level()) {}
    ~SIMDLevelGuard() {
        SIMDConfig::set_level(prev_);
    }

    SIMDLevel prev_;
};

std::vector<SIMDLevel> available_levels() {
    static const std::vector<SIMDLevel> all = {
            SIMDLevel::NONE,
            SIMDLevel::AVX2,
            SIMDLevel::AVX512,
            SIMDLevel::AVX512_SPR,
            SIMDLevel::AVX512_VPOPCNT,
            SIMDLevel::ARM_NEON,
            SIMDLevel::ARM_SVE,
            SIMDLevel::ARM_SVE_BF16,
    };
    std::vector<SIMDLevel> out;
    for (auto lv : all) {
        if (SIMDConfig::is_simd_level_available(lv)) {
            out.push_back(lv);
        }
    }
    return out;
}

std::vector<SIMDLevel> available_fp16_levels() {
    static const std::vector<SIMDLevel> all = {
            SIMDLevel::NONE,
            SIMDLevel::AVX2,
            SIMDLevel::AVX512,
            SIMDLevel::AVX512_SPR,
            SIMDLevel::AVX512_VPOPCNT,
            SIMDLevel::ARM_NEON,
            SIMDLevel::ARM_SVE,
            SIMDLevel::ARM_SVE_BF16,
            SIMDLevel::RISCV_RVV,
    };
    std::vector<SIMDLevel> out;
    for (auto lv : all) {
        if (SIMDConfig::is_simd_level_available(lv)) {
            out.push_back(lv);
        }
    }
    return out;
}

std::vector<float> rand_vec(size_t n, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(-1.f, 1.f);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = u(rng);
    }
    return v;
}

const std::vector<size_t> kDims = {1, 3, 7, 8, 9, 15, 16, 17, 31, 32, 33, 64};

// Tolerance per accumulator term. With inputs in [-1, 1], each squared term
// is in [0, 4]; FP-reassociation differences across SIMD widths grow at
// most linearly with d. 1e-6 per term gives a generous bound (e.g. 6.4e-5
// at d=64) that is still many orders of magnitude tighter than any real
// dispatch bug would produce.
constexpr float kPerTermEps = 1e-6f;

float tol_for_d(size_t d) {
    return d * kPerTermEps;
}

#define SKIP_IF_SINGLE_LEVEL(levels)                                         \
    if ((levels).size() <= 1) {                                              \
        GTEST_SKIP() << "only one SIMD level available; nothing to compare"; \
    }

template <typename Fn>
void check_floats_at_levels(
        Fn fn,
        const std::vector<SIMDLevel>& levels,
        float tol) {
    auto ref = (SIMDConfig::set_level(SIMDLevel::NONE), fn());
    for (auto lv : levels) {
        if (lv == SIMDLevel::NONE) {
            continue;
        }
        SIMDConfig::set_level(lv);
        auto got = fn();
        for (size_t i = 0; i < ref.size(); ++i) {
            EXPECT_NEAR(ref[i], got[i], tol)
                    << "diverged at level " << static_cast<int>(lv) << " idx "
                    << i;
        }
    }
}

// For functions returning an integer index (cast to size_t).
template <typename Fn>
void check_index_at_levels(Fn fn, const std::vector<SIMDLevel>& levels) {
    auto ref = (SIMDConfig::set_level(SIMDLevel::NONE), fn());
    for (auto lv : levels) {
        if (lv == SIMDLevel::NONE) {
            continue;
        }
        SIMDConfig::set_level(lv);
        auto got = fn();
        EXPECT_EQ(ref, got)
                << "index diverged at level " << static_cast<int>(lv);
    }
}

} // namespace

TEST(DistancesDispatch, Fp16ConversionTails_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_fp16_levels();
    constexpr uint16_t kValues[] = {
            0x0000,
            0x8000,
            0x3c00,
            0xc000,
            0x3555,
            0x0400,
            0x03ff,
            0x7bff,
            0x0001,
    };
    std::vector<size_t> sizes;
    for (size_t n = 1; n <= 31; ++n) {
        sizes.push_back(n);
    }
    sizes.push_back((size_t(1) << 16) + 17);

    for (size_t n : sizes) {
        std::vector<uint16_t> input(n);
        std::vector<float> expected(n);
        for (size_t i = 0; i < n; ++i) {
            input[i] = kValues[i % (sizeof(kValues) / sizeof(kValues[0]))];
            expected[i] = decode_fp16(input[i]);
        }
        for (auto lv : levels) {
            SIMDConfig::set_level(lv);
            std::vector<float> actual(n);
            fp16_to_fp32(n, input.data(), actual.data());
            EXPECT_EQ(
                    0,
                    std::memcmp(
                            expected.data(), actual.data(), n * sizeof(float)))
                    << "diverged at level " << static_cast<int>(lv) << " size "
                    << n;
        }
    }
}

TEST(DistancesDispatch, Fp16CentroidMaddTails_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_fp16_levels();
    constexpr size_t n = 3;
    constexpr int64_t kUnweightedAssign[n] = {0, 1, 0};
    constexpr int64_t kWeightedAssign[n] = {0, 0, 0};
    constexpr float kWeights[n] = {0.1f, 0.3f, 0.7f};
    constexpr float kValues[] = {0.0f, 0.5f, -1.0f, 2.0f, -0.25f, 4.0f, 0.125f};

    for (size_t d = 1; d <= 31; ++d) {
        std::vector<uint16_t> input(n * d);
        for (size_t i = 0; i < input.size(); ++i) {
            input[i] = encode_fp16(
                    kValues[i % (sizeof(kValues) / sizeof(kValues[0]))]);
        }

        auto check_case = [&](size_t k,
                              const int64_t* assign,
                              const float* weights,
                              const char* case_name) {
            std::vector<float> expected_hassign(k, 0.0f);
            std::vector<float> expected(k * d, 0.0f);
            for (size_t i = 0; i < n; ++i) {
                const size_t ci = static_cast<size_t>(assign[i]);
                const float weight = weights ? weights[i] : 1.0f;
                expected_hassign[ci] += weight;
                for (size_t j = 0; j < d; ++j) {
                    expected[ci * d + j] +=
                            decode_fp16(input[i * d + j]) * weight;
                }
            }
            for (size_t ci = 0; ci < k; ++ci) {
                for (size_t j = 0; j < d; ++j) {
                    expected[ci * d + j] /= expected_hassign[ci];
                }
            }

            for (auto lv : levels) {
                SIMDConfig::set_level(lv);
                std::vector<float> hassign(k, 0.0f);
                std::vector<float> actual(k * d);
                detail::compute_centroids_fp16(
                        d,
                        k,
                        n,
                        0,
                        input.data(),
                        assign,
                        weights,
                        hassign.data(),
                        actual.data());
                for (size_t ci = 0; ci < k; ++ci) {
                    EXPECT_NEAR(expected_hassign[ci], hassign[ci], tol_for_d(d))
                            << case_name << " histogram diverged at level "
                            << static_cast<int>(lv) << " dimension " << d
                            << " centroid " << ci;
                }
                for (size_t i = 0; i < actual.size(); ++i) {
                    EXPECT_NEAR(expected[i], actual[i], tol_for_d(d))
                            << case_name << " centroid diverged at level "
                            << static_cast<int>(lv) << " dimension " << d
                            << " index " << i;
                }
            }
        };

        check_case(2, kUnweightedAssign, nullptr, "unweighted");
        check_case(1, kWeightedAssign, kWeights, "weighted");
    }
}

TEST(DistancesDispatch, FvecL1_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);
    for (size_t d : kDims) {
        auto x = rand_vec(d, 1);
        auto y = rand_vec(d, 2);
        check_floats_at_levels(
                [&]() {
                    return std::vector<float>{fvec_L1(x.data(), y.data(), d)};
                },
                levels,
                tol_for_d(d));
    }
}

TEST(DistancesDispatch, FvecLinf_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);
    for (size_t d : kDims) {
        auto x = rand_vec(d, 3);
        auto y = rand_vec(d, 4);
        // Linf is a max, not a sum — no FP-reassociation drift; bit-exact.
        check_floats_at_levels(
                [&]() {
                    return std::vector<float>{fvec_Linf(x.data(), y.data(), d)};
                },
                levels,
                0.0f);
    }
}

TEST(DistancesDispatch, FvecL2sqrBatch4_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);
    for (size_t d : kDims) {
        auto x = rand_vec(d, 10);
        auto y0 = rand_vec(d, 11);
        auto y1 = rand_vec(d, 12);
        auto y2 = rand_vec(d, 13);
        auto y3 = rand_vec(d, 14);
        check_floats_at_levels(
                [&]() {
                    float d0, d1, d2, d3;
                    fvec_L2sqr_batch_4(
                            x.data(),
                            y0.data(),
                            y1.data(),
                            y2.data(),
                            y3.data(),
                            d,
                            d0,
                            d1,
                            d2,
                            d3);
                    return std::vector<float>{d0, d1, d2, d3};
                },
                levels,
                tol_for_d(d));
    }
}

TEST(DistancesDispatch, FvecInnerProductBatch4_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);
    for (size_t d : kDims) {
        auto x = rand_vec(d, 20);
        auto y0 = rand_vec(d, 21);
        auto y1 = rand_vec(d, 22);
        auto y2 = rand_vec(d, 23);
        auto y3 = rand_vec(d, 24);
        check_floats_at_levels(
                [&]() {
                    float d0, d1, d2, d3;
                    fvec_inner_product_batch_4(
                            x.data(),
                            y0.data(),
                            y1.data(),
                            y2.data(),
                            y3.data(),
                            d,
                            d0,
                            d1,
                            d2,
                            d3);
                    return std::vector<float>{d0, d1, d2, d3};
                },
                levels,
                tol_for_d(d));
    }
}

TEST(DistancesDispatch, FvecL2sqrNyTransposed_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);
    constexpr size_t ny = 13;
    for (size_t d : kDims) {
        // y[i + k * d_offset] is component k of vector i; d_offset > ny
        // exercises striding.
        const size_t d_offset = ny + 5;
        auto x = rand_vec(d, 30);
        auto y = rand_vec((d - 1) * d_offset + ny, 31);
        std::vector<float> y_sqlen(ny);
        for (size_t i = 0; i < ny; ++i) {
            float s = 0;
            for (size_t k = 0; k < d; ++k) {
                float v = y[i + k * d_offset];
                s += v * v;
            }
            y_sqlen[i] = s;
        }
        check_floats_at_levels(
                [&]() {
                    std::vector<float> dis(ny);
                    fvec_L2sqr_ny_transposed(
                            dis.data(),
                            x.data(),
                            y.data(),
                            y_sqlen.data(),
                            d,
                            d_offset,
                            ny);
                    return dis;
                },
                levels,
                tol_for_d(d));
    }
}

TEST(DistancesDispatch, FvecL2sqrNyNearest_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);
    constexpr size_t ny = 23;
    for (size_t d : kDims) {
        auto x = rand_vec(d, 40);
        auto y = rand_vec(d * ny, 41);
        check_index_at_levels(
                [&]() {
                    // only the returned index is part of the contract
                    std::vector<float> tmp(ny);
                    return fvec_L2sqr_ny_nearest(
                            tmp.data(), x.data(), y.data(), d, ny);
                },
                levels);
    }
}

// The vectors share a large offset, where |x|^2 + |y|^2 - 2 <x, y> loses the
// small distances and |x - y|^2 is exact. ny = 83 = 64 + 16 + 3 runs the blocks
// and both tails of the kernel for any d.
TEST(DistancesDispatch, FvecL2sqrNyTransposedLargeValues_AllLevels) {
    SIMDLevelGuard guard;
    constexpr size_t d = 16;
    constexpr size_t ny = 83;
    constexpr float offset = 4096;
    std::vector<float> x(d, offset);
    std::vector<float> y(d * ny);
    std::vector<float> y_sqlen(ny, 0);
    std::vector<float> expected(ny, 0);
    for (size_t i = 0; i < ny; i++) {
        for (size_t j = 0; j < d; j++) {
            const int k = (i + j) % 3;
            y[i + j * ny] = offset + k;
            y_sqlen[i] += y[i + j * ny] * y[i + j * ny];
            expected[i] += k * k;
        }
    }
    for (auto lv : available_levels()) {
        if (lv == SIMDLevel::ARM_SVE || lv == SIMDLevel::ARM_SVE_BF16) {
            continue; // SVE computes |x|^2 + |y|^2 - 2 <x, y>.
        }
        SIMDConfig::set_level(lv);
        std::vector<float> dis(ny);
        fvec_L2sqr_ny_transposed(
                dis.data(), x.data(), y.data(), y_sqlen.data(), d, ny, ny);
        EXPECT_EQ(dis, expected) << "level " << static_cast<int>(lv);
    }
}

// Each row of fvec_L2sqr_ny gets the value of fvec_L2sqr, whatever ny is. The
// dimensions have no fvec_L2sqr_ny kernel at any level.
TEST(DistancesDispatch, FvecL2sqrNy_RowsEqualFvecL2sqr) {
    SIMDLevelGuard guard;
    constexpr size_t ny = 23;
    for (auto lv : available_levels()) {
        if (lv == SIMDLevel::ARM_SVE || lv == SIMDLevel::ARM_SVE_BF16) {
            continue; // SVE has its own fvec_L2sqr_ny kernels.
        }
        SIMDConfig::set_level(lv);
        for (size_t d : {3, 5, 24, 64, 128}) {
            auto x = rand_vec(d, 40);
            auto y = rand_vec(d * ny, 41);
            std::vector<float> dis(ny), expected(ny);
            fvec_L2sqr_ny(dis.data(), x.data(), y.data(), d, ny);
            for (size_t i = 0; i < ny; i++) {
                expected[i] = fvec_L2sqr(x.data(), y.data() + i * d, d);
            }
            EXPECT_EQ(dis, expected)
                    << "level " << static_cast<int>(lv) << ", d = " << d;
        }
    }
}

TEST(DistancesDispatch, FvecL2sqrNyNearest_UsesSelectedRowKernel) {
    SIMDLevelGuard guard;
    constexpr size_t d = 128;
    constexpr size_t ny = 23;
    auto x = rand_vec(d, 40);
    auto y = rand_vec(d * ny, 41);
    for (auto lv : available_levels()) {
        if (lv == SIMDLevel::ARM_SVE || lv == SIMDLevel::ARM_SVE_BF16) {
            continue; // SVE has a separate nearest kernel.
        }
        SIMDConfig::set_level(lv);
        std::vector<float> expected(ny), distances(ny);
        fvec_L2sqr_ny(expected.data(), x.data(), y.data(), d, ny);
        fvec_L2sqr_ny_nearest(distances.data(), x.data(), y.data(), d, ny);
        EXPECT_EQ(distances, expected) << "level " << static_cast<int>(lv);
    }
}

// The low-dimensional nearest path (d in {2,4,8}, one SIMD lane per
// centroid) must agree with the generic implementation for any ny, including
// values around common SIMD widths and non-multiple tails.
TEST(DistancesDispatch, FvecL2sqrNyNearest_LowDim) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);
    constexpr size_t kLowDims[] = {2, 4, 8};
    constexpr size_t kNy[] = {
            1,
            2,
            3,
            7,
            8,
            9,
            15,
            16,
            17,
            23,
            31,
            32,
            33,
            63,
            64,
            65,
            255,
            256,
            257};
    for (size_t d : kLowDims) {
        for (size_t ny : kNy) {
            auto x = rand_vec(d, 40);
            auto y = rand_vec(d * ny, 41);
            check_index_at_levels(
                    [&]() {
                        std::vector<float> tmp(ny);
                        return fvec_L2sqr_ny_nearest(
                                tmp.data(), x.data(), y.data(), d, ny);
                    },
                    levels);
        }
    }
}

TEST(DistancesDispatch, FvecL2sqrNyNearest_LowDimKeepsFirstTie) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);
    constexpr size_t kLowDims[] = {2, 4, 8};
    constexpr size_t ny = 23;
    constexpr size_t expected = 3;
    for (size_t d : kLowDims) {
        std::vector<float> x(d, 0.0f);
        std::vector<float> y(d * ny, 1.0f);
        std::fill_n(y.data() + expected * d, d, 0.0f);
        std::fill_n(y.data() + 17 * d, d, 0.0f);
        auto nearest = [&]() {
            std::vector<float> tmp(ny);
            return fvec_L2sqr_ny_nearest(tmp.data(), x.data(), y.data(), d, ny);
        };
        SIMDConfig::set_level(SIMDLevel::NONE);
        EXPECT_EQ(expected, nearest());
        check_index_at_levels(nearest, levels);
    }
}

// knn_L2sqr with k = 1 uses the top-1 BLAS kernel of the SIMD level. Each
// query is a database vector plus a small offset, so its nearest neighbor is
// that vector. ny covers multiples of 16 and tails.
TEST(DistancesDispatch, KnnL2sqrTop1Blas_AllLevels) {
    SIMDLevelGuard guard;
    const int saved_threshold = distance_compute_blas_threshold;
    distance_compute_blas_threshold = 1;
    const size_t nx = 40;
    for (size_t d : {33, 64, 100}) {
        for (size_t ny : {40, 64, 77, 300}) {
            auto y = rand_vec(d * ny, 50);
            auto noise = rand_vec(d * nx, 51);
            std::vector<float> x(d * nx);
            for (size_t i = 0; i < d * nx; i++) {
                x[i] = y[i] + 1e-3f * noise[i];
            }
            for (SIMDLevel level : available_levels()) {
                SCOPED_TRACE(
                        testing::Message()
                        << "level=" << static_cast<int>(level) << " d=" << d
                        << " ny=" << ny);
                SIMDConfig::set_level(level);
                std::vector<float> dis(nx);
                std::vector<int64_t> ids(nx);
                knn_L2sqr(
                        x.data(),
                        y.data(),
                        d,
                        nx,
                        ny,
                        1,
                        dis.data(),
                        ids.data());
                for (size_t i = 0; i < nx; i++) {
                    EXPECT_EQ(ids[i], static_cast<int64_t>(i));
                    EXPECT_NEAR(
                            dis[i],
                            fvec_L2sqr(x.data() + i * d, y.data() + i * d, d),
                            1e-4f);
                }
            }
        }
    }
    distance_compute_blas_threshold = saved_threshold;
}

namespace {

// The database of the ARM_NEON top-1 tests: 32 different vectors with small
// integer components, so that the norms and the dot products are exact.
// Vectors 0 and 16 go to the same lane of the NEON kernel.
constexpr size_t kTop1Dim = 33;
constexpr size_t kTop1Rows = 32;

std::vector<float> top1_database() {
    std::vector<float> y(kTop1Dim * kTop1Rows);
    for (size_t i = 0; i < y.size(); i++) {
        y[i] = static_cast<float>((i * 7) % 37);
    }
    return y;
}

std::vector<float> top1_norms(const std::vector<float>& y) {
    std::vector<float> y_norms(kTop1Rows);
    fvec_norms_L2sqr(y_norms.data(), y.data(), kTop1Dim, kTop1Rows);
    return y_norms;
}

// The nearest neighbor of query x at ARM_NEON.
std::pair<float, int64_t> neon_top1(
        const std::vector<float>& x,
        const std::vector<float>& y,
        const std::vector<float>& y_norms,
        size_t block_size = distance_compute_blas_database_bs) {
    SIMDLevelGuard guard;
    SIMDConfig::set_level(SIMDLevel::ARM_NEON);
    float distance = -1;
    int64_t index = -1;
    knn_L2sqr_with_norms(
            x.data(),
            y.data(),
            kTop1Dim,
            1,
            kTop1Rows,
            1,
            &distance,
            &index,
            y_norms.data(),
            block_size,
            block_size);
    return {distance, index};
}

// The nearest neighbor of database vector 0 at ARM_NEON.
std::pair<float, int64_t> neon_top1_of_vector_0(
        const std::vector<float>& y,
        const std::vector<float>& y_norms,
        size_t block_size = distance_compute_blas_database_bs) {
    return neon_top1(
            std::vector<float>(y.begin(), y.begin() + kTop1Dim),
            y,
            y_norms,
            block_size);
}

#define SKIP_WITHOUT_ARM_NEON()                                            \
    if (!SIMDConfig::is_simd_level_available(SIMDLevel::ARM_NEON)) {       \
        GTEST_SKIP() << "the ARM_NEON top-1 kernel needs an ARM_NEON CPU"; \
    }

} // namespace

// A NaN distance in the lane of the exact match does not replace it.
TEST(DistancesDispatch, Top1BlasNeon_NaNDoesNotReplaceMinimum) {
    SKIP_WITHOUT_ARM_NEON();
    auto y = top1_database();
    std::fill_n(y.begin() + 16 * kTop1Dim, kTop1Dim, std::nanf(""));

    EXPECT_EQ(
            neon_top1_of_vector_0(y, top1_norms(y)),
            std::make_pair(0.0f, int64_t{0}));
}

// Vectors 0 and 16 have negative distances before the clamp at 0, and vector
// 16 has the lower one. After the clamp the distances are equal, so the lower
// index wins.
TEST(DistancesDispatch, Top1BlasNeon_ClampedTieLowerIndexWins) {
    SKIP_WITHOUT_ARM_NEON();
    auto y = top1_database();
    std::copy_n(y.begin(), kTop1Dim, y.begin() + 16 * kTop1Dim);
    auto y_norms = top1_norms(y);
    y_norms[0] -= 0.5f;
    y_norms[16] -= 1.0f;

    EXPECT_EQ(
            neon_top1_of_vector_0(y, y_norms),
            std::make_pair(0.0f, int64_t{0}));
}

// The query is e_0. Vector 0 is 0, and vector 16 is 2^-27 e_0, so its
// distance is (1 - 2^-27)^2, which rounds to 1 in fp32. The other vectors are
// far away. Both distances are 1 after rounding, so the lower index wins for
// each block size.
TEST(DistancesDispatch, Top1BlasNeon_RoundedTieLowerIndexWins) {
    SKIP_WITHOUT_ARM_NEON();
    auto y = top1_database();
    for (float& v : y) {
        v += 100;
    }
    std::fill_n(y.begin(), kTop1Dim, 0.0f);
    std::fill_n(y.begin() + 16 * kTop1Dim, kTop1Dim, 0.0f);
    y[16 * kTop1Dim] = std::ldexp(1.0f, -27);
    std::vector<float> x(kTop1Dim, 0.0f);
    x[0] = 1;

    for (size_t block_size : {15, 16, 1024}) {
        SCOPED_TRACE(testing::Message() << "block_size=" << block_size);
        EXPECT_EQ(
                neon_top1(x, y, top1_norms(y), block_size),
                std::make_pair(1.0f, int64_t{0}));
    }
}

// The query is 2^15 e_0, and the caller gives the norm -2^30 to vectors 0 and
// 16. Vector 0 is -2^-16 e_0, so its distance is 2^30 - 2^30 + 1 = 1. Vector 16
// is 0, so its distance is 0. The kernel adds the two norms before it
// subtracts the dot products, as the default kernel does, so vector 16 wins.
TEST(DistancesDispatch, Top1BlasNeon_NormsAddedBeforeDotProduct) {
    SKIP_WITHOUT_ARM_NEON();
    auto y = top1_database();
    std::fill_n(y.begin(), kTop1Dim, 0.0f);
    std::fill_n(y.begin() + 16 * kTop1Dim, kTop1Dim, 0.0f);
    y[0] = -std::ldexp(1.0f, -16);
    auto y_norms = top1_norms(y);
    y_norms[0] = -std::ldexp(1.0f, 30);
    y_norms[16] = -std::ldexp(1.0f, 30);
    std::vector<float> x(kTop1Dim, 0.0f);
    x[0] = std::ldexp(1.0f, 15);

    for (size_t block_size : {1, 16, 1024}) {
        SCOPED_TRACE(testing::Message() << "block_size=" << block_size);
        EXPECT_EQ(
                neon_top1(x, y, y_norms, block_size),
                std::make_pair(0.0f, int64_t{16}));
    }
}

// The block sizes are larger than the matrices, and their product does not
// fit in size_t.
TEST(DistancesDispatch, Top1BlasNeon_BlockSizesLargerThanMatrices) {
    SKIP_WITHOUT_ARM_NEON();
    const auto y = top1_database();

    EXPECT_EQ(
            neon_top1_of_vector_0(y, top1_norms(y), size_t{1} << 32),
            std::make_pair(0.0f, int64_t{0}));
}

namespace {

double ref_extra_distance_f64(
        MetricType metric,
        const float* x,
        const float* y,
        size_t d) {
    switch (metric) {
        case METRIC_Canberra: {
            double acc = 0.0;
            for (size_t i = 0; i < d; ++i) {
                double xi = x[i], yi = y[i];
                double den = std::fabs(xi) + std::fabs(yi);
                if (den != 0.0) {
                    acc += std::fabs(xi - yi) / den;
                }
            }
            return acc;
        }
        case METRIC_BrayCurtis: {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < d; ++i) {
                double xi = x[i], yi = y[i];
                num += std::fabs(xi - yi);
                den += std::fabs(xi + yi);
            }
            return num / den;
        }
        case METRIC_JensenShannon: {
            constexpr double kLn2 = 0.693147180559945309417232121458176568;
            double acc = 0.0;
            for (size_t i = 0; i < d; ++i) {
                double xi = x[i], yi = y[i];
                double mi = 0.5 * (xi + yi);
                double kl1 = xi > 0.0
                        ? (yi == 0.0 ? xi * kLn2 : -xi * std::log(mi / xi))
                        : 0.0;
                double kl2 = yi > 0.0
                        ? (xi == 0.0 ? yi * kLn2 : -yi * std::log(mi / yi))
                        : 0.0;
                acc += kl1 + kl2;
            }
            return 0.5 * acc;
        }
        case METRIC_Jaccard: {
            double num = 0.0, den = 0.0;
            for (size_t i = 0; i < d; ++i) {
                double xi = x[i], yi = y[i];
                num += std::fmin(xi, yi);
                den += std::fmax(xi, yi);
            }
            return num / den;
        }
        default:
            return 0.0;
    }
}

std::vector<float> rand_nonneg_vec(size_t n, uint32_t seed, bool sparse) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u(0.0f, 2.0f);
    std::uniform_real_distribution<float> z(0.0f, 1.0f);
    std::vector<float> v(n);
    for (auto& x : v) {
        x = (sparse && z(rng) < 0.35f) ? 0.0f : u(rng);
    }
    return v;
}

} // namespace

TEST(DistancesDispatch, ExtraDistances_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    constexpr MetricType kMetrics[] = {
            METRIC_Canberra,
            METRIC_BrayCurtis,
            METRIC_JensenShannon,
            METRIC_Jaccard,
    };
    constexpr size_t nq = 3;
    constexpr size_t nb = 5;

    for (MetricType mt : kMetrics) {
        const bool nonneg =
                (mt == METRIC_JensenShannon || mt == METRIC_Jaccard);
        for (size_t d : kDims) {
            for (bool sparse : {false, true}) {
                auto xq = nonneg
                        ? rand_nonneg_vec(nq * d, 100u + d + sparse, sparse)
                        : rand_vec(nq * d, 100u + d + sparse);
                auto xb = nonneg
                        ? rand_nonneg_vec(nb * d, 200u + d + sparse, sparse)
                        : rand_vec(nb * d, 200u + d + sparse);
                if (sparse) {
                    if (!nonneg) {
                        for (size_t i = 0; i < xq.size(); i += 3) {
                            xq[i] = 0.0f;
                        }
                        for (size_t i = 0; i < xb.size(); i += 5) {
                            xb[i] = 0.0f;
                        }
                    }
                    if (mt == METRIC_BrayCurtis || mt == METRIC_Jaccard) {
                        for (size_t i = 0; i < nq; ++i) {
                            xq[i * d] = std::max(xq[i * d], 0.5f);
                        }
                        for (size_t j = 0; j < nb; ++j) {
                            xb[j * d] = std::max(xb[j * d], 0.25f);
                        }
                    }
                }

                std::vector<float> ref64(nq * nb);
                for (size_t i = 0; i < nq; ++i) {
                    for (size_t j = 0; j < nb; ++j) {
                        ref64[i * nb + j] =
                                static_cast<float>(ref_extra_distance_f64(
                                        mt,
                                        xq.data() + i * d,
                                        xb.data() + j * d,
                                        d));
                    }
                }

                const float tol = std::max(1e-5f, tol_for_d(d) * 2.0f);
                for (auto lv : levels) {
                    SIMDConfig::set_level(lv);
                    std::vector<float> dis(nq * nb, 0.0f);
                    pairwise_extra_distances(
                            d,
                            nq,
                            xq.data(),
                            nb,
                            xb.data(),
                            mt,
                            0.0f,
                            dis.data());
                    for (size_t k = 0; k < dis.size(); ++k) {
                        EXPECT_NEAR(ref64[k], dis[k], tol)
                                << "metric=" << static_cast<int>(mt)
                                << " level=" << static_cast<int>(lv)
                                << " d=" << d << " sparse=" << sparse
                                << " idx=" << k;
                    }
                }

                if (levels.size() > 1) {
                    check_floats_at_levels(
                            [&]() {
                                std::vector<float> dis(nq * nb, 0.0f);
                                pairwise_extra_distances(
                                        d,
                                        nq,
                                        xq.data(),
                                        nb,
                                        xb.data(),
                                        mt,
                                        0.0f,
                                        dis.data());
                                return dis;
                            },
                            levels,
                            tol);
                }
            }
        }
    }
}

TEST(DistancesDispatch, ExtraDistancesEdgeCases_AllLevels) {
    SIMDLevelGuard guard;
    const float tiny = std::nextafter(0.0f, 1.0f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();

    for (auto lv : available_levels()) {
        SIMDConfig::set_level(lv);
        SCOPED_TRACE(testing::Message() << "level=" << static_cast<int>(lv));

        // Canberra shared-zero denominator and subnormal divisor across SIMD
        // vector + tail lanes.
        {
            std::vector<float> x(19, 0.0f);
            std::vector<float> y(19, 0.0f);
            x[1] = -0.0f;
            y[1] = -0.0f;
            x[2] = tiny;
            x[5] = 1.0f;
            y[17] = 2.0f;
            float dis = -1.0f;
            pairwise_extra_distances(
                    x.size(),
                    1,
                    x.data(),
                    1,
                    y.data(),
                    METRIC_Canberra,
                    0.0f,
                    &dis);
            EXPECT_TRUE(std::isfinite(dis));
            EXPECT_FLOAT_EQ(3.0f, dis);
        }

        // Jensen-Shannon zero coordinates, subnormals, self-distance, NaN/Inf.
        {
            std::vector<float> x(19, 0.0f);
            std::vector<float> y(19, 0.0f);
            x[0] = tiny;
            x[1] = 1.0f;
            y[1] = 1.0f;
            x[9] = 0.25f;
            y[9] = 0.75f;
            x[18] = 0.5f;
            float dis = -1.0f;
            pairwise_extra_distances(
                    x.size(),
                    1,
                    x.data(),
                    1,
                    y.data(),
                    METRIC_JensenShannon,
                    0.0f,
                    &dis);
            EXPECT_TRUE(std::isfinite(dis));
            double expected = ref_extra_distance_f64(
                    METRIC_JensenShannon, x.data(), y.data(), x.size());
            EXPECT_NEAR(static_cast<float>(expected), dis, 1e-6f);

            float self_dis = -1.0f;
            pairwise_extra_distances(
                    x.size(),
                    1,
                    x.data(),
                    1,
                    x.data(),
                    METRIC_JensenShannon,
                    0.0f,
                    &self_dis);
            EXPECT_FLOAT_EQ(0.0f, self_dis);

            float a_nan = qnan, b_pos = 1.0f, b_zero = 0.0f, a_inf = pinf;
            float d_nan_pos = 0.0f, d_pos_nan = 0.0f;
            float d_nan_zero = -1.0f, d_zero_nan = -1.0f;
            float d_inf_pos = 0.0f, d_inf_zero = 0.0f;
            pairwise_extra_distances(
                    1,
                    1,
                    &a_nan,
                    1,
                    &b_pos,
                    METRIC_JensenShannon,
                    0.0f,
                    &d_nan_pos);
            pairwise_extra_distances(
                    1,
                    1,
                    &b_pos,
                    1,
                    &a_nan,
                    METRIC_JensenShannon,
                    0.0f,
                    &d_pos_nan);
            pairwise_extra_distances(
                    1,
                    1,
                    &a_nan,
                    1,
                    &b_zero,
                    METRIC_JensenShannon,
                    0.0f,
                    &d_nan_zero);
            pairwise_extra_distances(
                    1,
                    1,
                    &b_zero,
                    1,
                    &a_nan,
                    METRIC_JensenShannon,
                    0.0f,
                    &d_zero_nan);
            pairwise_extra_distances(
                    1,
                    1,
                    &a_inf,
                    1,
                    &b_pos,
                    METRIC_JensenShannon,
                    0.0f,
                    &d_inf_pos);
            pairwise_extra_distances(
                    1,
                    1,
                    &a_inf,
                    1,
                    &b_zero,
                    METRIC_JensenShannon,
                    0.0f,
                    &d_inf_zero);
            EXPECT_TRUE(std::isnan(d_nan_pos));
            EXPECT_TRUE(std::isnan(d_pos_nan));
            EXPECT_FLOAT_EQ(0.0f, d_nan_zero);
            EXPECT_FLOAT_EQ(0.0f, d_zero_nan);
            EXPECT_TRUE(std::isnan(d_inf_pos));
            EXPECT_TRUE(std::isinf(d_inf_zero) && d_inf_zero > 0.0f);
        }
    }
}

TEST(DistancesDispatch, ExtraDistancesIndexSearch_AllLevels) {
    SIMDLevelGuard guard;
    auto levels = available_levels();
    SKIP_IF_SINGLE_LEVEL(levels);

    constexpr size_t d = 33;
    constexpr size_t nb = 48;
    constexpr size_t nq = 4;
    constexpr size_t k = 5;
    auto xb = rand_nonneg_vec(nb * d, 701, false);
    auto xq = rand_nonneg_vec(nq * d, 702, false);
    for (float& v : xb) {
        v += 0.1f;
    }
    for (float& v : xq) {
        v += 0.1f;
    }

    for (MetricType mt :
         {METRIC_Canberra,
          METRIC_BrayCurtis,
          METRIC_JensenShannon,
          METRIC_Jaccard}) {
        IndexFlat flat(d, mt);
        flat.add(nb, xb.data());
        check_floats_at_levels(
                [&]() {
                    std::vector<float> D(nq * k);
                    std::vector<idx_t> I(nq * k);
                    flat.search(nq, xq.data(), k, D.data(), I.data());
                    return D;
                },
                levels,
                1e-4f);

        IndexFlat quantizer(d, METRIC_L2);
        IndexIVFFlat ivf(&quantizer, d, 4, mt);
        ivf.train(nb, xb.data());
        ivf.add(nb, xb.data());
        ivf.nprobe = 4;
        check_floats_at_levels(
                [&]() {
                    std::vector<float> D(nq * k);
                    std::vector<idx_t> I(nq * k);
                    ivf.search(nq, xq.data(), k, D.data(), I.data());
                    return D;
                },
                levels,
                1e-4f);
    }
}
