/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <faiss/impl/simd_dispatch.h>
#include <faiss/utils/distances.h>

static void fvec_inner_products_ny_ref(
        float* ip,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    for (size_t i = 0; i < ny; i++) {
        ip[i] = faiss::fvec_inner_product(x, y, d);
        y += d;
    }
}

static void fvec_L2sqr_ny_ref(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    for (size_t i = 0; i < ny; i++) {
        dis[i] = faiss::fvec_L2sqr(x, y, d);
        y += d;
    }
}

TEST(TestFvecL2sqrNy, D2) {
    // we're using int values in order to get 100% accurate
    // results with floats.
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> u(0, 32);

    // 1/2/4/8 hit the dedicated per-dimension kernels; the multiples of 4, 8
    // and 16 reach the `lanes1`..`lanes4` kernels on 128/256/512-bit SVE
    // respectively, and 3/5 fall through to the scalar tail. 7, 9, 40 and 96
    // have no dedicated kernel on any level. From 96, the x86, NEON and NONE
    // levels compute one distance at a time.
    for (const auto dim :
         {1, 2, 3, 4, 5, 7, 8, 9, 12, 16, 24, 32, 40, 48, 64, 96}) {
        std::vector<float> x(dim, 0);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = u(rng);
        }

        for (const auto nrows : {1, 2, 5, 10, 15, 20, 25}) {
            std::vector<float> y(nrows * dim);
            for (size_t i = 0; i < y.size(); i++) {
                y[i] = u(rng);
            }

            std::vector<float> distances(nrows, 0);
            faiss::fvec_L2sqr_ny(
                    distances.data(), x.data(), y.data(), dim, nrows);

            std::vector<float> distances_ref(nrows, 0);
            fvec_L2sqr_ny_ref(
                    distances_ref.data(), x.data(), y.data(), dim, nrows);

            ASSERT_EQ(distances, distances_ref)
                    << "Mismatching results for dim = " << dim
                    << ", nrows = " << nrows;
        }
    }
}

TEST(TestFvecInnerProductsNy, D2) {
    // we're using int values in order to get 100% accurate
    // results with floats.
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> u(0, 32);

    for (const auto dim : {2, 4, 8, 12}) {
        std::vector<float> x(dim, 0);
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = u(rng);
        }

        for (const auto nrows : {1, 2, 5, 10, 15, 20, 25}) {
            std::vector<float> y(nrows * dim);
            for (size_t i = 0; i < y.size(); i++) {
                y[i] = u(rng);
            }

            std::vector<float> distances(nrows, 0);
            faiss::fvec_inner_products_ny(
                    distances.data(), x.data(), y.data(), dim, nrows);

            std::vector<float> distances_ref(nrows, 0);
            fvec_inner_products_ny_ref(
                    distances_ref.data(), x.data(), y.data(), dim, nrows);

            ASSERT_EQ(distances, distances_ref)
                    << "Mismatching results for dim = " << dim
                    << ", nrows = " << nrows;
        }
    }
}

TEST(TestFvecL2sqr, distances_L2_squared_y_transposed) {
    // ints instead of floats for 100% accuracy
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> uniform(0, 32);

    // ny = 8/16/32 are exact multiples of the SVE vector length on 256/512/1024
    // bit implementations, so they leave no partial-predicate tail; 5 and 11
    // do. The kernel for any d scores blocks of 64 in chunks of 256, and reads
    // 8 rows of y per pass. 37 and 70 add vector and scalar tails, and 400
    // adds a second chunk of two blocks. d = 9, 10 and 40 need more than one
    // pass. d = 5, 7, 9, 10, 16 and 40 have no dedicated x86 kernel. With
    // d = 0, each distance is y_sqlen.
    for (const auto ny : {5, 8, 11, 16, 32, 37, 70, 400}) {
        for (const auto d : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 40}) {
            std::vector<float> x(d);
            float x_sqlen = 0;
            for (size_t i = 0; i < x.size(); i++) {
                x[i] = uniform(rng);
                x_sqlen += x[i] * x[i];
            }
            std::vector<float> y(d * ny);
            std::vector<float> y_sqlens(ny, 0);
            for (int i = 0; i < ny; i++) {
                for (int j = 0; j < d; j++) {
                    y[i + j * ny] = uniform(rng);
                    y_sqlens[i] += y[i + j * ny] * y[i + j * ny];
                }
            }

            std::vector<float> true_distances(ny, 0);
            for (int i = 0; i < ny; i++) {
                float dp = 0;
                for (int j = 0; j < d; j++) {
                    dp += x[j] * y[i + j * ny];
                }
                true_distances[i] = x_sqlen + y_sqlens[i] - 2 * dp;
            }

            std::vector<float> distances(ny, -1);
            faiss::fvec_L2sqr_ny_transposed(
                    distances.data(),
                    x.data(),
                    y.data(),
                    y_sqlens.data(),
                    d,
                    ny, // no need for special offset to test all lines of code
                    ny);

            ASSERT_EQ(distances, true_distances)
                    << "Mismatching fvec_L2sqr_ny_transposed results for d = "
                    << d << ", ny = " << ny;
        }
    }
}

TEST(TestFvecL2sqr, nearest_L2_squared_y_transposed) {
    // ints instead of floats for 100% accuracy
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> uniform(0, 32);

    // ny = 8/16/32 are exact multiples of the SVE vector length on 256/512/1024
    // bit implementations, so they leave no partial-predicate tail; 5 and 11
    // do. The kernel for any d scores blocks of 64 in chunks of 256, and reads
    // 8 rows of y per pass. 37 and 70 add vector and scalar tails, and 400
    // adds a second chunk of two blocks. d = 9, 10 and 40 need more than one
    // pass. d = 5, 7, 9, 10, 16 and 40 have no dedicated x86 kernel. With
    // d = 0, each distance is y_sqlen.
    for (const auto ny : {5, 8, 11, 16, 32, 37, 70, 400}) {
        for (const auto d : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 40}) {
            std::vector<float> x(d);
            float x_sqlen = 0;
            for (size_t i = 0; i < x.size(); i++) {
                x[i] = uniform(rng);
                x_sqlen += x[i] * x[i];
            }
            std::vector<float> y(d * ny);
            std::vector<float> y_sqlens(ny, 0);
            for (int i = 0; i < ny; i++) {
                for (int j = 0; j < d; j++) {
                    y[i + j * ny] = uniform(rng);
                    y_sqlens[i] += y[i + j * ny] * y[i + j * ny];
                }
            }

            std::vector<float> distances(ny, 0);
            for (int i = 0; i < ny; i++) {
                float dp = 0;
                for (int j = 0; j < d; j++) {
                    dp += x[j] * y[i + j * ny];
                }
                distances[i] = x_sqlen + y_sqlens[i] - 2 * dp;
            }
            const float min_dis =
                    *std::min_element(distances.begin(), distances.end());

            std::vector<float> buffer(ny);
            size_t nearest_idx = faiss::fvec_L2sqr_ny_nearest_y_transposed(
                    buffer.data(),
                    x.data(),
                    y.data(),
                    y_sqlens.data(),
                    d,
                    ny, // no need for special offset to test all lines of code
                    ny);

            // Several centroids can share the smallest distance, and the
            // kernels can return any of them.
            ASSERT_LT(nearest_idx, size_t(ny));
            ASSERT_EQ(distances[nearest_idx], min_dis)
                    << "Mismatching fvec_L2sqr_ny_nearest_y_transposed results for d = "
                    << d << ", ny = " << ny;
        }
    }
}

TEST(TestFvecL1, manhattan_distance) {
    // ints instead of floats for 100% accuracy
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> uniform(0, 32);

    // every n % 8 tail, plus 16 for a second full block
    for (const auto nrows : {8, 9, 10, 11, 12, 13, 14, 15, 16}) {
        std::vector<float> x(nrows);
        std::vector<float> y(nrows);
        float true_distance = 0;
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = uniform(rng);
            y[i] = uniform(rng);
            true_distance += std::abs(x[i] - y[i]);
        }

        auto distance = faiss::fvec_L1(x.data(), y.data(), x.size());

        ASSERT_EQ(distance, true_distance)
                << "Mismatching fvec_L1 results for nrows = " << nrows;
    }
}

TEST(TestFvecLinf, chebyshev_distance) {
    // ints instead of floats for 100% accuracy
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> uniform(0, 32);

    // every n % 8 tail, plus 16 for a second full block
    for (const auto nrows : {8, 9, 10, 11, 12, 13, 14, 15, 16}) {
        std::vector<float> x(nrows);
        std::vector<float> y(nrows);
        float true_distance = 0;
        for (size_t i = 0; i < x.size(); i++) {
            x[i] = uniform(rng);
            y[i] = uniform(rng);
            true_distance = std::max(true_distance, std::abs(x[i] - y[i]));
        }

        auto distance = faiss::fvec_Linf(x.data(), y.data(), x.size());

        ASSERT_EQ(distance, true_distance)
                << "Mismatching fvec_Linf results for nrows = " << nrows;
    }
}

TEST(TestFvecMadd, multiple_add) {
    // ints instead of floats for 100% accuracy
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> uniform(0, 32);

    // every n % 8 tail, plus 16 for a second full block
    for (const auto nrows : {8, 9, 10, 11, 12, 13, 14, 15, 16}) {
        std::vector<float> a(nrows);
        std::vector<float> b(nrows);
        const float bf = uniform(rng);
        std::vector<float> true_distances(nrows);
        for (size_t i = 0; i < a.size(); i++) {
            a[i] = uniform(rng);
            b[i] = uniform(rng);
            true_distances[i] = a[i] + bf * b[i];
        }

        std::vector<float> distances(nrows);
        faiss::fvec_madd(a.size(), a.data(), bf, b.data(), distances.data());

        ASSERT_EQ(distances, true_distances)
                << "Mismatching fvec_madd results for nrows = " << nrows;
    }
}

TEST(TestFvecMaskedSum, masked_sum) {
    // ints instead of floats for 100% accuracy
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> uniform(0, 32);

    // 0, 1 and 2 full 16-float blocks, each with a tail; the random bits past
    // d in the last byte must be ignored
    for (const size_t d : {7, 31, 33}) {
        std::vector<uint8_t> bits((d + 7) / 8);
        for (auto& b : bits) {
            b = rng();
        }
        std::vector<float> x(d);
        float expected = 0;
        for (size_t j = 0; j < d; j++) {
            x[j] = uniform(rng);
            if ((bits[j / 8] >> (j % 8)) & 1) {
                expected += x[j];
            }
        }

        const float actual = faiss::with_simd_level([&]<faiss::SIMDLevel SL>() {
            return faiss::fvec_masked_sum<
                    faiss::simd512_level_selector<SL>::value>(
                    x.data(), bits.data(), d);
        });
        ASSERT_EQ(actual, expected) << "d = " << d;
    }
}

TEST(TestFvecAdd, add_array) {
    // ints instead of floats for 100% accuracy
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> uniform(0, 32);

    for (const auto nrows : {1, 2, 5, 10, 15, 20, 25}) {
        std::vector<float> a(nrows);
        std::vector<float> b(nrows);
        std::vector<float> true_distances(nrows);
        for (size_t i = 0; i < a.size(); i++) {
            a[i] = uniform(rng);
            b[i] = uniform(rng);
            true_distances[i] = a[i] + b[i];
        }

        std::vector<float> distances(nrows);
        faiss::fvec_add(a.size(), a.data(), b.data(), distances.data());

        ASSERT_EQ(distances, true_distances)
                << "Mismatching array-array fvec_add results for nrows = "
                << nrows;
    }
}

TEST(TestFvecAdd, add_value) {
    // ints instead of floats for 100% accuracy
    std::default_random_engine rng(123);
    std::uniform_int_distribution<int32_t> uniform(0, 32);

    for (const auto nrows : {1, 2, 5, 10, 15, 20, 25}) {
        std::vector<float> a(nrows);
        const float b = uniform(rng);
        std::vector<float> true_distances(nrows);
        for (size_t i = 0; i < a.size(); i++) {
            a[i] = uniform(rng);
            true_distances[i] = a[i] + b;
        }

        std::vector<float> distances(nrows);
        faiss::fvec_add(a.size(), a.data(), b, distances.data());

        ASSERT_EQ(distances, true_distances)
                << "Mismatching array-value fvec_add results for nrows = "
                << nrows;
    }
}
