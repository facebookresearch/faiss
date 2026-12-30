/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <benchmark/benchmark.h>
#include <faiss/IndexRaBitQ.h>
#include <faiss/utils/AlignedTable.h>
#include <faiss/utils/rabitq_simd.h>
#include <faiss/utils/random.h>

#include <memory>
#include <vector>

namespace faiss {

const auto& randomData() {
    static auto data = [] {
        AlignedTable<uint8_t> x(10 << 20); // 10 MiB
        byte_rand(x.data(), x.size(), 456);
        return x;
    }();
    return data;
}

void bench_rabitq_generic(benchmark::State& state, auto distFn) {
    uint8_t qb = state.range(0);
    size_t d = state.range(1);
    size_t size = (d + 7) / 8;

    auto& x = randomData();
    AlignedTable<uint8_t> q(qb * size);
    byte_rand(q.data(), q.size(), 123);

    size_t n = x.size() / size;

    uint64_t sum = 0;
    size_t r = 0;
    for (auto _ : state) {
        ++r;
        for (size_t i = 0; i < n; ++i) {
            sum += distFn(q.data(), x.data() + i * size, size, qb);
        }
        benchmark::DoNotOptimize(sum);
    }
    state.SetItemsProcessed(n * r);
    state.SetBytesProcessed(r * x.size());
}

void bench_rabitq_sum(benchmark::State& state) {
    bench_rabitq_generic(
            state,
            [](const uint8_t*, const uint8_t* x, size_t size, size_t)
                    -> int64_t { return rabitq::popcount(x, size); });
}

void bench_rabitq_and_dot_product(benchmark::State& state) {
    bench_rabitq_generic(
            state,
            [](const uint8_t* q, const uint8_t* x, size_t size, size_t qb)
                    -> int64_t {
                return rabitq::bitwise_and_dot_product(q, x, size, qb);
            });
}

void bench_rabitq_xor_dot_product(benchmark::State& state) {
    bench_rabitq_generic(
            state,
            [](const uint8_t* q, const uint8_t* x, size_t size, size_t qb)
                    -> int64_t {
                return rabitq::bitwise_xor_dot_product(q, x, size, qb);
            });
}

void bench_rabitq_and_dot_product_with_sum(benchmark::State& state) {
    bench_rabitq_generic(
            state,
            [](const uint8_t* q, const uint8_t* x, size_t size, size_t qb)
                    -> int64_t {
                auto sum_q = rabitq::popcount(x, size);
                auto dp = rabitq::bitwise_and_dot_product(q, x, size, qb);
                // Synthetic operation using both inputs for benchmarking.
                return sum_q + dp;
            });
}

void bench_rabitq_and_dot_product_with_sum_fused(benchmark::State& state) {
    bench_rabitq_generic(
            state,
            [](const uint8_t* q, const uint8_t* x, size_t size, size_t qb)
                    -> int64_t {
                auto result = rabitq::bitwise_and_dot_product_with_popcount(
                        q, x, size, qb);
                // Synthetic operation using both inputs for benchmarking.
                return result.popcount + result.dot_product;
            });
}

template <SIMDLevel SL>
void bench_rabitq_rearrange_impl(benchmark::State& state) {
    size_t qb = state.range(0);
    size_t d = state.range(1);
    size_t offset = (d + 7) / 8;

    AlignedTable<uint8_t> rotated_qq(d);
    byte_rand(rotated_qq.data(), rotated_qq.size(), 10996);
    // codes are qb-bit values, one per dimension
    const uint8_t code_mask = static_cast<uint8_t>((1u << qb) - 1);
    for (size_t i = 0; i < d; i++) {
        rotated_qq[i] &= code_mask;
    }
    AlignedTable<uint8_t> out(offset * qb);

    for (auto _ : state) {
        rabitq::rearrange_bit_planes<SL>(rotated_qq.data(), d, qb, out.data());
        benchmark::DoNotOptimize(out.data());
    }
    state.SetItemsProcessed(state.iterations() * d);
}

void bench_rabitq_rearrange_scalar(benchmark::State& state) {
    bench_rabitq_rearrange_impl<SIMDLevel::NONE>(state);
}

#if defined(__x86_64__)
void bench_rabitq_rearrange_avx2(benchmark::State& state) {
    bench_rabitq_rearrange_impl<SIMDLevel::AVX2>(state);
}
#endif

// Full multi-bit distances, one code per call, as graph indexes compute them.
// The 16 codes and the query stay in L1.
void bench_rabitq_full_distance_impl(
        benchmark::State& state,
        bool int8_full_distance) {
    const size_t nb_bits = state.range(0);
    const size_t d = state.range(1);
    constexpr size_t n = 16;
    std::vector<float> x((n + 1) * d);
    float_randn(x.data(), x.size(), 789);
    IndexRaBitQ index(d, METRIC_L2, nb_bits);
    index.train(n, x.data());
    index.add(n, x.data());
    std::unique_ptr<FlatCodesDistanceComputer> dc(
            index.get_quantized_distance_computer(
                    4, false, int8_full_distance));
    auto& rabitq_dc = dynamic_cast<RaBitQDistanceComputer&>(*dc);
    rabitq_dc.set_query(x.data() + n * d);

    float sum = 0;
    for (auto _ : state) {
        for (size_t i = 0; i < n; i++) {
            sum += rabitq_dc.distance_to_code_full(
                    index.codes.data() + i * index.code_size);
        }
    }
    benchmark::DoNotOptimize(sum);
    state.SetItemsProcessed(state.iterations() * n);
}

void bench_rabitq_full_distance(benchmark::State& state) {
    bench_rabitq_full_distance_impl(state, false);
}

void bench_rabitq_full_distance_int8(benchmark::State& state) {
    bench_rabitq_full_distance_impl(state, true);
}

const std::vector<int64_t> qbs{1, 2, 4, 8};
const std::vector<int64_t> dims{64, 100, 256, 512, 1000, 1024, 3072};

BENCHMARK(bench_rabitq_sum)->ArgsProduct({{0}, dims})->ArgNames({"qb", "d"});
BENCHMARK(bench_rabitq_and_dot_product)
        ->ArgsProduct({qbs, dims})
        ->ArgNames({"qb", "d"});
BENCHMARK(bench_rabitq_xor_dot_product)
        ->ArgsProduct({qbs, dims})
        ->ArgNames({"qb", "d"});
BENCHMARK(bench_rabitq_and_dot_product_with_sum)
        ->ArgsProduct({qbs, dims})
        ->ArgNames({"qb", "d"});
BENCHMARK(bench_rabitq_and_dot_product_with_sum_fused)
        ->ArgsProduct({qbs, dims})
        ->ArgNames({"qb", "d"});
BENCHMARK(bench_rabitq_rearrange_scalar)
        ->ArgsProduct({qbs, dims})
        ->ArgNames({"qb", "d"});
#if defined(__x86_64__)
BENCHMARK(bench_rabitq_rearrange_avx2)
        ->ArgsProduct({qbs, dims})
        ->ArgNames({"qb", "d"});
#endif
BENCHMARK(bench_rabitq_full_distance)
        ->ArgsProduct({{2, 3, 4, 5, 6, 7, 8, 9}, {128, 960}})
        ->ArgNames({"nb_bits", "d"});
BENCHMARK(bench_rabitq_full_distance_int8)
        ->ArgsProduct({{2, 3, 4, 5, 6, 7, 8, 9}, {128, 960}})
        ->ArgNames({"nb_bits", "d"});
BENCHMARK_MAIN();

} // namespace faiss
