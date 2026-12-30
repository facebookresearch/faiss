/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cassert>

#include <faiss/utils/partitioning.h>

namespace faiss {
namespace {

// #define MICRO_BENCHMARK

uint64_t get_cy() {
#ifdef MICRO_BENCHMARK
    uint32_t high, low;
    asm volatile("rdtsc \n\t" : "=a"(low), "=d"(high));
    return ((uint64_t)high << 32) | (low);
#else
    return 0;
#endif
}

template <class C, auto Count, auto Compress>
uint16_t simd_partition_fuzzy_with_bounds(
        uint16_t* vals,
        typename C::TI* ids,
        size_t n,
        size_t q_min,
        size_t q_max,
        size_t* q_out,
        uint16_t min_val,
        uint16_t max_val) {
    if (q_min == 0) {
        if (q_out) {
            *q_out = 0;
        }
        return 0;
    }
    if (q_max >= n) {
        if (q_out) {
            *q_out = q_max;
        }
        return 0xffff;
    }
    if (min_val == max_val) {
        if (q_out) {
            *q_out = q_min;
        }
        return min_val;
    }

    const uint64_t t0 = get_cy();
    int lo = min_val;
    int hi = int(max_val) + 1;
    int thresh;
    size_t n_lt, n_eq;
    for (;;) {
        thresh = (lo + hi) / 2;
        Count(vals, n, thresh, n_lt, n_eq);
        if (n_lt <= q_max && n_lt + n_eq >= q_min) {
            break;
        }
        if (lo == thresh) {
            // No smaller interval remains. The cutoff is the lower endpoint.
            break;
        }
        if ((n_lt > q_max) == C::is_max) {
            hi = thresh;
        } else {
            lo = thresh;
        }
    }

    const size_t q = std::max(q_min, n_lt);
    assert(q <= q_max && q - n_lt <= n_eq);
    const uint64_t t1 = get_cy();
    [[maybe_unused]] const size_t wp = Compress(vals, ids, n, thresh, q - n_lt);
    assert(wp == q);
    if (q_out) {
        *q_out = q;
    }
    const uint64_t t2 = get_cy();
    partition_stats.bisect_cycles += t1 - t0;
    partition_stats.compress_cycles += t2 - t1;
    return thresh;
}

} // namespace
} // namespace faiss
