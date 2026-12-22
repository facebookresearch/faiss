/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Included only by avx2.cpp and avx512.cpp: the anonymous namespace gives each
// its own copy, compiled with its flags.

#include <faiss/impl/pipnn/simd_kernels.h>

#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>

namespace faiss {
namespace pipnn {
namespace {

constexpr float kInf = std::numeric_limits<float>::infinity();

/// Inserts (v, id) into k slots sorted by (dist, id) if it beats the last.
void topk_insert(float* D, int32_t* I, size_t k, float v, int32_t id) {
    auto less = [&](size_t p) { return v < D[p] || (v == D[p] && id < I[p]); };
    if (!less(k - 1)) {
        return;
    }
    size_t p = k - 1;
    for (; p > 0 && less(p - 1); p--) {
        D[p] = D[p - 1];
        I[p] = I[p - 1];
    }
    D[p] = v;
    I[p] = id;
}

/// Top-k slots of n points with thr[p] = the last slot of point p, the bar a
/// candidate must reach.
struct TopK {
    size_t k;
    float* D;
    int32_t* I;
    float* thr;

    TopK(size_t n, size_t k_in, float* D_in, int32_t* I_in, float* thr_in)
            : k(k_in), D(D_in), I(I_in), thr(thr_in) {
        for (size_t t = 0; t < n * k; t++) {
            D[t] = kInf;
            I[t] = kEmpty;
        }
        for (size_t p = 0; p < n; p++) {
            thr[p] = kInf;
        }
    }

    void insert(size_t p, float v, int32_t id) {
        topk_insert(D + p * k, I + p * k, k, v, id);
        thr[p] = D[p * k + k - 1];
    }
};

/// One thread's grow-only buffer. Not std::vector: its out-of-line members,
/// compiled with the per-level flags, could be kept by the linker for
/// baseline callers.
template <class T>
struct Scratch {
    std::unique_ptr<T[]> p;
    size_t cap = 0;

    T* get(size_t n) {
        if (n > cap) {
            p.reset(new T[n]);
            cap = n;
        }
        return p.get();
    }
};

} // namespace
} // namespace pipnn
} // namespace faiss
