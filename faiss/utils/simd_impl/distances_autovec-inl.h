/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cmath>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/extra_distances.h>

#ifndef THE_SIMD_LEVEL
#error "THE_SIMD_LEVEL not defined"
#endif

namespace faiss {

constexpr faiss::SIMDLevel SL = THE_SIMD_LEVEL;
/******************************************************************
 * These functions are simple enough that the compile will do a good job
 * vectorizing them given the appropriate flags.
 ******************************************************************/

FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <>
float fvec_norm_L2sqr<SL>(const float* x, size_t d) {
    // the double in the _ref is suspected to be a typo. Some of the manual
    // implementations this replaces used float.
    float res = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (size_t i = 0; i != d; ++i) {
        res += x[i] * x[i];
    }

    return res;
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <>
float fvec_L2sqr<SL>(const float* x, const float* y, size_t d) {
    size_t i;
    float res = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (i = 0; i < d; i++) {
        const float tmp = x[i] - y[i];
        res += tmp * tmp;
    }
    return res;
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <>
float fvec_inner_product<SL>(const float* x, const float* y, size_t d) {
    float res = 0.F;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (size_t i = 0; i != d; ++i) {
        res += x[i] * y[i];
    }
    return res;
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <>
float fvec_L1<SL>(const float* x, const float* y, size_t d) {
    size_t i;
    float res = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (i = 0; i < d; i++) {
        const float tmp = x[i] - y[i];
        res += fabs(tmp);
    }
    return res;
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <>
float fvec_Linf<SL>(const float* x, const float* y, size_t d) {
    float res = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (size_t i = 0; i < d; i++) {
        res = fmax(res, fabs(x[i] - y[i]));
    }
    return res;
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <>
void fvec_inner_product_batch_4<SL>(
        const float* x,
        const float* y0,
        const float* y1,
        const float* y2,
        const float* y3,
        const size_t d,
        float& dis0,
        float& dis1,
        float& dis2,
        float& dis3) {
    float d0 = 0;
    float d1 = 0;
    float d2 = 0;
    float d3 = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (size_t i = 0; i < d; ++i) {
        d0 += x[i] * y0[i];
        d1 += x[i] * y1[i];
        d2 += x[i] * y2[i];
        d3 += x[i] * y3[i];
    }

    dis0 = d0;
    dis1 = d1;
    dis2 = d2;
    dis3 = d3;
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
template <>
void fvec_L2sqr_batch_4<SL>(
        const float* x,
        const float* y0,
        const float* y1,
        const float* y2,
        const float* y3,
        const size_t d,
        float& dis0,
        float& dis1,
        float& dis2,
        float& dis3) {
    float d0 = 0;
    float d1 = 0;
    float d2 = 0;
    float d3 = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (size_t i = 0; i < d; ++i) {
        const float q0 = x[i] - y0[i];
        const float q1 = x[i] - y1[i];
        const float q2 = x[i] - y2[i];
        const float q3 = x[i] - y3[i];
        d0 += q0 * q0;
        d1 += q1 * q1;
        d2 += q2 * q2;
        d3 += q3 * q3;
    }

    dis0 = d0;
    dis1 = d1;
    dis2 = d2;
    dis3 = d3;
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

/******************************************************************
 * Kernels for any d. Each compilation unit must instantiate them with its own
 * types: the simdlib float vector of SL, or SL itself. Then each set of
 * compiler flags gets its own symbol.
 ******************************************************************/

constexpr size_t transposed_l2_block_size = 64;

/// dis[i] = |x - y_i|^2, where component j of y_i is y[j * d_offset + i].
/// Computing |x|^2 + |y_i|^2 - 2 <x, y_i> instead would lose small distances
/// between large vectors, and could overflow when |x - y_i|^2 does not. V is a
/// simdlib float vector of SL, and kBlock floats must fit in the registers.
template <class V, size_t kBlock = transposed_l2_block_size>
void fvec_L2sqr_ny_transposed_simd(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t d_offset,
        size_t ny) {
    constexpr size_t kLanes = sizeof(V) / sizeof(float);
    constexpr size_t kVecs = kBlock / kLanes;
    // Partial sums of up to kChunk centroids stay in a stack buffer, so each
    // pass reads only kRowsPerPass rows of y.
    constexpr size_t kRowsPerPass = 8;
    constexpr size_t kChunk = 256;
    static_assert(kBlock % kLanes == 0 && kChunk % kBlock == 0);

    float partial[kChunk];
    size_t i0 = 0;
    while (ny - i0 >= kBlock) {
        const size_t i1 = i0 + std::min(kChunk, (ny - i0) / kBlock * kBlock);
        // The final pass writes dis, so it must run also when d == 0.
        size_t j0 = 0;
        do {
            const size_t j1 = std::min(d, j0 + kRowsPerPass);
            for (size_t i = i0; i < i1; i += kBlock) {
                float* p = partial + (i - i0);
                V acc[kVecs];
                for (size_t b = 0; b < kVecs; b++) {
                    if (j0 == 0) {
                        acc[b].clear();
                    } else {
                        acc[b].loadu(p + b * kLanes);
                    }
                }
                for (size_t j = j0; j < j1; j++) {
                    const V xj(x[j]);
                    const float* yj = y + j * d_offset + i;
                    for (size_t b = 0; b < kVecs; b++) {
                        const V diff = xj - V(yj + b * kLanes);
                        acc[b] = fmadd(diff, diff, acc[b]);
                    }
                }
                for (size_t b = 0; b < kVecs; b++) {
                    acc[b].storeu((j1 < d ? p : dis + i) + b * kLanes);
                }
            }
            j0 = j1;
        } while (j0 < d);
        i0 = i1;
    }
    for (; i0 + kLanes <= ny; i0 += kLanes) {
        V acc;
        acc.clear();
        for (size_t j = 0; j < d; j++) {
            const V diff = V(x[j]) - V(y + j * d_offset + i0);
            acc = fmadd(diff, diff, acc);
        }
        acc.storeu(dis + i0);
    }
    for (; i0 < ny; i0++) {
        float accu = 0;
        for (size_t j = 0; j < d; j++) {
            const float diff = x[j] - y[j * d_offset + i0];
            accu += diff * diff;
        }
        dis[i0] = accu;
    }
}

/// Index of the first smallest of the ny distances that
/// fvec_L2sqr_ny_transposed_simd writes to dis, or 0 if no distance is smaller
/// than HUGE_VALF.
template <class V, size_t kBlock = transposed_l2_block_size>
size_t fvec_L2sqr_ny_nearest_y_transposed_simd(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t d_offset,
        size_t ny) {
    fvec_L2sqr_ny_transposed_simd<V, kBlock>(dis, x, y, d, d_offset, ny);
    constexpr size_t kMinLanes = 16;
    float lane_min[kMinLanes];
    std::fill_n(lane_min, kMinLanes, HUGE_VALF);
    size_t i = 0;
    // One minimum per lane lets the compiler vectorize this loop without
    // reordering any comparison.
    for (; i + kMinLanes <= ny; i += kMinLanes) {
        for (size_t k = 0; k < kMinLanes; k++) {
            lane_min[k] = dis[i + k] < lane_min[k] ? dis[i + k] : lane_min[k];
        }
    }
    float min_dis = HUGE_VALF;
    for (size_t k = 0; k < kMinLanes; k++) {
        min_dis = lane_min[k] < min_dis ? lane_min[k] : min_dis;
    }
    for (; i < ny; i++) {
        min_dis = dis[i] < min_dis ? dis[i] : min_dis;
    }
    if (!(min_dis < HUGE_VALF)) {
        return 0;
    }
    size_t nearest_idx = 0;
    while (dis[nearest_idx] != min_dis) {
        nearest_idx++;
    }
    return nearest_idx;
}

/// dis[i] = fvec_L2sqr<L>(x, y_i, d) for ny contiguous y vectors. Callers rely
/// on this equality for each i and ny, so the rows are not computed in batches.
template <SIMDLevel L>
inline void fvec_L2sqr_ny_generic(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    for (size_t i = 0; i < ny; i++) {
        dis[i] = fvec_L2sqr<L>(x, y, d);
        y += d;
    }
}

template <SIMDLevel L>
size_t fvec_L2sqr_ny_nearest_generic(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    fvec_L2sqr_ny<L>(dis, x, y, d, ny);
    size_t nearest = 0;
    float min_dis = HUGE_VALF;
    for (size_t i = 0; i < ny; i++) {
        if (dis[i] < min_dis) {
            min_dis = dis[i];
            nearest = i;
        }
    }
    return nearest;
}

/******************************************************************
 * VectorDistance::operator() specializations — defined out-of-class
 * so that SIMD compilation units produce externally-linkable symbols.
 ******************************************************************/

template <>
float VectorDistance<METRIC_L2, SL>::operator()(const float* x, const float* y)
        const {
    return fvec_L2sqr<SL>(x, y, this->d);
}

template <>
float VectorDistance<METRIC_INNER_PRODUCT, SL>::operator()(
        const float* x,
        const float* y) const {
    return fvec_inner_product<SL>(x, y, this->d);
}

template <>
float VectorDistance<METRIC_L1, SL>::operator()(const float* x, const float* y)
        const {
    return fvec_L1<SL>(x, y, this->d);
}

template <>
float VectorDistance<METRIC_Linf, SL>::operator()(
        const float* x,
        const float* y) const {
    return fvec_Linf<SL>(x, y, this->d);
}

template <>
float VectorDistance<METRIC_Lp, SL>::operator()(const float* x, const float* y)
        const {
    float accu = 0;
    for (size_t i = 0; i < this->d; i++) {
        float diff = fabs(x[i] - y[i]);
        accu += powf(diff, this->metric_arg);
    }
    return accu;
}

template <>
float VectorDistance<METRIC_Canberra, SL>::operator()(
        const float* x,
        const float* y) const {
    float accu = 0;
    for (size_t i = 0; i < this->d; i++) {
        float xi = x[i], yi = y[i];
        float denominator = fabs(xi) + fabs(yi);
        if (denominator != 0.0f) {
            accu += fabs(xi - yi) / denominator;
        }
    }
    return accu;
}

template <>
float VectorDistance<METRIC_BrayCurtis, SL>::operator()(
        const float* x,
        const float* y) const {
    float accu_num = 0, accu_den = 0;
    for (size_t i = 0; i < this->d; i++) {
        float xi = x[i], yi = y[i];
        accu_num += fabs(xi - yi);
        accu_den += fabs(xi + yi);
    }
    return accu_num / accu_den;
}

template <>
float VectorDistance<METRIC_JensenShannon, SL>::operator()(
        const float* x,
        const float* y) const {
    constexpr float kLn2 = 0.6931471805599453f;
    float accu = 0;
    for (size_t i = 0; i < this->d; i++) {
        float xi = x[i], yi = y[i];
        float mi = 0.5 * (xi + yi);
        float kl1 = xi > 0 ? (yi == 0 ? xi * kLn2 : -xi * log(mi / xi)) : 0.0f;
        float kl2 = yi > 0 ? (xi == 0 ? yi * kLn2 : -yi * log(mi / yi)) : 0.0f;
        accu += kl1 + kl2;
    }
    return 0.5 * accu;
}

template <>
float VectorDistance<METRIC_Jaccard, SL>::operator()(
        const float* x,
        const float* y) const {
    float accu_num = 0, accu_den = 0;
    for (size_t i = 0; i < this->d; i++) {
        // not fmin and fmax, which can be library calls
        accu_num += x[i] < y[i] ? x[i] : y[i];
        accu_den += x[i] < y[i] ? y[i] : x[i];
    }
    return accu_num / accu_den;
}

template <>
float VectorDistance<METRIC_NaNEuclidean, SL>::operator()(
        const float* x,
        const float* y) const {
    float accu = 0;
    size_t present = 0;
    for (size_t i = 0; i < this->d; i++) {
        if (!std::isnan(x[i]) && !std::isnan(y[i])) {
            float diff = x[i] - y[i];
            accu += diff * diff;
            present++;
        }
    }
    if (present == 0) {
        return NAN;
    }
    return float(this->d) / float(present) * accu;
}

template <>
float VectorDistance<METRIC_GOWER, SL>::operator()(
        const float* x,
        const float* y) const {
    float accu = 0;
    size_t valid_dims = 0;

    for (size_t i = 0; i < this->d; i++) {
        if (std::isnan(x[i]) || std::isnan(y[i])) {
            continue;
        }

        if (x[i] >= 0 && y[i] >= 0) {
            if (x[i] > 1 || y[i] > 1) {
                return std::numeric_limits<float>::quiet_NaN();
            }
            accu += fabs(x[i] - y[i]);
        } else if (x[i] < 0 && y[i] < 0) {
            accu += float(int(x[i] != y[i]));
        } else {
            return std::numeric_limits<float>::quiet_NaN();
        }
        valid_dims++;
    }

    if (valid_dims == 0) {
        return std::numeric_limits<float>::quiet_NaN();
    }
    return accu / valid_dims;
}

} // namespace faiss
