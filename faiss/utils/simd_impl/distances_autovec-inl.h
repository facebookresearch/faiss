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

/// dis[i] = |x|^2 + y_sqlen[i] - 2 <x, y_i> for i < ny, where component j
/// of y_i is y[j * d_offset + i]. V is a simdlib float vector with kLanes
/// lanes.
///
/// The results of one block of 64 centroids stay in registers while the loop
/// reads 8 rows of y. Between these passes, the partial sums of up to 256
/// centroids stay in a stack buffer. Thus each pass reads only 8 streams of y,
/// for any d.
template <class V, size_t kLanes>
void fvec_L2sqr_ny_transposed_simd(
        float* dis,
        const float* x,
        const float* y,
        const float* y_sqlen,
        size_t d,
        size_t d_offset,
        size_t ny) {
    constexpr size_t kBlock = 64;
    constexpr size_t kVecs = kBlock / kLanes;
    constexpr size_t kRowsPerPass = 8;
    constexpr size_t kChunk = 256;
    static_assert(kBlock % kLanes == 0 && kChunk % kBlock == 0);

    float x_sqlen = 0;
    for (size_t j = 0; j < d; j++) {
        x_sqlen += x[j] * x[j];
    }
    const V x_sqlen_v(x_sqlen);
    const V two(2.0f);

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
                        acc[b] = fmadd(xj, V(yj + b * kLanes), acc[b]);
                    }
                }
                for (size_t b = 0; b < kVecs; b++) {
                    if (j1 < d) {
                        acc[b].storeu(p + b * kLanes);
                    } else {
                        const V sqlen(y_sqlen + i + b * kLanes);
                        (x_sqlen_v + sqlen - two * acc[b])
                                .storeu(dis + i + b * kLanes);
                    }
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
            acc = fmadd(V(x[j]), V(y + j * d_offset + i0), acc);
        }
        (x_sqlen_v + V(y_sqlen + i0) - two * acc).storeu(dis + i0);
    }
    for (; i0 < ny; i0++) {
        float dp = 0;
        for (size_t j = 0; j < d; j++) {
            dp += x[j] * y[j * d_offset + i0];
        }
        dis[i0] = x_sqlen + y_sqlen[i0] - 2 * dp;
    }
}

/// Index of the first smallest of the ny distances that
/// fvec_L2sqr_ny_transposed_simd writes to distances_tmp_buffer, or 0 if no
/// distance is smaller than HUGE_VALF.
///
/// The first loop keeps one minimum for each of 16 lanes, so the compiler can
/// vectorize it without reordering any comparison. The second loop finds the
/// first distance equal to the minimum.
template <class V, size_t kLanes>
size_t fvec_L2sqr_ny_nearest_y_transposed_simd(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        const float* y_sqlen,
        size_t d,
        size_t d_offset,
        size_t ny) {
    fvec_L2sqr_ny_transposed_simd<V, kLanes>(
            distances_tmp_buffer, x, y, y_sqlen, d, d_offset, ny);
    const float* dis = distances_tmp_buffer;
    constexpr size_t kMinLanes = 16;
    float lane_min[kMinLanes];
    for (size_t k = 0; k < kMinLanes; k++) {
        lane_min[k] = HUGE_VALF;
    }
    size_t i = 0;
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

/// dis[i] = |x - y_i|^2 for ny contiguous y vectors. For d <= 64, it computes
/// four distances at a time. For a larger d, one distance at a time is faster
/// on some CPUs.
template <SIMDLevel L>
inline void fvec_L2sqr_ny_generic(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    size_t i = 0;
    for (; d <= 64 && i + 4 <= ny; i += 4) {
        fvec_L2sqr_batch_4<L>(
                x,
                y,
                y + d,
                y + 2 * d,
                y + 3 * d,
                d,
                dis[i],
                dis[i + 1],
                dis[i + 2],
                dis[i + 3]);
        y += 4 * d;
    }
    for (; i < ny; i++) {
        dis[i] = fvec_L2sqr<L>(x, y, d);
        y += d;
    }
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
        accu_num += fmin(x[i], y[i]);
        accu_den += fmax(x[i], y[i]);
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
