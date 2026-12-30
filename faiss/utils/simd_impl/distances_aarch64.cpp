/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/distances.h>
#include <faiss/utils/simd_impl/masked_sum.h>

#include <arm_neon.h>
#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/utils/simd_impl/exhaustive_L2sqr_blas_cmax.h>

#ifndef FINTEGER
#define FINTEGER long
#endif

extern "C" {

int sgemm_(
        const char* transa,
        const char* transb,
        FINTEGER* m,
        FINTEGER* n,
        FINTEGER* k,
        const float* alpha,
        const float* a,
        FINTEGER* lda,
        const float* b,
        FINTEGER* ldb,
        float* beta,
        float* c,
        FINTEGER* ldc);
}

#define THE_SIMD_LEVEL SIMDLevel::ARM_NEON
#include <faiss/utils/simd_impl/distances_autovec-inl.h>
// NOLINTNEXTLINE(facebook-hte-InlineHeader)
#include <faiss/utils/simd_impl/IVFFlatScanner-inl.h>

#include <faiss/utils/simd_impl/distances_simdlib256.h>

namespace faiss {

namespace {

struct NeonElementOpIP {
    static float op(float x, float y) {
        return x * y;
    }

    static float32x4_t op(float32x4_t x, float32x4_t y) {
        return vmulq_f32(x, y);
    }

    static float32x4_t merge(float32x4_t sum, float32x4_t x, float32x4_t y) {
        return vfmaq_f32(sum, x, y);
    }
};

struct NeonElementOpL2 {
    static float op(float x, float y) {
        const float tmp = x - y;
        return tmp * tmp;
    }

    static float32x4_t op(float32x4_t x, float32x4_t y) {
        const float32x4_t tmp = vsubq_f32(x, y);
        return vmulq_f32(tmp, tmp);
    }

    static float32x4_t merge(float32x4_t sum, float32x4_t x, float32x4_t y) {
        const float32x4_t diff = vsubq_f32(x, y);
        return vfmaq_f32(sum, diff, diff);
    }
};

template <class ElementOp>
void fvec_op_ny_neon_d1(float* dis, const float* x, const float* y, size_t ny) {
    const float x0s = x[0];
    const float32x4_t x0 = vdupq_n_f32(x0s);
    size_t i = 0;
    for (; i + 16 <= ny; i += 16) {
        vst1q_f32(dis + i, ElementOp::op(x0, vld1q_f32(y + i)));
        vst1q_f32(dis + i + 4, ElementOp::op(x0, vld1q_f32(y + i + 4)));
        vst1q_f32(dis + i + 8, ElementOp::op(x0, vld1q_f32(y + i + 8)));
        vst1q_f32(dis + i + 12, ElementOp::op(x0, vld1q_f32(y + i + 12)));
    }
    for (; i + 4 <= ny; i += 4) {
        vst1q_f32(dis + i, ElementOp::op(x0, vld1q_f32(y + i)));
    }
    for (; i < ny; i++) {
        dis[i] = ElementOp::op(x0s, y[i]);
    }
}

template <class ElementOp>
void fvec_op_ny_neon_d2(float* dis, const float* x, const float* y, size_t ny) {
    // {x0, x1, x0, x1}: one register covers two rows of y
    const float32x4_t x01 = vcombine_f32(vld1_f32(x), vld1_f32(x));
    size_t i = 0;
    for (; i + 4 <= ny; i += 4) {
        const float32x4_t a = ElementOp::op(x01, vld1q_f32(y));
        const float32x4_t b = ElementOp::op(x01, vld1q_f32(y + 4));
        vst1q_f32(dis + i, vpaddq_f32(a, b));
        y += 8;
    }
    for (; i < ny; i++) {
        dis[i] = ElementOp::op(x[0], y[0]) + ElementOp::op(x[1], y[1]);
        y += 2;
    }
}

/// d = 4 * NV: each row of y is NV registers, reduced to one register per
/// row and then across four rows so that four results leave in one store.
template <class ElementOp, size_t NV>
void fvec_op_ny_neon_d4n(
        float* dis,
        const float* x,
        const float* y,
        size_t ny) {
    constexpr size_t d = 4 * NV;
    float32x4_t xv[NV];
    for (size_t k = 0; k < NV; k++) {
        xv[k] = vld1q_f32(x + 4 * k);
    }
    auto row = [&](const float* yr) {
        float32x4_t acc = ElementOp::op(xv[0], vld1q_f32(yr));
        for (size_t k = 1; k < NV; k++) {
            acc = ElementOp::merge(acc, xv[k], vld1q_f32(yr + 4 * k));
        }
        return acc;
    };
    size_t i = 0;
    for (; i + 4 <= ny; i += 4) {
        vst1q_f32(
                dis + i,
                vpaddq_f32(
                        vpaddq_f32(row(y), row(y + d)),
                        vpaddq_f32(row(y + 2 * d), row(y + 3 * d))));
        y += 4 * d;
    }
    for (; i < ny; i++) {
        dis[i] = vaddvq_f32(row(y));
        y += d;
    }
}

template <float (*fvec_op)(const float*, const float*, size_t)>
void fvec_op_ny_rows(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    for (size_t i = 0; i < ny; i++) {
        dis[i] = fvec_op(x, y, d);
        y += d;
    }
}

template <
        class ElementOp,
        void (*fvec_op_ny)(float*, const float*, const float*, size_t, size_t)>
void fvec_op_ny_neon(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    switch (d) {
        case 1:
            fvec_op_ny_neon_d1<ElementOp>(dis, x, y, ny);
            return;
        case 2:
            fvec_op_ny_neon_d2<ElementOp>(dis, x, y, ny);
            return;
        case 4:
            fvec_op_ny_neon_d4n<ElementOp, 1>(dis, x, y, ny);
            return;
        case 8:
            fvec_op_ny_neon_d4n<ElementOp, 2>(dis, x, y, ny);
            return;
        case 12:
            fvec_op_ny_neon_d4n<ElementOp, 3>(dis, x, y, ny);
            return;
        case 16:
            fvec_op_ny_neon_d4n<ElementOp, 4>(dis, x, y, ny);
            return;
        default:
            fvec_op_ny(dis, x, y, d, ny);
    }
}

} // namespace

template <>
void fvec_madd<SIMDLevel::ARM_NEON>(
        size_t n,
        const float* a,
        float bf,
        const float* b,
        float* c) {
    const size_t n_simd = n - (n & 3);
    const float32x4_t bfv = vdupq_n_f32(bf);
    size_t i;
    for (i = 0; i < n_simd; i += 4) {
        const float32x4_t ai = vld1q_f32(a + i);
        const float32x4_t bi = vld1q_f32(b + i);
        const float32x4_t ci = vfmaq_f32(ai, bfv, bi);
        vst1q_f32(c + i, ci);
    }
    for (; i < n; ++i)
        c[i] = a[i] + bf * b[i];
}

template <>
float fvec_masked_sum<SIMDLevel::ARM_NEON>(
        const float* x,
        const uint8_t* bits,
        size_t d) {
    return masked_sum<SIMDLevel::ARM_NEON>(x, bits, d);
}

template <>
void fvec_L2sqr_ny_transposed<SIMDLevel::ARM_NEON>(
        float* dis,
        const float* x,
        const float* y,
        const float*,
        size_t d,
        size_t d_offset,
        size_t ny) {
    fvec_L2sqr_ny_transposed_simd<simd8float32_tpl<SL>>(
            dis, x, y, d, d_offset, ny);
}

template <>
bool fvec_L2sqr_ny_transposed_preferred<SIMDLevel::ARM_NEON>(size_t d) {
    // The row kernels of fvec_op_ny_neon are faster at d = 8, 12 and 16.
    return d <= 64 && d != 8 && d != 12 && d != 16;
}

template <>
void fvec_inner_products_ny<SIMDLevel::ARM_NEON>(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    fvec_op_ny_neon<
            NeonElementOpIP,
            fvec_op_ny_rows<fvec_inner_product<SIMDLevel::ARM_NEON>>>(
            dis, x, y, d, ny);
}

template <>
void fvec_L2sqr_ny<SIMDLevel::ARM_NEON>(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    fvec_op_ny_neon<NeonElementOpL2, fvec_L2sqr_ny_generic<SL>>(
            dis, x, y, d, ny);
}

template <>
size_t fvec_L2sqr_ny_nearest<SIMDLevel::ARM_NEON>(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    return fvec_L2sqr_ny_nearest_generic<SL>(distances_tmp_buffer, x, y, d, ny);
}

template <>
size_t fvec_L2sqr_ny_nearest_y_transposed<SIMDLevel::ARM_NEON>(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        const float*,
        size_t d,
        size_t d_offset,
        size_t ny) {
    return fvec_L2sqr_ny_nearest_y_transposed_simd<simd8float32_tpl<SL>>(
            distances_tmp_buffer, x, y, d, d_offset, ny);
}

template <>
int fvec_madd_and_argmin<SIMDLevel::ARM_NEON>(
        size_t n,
        const float* a,
        float bf,
        const float* b,
        float* c) {
    float32x4_t vminv = vdupq_n_f32(1e20);
    uint32x4_t iminv = vdupq_n_u32(static_cast<uint32_t>(-1));
    size_t i;
    {
        const size_t n_simd = n - (n & 3);
        const uint32_t iota[] = {0, 1, 2, 3};
        uint32x4_t iv = vld1q_u32(iota);
        const uint32x4_t incv = vdupq_n_u32(4);
        const float32x4_t bfv = vdupq_n_f32(bf);
        for (i = 0; i < n_simd; i += 4) {
            const float32x4_t ai = vld1q_f32(a + i);
            const float32x4_t bi = vld1q_f32(b + i);
            const float32x4_t ci = vfmaq_f32(ai, bfv, bi);
            vst1q_f32(c + i, ci);
            const uint32x4_t less_than = vcltq_f32(ci, vminv);
            vminv = vminq_f32(ci, vminv);
            iminv = vorrq_u32(
                    vandq_u32(less_than, iv),
                    vandq_u32(vmvnq_u32(less_than), iminv));
            iv = vaddq_u32(iv, incv);
        }
    }
    float vmin = vminvq_f32(vminv);
    uint32_t imin;
    {
        const float32x4_t vminy = vdupq_n_f32(vmin);
        const uint32x4_t equals = vceqq_f32(vminv, vminy);
        imin = vminvq_u32(vorrq_u32(
                vandq_u32(equals, iminv),
                vandq_u32(
                        vmvnq_u32(equals),
                        vdupq_n_u32(std::numeric_limits<uint32_t>::max()))));
    }
    for (; i < n; ++i) {
        c[i] = a[i] + bf * b[i];
        if (c[i] < vmin) {
            vmin = c[i];
            imin = static_cast<uint32_t>(i);
        }
    }
    return static_cast<int>(imin);
}

namespace {

// The distance between x_i and y_j, clamped at 0, because the expansion can
// round below 0 for identical vectors. The multiplication by 2 is exact, so
// the result is equal to ||x||^2 + ||y||^2 - 2 * ip of the default kernel.
inline float top1_distance(float ip, float y_norm, float x_norm) {
    return std::max(std::fma(ip, -2.0f, x_norm + y_norm), 0.0f);
}

// The nearest database vector of query i among database vectors [j0, j0 +
// count), from the dot products in ip_line. Four accumulators of 4 lanes track
// the minimum of every 16th vector, so the compare and select of consecutive
// vectors do not wait for each other. A lane takes a vector only if its
// distance is smaller, so a NaN distance never replaces a minimum, and the
// lower index wins between equal distances.
void nearest_in_block(
        const float* ip_line,
        const float* y_norms,
        size_t count,
        size_t j0,
        float x_norm,
        float& min_distance,
        int64_t& min_index) {
    constexpr size_t kAccumulators = 4;
    constexpr size_t kStep = 4 * kAccumulators;
    float32x4_t min_distances[kAccumulators];
    uint32x4_t min_indices[kAccumulators];
    uint32x4_t indices[kAccumulators];
    const uint32_t iota[4] = {0, 1, 2, 3};
    for (size_t k = 0; k < kAccumulators; k++) {
        min_distances[k] = vdupq_n_f32(std::numeric_limits<float>::infinity());
        min_indices[k] = vdupq_n_u32(0);
        indices[k] = vaddq_u32(
                vld1q_u32(iota), vdupq_n_u32(static_cast<uint32_t>(4 * k)));
    }
    const uint32x4_t step = vdupq_n_u32(static_cast<uint32_t>(kStep));
    const float32x4_t x_norms = vdupq_n_f32(x_norm);
    const float32x4_t zeros = vdupq_n_f32(0.0f);

    size_t j = 0;
    for (; j + kStep <= count; j += kStep) {
        for (size_t k = 0; k < kAccumulators; k++) {
            // top1_distance for 4 vectors
            const float32x4_t distances = vmaxq_f32(
                    vfmaq_n_f32(
                            vaddq_f32(x_norms, vld1q_f32(y_norms + j + 4 * k)),
                            vld1q_f32(ip_line + j + 4 * k),
                            -2.0f),
                    zeros);
            const uint32x4_t smaller = vcltq_f32(distances, min_distances[k]);
            min_distances[k] = vbslq_f32(smaller, distances, min_distances[k]);
            min_indices[k] = vbslq_u32(smaller, indices[k], min_indices[k]);
            indices[k] = vaddq_u32(indices[k], step);
        }
    }

    float lane_distances[kStep];
    uint32_t lane_indices[kStep];
    for (size_t k = 0; k < kAccumulators; k++) {
        vst1q_f32(lane_distances + 4 * k, min_distances[k]);
        vst1q_u32(lane_indices + 4 * k, min_indices[k]);
    }
    for (size_t l = 0; l < kStep; l++) {
        const int64_t index = lane_indices[l] + j0;
        if (min_distance > lane_distances[l] ||
            (min_distance == lane_distances[l] && min_index > index)) {
            min_distance = lane_distances[l];
            min_index = index;
        }
    }

    for (; j < count; j++) {
        const float distance = top1_distance(ip_line[j], y_norms[j], x_norm);
        if (min_distance > distance) {
            min_distance = distance;
            min_index = j + j0;
        }
    }
}

template <class QueryTiles>
void exhaustive_L2sqr_blas_cmax_neon(
        QueryTiles& queries,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms,
        size_t bs_x,
        size_t bs_y) {
    // BLAS does not like empty matrices
    if (nx == 0 || ny == 0) {
        return;
    }

    std::unique_ptr<float[]> ip_block(
            new float[std::min(bs_x, nx) * std::min(bs_y, ny)]);
    std::unique_ptr<float[]> x_norms(new float[nx]);
    std::unique_ptr<float[]> del2;

    queries.prepare_norms(nx, x_norms.get());

    if (!y_norms) {
        float* y_norms2 = new float[ny];
        del2.reset(y_norms2);
        fvec_norms_L2sqr(y_norms2, y, d, ny);
        y_norms = y_norms2;
    }

    for (size_t i0 = 0; i0 < nx; i0 += bs_x) {
        const size_t i1 = std::min(i0 + bs_x, nx);
        const float* xt = queries.tile(i0, i1, x_norms.get());

        res.begin_multiple(i0, i1);

        for (size_t j0 = 0; j0 < ny; j0 += bs_y) {
            const size_t j1 = std::min(j0 + bs_y, ny);
            {
                float one = 1, zero = 0;
                FINTEGER nyi = j1 - j0, nxi = i1 - i0, di = d;
                sgemm_("Transpose",
                       "Not transpose",
                       &nyi,
                       &nxi,
                       &di,
                       &one,
                       y + j0 * d,
                       &di,
                       xt,
                       &di,
                       &zero,
                       ip_block.get(),
                       &nyi);
            }
#pragma omp parallel for schedule(static) if ((i1 - i0) >= 16)
            for (int64_t i = static_cast<int64_t>(i0);
                 i < static_cast<int64_t>(i1);
                 i++) {
                const size_t count = j1 - j0;
                float min_distance = res.dis_tab[i];
                int64_t min_index = res.ids_tab[i];
                nearest_in_block(
                        ip_block.get() + (i - i0) * count,
                        y_norms + j0,
                        count,
                        j0,
                        x_norms[i],
                        min_distance,
                        min_index);
                res.add_result(i, min_distance, min_index);
            }
        }
        // Does nothing for SingleBestResultHandler, but
        // keeping the call for the consistency.
        res.end_multiple();
        InterruptCallback::check();
    }
}

} // namespace

template <>
void exhaustive_L2sqr_blas_cmax<SIMDLevel::ARM_NEON>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms,
        size_t query_block_size,
        size_t database_block_size) {
    Fp32QueryTiles queries{x, d};
    exhaustive_L2sqr_blas_cmax_neon(
            queries,
            y,
            d,
            nx,
            ny,
            res,
            y_norms,
            query_block_size,
            database_block_size);
}

template <>
void exhaustive_L2sqr_blas_cmax<SIMDLevel::ARM_NEON>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms) {
    exhaustive_L2sqr_blas_cmax<SIMDLevel::ARM_NEON>(
            x,
            y,
            d,
            nx,
            ny,
            res,
            y_norms,
            distance_compute_blas_query_bs,
            distance_compute_blas_database_bs);
}

template <>
void exhaustive_L2sqr_blas_cmax_fp16<SIMDLevel::ARM_NEON>(
        const uint16_t* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms) {
    Fp16QueryTiles queries(x, d, nx);
    exhaustive_L2sqr_blas_cmax_neon(
            queries,
            y,
            d,
            nx,
            ny,
            res,
            y_norms,
            distance_compute_blas_query_bs,
            distance_compute_blas_database_bs);
}

} // namespace faiss
