/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// -*- c++ -*-

#include <faiss/utils/distances.h>
#include <faiss/utils/simd_impl/masked_sum.h>

#include <cmath>
#include <cstring>

#include <faiss/impl/simdlib/simdlib_dispatch.h>

#define THE_SIMD_LEVEL SIMDLevel::NONE
// NOLINTNEXTLINE(facebook-hte-InlineHeader)
#include <faiss/utils/simd_impl/distances_autovec-inl.h>

// This TU is the SIMDLevel::NONE build of the specializations that
// distances_simdlib256.h emits, so the include is required despite no symbol
// being named directly here.
// NOLINTNEXTLINE(facebook-hte-InlineHeader)
#include <faiss/utils/simd_impl/distances_simdlib256.h> // IWYU pragma: keep

namespace faiss {

/*******
Functions with SIMDLevel::NONE
*/

template <>
void fvec_madd<SIMDLevel::NONE>(
        size_t n,
        const float* a,
        float bf,
        const float* b,
        float* c) {
    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + bf * b[i];
    }
}

template <>
float fvec_masked_sum<SIMDLevel::NONE>(
        const float* x,
        const uint8_t* bits,
        size_t d) {
    return masked_sum<SIMDLevel::NONE>(x, bits, d);
}

// The sums of 64 centroids would take all 16 SSE registers of x86.
constexpr size_t kTransposedBlock = 32;

template <>
void fvec_L2sqr_ny_transposed<SIMDLevel::NONE>(
        float* dis,
        const float* x,
        const float* y,
        const float*,
        size_t d,
        size_t d_offset,
        size_t ny) {
    fvec_L2sqr_ny_transposed_simd<simd8float32_tpl<SL>, kTransposedBlock>(
            dis, x, y, d, d_offset, ny);
}

template <>
bool fvec_L2sqr_ny_transposed_preferred<SIMDLevel::NONE>(size_t) {
    return false;
}

template <>
void fvec_inner_products_ny<SIMDLevel::NONE>(
        float* ip,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
// BLAS slower for the use cases here
#if 0
{
    FINTEGER di = d;
    FINTEGER nyi = ny;
    float one = 1.0, zero = 0.0;
    FINTEGER onei = 1;
    sgemv_ ("T", &di, &nyi, &one, y, &di, x, &onei, &zero, ip, &onei);
}
#endif
    for (size_t i = 0; i < ny; i++) {
        ip[i] = fvec_inner_product(x, y, d);
        y += d;
    }
}

template <>
void fvec_L2sqr_ny<SIMDLevel::NONE>(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    fvec_L2sqr_ny_generic<SL>(dis, x, y, d, ny);
}

template <>
size_t fvec_L2sqr_ny_nearest<SIMDLevel::NONE>(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    return fvec_L2sqr_ny_nearest_generic<SL>(distances_tmp_buffer, x, y, d, ny);
}

template <>
size_t fvec_L2sqr_ny_nearest_y_transposed<SIMDLevel::NONE>(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        const float*,
        size_t d,
        size_t d_offset,
        size_t ny) {
    return fvec_L2sqr_ny_nearest_y_transposed_simd<
            simd8float32_tpl<SL>,
            kTransposedBlock>(distances_tmp_buffer, x, y, d, d_offset, ny);
}

template <>
int fvec_madd_and_argmin<SIMDLevel::NONE>(
        size_t n,
        const float* a,
        float bf,
        const float* b,
        float* c) {
    float vmin = 1e20;
    int imin = -1;

    for (size_t i = 0; i < n; i++) {
        c[i] = a[i] + bf * b[i];
        if (c[i] < vmin) {
            vmin = c[i];
            imin = i;
        }
    }
    return imin;
}

} // namespace faiss
