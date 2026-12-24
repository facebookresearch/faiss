/*
 * Portions Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Portions Copyright 2026 Arm Limited and/or its affiliates
 * <open-source-office@arm.com>
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/distances.h>

#include <algorithm>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <type_traits>
#include <vector>

#include <omp.h>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ResultHandler.h>

#include <faiss/impl/simd_dispatch.h>
#include <faiss/utils/distances_dispatch.h>
#include <faiss/utils/distances_fused/distances_fused.h>
#include <faiss/utils/prefetch.h>
#include <faiss/utils/simd_impl/exhaustive_L2sqr_blas_cmax.h>
#include <faiss/utils/utils.h>

#ifndef FINTEGER
#define FINTEGER long
#endif

extern "C" {

/* declare BLAS functions, see http://www.netlib.org/clapack/cblas/ */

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

namespace faiss {

/***************************************************************************
 * Public API dispatch wrappers
 ***************************************************************************/

float fvec_L1(const float* x, const float* y, size_t d) {
    return fvec_L1_dispatch(x, y, d);
}

float fvec_Linf(const float* x, const float* y, size_t d) {
    return fvec_Linf_dispatch(x, y, d);
}

float fvec_norm_L2sqr(const float* x, size_t d) {
    return fvec_norm_L2sqr_dispatch(x, d);
}

float fvec_L2sqr(const float* x, const float* y, size_t d) {
    return fvec_L2sqr_dispatch(x, y, d);
}

float fvec_inner_product(const float* x, const float* y, size_t d) {
    return fvec_inner_product_dispatch(x, y, d);
}

void fvec_inner_product_batch_4(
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
    fvec_inner_product_batch_4_dispatch(
            x, y0, y1, y2, y3, d, dis0, dis1, dis2, dis3);
}

void fvec_L2sqr_batch_4(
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
    fvec_L2sqr_batch_4_dispatch(x, y0, y1, y2, y3, d, dis0, dis1, dis2, dis3);
}

void fvec_L2sqr_ny_transposed(
        float* dis,
        const float* x,
        const float* y,
        const float* y_sqlen,
        size_t d,
        size_t d_offset,
        size_t ny) {
    fvec_L2sqr_ny_transposed_dispatch(dis, x, y, y_sqlen, d, d_offset, ny);
}

void fvec_inner_products_ny(
        float* ip,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    fvec_inner_products_ny_dispatch(ip, x, y, d, ny);
}

void fvec_L2sqr_ny(
        float* dis,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    fvec_L2sqr_ny_dispatch(dis, x, y, d, ny);
}

size_t fvec_L2sqr_ny_nearest(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        size_t d,
        size_t ny) {
    return fvec_L2sqr_ny_nearest_dispatch(distances_tmp_buffer, x, y, d, ny);
}

size_t fvec_L2sqr_ny_nearest_y_transposed(
        float* distances_tmp_buffer,
        const float* x,
        const float* y,
        const float* y_sqlen,
        size_t d,
        size_t d_offset,
        size_t ny) {
    return fvec_L2sqr_ny_nearest_y_transposed_dispatch(
            distances_tmp_buffer, x, y, y_sqlen, d, d_offset, ny);
}

void fvec_madd(size_t n, const float* a, float bf, const float* b, float* c) {
    fvec_madd_dispatch(n, a, bf, b, c);
}

int fvec_madd_and_argmin(
        size_t n,
        const float* a,
        float bf,
        const float* b,
        float* c) {
    return fvec_madd_and_argmin_dispatch(n, a, bf, b, c);
}

void fvec_sub(size_t d, const float* a, const float* b, float* c) {
    fvec_sub_dispatch(d, a, b, c);
}

void fvec_add(size_t d, const float* a, const float* b, float* c) {
    fvec_add_dispatch(d, a, b, c);
}

void fvec_add(size_t d, const float* a, float b, float* c) {
    fvec_add_scalar_dispatch(d, a, b, c);
}

void compute_PQ_dis_tables_dsub2(
        size_t d,
        size_t ksub,
        const float* all_centroids,
        size_t nx,
        const float* x,
        bool is_inner_product,
        float* dis_tables) {
    compute_PQ_dis_tables_dsub2_dispatch(
            d, ksub, all_centroids, nx, x, is_inner_product, dis_tables);
}

/***************************************************************************
 * Matrix/vector ops
 ***************************************************************************/

/* Compute the L2 norm of a set of nx vectors */
void fvec_norms_L2(
        float* __restrict nr,
        const float* __restrict x,
        size_t d,
        size_t nx) {
    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for if (nx > 10000)
        for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
            nr[i] = sqrtf(fvec_norm_L2sqr<SL>(x + i * d, d));
        }
    });
}

void fvec_norms_L2sqr(
        float* __restrict nr,
        const float* __restrict x,
        size_t d,
        size_t nx) {
    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for if (nx > 10000)
        for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
            nr[i] = fvec_norm_L2sqr<SL>(x + i * d, d);
        }
    });
}

// The following is a workaround to a problem
// in OpenMP in fbcode. The crash occurs
// inside OMP when IndexIVFSpectralHash::set_query()
// calls fvec_renorm_L2. set_query() is always
// calling this function with nx == 1, so even
// the omp version should run single threaded,
// as per the if condition of the omp pragma.
// Instead, the omp version crashes inside OMP.
// The workaround below is explicitly branching
// off to a codepath without omp.

void fvec_renorm_L2_noomp(size_t d, size_t nx, float* __restrict x) {
    with_simd_level([&]<SIMDLevel SL>() {
        for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
            float* __restrict xi = x + i * d;
            float nr = fvec_norm_L2sqr<SL>(xi, d);
            if (nr > 0) {
                const float inv_nr = 1.0 / sqrtf(nr);
                for (size_t j = 0; j < d; j++) {
                    xi[j] *= inv_nr;
                }
            }
        }
    });
}

void fvec_renorm_L2_omp(size_t d, size_t nx, float* __restrict x) {
    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for if (nx > 10000)
        for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
            float* __restrict xi = x + i * d;
            float nr = fvec_norm_L2sqr<SL>(xi, d);
            if (nr > 0) {
                const float inv_nr = 1.0 / sqrtf(nr);
                for (size_t j = 0; j < d; j++) {
                    xi[j] *= inv_nr;
                }
            }
        }
    });
}

void fvec_renorm_L2(size_t d, size_t nx, float* __restrict x) {
    if (nx <= 10000) {
        fvec_renorm_L2_noomp(d, nx, x);
    } else {
        fvec_renorm_L2_omp(d, nx, x);
    }
}

/***************************************************************************
 * KNN functions
 ***************************************************************************/

namespace {

/* Find the nearest neighbors for nx queries in a set of ny vectors */
template <class BlockResultHandler>
void exhaustive_inner_product_seq(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res) {
    using SingleResultHandler =
            typename BlockResultHandler::SingleResultHandler;

    if (nx == 0) {
        return;
    }

    [[maybe_unused]] int nt = std::min(int(nx), omp_get_max_threads());

#pragma omp parallel num_threads(nt)
    {
        SingleResultHandler resi(res);
        with_simd_level([&]<SIMDLevel SL>() {
#pragma omp for
            for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
                const float* x_i = x + i * d;
                const float* y_j = y;

                resi.begin(i);

                for (size_t j = 0; j < ny; j++, y_j += d) {
                    if (!res.is_in_selection(j)) {
                        continue;
                    }
                    float ip = fvec_inner_product<SL>(x_i, y_j, d);
                    resi.add_result(ip, j);
                }
                resi.end();
            }
        });
    }
}

template <class BlockResultHandler>
void exhaustive_L2sqr_seq(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res) {
    using SingleResultHandler =
            typename BlockResultHandler::SingleResultHandler;

    if (nx == 0) {
        return;
    }

    [[maybe_unused]] int nt = std::min(int(nx), omp_get_max_threads());

#pragma omp parallel num_threads(nt)
    {
        SingleResultHandler resi(res);
        with_simd_level([&]<SIMDLevel SL>() {
#pragma omp for
            for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
                const float* x_i = x + i * d;
                const float* y_j = y;
                resi.begin(i);
                for (size_t j = 0; j < ny; j++, y_j += d) {
                    if (!res.is_in_selection(j)) {
                        continue;
                    }
                    float disij = fvec_L2sqr<SL>(x_i, y_j, d);
                    resi.add_result(disij, j);
                }
                resi.end();
            }
        });
    }
}

/** Find the nearest neighbors for nx queries (see Fp32QueryTiles) in a set
 * of ny vectors */
template <class BlockResultHandler, class QueryTiles>
void exhaustive_inner_product_blas_tiles(
        QueryTiles& queries,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res) {
    // BLAS does not like empty matrices
    if (nx == 0 || ny == 0) {
        return;
    }

    /* block sizes */
    const size_t bs_x = distance_compute_blas_query_bs;
    const size_t bs_y = distance_compute_blas_database_bs;
    std::unique_ptr<float[]> ip_block(
            new float[std::min(bs_x, nx) * std::min(bs_y, ny)]);

    for (size_t i0 = 0; i0 < nx; i0 += bs_x) {
        size_t i1 = i0 + bs_x;
        if (i1 > nx) {
            i1 = nx;
        }

        const float* xt = queries.tile(i0, i1, nullptr);

        res.begin_multiple(i0, i1);

        for (size_t j0 = 0; j0 < ny; j0 += bs_y) {
            size_t j1 = j0 + bs_y;
            if (j1 > ny) {
                j1 = ny;
            }
            /* compute the actual dot products */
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

            res.add_results(j0, j1, ip_block.get());
        }
        res.end_multiple();
        InterruptCallback::check();
    }
}

// distance correction is an operator that can be applied to transform
// the distances
template <class BlockResultHandler, class QueryTiles>
void exhaustive_L2sqr_blas_tiles(
        QueryTiles& queries,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res,
        const float* y_norms = nullptr,
        size_t bs_x = distance_compute_blas_query_bs,
        size_t bs_y = distance_compute_blas_database_bs) {
    // BLAS does not like empty matrices
    if (nx == 0 || ny == 0) {
        return;
    }

    [[maybe_unused]] constexpr bool parallel_distances = std::is_same_v<
            BlockResultHandler,
            Top2BlockResultHandler<CMax<float, int64_t>>>;
    // const size_t bs_x = 16, bs_y = 16;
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
        size_t i1 = i0 + bs_x;
        if (i1 > nx) {
            i1 = nx;
        }

        const float* xt = queries.tile(i0, i1, x_norms.get());

        res.begin_multiple(i0, i1);

        for (size_t j0 = 0; j0 < ny; j0 += bs_y) {
            size_t j1 = j0 + bs_y;
            if (j1 > ny) {
                j1 = ny;
            }
            /* compute the actual dot products */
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
            // The top-2 handler is too cheap to hide this pass: share it.
#pragma omp parallel for if (parallel_distances && i1 - i0 >= 16)
            for (int64_t i = i0; i < static_cast<int64_t>(i1); i++) {
                float* ip_line = ip_block.get() + (i - i0) * (j1 - j0);

                for (size_t j = j0; j < j1; j++) {
                    float ip = *ip_line;
                    float dis = x_norms[i] + y_norms[j] - 2 * ip;

                    if (!res.is_in_selection(j)) {
                        dis = HUGE_VALF;
                    }
                    // negative values can occur for identical vectors
                    // due to roundoff errors
                    if (dis < 0) {
                        dis = 0;
                    }

                    *ip_line = dis;
                    ip_line++;
                }
            }
            res.add_results(j0, j1, ip_block.get());
        }
        res.end_multiple();
        InterruptCallback::check();
    }
}

template <class BlockResultHandler>
void exhaustive_inner_product_blas(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res) {
    Fp32QueryTiles queries{x, d};
    exhaustive_inner_product_blas_tiles(queries, y, d, nx, ny, res);
}

template <class BlockResultHandler>
void exhaustive_L2sqr_blas_default_impl(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res,
        const float* y_norms = nullptr,
        size_t bs_x = distance_compute_blas_query_bs,
        size_t bs_y = distance_compute_blas_database_bs) {
    Fp32QueryTiles queries{x, d};
    exhaustive_L2sqr_blas_tiles(
            queries, y, d, nx, ny, res, y_norms, bs_x, bs_y);
}

template <class BlockResultHandler>
void exhaustive_L2sqr_blas(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res,
        const float* y_norms = nullptr,
        size_t bs_x = distance_compute_blas_query_bs,
        size_t bs_y = distance_compute_blas_database_bs) {
    exhaustive_L2sqr_blas_default_impl(
            x, y, d, nx, ny, res, y_norms, bs_x, bs_y);
}

} // anonymous namespace

namespace {

// an override if only a single closest point is needed
template <>
void exhaustive_L2sqr_blas<Top1BlockResultHandler<CMax<float, int64_t>>>(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms,
        size_t bs_x,
        size_t bs_y) {
    // use a faster fused kernel if available
    if (exhaustive_L2sqr_fused_cmax(x, y, d, nx, ny, res, y_norms)) {
        return;
    }

    with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_SVE>(
            [&]<SIMDLevel SL>() {
                if constexpr (
                        SL == SIMDLevel::AVX2 || SL == SIMDLevel::AVX512 ||
                        SL == SIMDLevel::ARM_NEON || SL == SIMDLevel::ARM_SVE) {
                    exhaustive_L2sqr_blas_cmax<SL>(
                            x, y, d, nx, ny, res, y_norms, bs_x, bs_y);
                } else {
                    exhaustive_L2sqr_blas_default_impl<
                            Top1BlockResultHandler<CMax<float, int64_t>>>(
                            x, y, d, nx, ny, res, y_norms, bs_x, bs_y);
                }
            });
}

/// exhaustive_L2sqr_blas for packed IEEE binary16 queries
template <class BlockResultHandler>
void exhaustive_L2sqr_blas_fp16(
        const uint16_t* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        BlockResultHandler& res,
        const float* y_norms) {
    Fp16QueryTiles queries(x, d, nx);
    exhaustive_L2sqr_blas_tiles(queries, y, d, nx, ny, res, y_norms);
}

template <>
void exhaustive_L2sqr_blas_fp16<Top1BlockResultHandler<CMax<float, int64_t>>>(
        const uint16_t* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        Top1BlockResultHandler<CMax<float, int64_t>>& res,
        const float* y_norms) {
    with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_SVE>(
            [&]<SIMDLevel SL>() {
                if constexpr (
                        SL == SIMDLevel::AVX2 || SL == SIMDLevel::AVX512 ||
                        SL == SIMDLevel::ARM_NEON || SL == SIMDLevel::ARM_SVE) {
                    exhaustive_L2sqr_blas_cmax_fp16<SL>(
                            x, y, d, nx, ny, res, y_norms);
                } else {
                    Fp16QueryTiles queries(x, d, nx);
                    exhaustive_L2sqr_blas_tiles(
                            queries, y, d, nx, ny, res, y_norms);
                }
            });
}

// BLAS is faster for the small query slices that each OpenMP worker of
// IndexIVF::search passes to the quantizer, when the total work is large.
// Measured on Neoverse-V2 with ArmPL and on Neoverse-V3 with OpenBLAS,
// both on Linux. The rule applies to all GCC and Clang aarch64 builds.
bool should_use_blas(size_t nx, [[maybe_unused]] size_t ny, size_t d) {
#ifdef __aarch64__
    if (omp_in_parallel() && d >= 64 && nx >= 4 &&
        nx * d * ny >=
                static_cast<size_t>(distance_compute_blas_threshold) * 32) {
        return true;
    }
#endif
    return nx * d >= static_cast<size_t>(distance_compute_blas_threshold);
}

struct Run_search_inner_product {
    using T = void;
    template <class BlockResultHandler>
    void f(BlockResultHandler& res,
           const float* x,
           const float* y,
           size_t d,
           size_t nx,
           size_t ny) {
        // ny == 0 goes to the sequential path: it guards only on nx, so its
        // per-query begin()/end() still runs and each handler writes its own
        // neutral distance and -1 label. The BLAS path instead returns early
        // on ny == 0, before the handler is initialized.
        if (res.sel || ny == 0 || !should_use_blas(nx, ny, d)) {
            exhaustive_inner_product_seq(x, y, d, nx, ny, res);
        } else {
            exhaustive_inner_product_blas(x, y, d, nx, ny, res);
        }
    }
};

struct Run_search_L2sqr {
    using T = void;
    template <class BlockResultHandler>
    void f(BlockResultHandler& res,
           const float* x,
           const float* y,
           size_t d,
           size_t nx,
           size_t ny,
           const float* y_norm2) {
        // See the note on ny == 0 in Run_search_inner_product.
        if (res.sel || ny == 0 || !should_use_blas(nx, ny, d)) {
            exhaustive_L2sqr_seq(x, y, d, nx, ny, res);
        } else {
            exhaustive_L2sqr_blas(x, y, d, nx, ny, res, y_norm2);
        }
    }
};

// Supplied score norms are authoritative: use norm expansion even for a
// small query. Keep the same BLAS/fused/SIMD result handlers as knn_L2sqr.
struct Run_search_L2sqr_with_norms {
    using T = void;
    template <class BlockResultHandler>
    void f(BlockResultHandler& res,
           const float* x,
           const float* y,
           size_t d,
           size_t nx,
           size_t ny,
           const float* y_norm2,
           size_t bs_x,
           size_t bs_y) {
        // Initialize each handler's neutral distance/-1 outputs for ny == 0.
        if (ny == 0) {
            exhaustive_L2sqr_seq(x, y, d, nx, ny, res);
        } else {
            exhaustive_L2sqr_blas(x, y, d, nx, ny, res, y_norm2, bs_x, bs_y);
        }
    }
};

// fp16 consumers only run the BLAS kernels, see use_fp16_blas_kernels
struct Run_search_inner_product_fp16 {
    using T = void;
    template <class BlockResultHandler>
    void f(BlockResultHandler& res,
           const uint16_t* x,
           const float* y,
           size_t d,
           size_t nx,
           size_t ny) {
        Fp16QueryTiles queries(x, d, nx);
        exhaustive_inner_product_blas_tiles(queries, y, d, nx, ny, res);
    }
};

struct Run_search_L2sqr_fp16 {
    using T = void;
    template <class BlockResultHandler>
    void f(BlockResultHandler& res,
           const uint16_t* x,
           const float* y,
           size_t d,
           size_t nx,
           size_t ny,
           const float* y_norm2) {
        exhaustive_L2sqr_blas_fp16(x, y, d, nx, ny, res, y_norm2);
    }
};

} // anonymous namespace

const float* Fp16QueryTiles::tile(size_t i0, size_t i1, float* x_norms) {
    if (i1 > chunk_end) {
        if (!buffer) {
            const size_t tile_rows = i1 - i0;
            chunk_rows =
                    tile_rows *
                    std::max<size_t>(
                            1, chunk_bytes / (tile_rows * d * sizeof(float)));
            chunk_rows = std::min(chunk_rows, nx - i0);
            buffer.reset(new float[chunk_rows * d]);
        }
        chunk_begin = i0;
        chunk_end = std::min(nx, i0 + chunk_rows);
        const int64_t n = static_cast<int64_t>(chunk_end - chunk_begin);
#pragma omp parallel for if (n * static_cast<int64_t>(d) > (1 << 16))
        for (int64_t i = 0; i < n; i++) {
            float* row = buffer.get() + i * d;
            fp16_to_fp32(d, x + (chunk_begin + i) * d, row);
            if (x_norms) {
                x_norms[chunk_begin + i] = fvec_norm_L2sqr(row, d);
            }
        }
    }
    return buffer.get() + (i0 - chunk_begin) * d;
}

/*******************************************************
 * KNN driver functions
 *******************************************************/

int distance_compute_blas_threshold = 128000;
int distance_compute_blas_query_bs = 4096;
int distance_compute_blas_database_bs = 1024;
int distance_compute_min_k_reservoir = 100;

// Database-parallel KNN: parallelizes over database segments instead of
// queries, for a large database and as many queries as its buffers allow.
static constexpr size_t kDbParallelMinVectors = 10000;
// Bound on its per-thread result heaps and inner-product blocks when
// nx >= nthreads.
static constexpr size_t kDbParallelMaxBytes = size_t(256) << 20;
// Inner-product block of one thread, in floats.
static constexpr size_t kDbParallelBlockFloats = size_t(1) << 16;

// Database vectors per inner-product block: fewer for more queries, so that
// the block stays near kDbParallelBlockFloats.
static size_t db_parallel_block(
        size_t nx,
        size_t database_block_size = distance_compute_blas_database_bs) {
    return std::min<size_t>(
            database_block_size,
            std::max<size_t>(32, kDbParallelBlockFloats / nx));
}

template <class C>
static void knn_db_parallel_impl(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norms,
        size_t database_block_size = distance_compute_blas_database_bs) {
    using T = typename C::T;
    using TI = typename C::TI;

    int nt = omp_get_max_threads();
    const size_t bs_y = db_parallel_block(nx, database_block_size);

    // Result heaps: nt segments x nx queries x k results
    std::vector<T> all_dis(static_cast<size_t>(nt) * nx * k);
    std::vector<TI> all_ids(static_cast<size_t>(nt) * nx * k);

    std::unique_ptr<float[]> x_norms_storage;
    std::unique_ptr<float[]> y_norms_storage;
    const float* x_norms = nullptr;
    // C::is_max corresponds to L2 (CMax), not IP (CMin)
    if constexpr (C::is_max) {
        x_norms_storage.reset(new float[nx]);
        fvec_norms_L2sqr(x_norms_storage.get(), x, d, nx);
        x_norms = x_norms_storage.get();

        if (!y_norms) {
            y_norms_storage.reset(new float[ny]);
            y_norms = y_norms_storage.get();
        }
    }

#pragma omp parallel for
    for (int tid = 0; tid < nt; tid++) {
        size_t j_begin = static_cast<size_t>(tid) * ny / nt;
        size_t j_end = static_cast<size_t>(tid + 1) * ny / nt;
        size_t local_ny = j_end - j_begin;

        // Compute y_norms for this thread's segment (cache locality)
        if constexpr (C::is_max) {
            if (y_norms_storage && local_ny > 0) {
                fvec_norms_L2sqr(
                        y_norms_storage.get() + j_begin,
                        y + j_begin * d,
                        d,
                        local_ny);
            }
        }

        T* my_dis = all_dis.data() + tid * nx * k;
        TI* my_ids = all_ids.data() + tid * nx * k;

        // Each thread initializes its own heaps
        for (size_t i = 0; i < nx; i++) {
            heap_heapify<C>(k, my_dis + i * k, my_ids + i * k);
        }

        if (local_ny > 0) {
            size_t max_block = std::min(bs_y, local_ny);
            std::unique_ptr<float[]> ip_block(new float[nx * max_block]);

            for (size_t jj0 = 0; jj0 < local_ny; jj0 += bs_y) {
                size_t jj1 = std::min(jj0 + bs_y, local_ny);
                size_t block_ny = jj1 - jj0;

                {
                    float one = 1, zero = 0;
                    FINTEGER nyi = static_cast<FINTEGER>(block_ny);
                    FINTEGER nxi = static_cast<FINTEGER>(nx);
                    FINTEGER di = static_cast<FINTEGER>(d);
                    sgemm_("Transpose",
                           "Not transpose",
                           &nyi,
                           &nxi,
                           &di,
                           &one,
                           y + (j_begin + jj0) * d,
                           &di,
                           x,
                           &di,
                           &zero,
                           ip_block.get(),
                           &nyi);
                }

                for (size_t i = 0; i < nx; i++) {
                    T* heap_dis = my_dis + i * k;
                    TI* heap_ids = my_ids + i * k;
                    const float* ip_line = ip_block.get() + i * block_ny;
                    T thresh = heap_dis[0];

                    for (size_t jj = 0; jj < block_ny; jj++) {
                        size_t global_j = j_begin + jj0 + jj;
                        float ip = ip_line[jj];
                        T dis;

                        if constexpr (C::is_max) {
                            dis = x_norms[i] + y_norms[global_j] - 2 * ip;
                            if (dis < 0) {
                                dis = 0;
                            }
                        } else {
                            dis = ip;
                        }

                        if (C::cmp(thresh, dis)) {
                            heap_replace_top<C>(
                                    k, heap_dis, heap_ids, dis, global_j);
                            thresh = heap_dis[0];
                        }
                    }
                }
            }
        }
    }

    // Merge per-segment heaps into output, parallelized over queries
#pragma omp parallel for
    for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
        heap_heapify<C>(k, vals + i * k, ids + i * k);

        for (int t = 0; t < nt; t++) {
            T* t_dis = all_dis.data() + (t * nx + i) * k;
            TI* t_ids = all_ids.data() + (t * nx + i) * k;
            T* out_dis = vals + i * k;
            TI* out_ids = ids + i * k;

            for (size_t j = 0; j < k; j++) {
                if (t_ids[j] >= 0 && C::cmp(out_dis[0], t_dis[j])) {
                    heap_replace_top<C>(
                            k, out_dis, out_ids, t_dis[j], t_ids[j]);
                }
            }
        }

        heap_reorder<C>(k, vals + i * k, ids + i * k);
    }
}

static bool should_use_db_parallel(
        size_t nx,
        size_t ny,
        size_t k,
        const IDSelector* sel,
        size_t database_block_size = distance_compute_blas_database_bs) {
    if (sel) {
        return false;
    }
    const size_t nt = omp_get_max_threads();
    const size_t min_ny =
            std::max(kDbParallelMinVectors, nt * database_block_size);
    if (nt <= 1 || ny < min_ny) {
        return false;
    }
    if (nx < nt) {
        return true;
    }
    // Otherwise the sequential scan or BLAS runs. The sequential scan reads
    // the whole database once per query per thread, and BLAS synchronizes
    // all threads twice per database block.
    const size_t bytes = nt *
            (nx * k * (sizeof(float) + sizeof(int64_t)) +
             nx * db_parallel_block(nx, database_block_size) * sizeof(float));
    return bytes <= kDbParallelMaxBytes;
}

void knn_inner_product(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const IDSelector* sel) {
    int64_t imin = 0;
    if (auto selr = dynamic_cast<const IDSelectorRange*>(sel)) {
        imin = std::max(selr->imin, int64_t(0));
        int64_t imax = std::min(selr->imax, int64_t(ny));
        ny = imax - imin;
        y += d * imin;
        sel = nullptr;
    }
    if (auto sela = dynamic_cast<const IDSelectorArray*>(sel)) {
        knn_inner_products_by_idx(
                x, y, sela->ids, d, nx, ny, sela->n, k, vals, ids, 0);
        return;
    }

    if (should_use_db_parallel(nx, ny, k, sel)) {
        knn_db_parallel_impl<CMin<float, int64_t>>(
                x, y, d, nx, ny, k, vals, ids, nullptr);
    } else {
        Run_search_inner_product r;
        // @lint-ignore CLANGTIDY facebook-hte-NullableDereference
        dispatch_knn_ResultHandler(
                nx,
                vals,
                ids,
                k,
                METRIC_INNER_PRODUCT,
                sel,
                r,
                x,
                y,
                d,
                nx,
                ny);
    }

    if (imin != 0) {
        for (size_t i = 0; i < nx * k; i++) {
            if (ids[i] >= 0) {
                ids[i] += imin;
            }
        }
    }
}

void knn_inner_product(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        float_minheap_array_t* res,
        const IDSelector* sel) {
    FAISS_THROW_IF_NOT(nx == res->nh);
    knn_inner_product(x, y, d, nx, ny, res->k, res->val, res->ids, sel);
}

void knn_L2sqr(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2,
        const IDSelector* sel) {
    int64_t imin = 0;
    if (auto selr = dynamic_cast<const IDSelectorRange*>(sel)) {
        imin = std::max(selr->imin, int64_t(0));
        int64_t imax = std::min(selr->imax, int64_t(ny));
        ny = imax - imin;
        y += d * imin;
        sel = nullptr;
    }
    if (auto sela = dynamic_cast<const IDSelectorArray*>(sel)) {
        knn_L2sqr_by_idx(x, y, sela->ids, d, nx, ny, sela->n, k, vals, ids, 0);
        return;
    }

    if (should_use_db_parallel(nx, ny, k, sel)) {
        knn_db_parallel_impl<CMax<float, int64_t>>(
                x, y, d, nx, ny, k, vals, ids, y_norm2);
    } else {
        Run_search_L2sqr r;
        // @lint-ignore CLANGTIDY facebook-hte-NullableDereference
        dispatch_knn_ResultHandler(
                nx, vals, ids, k, METRIC_L2, sel, r, x, y, d, nx, ny, y_norm2);
    }

    if (imin != 0) {
        for (size_t i = 0; i < nx * k; i++) {
            if (ids[i] >= 0) {
                ids[i] += imin;
            }
        }
    }
}

void knn_L2sqr(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        float_maxheap_array_t* res,
        const float* y_norm2,
        const IDSelector* sel) {
    FAISS_THROW_IF_NOT(res->nh == nx);
    knn_L2sqr(x, y, d, nx, ny, res->k, res->val, res->ids, y_norm2, sel);
}

void knn_L2sqr_with_norms(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2,
        size_t query_block_size,
        size_t database_block_size) {
    FAISS_THROW_IF_NOT(query_block_size > 0 && database_block_size > 0);
    FAISS_THROW_IF_NOT(ny == 0 || y_norm2 != nullptr);
    if (nx == 0) {
        return;
    }
    if (should_use_db_parallel(nx, ny, k, nullptr, database_block_size)) {
        knn_db_parallel_impl<CMax<float, int64_t>>(
                x, y, d, nx, ny, k, vals, ids, y_norm2, database_block_size);
    } else {
        Run_search_L2sqr_with_norms r;
        dispatch_knn_ResultHandler(
                nx,
                vals,
                ids,
                k,
                METRIC_L2,
                nullptr,
                r,
                x,
                y,
                d,
                nx,
                ny,
                y_norm2,
                query_block_size,
                database_block_size);
    }
}

void accumulate_cluster_sums(
        size_t d,
        size_t n,
        size_t k,
        const float* x,
        const int64_t* labels,
        float* sums) {
    // Each thread owns a range of labels, so no two threads write one row.
#pragma omp parallel if (n * d > 65536)
    {
        const int64_t nt = omp_get_num_threads(), rank = omp_get_thread_num();
        const int64_t a0 = k * rank / nt, a1 = k * (rank + 1) / nt;
        for (size_t i = 0; i < n; i++) {
            const int64_t a = labels[i];
            if (a >= a0 && a < a1) {
                float* row = sums + a * (d + 1);
                fvec_add(d, row, x + i * d, row);
                row[d] += 1;
            }
        }
    }
}

void accumulate_removal_stats(
        size_t d,
        size_t n,
        size_t k,
        const float* x,
        const int64_t* labels,
        const float* d1,
        const float* d2,
        const float* centroids,
        const float* axes,
        float* stats) {
    // Each thread owns a range of labels, so no two threads write one row.
#pragma omp parallel if (n * d > 65536)
    {
        const int64_t nt = omp_get_num_threads(), rank = omp_get_thread_num();
        const int64_t a0 = k * rank / nt, a1 = k * (rank + 1) / nt;
        std::vector<float> y(d);
        for (size_t i = 0; i < n; i++) {
            const int64_t a = labels[i];
            if (a < a0 || a >= a1) {
                continue;
            }
            fvec_sub(d, x + i * d, centroids + a * d, y.data());
            const float p = fvec_inner_product(y.data(), axes + a * d, d);
            float* row = stats + a * (d + 1);
            fvec_madd(d, row, p, y.data(), row);
            const float margin = d2[i] - d1[i];
            row[d] += std::isfinite(margin) ? margin : 0;
        }
    }
}

void update_removal_axes(
        size_t d,
        size_t n,
        const int64_t* ids,
        float weight,
        float* batch,
        float* axis,
        float* axes) {
#pragma omp parallel for if (n * d > 65536)
    for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
        const int64_t a = ids[i];
        float* b = batch + a * (d + 1);
        float* u = axis + a * (d + 1);
        fvec_madd(d, u, weight, b, u);
        double norm2 = 0;
        for (size_t j = 0; j < d; j++) {
            norm2 += double(u[j]) * u[j];
        }
        const double norm = std::sqrt(norm2);
        if (norm > 0) {
            for (size_t j = 0; j < d; j++) {
                axes[a * d + j] = u[j] / norm;
            }
        }
        std::fill(b, b + d + 1, 0.0f);
    }
}

namespace {

/** Whether fp16 queries go to the BLAS kernels directly.
 *
 * Other cases widen chunks of queries and run the fp32 search: selectors,
 * sequential and database-parallel searches, and small d, where the fused
 * top-1 kernels need fp32 rows.
 */
bool use_fp16_blas_kernels(
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        const IDSelector* sel) {
    return !sel && ny > 0 && d > 32 &&
            nx * d >= static_cast<size_t>(distance_compute_blas_threshold) &&
            !should_use_db_parallel(nx, ny, k, sel);
}

/// widens chunks of queries and calls search(x_chunk, n_chunk, i0) on them
template <class Fp32Search>
void search_fp16_by_chunks(
        const uint16_t* x,
        size_t d,
        size_t nx,
        const Fp32Search& search) {
    // a multiple of the query tile, so the fp32 kernels see the same tiles
    const size_t bs_x = std::max(distance_compute_blas_query_bs, 1);
    const size_t chunk = bs_x *
            std::max<size_t>(1, (size_t(8) << 20) / (bs_x * d * sizeof(float)));
    std::vector<float> buffer(std::min(nx, chunk) * d);
    for (size_t i0 = 0; i0 < nx; i0 += chunk) {
        const size_t i1 = std::min(nx, i0 + chunk);
        fp16_to_fp32((i1 - i0) * d, x + i0 * d, buffer.data());
        search(buffer.data(), i1 - i0, i0);
    }
}

} // namespace

void knn_inner_product_fp16(
        const uint16_t* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const IDSelector* sel) {
    if (!use_fp16_blas_kernels(d, nx, ny, k, sel)) {
        search_fp16_by_chunks(
                x, d, nx, [&](const float* xc, size_t nc, size_t i0) {
                    knn_inner_product(
                            xc,
                            y,
                            d,
                            nc,
                            ny,
                            k,
                            vals + i0 * k,
                            ids + i0 * k,
                            sel);
                });
        return;
    }
    Run_search_inner_product_fp16 r;
    dispatch_knn_ResultHandler(
            nx,
            vals,
            ids,
            k,
            METRIC_INNER_PRODUCT,
            nullptr,
            r,
            x,
            y,
            d,
            nx,
            ny);
}

void knn_L2sqr_fp16(
        const uint16_t* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        size_t k,
        float* vals,
        int64_t* ids,
        const float* y_norm2,
        const IDSelector* sel) {
    if (!use_fp16_blas_kernels(d, nx, ny, k, sel)) {
        search_fp16_by_chunks(
                x, d, nx, [&](const float* xc, size_t nc, size_t i0) {
                    knn_L2sqr(
                            xc,
                            y,
                            d,
                            nc,
                            ny,
                            k,
                            vals + i0 * k,
                            ids + i0 * k,
                            y_norm2,
                            sel);
                });
        return;
    }
    Run_search_L2sqr_fp16 r;
    dispatch_knn_ResultHandler(
            nx, vals, ids, k, METRIC_L2, nullptr, r, x, y, d, nx, ny, y_norm2);
}

/***************************************************************************
 * Range search
 ***************************************************************************/

// TODO accept a y_norm2 as well
void range_search_L2sqr(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        float radius,
        RangeSearchResult* res,
        const IDSelector* sel) {
    Run_search_L2sqr r;
    dispatch_range_ResultHandler(
            res, radius, METRIC_L2, sel, r, x, y, d, nx, ny, nullptr);
}

void range_search_inner_product(
        const float* x,
        const float* y,
        size_t d,
        size_t nx,
        size_t ny,
        float radius,
        RangeSearchResult* res,
        const IDSelector* sel) {
    Run_search_inner_product r;
    dispatch_range_ResultHandler(
            res, radius, METRIC_INNER_PRODUCT, sel, r, x, y, d, nx, ny);
}

/***************************************************************************
 * compute a subset of  distances
 ***************************************************************************/

namespace {

constexpr size_t by_idx_prefetch_distance = 4;
constexpr size_t by_idx_prefetch_min_ny = 256;
constexpr size_t by_idx_prefetch_max_bytes = 512;
constexpr size_t by_idx_prefetch_step = 64;

inline size_t by_idx_prefetch_len(size_t d) {
    return std::min(d * sizeof(float), by_idx_prefetch_max_bytes);
}

} // namespace

/* compute the inner product between x and a subset y of ny vectors,
   whose indices are given by idy.  */
void fvec_inner_products_by_idx(
        float* __restrict ip,
        const float* x,
        const float* y,
        const int64_t* __restrict ids, /* for y vecs */
        size_t d,
        size_t nx,
        size_t ny) {
    const bool prefetch_rows = ny >= by_idx_prefetch_min_ny;
    const size_t prefetch_len = by_idx_prefetch_len(d);
    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for
        for (int64_t j = 0; j < static_cast<int64_t>(nx); j++) {
            const int64_t* __restrict idsj = ids + j * ny;
            const float* xj = x + j * d;
            float* __restrict ipj = ip + j * ny;
            for (size_t i = 0; i < ny; i++) {
                const size_t pfi = i + by_idx_prefetch_distance;
                if (prefetch_rows && pfi < ny) {
                    const int64_t idp = idsj[pfi];
                    if (idp >= 0) {
                        const char* row =
                                reinterpret_cast<const char*>(y + d * idp);
                        for (size_t b = 0; b < prefetch_len;
                             b += by_idx_prefetch_step) {
                            prefetch_L1(row + b);
                        }
                    }
                }
                if (idsj[i] < 0) {
                    ipj[i] = -INFINITY;
                } else {
                    ipj[i] = fvec_inner_product<SL>(xj, y + d * idsj[i], d);
                }
            }
        }
    });
}

/* compute the inner product between x and a subset y of ny vectors,
   whose indices are given by idy.  */
void fvec_L2sqr_by_idx(
        float* __restrict dis,
        const float* x,
        const float* y,
        const int64_t* __restrict ids, /* ids of y vecs */
        size_t d,
        size_t nx,
        size_t ny) {
    const bool prefetch_rows = ny >= by_idx_prefetch_min_ny;
    const size_t prefetch_len = by_idx_prefetch_len(d);
    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for
        for (int64_t j = 0; j < static_cast<int64_t>(nx); j++) {
            const int64_t* __restrict idsj = ids + j * ny;
            const float* xj = x + j * d;
            float* __restrict disj = dis + j * ny;
            for (size_t i = 0; i < ny; i++) {
                const size_t pfi = i + by_idx_prefetch_distance;
                if (prefetch_rows && pfi < ny) {
                    const int64_t idp = idsj[pfi];
                    if (idp >= 0) {
                        const char* row =
                                reinterpret_cast<const char*>(y + d * idp);
                        for (size_t b = 0; b < prefetch_len;
                             b += by_idx_prefetch_step) {
                            prefetch_L1(row + b);
                        }
                    }
                }
                if (idsj[i] < 0) {
                    disj[i] = INFINITY;
                } else {
                    disj[i] = fvec_L2sqr<SL>(xj, y + d * idsj[i], d);
                }
            }
        }
    });
}

void pairwise_indexed_L2sqr(
        size_t d,
        size_t n,
        const float* x,
        const int64_t* ix,
        const float* y,
        const int64_t* iy,
        float* dis) {
    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for if (n > 1)
        for (int64_t j = 0; j < static_cast<int64_t>(n); j++) {
            if (ix[j] >= 0 && iy[j] >= 0) {
                dis[j] = fvec_L2sqr<SL>(x + d * ix[j], y + d * iy[j], d);
            } else {
                dis[j] = INFINITY;
            }
        }
    });
}

void pairwise_indexed_inner_product(
        size_t d,
        size_t n,
        const float* x,
        const int64_t* ix,
        const float* y,
        const int64_t* iy,
        float* dis) {
    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for if (n > 1)
        for (int64_t j = 0; j < static_cast<int64_t>(n); j++) {
            if (ix[j] >= 0 && iy[j] >= 0) {
                dis[j] =
                        fvec_inner_product<SL>(x + d * ix[j], y + d * iy[j], d);
            } else {
                dis[j] = -INFINITY;
            }
        }
    });
}

/* Find the nearest neighbors for nx queries in a set of ny vectors
   indexed by ids. May be useful for re-ranking a pre-selected vector list */
void knn_inner_products_by_idx(
        const float* x,
        const float* y,
        const int64_t* ids,
        size_t d,
        size_t nx,
        size_t ny,
        size_t nsubset,
        size_t k,
        float* res_vals,
        int64_t* res_ids,
        int64_t ld_ids) {
    if (ld_ids < 0) {
        ld_ids = ny;
    }

    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for if (nx > 100)
        for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
            const float* x_ = x + i * d;
            const int64_t* idsi = ids + i * ld_ids;
            size_t j;
            float* __restrict simi = res_vals + i * k;
            int64_t* __restrict idxi = res_ids + i * k;
            minheap_heapify(k, simi, idxi);

            for (j = 0; j < nsubset; j++) {
                if (idsi[j] < 0 || static_cast<size_t>(idsi[j]) >= ny) {
                    break;
                }
                float ip = fvec_inner_product<SL>(x_, y + d * idsi[j], d);

                if (ip > simi[0]) {
                    minheap_replace_top(k, simi, idxi, ip, idsi[j]);
                }
            }
            minheap_reorder(k, simi, idxi);
        }
    });
}

void knn_L2sqr_by_idx(
        const float* x,
        const float* y,
        const int64_t* __restrict ids,
        size_t d,
        size_t nx,
        size_t ny,
        size_t nsubset,
        size_t k,
        float* res_vals,
        int64_t* res_ids,
        int64_t ld_ids) {
    if (ld_ids < 0) {
        ld_ids = ny;
    }
    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for if (nx > 100)
        for (int64_t i = 0; i < static_cast<int64_t>(nx); i++) {
            const float* x_ = x + i * d;
            const int64_t* __restrict idsi = ids + i * ld_ids;
            float* __restrict simi = res_vals + i * k;
            int64_t* __restrict idxi = res_ids + i * k;
            maxheap_heapify(k, simi, idxi);
            for (size_t j = 0; j < nsubset; j++) {
                if (idsi[j] < 0 || static_cast<size_t>(idsi[j]) >= ny) {
                    break;
                }
                float disij = fvec_L2sqr<SL>(x_, y + d * idsi[j], d);

                if (disij < simi[0]) {
                    maxheap_replace_top(k, simi, idxi, disij, idsi[j]);
                }
            }
            maxheap_reorder(k, simi, idxi);
        }
    });
}

void pairwise_L2sqr(
        int64_t d,
        int64_t nq,
        const float* xq,
        int64_t nb,
        const float* xb,
        float* dis,
        int64_t ldq,
        int64_t ldb,
        int64_t ldd) {
    if (nq == 0 || nb == 0) {
        return;
    }
    if (ldq == -1) {
        ldq = d;
    }
    if (ldb == -1) {
        ldb = d;
    }
    if (ldd == -1) {
        ldd = nb;
    }

    // store in beginning of distance matrix to avoid malloc
    float* b_norms = dis;

    with_simd_level([&]<SIMDLevel SL>() {
#pragma omp parallel for if (nb > 1)
        for (int64_t i = 0; i < nb; i++) {
            b_norms[i] = fvec_norm_L2sqr<SL>(xb + i * ldb, d);
        }

#pragma omp parallel for
        for (int64_t i = 1; i < nq; i++) {
            float q_norm = fvec_norm_L2sqr<SL>(xq + i * ldq, d);
            for (int64_t j = 0; j < nb; j++) {
                dis[i * ldd + j] = q_norm + b_norms[j];
            }
        }

        {
            float q_norm = fvec_norm_L2sqr<SL>(xq, d);
            for (int64_t j = 0; j < nb; j++) {
                dis[j] += q_norm;
            }
        }
    });

    {
        FINTEGER nbi = nb, nqi = nq, di = d, ldqi = ldq, ldbi = ldb, lddi = ldd;
        float one = 1.0, minus_2 = -2.0;

        sgemm_("Transposed",
               "Not transposed",
               &nbi,
               &nqi,
               &di,
               &minus_2,
               xb,
               &ldbi,
               xq,
               &ldqi,
               &one,
               dis,
               &lddi);
    }
}

void inner_product_to_L2sqr(
        float* __restrict dis,
        const float* nr1,
        const float* nr2,
        size_t n1,
        size_t n2) {
#pragma omp parallel for
    for (int64_t j = 0; j < static_cast<int64_t>(n1); j++) {
        float* disj = dis + j * n2;
        for (size_t i = 0; i < n2; i++) {
            disj[i] = nr1[j] + nr2[i] - 2 * disj[i];
        }
    }
}

} // namespace faiss
