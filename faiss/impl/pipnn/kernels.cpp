/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/pipnn/kernels.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <memory>
#include <typeinfo>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/pipnn/simd_kernels.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/utils/Heap.h>

extern "C" {

// this is to keep the clang syntax checker happy
#ifndef FINTEGER
#define FINTEGER int
#endif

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

int ssyrk_(
        const char* uplo,
        const char* trans,
        FINTEGER* n,
        FINTEGER* k,
        float* alpha,
        float* a,
        FINTEGER* lda,
        float* beta,
        float* c,
        FINTEGER* ldc);
}

namespace faiss {
namespace pipnn {

namespace {

FINTEGER to_finteger(size_t v, const char* what) {
    FAISS_THROW_IF_NOT_FMT(
            v <= size_t(std::numeric_limits<FINTEGER>::max()),
            "PiPNN kernel: %s=%zu exceeds the BLAS integer range",
            what,
            v);
    return static_cast<FINTEGER>(v);
}

float nan_to_inf(float v) {
    return std::isnan(v) ? std::numeric_limits<float>::infinity() : v;
}

/// Top-k in (dist, index) order on a Faiss max-heap. Empty slots are
/// (+inf, INT32_MAX), so +inf offers still fill them, in index order.
using TopK = CMax<float, int32_t>;

void topk_init(float* D, int32_t* I, size_t k) {
    std::fill(D, D + k, std::numeric_limits<float>::infinity());
    std::fill(I, I + k, kEmpty);
}

void topk_offer(float* D, int32_t* I, size_t k, float v, int32_t id) {
    if (TopK::cmp2(D[0], v, I[0], id)) {
        heap_replace_top<TopK>(k, D, I, v, id);
    }
}

/// Sorts the slots by (dist, index); slots never filled become (+inf, -1).
void topk_finish(float* D, int32_t* I, size_t k) {
    heap_reorder<TopK>(k, D, I);
    std::replace(I, I + k, kEmpty, int32_t(-1));
}

/// rows[0] if the n rows are consecutive, else their copy (n x d) in buf.
const float* contiguous(
        const float* const* rows,
        size_t n,
        size_t d,
        AlignedTable<float, 64>& buf) {
    size_t i = 1;
    while (i < n && rows[i] == rows[0] + i * d) {
        i++;
    }
    if (i >= n) {
        return rows[0];
    }
    ensure_size(buf, n * d);
    for (size_t r = 0; r < n; r++) {
        std::copy_n(rows[r], d, buf.get() + r * d);
    }
    return buf.get();
}

} // namespace

template <>
void stripe_assign<SIMDLevel::NONE>(
        const float* const* P,
        size_t S,
        const float* const* leaders,
        size_t L,
        size_t d,
        const float* a,
        const float* b,
        size_t f,
        float* scratch,
        uint16_t* out) {
    FINTEGER li = to_finteger(L, "L");
    FINTEGER si = to_finteger(S, "S");
    FINTEGER di = to_finteger(d, "d");
    thread_local AlignedTable<float, 64> pbuf, lbuf;

    // Column-major BLAS sees row-major scratch (S x L) as L x S, so "T", "N"
    // gives scratch[i * L + j] = p_i.l_j.
    float one = 1, zero = 0;
    sgemm_("T",
           "N",
           &li,
           &si,
           &di,
           &one,
           contiguous(leaders, L, d, lbuf),
           &di,
           contiguous(P, S, d, pbuf),
           &di,
           &zero,
           scratch,
           &li);

    std::vector<float> D(f);
    std::vector<int32_t> I(f);
    for (size_t i = 0; i < S; i++) {
        topk_init(D.data(), I.data(), f);
        const float* row = scratch + i * L;
        for (size_t j = 0; j < L; j++) {
            const float v = nan_to_inf(a[j] + b[j] * row[j]);
            topk_offer(D.data(), I.data(), f, v, int32_t(j));
        }
        topk_finish(D.data(), I.data(), f);
        for (size_t r = 0; r < f; r++) {
            out[i * f + r] = uint16_t(I[r]);
        }
    }
}

void stripe_assign(
        const float* const* points,
        size_t S,
        const float* const* leaders,
        const float* leader_norms,
        size_t L,
        size_t d,
        Ranking ranking,
        int fanout,
        float* scratch,
        uint16_t* out) {
    FAISS_THROW_IF_NOT_FMT(
            L >= 1 && L <= 65535,
            "stripe_assign: L=%zu must be in [1, 65535]",
            L);
    FAISS_THROW_IF_NOT_FMT(
            fanout >= 1 && size_t(fanout) <= L,
            "stripe_assign: fanout=%d must be in [1, L=%zu]",
            fanout,
            L);
    FAISS_THROW_IF_NOT_MSG(d >= 1, "stripe_assign: d must be >= 1");
    FAISS_THROW_IF_NOT_MSG(
            ranking == Ranking::IP || leader_norms,
            "stripe_assign: leader_norms is required for the L2 and Angle rankings");
    if (S == 0) {
        return;
    }
    std::vector<float> a(L, 0), b(L, -1);
    for (size_t j = 0; j < L; j++) {
        if (ranking == Ranking::L2) {
            a[j] = leader_norms[j];
            b[j] = -2;
        } else if (ranking == Ranking::Angle) {
            // A zero-norm leader has no direction: rank it +inf, not the -inf
            // of a positive dot product divided by 0.
            const float len = std::sqrt(leader_norms[j]);
            a[j] = len > 0 ? 0 : std::numeric_limits<float>::infinity();
            b[j] = len > 0 ? -1 / len : 0;
        }
    }
    with_selected_simd_levels<kSimdLevels>([&]<SIMDLevel SL>() {
        stripe_assign<SL>(
                points,
                S,
                leaders,
                L,
                d,
                a.data(),
                b.data(),
                fanout,
                scratch,
                out);
    });
}

namespace {

/// Distance from a Gram entry: L2 max(0, ni + nj - 2g), IP -g. NaN is mapped
/// to +inf before the L2 clamp, which would otherwise turn it into 0.
float gram_to_distance(bool is_l2, float ni, float nj, float g) {
    if (is_l2) {
        const float v = ni + nj - 2 * g;
        if (std::isnan(v)) {
            return std::numeric_limits<float>::infinity();
        }
        return v < 0 ? 0 : v;
    }
    return nan_to_inf(-g);
}

/// Lower triangle of X X^T, diagonal included, into row-major gram (s x s);
/// the strict upper triangle is not written.
void gram_lower(const float* X, size_t s, size_t d, float* gram) {
    // Column-major BLAS reads X as A = X^T (d x s); the upper triangle of
    // C = A^T A ("U", "T") is the row-major lower triangle of gram.
    FINTEGER si = to_finteger(s, "s");
    FINTEGER di = to_finteger(d, "d");
    float one = 1;
    float zero = 0; // BLAS does not read C when beta == 0
    ssyrk_("U",
           "T",
           &si,
           &di,
           &one,
           const_cast<float*>(X),
           &di,
           &zero,
           gram,
           &si);
}

} // namespace

template <>
void leaf_knn<SIMDLevel::NONE>(
        const float* const* X,
        const float* norms,
        size_t s,
        size_t d,
        bool is_l2,
        size_t k,
        float* gram,
        int32_t* nn_idx,
        float* nn_dist) {
    for (size_t i = 0; i < s; i++) {
        topk_init(nn_dist + i * k, nn_idx + i * k, k);
    }
    if (s >= 2) {
        thread_local AlignedTable<float, 64> xbuf;
        gram_lower(contiguous(X, s, d, xbuf), s, d, gram);
    }
    for (size_t i = 1; i < s; i++) {
        const float* gi = gram + i * s;
        const float ni = is_l2 ? norms[i] : 0;
        for (size_t j = 0; j < i; j++) {
            const float nj = is_l2 ? norms[j] : 0;
            const float v = gram_to_distance(is_l2, ni, nj, gi[j]);
            topk_offer(nn_dist + i * k, nn_idx + i * k, k, v, int32_t(j));
            topk_offer(nn_dist + j * k, nn_idx + j * k, k, v, int32_t(i));
        }
    }
    for (size_t i = 0; i < s; i++) {
        topk_finish(nn_dist + i * k, nn_idx + i * k, k);
    }
}

void leaf_knn(
        const float* const* X,
        const float* norms,
        size_t s,
        size_t d,
        MetricType metric,
        int k,
        float* gram,
        int32_t* nn_idx,
        float* nn_dist) {
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT,
            "leaf_knn: metric must be METRIC_L2 or METRIC_INNER_PRODUCT");
    FAISS_THROW_IF_NOT_MSG(k >= 1, "leaf_knn: k must be >= 1");
    FAISS_THROW_IF_NOT_MSG(d >= 1, "leaf_knn: d must be >= 1");
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_INNER_PRODUCT || norms,
            "leaf_knn: norms is required for METRIC_L2");
    with_selected_simd_levels<kSimdLevels>([&]<SIMDLevel SL>() {
        leaf_knn<SL>(
                X, norms, s, d, metric == METRIC_L2, k, gram, nn_idx, nn_dist);
    });
}

void pairwise_distances(
        const float* X,
        const float* norms,
        size_t n,
        size_t d,
        MetricType metric,
        float* out) {
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT,
            "pairwise_distances: metric must be METRIC_L2 or METRIC_INNER_PRODUCT");
    FAISS_THROW_IF_NOT_MSG(d >= 1, "pairwise_distances: d must be >= 1");
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_INNER_PRODUCT || norms,
            "pairwise_distances: norms is required for METRIC_L2");
    if (n == 0) {
        return;
    }
    // Row i reads only its lower part of the Gram scratch; mirrored writes of
    // earlier rows go to their strict upper triangle.
    gram_lower(X, n, d, out);
    const bool is_l2 = metric == METRIC_L2;
    for (size_t i = 0; i < n; i++) {
        float* oi = out + i * n;
        const float ni = is_l2 ? norms[i] : 0;
        for (size_t j = 0; j < i; j++) {
            const float nj = is_l2 ? norms[j] : 0;
            const float v = gram_to_distance(is_l2, ni, nj, oi[j]);
            oi[j] = v;
            out[j * n + i] = v;
        }
        oi[i] = gram_to_distance(is_l2, ni, ni, oi[i]);
    }
}

void gather_rows(
        const Index& storage,
        const int32_t* ids,
        size_t k,
        float* out) {
    const size_t d = static_cast<size_t>(storage.d);
    if (typeid(storage) == typeid(IndexScalarQuantizer)) {
        // Not reconstruct: ScalarQuantizer::decode opens an OpenMP region, and
        // a nested region inside the build's dynamic loops crashes libomp.
        const auto& sq = static_cast<const IndexScalarQuantizer&>(storage);
        std::unique_ptr<ScalarQuantizer::SQuantizer> quant(
                sq.sq.select_quantizer());
        for (size_t i = 0; i < k; i++) {
            quant->decode_vector(
                    sq.codes.data() +
                            static_cast<size_t>(ids[i]) * sq.code_size,
                    out + i * d);
        }
        return;
    }
    for (size_t i = 0; i < k; i++) {
        storage.reconstruct(ids[i], out + i * d);
    }
}

const float* flat_rows(const Index& storage) {
    const auto& t = typeid(storage);
    if (storage.d < kInPlaceMinDim ||
        (t != typeid(IndexFlat) && t != typeid(IndexFlatL2) &&
         t != typeid(IndexFlatIP))) {
        return nullptr;
    }
    return static_cast<const IndexFlat&>(storage).get_xb();
}

void row_pointers(
        const Index& storage,
        const int32_t* ids,
        size_t k,
        AlignedTable<float, 64>& buf,
        std::vector<const float*>& rows) {
    const size_t d = static_cast<size_t>(storage.d);
    rows.resize(k);
    // At NONE the rows go to BLAS, which may round differently on a table
    // that is not 64-byte aligned.
    const bool in_place = with_selected_simd_levels<kSimdLevels>(
            []<SIMDLevel SL>() { return SL != SIMDLevel::NONE; });
    const float* base = in_place ? flat_rows(storage) : nullptr;
    if (!base) {
        ensure_size(buf, k * d);
        gather_rows(storage, ids, k, buf.get());
    }
    for (size_t i = 0; i < k; i++) {
        rows[i] = base ? base + ids[i] * d : buf.get() + i * d;
    }
}

} // namespace pipnn
} // namespace faiss
