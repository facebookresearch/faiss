/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/RaBitQuantizer.h>
#include <faiss/utils/prefetch.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/RaBitQUtils.h>
#include <faiss/impl/RaBitQuantizerMultiBit.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/impl/simd_dispatch.h>
#include <faiss/invlists/DirectMap.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/rabitq_simd.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <vector>

namespace faiss {

RaBitQStats rabitq_stats;

void RaBitQStats::add_atomic(const RaBitQStats& other) {
    detail::atomic_fetch_add_relaxed(n_1bit, other.n_1bit);
    detail::atomic_fetch_add_relaxed(n_refine, other.n_refine);
}

// Import shared utilities from RaBitQUtils
using rabitq_utils::ExtraBitsFactors;
using rabitq_utils::QueryFactorsData;
using rabitq_utils::SignBitFactors;
using rabitq_utils::SignBitFactorsWithError;

RaBitQuantizer::RaBitQuantizer(
        size_t d_in,
        MetricType metric,
        size_t nb_bits_in)
        : Quantizer(d_in, 0), // code_size will be set below
          metric_type{metric},
          nb_bits{nb_bits_in} {
    // Validate nb_bits range
    FAISS_THROW_IF_NOT(nb_bits >= 1 && nb_bits <= 9);

    // Set code_size using compute_code_size
    code_size = compute_code_size(d, nb_bits);
}

size_t RaBitQuantizer::compute_code_size(size_t d_in, size_t num_bits) const {
    // Validate inputs
    FAISS_THROW_IF_NOT(num_bits >= 1 && num_bits <= 9);

    size_t ex_bits = num_bits - 1;

    // Base: 1-bit codes + base factors
    // Layout for 1-bit: [binary_code: (d+7)/8 bytes][SignBitFactors: 8 bytes]
    //   base_factors = or_minus_c_l2sqr (4) + dp_multiplier (4)
    // Layout for multi-bit: [binary_code: (d+7)/8
    // bytes][SignBitFactorsWithError: 12 bytes]
    //   factors = or_minus_c_l2sqr (4) + dp_multiplier (4) + f_error (4)
    size_t base_size = (d_in + 7) / 8 +
            (ex_bits == 0 ? sizeof(SignBitFactors)
                          : sizeof(SignBitFactorsWithError));

    // Extra: ex-bit codes + ex factors (only if ex_bits > 0)
    // Layout: [ex_code: (d*ex_bits+7)/8 bytes][ex_factors: 8 bytes]
    size_t ex_size = 0;
    if (ex_bits > 0) {
        ex_size = (d_in * ex_bits + 7) / 8 + sizeof(ExtraBitsFactors);
    }

    return base_size + ex_size;
}

void RaBitQuantizer::train(size_t /*n*/, const float* /*x*/) {
    // does nothing
}

void RaBitQuantizer::compute_codes(const float* x, uint8_t* codes, size_t n)
        const {
    compute_codes_core(x, codes, n, centroid);
}

void RaBitQuantizer::compute_codes_core(
        const float* x,
        uint8_t* codes,
        size_t n,
        const float* centroid_in) const {
    FAISS_ASSERT(codes != nullptr);
    FAISS_ASSERT(x != nullptr);
    FAISS_ASSERT(
            (metric_type == MetricType::METRIC_L2 ||
             metric_type == MetricType::METRIC_INNER_PRODUCT));

    if (n == 0) {
        return;
    }

    const size_t ex_bits = nb_bits - 1;

    // Compute codes
#pragma omp parallel for if (n > 1000)
    for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
        // Pointer to this vector's code
        uint8_t* code = codes + i * code_size;

        // Clear code memory
        memset(code, 0, code_size);

        const float* x_row = x + i * d;

        // Pointer arithmetic for code layout:
        // For 1-bit: [binary_code: (d+7)/8 bytes][SignBitFactors: 8 bytes]
        // For multi-bit: [binary_code: (d+7)/8 bytes][SignBitFactorsWithError:
        // 12 bytes]
        //                [ex_code: (d*ex_bits+7)/8 bytes][ex_factors: 8 bytes]
        uint8_t* binary_code = code;

        // Step 1: Compute 1-bit quantization and base factors
        // Store residual for potential ex-bits quantization
        std::vector<float> residual(d);

        // Use shared utilities for computing factors
        SignBitFactorsWithError factors_data =
                rabitq_utils::compute_vector_factors(
                        x_row, d, centroid_in, metric_type, ex_bits > 0);

        // Write appropriate factors based on nb_bits
        if (ex_bits == 0) {
            // For 1-bit: write only SignBitFactors (8 bytes)
            SignBitFactors* base_factors =
                    reinterpret_cast<SignBitFactors*>(code + (d + 7) / 8);
            base_factors->or_minus_c_l2sqr = factors_data.or_minus_c_l2sqr;
            base_factors->dp_multiplier = factors_data.dp_multiplier;
        } else {
            // For multi-bit: write full SignBitFactorsWithError (12 bytes)
            SignBitFactorsWithError* full_factors =
                    reinterpret_cast<SignBitFactorsWithError*>(
                            code + (d + 7) / 8);
            *full_factors = factors_data;
        }

        // Pack bits into standard RaBitQ format
        for (size_t j = 0; j < d; j++) {
            const float x_val = x_row[j];
            const float centroid_val =
                    (centroid_in == nullptr) ? 0.0f : centroid_in[j];
            const float or_minus_c = x_val - centroid_val;
            residual[j] = or_minus_c;

            const bool xb = (or_minus_c > 0.0f);

            // Store the 1-bit sign code
            if (xb) {
                rabitq_utils::set_bit_standard(binary_code, j);
            }
        }

        // Step 2: Compute ex-bits quantization (if nb_bits > 1)
        if (ex_bits > 0) {
            // Pointer to ex-bit code section
            uint8_t* ex_code =
                    code + (d + 7) / 8 + sizeof(SignBitFactorsWithError);
            // Pointer to ex-factors section
            ExtraBitsFactors* ex_factors = reinterpret_cast<ExtraBitsFactors*>(
                    ex_code + (d * ex_bits + 7) / 8);

            // Quantize residual to ex-bits (pass centroid for IP metric)
            rabitq_multibit::quantize_ex_bits(
                    residual.data(),
                    d,
                    nb_bits,
                    ex_code,
                    *ex_factors,
                    metric_type,
                    centroid_in);
        }
    }
}

void RaBitQuantizer::decode(const uint8_t* codes, float* x, size_t n) const {
    decode_core(codes, x, n, centroid);
}

void RaBitQuantizer::decode_core(
        const uint8_t* codes,
        float* x,
        size_t n,
        const float* centroid_in) const {
    FAISS_THROW_IF_MSG(
            codes == nullptr, "RaBitQuantizer::decode_core: null codes buffer");
    FAISS_THROW_IF_MSG(
            x == nullptr, "RaBitQuantizer::decode_core: null output buffer");

    const float inv_d_sqrt = (d == 0) ? 1.0f : (1.0f / std::sqrt((float)d));
    const size_t ex_bits = nb_bits - 1;

#pragma omp parallel for if (n > 1000)
    for (int64_t i = 0; i < static_cast<int64_t>(n); i++) {
        const uint8_t* code = codes + i * code_size;

        // split the code into parts
        const uint8_t* binary_data = code;

        // Cast to appropriate type based on nb_bits
        // For 1-bit: use SignBitFactors (8 bytes)
        // For multi-bit: use SignBitFactorsWithError (12 bytes, but only first
        // 8 bytes used for decode)
        const SignBitFactors* fac = (ex_bits == 0)
                ? reinterpret_cast<const SignBitFactors*>(code + (d + 7) / 8)
                : reinterpret_cast<const SignBitFactorsWithError*>(
                          code + (d + 7) / 8);

        // this is the baseline code
        //
        // compute <q,o> using floats
        for (size_t j = 0; j < d; j++) {
            // extract i-th bit
            const uint8_t masker = (1 << (j % 8));
            const float bit = ((binary_data[j / 8] & masker) == masker) ? 1 : 0;

            // compute the output code
            x[i * d + j] = (bit - 0.5f) * fac->dp_multiplier * 2 * inv_d_sqrt +
                    ((centroid_in == nullptr) ? 0 : centroid_in[j]);
        }
    }
}

template <SIMDLevel SL>
float symmetric_dis_1bit(const RaBitQDistanceComputer& dc, idx_t i, idx_t j) {
    FAISS_THROW_IF_NOT_MSG(
            dc.metric_type == MetricType::METRIC_L2,
            "RaBitQ symmetric distance supports only L2");
    FAISS_ASSERT(i >= 0 && j >= 0);
    FAISS_ASSERT(dc.codes != nullptr);

    const size_t sign_bytes = (dc.d + 7) / 8;
    const uint8_t* code_i = dc.codes + static_cast<size_t>(i) * dc.code_size;
    const uint8_t* code_j = dc.codes + static_cast<size_t>(j) * dc.code_size;
    const auto* factors_i =
            reinterpret_cast<const SignBitFactors*>(code_i + sign_bytes);
    const auto* factors_j =
            reinterpret_cast<const SignBitFactors*>(code_j + sign_bytes);

    const uint64_t xor_popcount =
            rabitq::bitwise_xor_dot_product<SL>(code_i, code_j, sign_bytes, 1);
    const float sign_dot =
            static_cast<float>(dc.d) - 2.0f * static_cast<float>(xor_popcount);

    // The L2-optimal reconstruction of residual r is alpha * sign(r), where
    // alpha = ||r||_1 / d. The stored factors give
    // alpha_i * alpha_j = ||r_i||^2 * ||r_j||^2 /
    //     (d * dp_multiplier_i * dp_multiplier_j).
    float cross_term = 0.0f;
    if (factors_i->dp_multiplier != 0.0f && factors_j->dp_multiplier != 0.0f) {
        // Dividing each norm first avoids overflowing the product of two
        // squared norms even when the final distance is representable.
        const float scaled_norm_i =
                factors_i->or_minus_c_l2sqr / factors_i->dp_multiplier;
        const float scaled_norm_j =
                factors_j->or_minus_c_l2sqr / factors_j->dp_multiplier;
        cross_term = (scaled_norm_i * (sign_dot / static_cast<float>(dc.d))) *
                scaled_norm_j;
    }
    const float distance = factors_i->or_minus_c_l2sqr +
            factors_j->or_minus_c_l2sqr - 2.0f * cross_term;
    return std::max(0.0f, distance);
}

float RaBitQDistanceComputer::symmetric_dis(idx_t i, idx_t j) {
    return symmetric_dis_1bit<SIMDLevel::NONE>(*this, i, j);
}

namespace {

FAISS_PRAGMA_IMPRECISE_FUNCTION_BEGIN
float sum_of(const float* x, size_t d) {
    float sum = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (size_t i = 0; i < d; i++) {
        sum += x[i];
    }
    return sum;
}
FAISS_PRAGMA_IMPRECISE_FUNCTION_END

/// Rounds x[i] * scale to out[i] and returns the sum of out. The values are
/// clamped to [-127, 127] first, NaN included, so that the cast is defined.
int64_t round_to_int8(const float* x, size_t d, float scale, int8_t* out) {
    int64_t sum = 0;
    for (size_t i = 0; i < d; i++) {
        // fmin and fmax return their other operand for NaN.
        const float v =
                std::fmax(-127.0f, std::fmin(127.0f, std::rint(x[i] * scale)));
        const int32_t q = static_cast<int32_t>(v);
        out[i] = static_cast<int8_t>(q);
        sum += q;
    }
    return sum;
}

/// What the full multi-bit distances need from the query besides rotated_q.
struct FullDistanceQuery {
    /// compute the full distances with qi instead of rotated_q
    bool int8 = false;
    /// rabitq_utils::multibit_cb of the codes
    float cb = 0;
    /// sum of rotated_q
    float q_sum = 0;
    /// rotated_q rounded to int8: rotated_q[i] ~= qi_scale * qi[i]
    std::vector<int8_t> qi;
    float qi_scale = 0;
    /// sum of qi
    int64_t qi_sum = 0;

    void set(const float* rotated_q, size_t d) {
        if (!int8) {
            q_sum = sum_of(rotated_q, d);
            return;
        }
        float v_min = 0;
        float v_max = 0;
        with_selected_simd_levels<rabitq::RABITQ_QUANTIZATION_SIMD_LEVELS>(
                [&]<SIMDLevel SL>() {
                    rabitq::minmax_values<SL>(rotated_q, d, v_min, v_max);
                });
        const float max_abs = std::max(-v_min, v_max);
        qi_scale = max_abs / 127;
        // A zero, tiny or non-finite query has no finite scale: its int8 copy
        // is 0.
        const float scale = 127 / max_abs;
        qi.resize(d);
        qi_sum = round_to_int8(
                rotated_q, d, std::isfinite(scale) ? scale : 0, qi.data());
    }

    /// sum_i rotated_q[i] * ((sign_i << ex_bits) + ex_i + cb) for a code
    template <SIMDLevel SL>
    float ex_ip(
            const uint8_t* sign_bits,
            const uint8_t* ex_code,
            const float* rotated_q,
            size_t d,
            size_t ex_bits) const {
        if (int8) {
            return ex_ip_int8<SL>(sign_bits, ex_code, d, ex_bits);
        }
        return rabitq::multibit::compute_inner_product_with_q_sum<SL>(
                sign_bits, ex_code, rotated_q, d, ex_bits, cb, q_sum);
    }

    /// ex_ip with qi. Not inlined, so that the float path saves no
    /// registers for it.
    template <SIMDLevel SL>
    FAISS_NOINLINE float ex_ip_int8(
            const uint8_t* sign_bits,
            const uint8_t* ex_code,
            size_t d,
            size_t ex_bits) const {
        const int64_t ip = rabitq::multibit::compute_inner_product_int8<SL>(
                sign_bits, ex_code, qi.data(), d, ex_bits);
        // 2 * sum_i qi[i] * ((sign_i << ex_bits) + ex_i + cb), an integer
        // since 2 * cb = 1 - 2^(ex_bits + 1). The sum of qi, rather than of
        // rotated_q, cancels part of the rounding error of qi.
        const int64_t twice = 2 * ip - ((int64_t(2) << ex_bits) - 1) * qi_sum;
        return 0.5f * qi_scale * static_cast<float>(twice);
    }
};

// Distance computers templatized on SIMDLevel to avoid per-call dynamic
// dispatch. The SIMDLevel is baked in at construction time via
// get_distance_computer, so virtual calls through the base class go
// directly to the SIMD-specialized code.

template <SIMDLevel SL>
struct RaBitQDistanceComputerNotQ final : RaBitQDistanceComputer {
    // the rotated query (qr - c)
    std::vector<float> rotated_q;
    // some additional numbers for the query
    QueryFactorsData query_fac;
    FullDistanceQuery full_query;

    RaBitQDistanceComputerNotQ() = default;

    float symmetric_dis(idx_t i, idx_t j) final {
        return symmetric_dis_1bit<SL>(*this, i, j);
    }

    // Compute distance using only 1-bit codes (fast)
    float distance_to_code_1bit_impl(
            const uint8_t* binary_data,
            const SignBitFactors* base_fac) const {
        const float dot_qo = fvec_masked_sum<simd512_level_selector<SL>::value>(
                rotated_q.data(), binary_data, d);

        float final_dot = query_fac.c1 * dot_qo - query_fac.c34;

        // pre_dist = ||or - c||^2 + ||qr - c||^2 -
        //     2 * ||or - c|| * ||qr - c|| * <q,o> - (IP ? ||or||^2 : 0)
        float pre_dist = base_fac->or_minus_c_l2sqr + query_fac.qr_to_c_L2sqr -
                2 * base_fac->dp_multiplier * final_dot;

        if (metric_type == MetricType::METRIC_L2) {
            // ||or - q||^ 2
            return std::max(0.0f, pre_dist);
        } else {
            // metric == MetricType::METRIC_INNER_PRODUCT
            // 2 * (or, q) = (||or - q||^2 - ||q||^2 - ||or||^2)
            return -0.5f * (pre_dist - query_fac.qr_norm_L2sqr);
        }
    }

    float distance_to_code_1bit(const uint8_t* code) final {
        FAISS_ASSERT(code != nullptr);
        FAISS_ASSERT(
                (metric_type == MetricType::METRIC_L2 ||
                 metric_type == MetricType::METRIC_INNER_PRODUCT));
        FAISS_ASSERT(rotated_q.size() == d);

        const size_t code_size_base = (d + 7) / 8;
        const size_t ex_bits = nb_bits - 1;
        const SignBitFactors* base_fac = (ex_bits == 0)
                ? reinterpret_cast<const SignBitFactors*>(code + code_size_base)
                : reinterpret_cast<const SignBitFactorsWithError*>(
                          code + code_size_base);
        return distance_to_code_1bit_impl(code, base_fac);
    }

    // Compute full distance using 1-bit + ex-bits (accurate)
    float distance_to_code_full(const uint8_t* code) final {
        FAISS_ASSERT(code != nullptr);
        FAISS_ASSERT(
                (metric_type == MetricType::METRIC_L2 ||
                 metric_type == MetricType::METRIC_INNER_PRODUCT));
        FAISS_ASSERT(rotated_q.size() == d);

        size_t ex_bits = nb_bits - 1;

        if (ex_bits == 0) {
            // No ex-bits, just return 1-bit distance
            return distance_to_code_1bit(code);
        }

        // Extract pointers to code sections
        const uint8_t* binary_data = code;
        size_t offset = (d + 7) / 8 + sizeof(SignBitFactorsWithError);
        const uint8_t* ex_code = code + offset;
        const ExtraBitsFactors* ex_fac =
                reinterpret_cast<const ExtraBitsFactors*>(
                        ex_code + (d * ex_bits + 7) / 8);

        float qr_base = (metric_type == MetricType::METRIC_INNER_PRODUCT)
                ? query_fac.q_dot_c
                : query_fac.qr_to_c_L2sqr;
        return rabitq_utils::multibit_distance_from_ip(
                full_query.ex_ip<SL>(
                        binary_data, ex_code, rotated_q.data(), d, ex_bits),
                *ex_fac,
                qr_base,
                metric_type);
    }

    void set_query(const float* x) final {
        q = x;
        FAISS_ASSERT(x != nullptr);
        FAISS_ASSERT(
                (metric_type == MetricType::METRIC_L2 ||
                 metric_type == MetricType::METRIC_INNER_PRODUCT));

        // compute the distance from the query to the centroid
        if (centroid != nullptr) {
            query_fac.qr_to_c_L2sqr = fvec_L2sqr(x, centroid, d);
        } else {
            query_fac.qr_to_c_L2sqr = fvec_norm_L2sqr(x, d);
        }

        // subtract c, obtain P^(-1)(qr - c)
        rotated_q.resize(d);
        for (size_t i = 0; i < d; i++) {
            rotated_q[i] = x[i] - ((centroid == nullptr) ? 0 : centroid[i]);
        }

        // Compute g_error = ||qr - c|| (L2 norm of rotated query)
        g_error = std::sqrt(query_fac.qr_to_c_L2sqr);

        // compute some numbers — do not quantize the query
        const float inv_d = (d == 0) ? 1.0f : (1.0f / std::sqrt((float)d));

        float sum_q = 0;
        for (size_t i = 0; i < d; i++) {
            sum_q += rotated_q[i];
        }

        query_fac.c1 = 2 * inv_d;
        query_fac.c34 = sum_q * inv_d;

        if (metric_type == MetricType::METRIC_INNER_PRODUCT) {
            query_fac.qr_norm_L2sqr = fvec_norm_L2sqr(x, d);
            query_fac.q_dot_c =
                    centroid ? fvec_inner_product(x, centroid, d) : 0.0f;
        }

        if (nb_bits > 1) {
            full_query.set(rotated_q.data(), d);
        }
    }

    size_t scan_codes_multibit(
            size_t list_size,
            const uint8_t* list_codes,
            const idx_t* ids,
            size_t list_code_size,
            idx_t list_no,
            bool store_pairs,
            const IDSelector* sel,
            bool keep_max,
            ResultHandler& handler) final {
        const size_t code_size_base = (d + 7) / 8;
        const size_t ex_bits = nb_bits - 1;
        FAISS_ASSERT(ex_bits > 0);

        // Honor IDSelectorWithContext on the multibit path too, so a RaBitQ
        // index does not silently lose the context hook once nb_bits >= 2 (the
        // 1-bit path already routes through run_scan_codes1).
        const IDSelectorContextDispatch sel_dispatch(sel, store_pairs);

        size_t nup = 0;
        for (size_t j = 0; j < list_size; j++) {
            if (sel != nullptr) {
                idx_t id = store_pairs ? lo_build(list_no, j) : ids[j];
                if (!sel_dispatch.is_member(
                            id, IDScanContext{ids, list_size, j})) {
                    list_codes += list_code_size;
                    continue;
                }
            }

            const auto* base_fac =
                    reinterpret_cast<const SignBitFactorsWithError*>(
                            list_codes + code_size_base);
            const float est_distance =
                    distance_to_code_1bit_impl(list_codes, base_fac);

            const bool should_refine = rabitq_utils::should_refine_candidate(
                    est_distance,
                    base_fac->f_error,
                    g_error,
                    handler.threshold,
                    keep_max);
            if (should_refine) {
                handler.stats.scan_cnt++;
                const float dis = distance_to_code_full(list_codes);
                idx_t id = store_pairs ? lo_build(list_no, j) : ids[j];

                if ((keep_max ? dis > handler.threshold
                              : dis < handler.threshold) &&
                    handler.add_result(dis, id)) {
                    handler.stats.nheap_updates++;
                    nup++;
                }
            }
            list_codes += list_code_size;
        }

        return nup;
    }
};

template <SIMDLevel SL>
struct RaBitQDistanceComputerQ final : RaBitQDistanceComputer {
    // the rotated and quantized query (qr - c)
    std::vector<float> rotated_q;
    // the rotated and quantized query (qr - c) for fast 1-bit computation
    std::vector<uint8_t> rotated_qq;
    // we're using the proposed relayout-ed scheme from 3.3 that allows
    //    using popcounts for computing the distance.
    std::vector<uint8_t> rearranged_rotated_qq;
    // some additional numbers for the query
    QueryFactorsData query_fac;

    // the number of bits for SQ quantization of the query (qb > 0)
    uint8_t qb = 8;
    bool centered = false;
    // the smallest value divisible by 8 that is not smaller than dim
    size_t popcount_aligned_dim = 0;
    FullDistanceQuery full_query;

    RaBitQDistanceComputerQ() = default;

    float symmetric_dis(idx_t i, idx_t j) final {
        return symmetric_dis_1bit<SL>(*this, i, j);
    }

    // Compute distance using only 1-bit codes (fast)
    float distance_to_code_1bit_impl(
            const uint8_t* binary_data,
            const SignBitFactors* base_fac,
            size_t size) const {
        // this is ||or - c||^2 - (IP ? ||or||^2 : 0)
        float final_dot = 0;
        if (centered) {
            final_dot += centered_1bit_dot(
                    rabitq::bitwise_xor_dot_product<SL>(
                            rearranged_rotated_qq.data(),
                            binary_data,
                            size,
                            qb));
        } else {
            auto bitwise_result =
                    rabitq::bitwise_and_dot_product_with_popcount<SL>(
                            rearranged_rotated_qq.data(),
                            binary_data,
                            size,
                            qb);
            // dot-product itself
            final_dot += query_fac.c1 * bitwise_result.dot_product;
            // normalizer coefficients
            final_dot += query_fac.c2 * bitwise_result.popcount;
            // normalizer coefficients
            final_dot -= query_fac.c34;
        }
        return final_dot_to_1bit_distance(final_dot, base_fac);
    }

    // Centered 1-bit dot product from the XOR popcount dot product.
    float centered_1bit_dot(uint64_t xor_dot) const {
        int64_t int_dot = ((1 << qb) - 1) * d;
        int_dot -= 2 * xor_dot;
        return int_dot * query_fac.int_dot_scale;
    }

    float final_dot_to_1bit_distance(
            float final_dot,
            const SignBitFactors* base_fac) const {
        const float pre_dist = base_fac->or_minus_c_l2sqr +
                query_fac.qr_to_c_L2sqr -
                2 * base_fac->dp_multiplier * final_dot;

        if (metric_type == MetricType::METRIC_L2) {
            // ||or - q||^ 2
            return std::max(0.0f, pre_dist);
        } else {
            // metric == MetricType::METRIC_INNER_PRODUCT
            // 2 * (or, q) = (||or - q||^2 - ||q||^2 - ||or||^2)
            return -0.5f * (pre_dist - query_fac.qr_norm_L2sqr);
        }
    }

    float distance_to_code_1bit(const uint8_t* code) final {
        FAISS_ASSERT(code != nullptr);
        FAISS_ASSERT(
                (metric_type == MetricType::METRIC_L2 ||
                 metric_type == MetricType::METRIC_INNER_PRODUCT));

        const size_t size = (d + 7) / 8;
        const size_t ex_bits = nb_bits - 1;
        const SignBitFactors* base_fac = (ex_bits == 0)
                ? reinterpret_cast<const SignBitFactors*>(code + size)
                : reinterpret_cast<const SignBitFactorsWithError*>(code + size);
        return distance_to_code_1bit_impl(code, base_fac, size);
    }

    void distance_to_code_1bit_batch_4(
            const uint8_t* const* codes_in,
            float* distances) final {
        if (qb != 4 || centered) {
            RaBitQDistanceComputer::distance_to_code_1bit_batch_4(
                    codes_in, distances);
            return;
        }
        const size_t size = (d + 7) / 8;
        const size_t prefix = size +
                (nb_bits == 1 ? sizeof(SignBitFactors)
                              : sizeof(SignBitFactorsWithError));
        for (int i = 0; i < 4; ++i) {
            for (size_t offset = 0; offset < prefix; offset += 64) {
                prefetch_L1(codes_in[i] + offset);
            }
        }
        rabitq::BitwiseAndDotProductResult results[4];
        rabitq::bitwise_q4_batch_4<SL>(
                rearranged_rotated_qq.data(), codes_in, size, results);
        for (int i = 0; i < 4; ++i) {
            const auto* factors =
                    reinterpret_cast<const SignBitFactors*>(codes_in[i] + size);
            float final_dot = 0;
            final_dot += query_fac.c1 * results[i].dot_product;
            final_dot += query_fac.c2 * results[i].popcount;
            final_dot -= query_fac.c34;
            const float pre_dist = factors->or_minus_c_l2sqr +
                    query_fac.qr_to_c_L2sqr -
                    2 * factors->dp_multiplier * final_dot;
            distances[i] = metric_type == METRIC_L2
                    ? std::max(0.0f, pre_dist)
                    : -0.5f * (pre_dist - query_fac.qr_norm_L2sqr);
        }
    }

    // Compute full distance using 1-bit + ex-bits (accurate)
    FAISS_ALWAYS_INLINE float distance_to_code_full(const uint8_t* code) final {
        FAISS_ASSERT(code != nullptr);
        FAISS_ASSERT(
                (metric_type == MetricType::METRIC_L2 ||
                 metric_type == MetricType::METRIC_INNER_PRODUCT));
        FAISS_ASSERT(rotated_q.size() == d);

        size_t ex_bits = nb_bits - 1;

        if (ex_bits == 0) {
            // No ex-bits, just return 1-bit distance
            return distance_to_code_1bit(code);
        }

        // Extract pointers to code sections
        const uint8_t* binary_data = code;
        size_t offset = (d + 7) / 8 + sizeof(SignBitFactorsWithError);
        const uint8_t* ex_code = code + offset;
        const ExtraBitsFactors* ex_fac =
                reinterpret_cast<const ExtraBitsFactors*>(
                        ex_code + (d * ex_bits + 7) / 8);

        float qr_base = (metric_type == MetricType::METRIC_INNER_PRODUCT)
                ? query_fac.q_dot_c
                : query_fac.qr_to_c_L2sqr;
        return rabitq_utils::multibit_distance_from_ip(
                full_query.ex_ip<SL>(
                        binary_data, ex_code, rotated_q.data(), d, ex_bits),
                *ex_fac,
                qr_base,
                metric_type);
    }

    void set_query(const float* x) final {
        q = x;
        FAISS_ASSERT(x != nullptr);
        FAISS_ASSERT(
                (metric_type == MetricType::METRIC_L2 ||
                 metric_type == MetricType::METRIC_INNER_PRODUCT));
        FAISS_THROW_IF_NOT(qb <= 8);
        FAISS_THROW_IF_NOT(qb > 0);

        // Use shared utilities for core query factor computation
        // rotated_q is populated directly by compute_query_factors as an
        // output parameter
        query_fac = rabitq_utils::compute_query_factors(
                x,
                d,
                centroid,
                qb,
                centered,
                metric_type,
                rotated_q,
                rotated_qq);

        // Compute g_error (query norm for lower bound computation)
        // g_error = ||qr - c|| (L2 norm of rotated query)
        g_error = std::sqrt(query_fac.qr_to_c_L2sqr);

        // Rearrange the query vector for SIMD operations
        // (RaBitQuantizer-specific)
        popcount_aligned_dim = ((d + 7) / 8) * 8;
        size_t offset = (d + 7) / 8;

        rearranged_rotated_qq.resize(offset * qb);
        with_selected_simd_levels<
                AVAILABLE_SIMD_LEVELS_NONE | (1 << int(SIMDLevel::AVX2)) |
                (1 << int(SIMDLevel::AVX512))>([&]<SIMDLevel RSL>() {
            rabitq::rearrange_bit_planes<RSL>(
                    rotated_qq.data(), d, qb, rearranged_rotated_qq.data());
        });

        if (nb_bits > 1) {
            full_query.set(rotated_q.data(), d);
        }
    }

    size_t scan_codes_multibit(
            size_t list_size,
            const uint8_t* list_codes,
            const idx_t* ids,
            size_t list_code_size,
            idx_t list_no,
            bool store_pairs,
            const IDSelector* sel,
            bool keep_max,
            ResultHandler& handler) final {
        const size_t code_size_base = (d + 7) / 8;

        const IDSelectorContextDispatch sel_dispatch(sel, store_pairs);

        auto scan = [&](auto multibit) {
            size_t nup = 0;
            // Refines and adds code j, given its 1-bit distance.
            auto add_code = [&](size_t j, const uint8_t* code, float dis) {
                if constexpr (decltype(multibit)::value) {
                    const auto* base_fac =
                            reinterpret_cast<const SignBitFactorsWithError*>(
                                    code + code_size_base);
                    if (!rabitq_utils::should_refine_candidate(
                                dis,
                                base_fac->f_error,
                                g_error,
                                handler.threshold,
                                keep_max)) {
                        return;
                    }
                    dis = distance_to_code_full(code);
                }
                handler.stats.scan_cnt++;
                idx_t id = store_pairs ? lo_build(list_no, j) : ids[j];

                if ((keep_max ? dis > handler.threshold
                              : dis < handler.threshold) &&
                    handler.add_result(dis, id)) {
                    handler.stats.nheap_updates++;
                    nup++;
                }
            };

            size_t j = 0;
            // Only the VPOPCNT kernel is fast enough to pay for the batching
            // and prefetch traffic; other levels keep the per-code loop below,
            // as does qb > 4, which has no batched kernel.
            if constexpr (SL == SIMDLevel::AVX512_VPOPCNT) {
                if (centered && sel == nullptr && qb <= 4) {
                    // The 1-bit estimates do not depend on the heap threshold,
                    // so computing four at a time leaves the results unchanged.
                    for (; j + 4 <= list_size; j += 4) {
                        const uint8_t* batch_codes[4];
                        for (size_t i = 0; i < 4; i++) {
                            batch_codes[i] =
                                    list_codes + (j + i) * list_code_size;
                        }
                        if constexpr (decltype(multibit)::value) {
                            // Only refined codes read their ex-bits, so the
                            // scan reads multi-bit codes with gaps that the
                            // hardware prefetchers do not follow.
                            for (size_t i = j + 4;
                                 i < std::min(j + 8, list_size);
                                 i++) {
                                const uint8_t* next =
                                        list_codes + i * list_code_size;
                                for (size_t off = 0; off < list_code_size;
                                     off += 64) {
                                    prefetch_L1(next + off);
                                }
                            }
                        }
                        uint64_t xor_dots[4];
                        rabitq::bitwise_xor_batch_4<SL>(
                                rearranged_rotated_qq.data(),
                                batch_codes,
                                code_size_base,
                                qb,
                                xor_dots);
                        for (size_t i = 0; i < 4; i++) {
                            const auto* base_fac =
                                    reinterpret_cast<const SignBitFactors*>(
                                            batch_codes[i] + code_size_base);
                            add_code(
                                    j + i,
                                    batch_codes[i],
                                    final_dot_to_1bit_distance(
                                            centered_1bit_dot(xor_dots[i]),
                                            base_fac));
                        }
                    }
                }
            }
            for (; j < list_size; j++) {
                if (sel != nullptr) {
                    idx_t id = store_pairs ? lo_build(list_no, j) : ids[j];
                    if (!sel_dispatch.is_member(
                                id, IDScanContext{ids, list_size, j})) {
                        continue;
                    }
                }
                const uint8_t* code = list_codes + j * list_code_size;
                const auto* base_fac =
                        reinterpret_cast<const SignBitFactorsWithError*>(
                                code + code_size_base);
                add_code(
                        j,
                        code,
                        distance_to_code_1bit_impl(
                                code, base_fac, code_size_base));
            }
            return nup;
        };
        return nb_bits == 1 ? scan(std::false_type{}) : scan(std::true_type{});
    }
};

// Use shared constant from RaBitQUtils
using rabitq_utils::Z_MAX_BY_QB;

} // anonymous namespace

FlatCodesDistanceComputer* RaBitQuantizer::get_distance_computer(
        uint8_t qb,
        const float* centroid_in,
        bool centered,
        bool int8_full_distance) const {
    // Dispatch on SIMDLevel once here so the distance computer methods
    // call the SIMD-specialized rabitq functions directly (no per-call
    // with_simd_level overhead).
    //
    // VPOPCNT rather than SPR: Ice Lake and Zen 4 have VPOPCNTDQ without the
    // rest of the SPR feature set. Below it, dispatch falls through to
    // rabitq_avx512.cpp.
    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_VPOPCNT>(
            [&]<SIMDLevel SL>() -> FlatCodesDistanceComputer* {
                if (qb == 0) {
                    auto dc =
                            std::make_unique<RaBitQDistanceComputerNotQ<SL>>();
                    dc->metric_type = metric_type;
                    dc->d = d;
                    dc->centroid = centroid_in;
                    dc->nb_bits = nb_bits;
                    dc->full_query.int8 = int8_full_distance;
                    dc->full_query.cb = rabitq_utils::multibit_cb(nb_bits - 1);

                    return dc.release();
                } else {
                    auto dc = std::make_unique<RaBitQDistanceComputerQ<SL>>();
                    dc->metric_type = metric_type;
                    dc->d = d;
                    dc->centroid = centroid_in;
                    dc->qb = qb;
                    dc->centered = centered;
                    dc->nb_bits = nb_bits;
                    dc->full_query.int8 = int8_full_distance;
                    dc->full_query.cb = rabitq_utils::multibit_cb(nb_bits - 1);

                    return dc.release();
                }
            });
}

} // namespace faiss
