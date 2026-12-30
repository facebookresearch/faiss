/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/impl/ScalarQuantizer.h>
#include <faiss/impl/simdlib/simdlib_dispatch.h>
#include <faiss/utils/simd_levels.h>

namespace faiss {

namespace scalar_quantizer {

using SQDistanceComputer = ScalarQuantizer::SQDistanceComputer;

/*******************************************************************
 * DistanceComputer: combines a similarity and a quantizer to do
 * code-to-vector or code-to-code comparisons
 *******************************************************************/

template <
        class Quantizer,
        class Similarity,
        SIMDLevel SL,
        bool four_acc = false>
struct DCTemplate : SQDistanceComputer {};

/// Returns components i to d - 1 of a vector, padded with zeros to the width of
/// Simd. f(j) returns component j. The SIMD distance computers use it for the
/// partial last block. The zero lanes add 0 to the L2 and inner product sums.
template <class Simd, class F>
FAISS_ALWAYS_INLINE Simd load_partial(size_t i, size_t d, F f) {
    float buf[sizeof(Simd) / sizeof(float)] = {};
    for (size_t j = i; j < d; j++) {
        buf[j - i] = f(j);
    }
    return Simd(buf);
}

template <class Quantizer, class Similarity>
struct DCTemplate<Quantizer, Similarity, SIMDLevel::NONE> : SQDistanceComputer {
    using Sim = Similarity;

    Quantizer quant;

    DCTemplate(size_t d, const std::vector<float>& trained)
            : quant(d, trained) {}

    float compute_distance(const float* x, const uint8_t* code) const {
        Similarity sim(x);
        sim.begin();
        for (size_t i = 0; i < quant.d; i++) {
            float xi = quant.reconstruct_component(code, i);
            sim.add_component(xi);
        }
        return sim.result();
    }

    float compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        Similarity sim(nullptr);
        sim.begin();
        for (size_t i = 0; i < quant.d; i++) {
            float x1 = quant.reconstruct_component(code1, i);
            float x2 = quant.reconstruct_component(code2, i);
            sim.add_component_2(x1, x2);
        }
        return sim.result();
    }

    void set_query(const float* x) final {
        q = x;
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_distance(q, code);
    }
};

/*******************************************************************
 * DistanceComputerByte: computes distances in the integer domain
 *******************************************************************/

template <class Similarity, SIMDLevel SL>
struct DistanceComputerByte : SQDistanceComputer {};

// Byte-domain distance computer for QT_8bit_direct_signed (storage is
// value+128). A level added to the sq-dispatch.h chain without a
// specialization here instantiates this empty template.
template <class Similarity, SIMDLevel SL>
struct DistanceComputerByteSigned : SQDistanceComputer {};

// QT_bf16 distance computer that encodes the query to bf16 and multiplies in
// bf16. A level defines a specialization with available = true only if the
// compiler targets bf16 dot product instructions.
template <class Similarity, SIMDLevel SL>
struct DistanceComputerBF16Dot : SQDistanceComputer {
    static constexpr bool available = false;
};

template <class Similarity>
struct DistanceComputerByte<Similarity, SIMDLevel::NONE> : SQDistanceComputer {
    using Sim = Similarity;

    int d;
    std::vector<uint8_t> tmp;

    DistanceComputerByte(int d_in, const std::vector<float>&)
            : d(d_in), tmp(d_in) {}

    int compute_code_distance(const uint8_t* code1, const uint8_t* code2)
            const {
        int accu = 0;
        for (int i = 0; i < d; i++) {
            if (Sim::metric_type == METRIC_INNER_PRODUCT) {
                accu += int(code1[i]) * code2[i];
            } else {
                int diff = int(code1[i]) - code2[i];
                accu += diff * diff;
            }
        }
        return accu;
    }

    void set_query(const float* x) final {
        for (int i = 0; i < d; i++) {
            tmp[i] = int(x[i]);
        }
    }

    int compute_distance(const float* x, const uint8_t* code) {
        set_query(x);
        return compute_code_distance(tmp.data(), code);
    }

    float symmetric_dis(idx_t i, idx_t j) override {
        return compute_code_distance(
                codes + i * code_size, codes + j * code_size);
    }

    float query_to_code(const uint8_t* code) const final {
        return compute_code_distance(tmp.data(), code);
    }
};

/*******************************************************************
 * Selection function
 *******************************************************************/

template <
        SIMDLevel SL,
        class Enable = SIMDLevelIn<
                SL,
                SIMDLevel::AVX2,
                SIMDLevel::AVX512,
                SIMDLevel::AVX512_SPR,
                SIMDLevel::ARM_NEON,
                SIMDLevel::ARM_SVE_BF16,
                SIMDLevel::RISCV_RVV>>
SQDistanceComputer* sq_select_distance_computer(
        MetricType metric,
        ScalarQuantizer::QuantizerType qtype,
        size_t d,
        const std::vector<float>& trained);

} // namespace scalar_quantizer
} // namespace faiss
