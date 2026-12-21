/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ScalarQuantizer.h>
#include <faiss/impl/scalar_quantizer/distance_computers.h>
#include <faiss/impl/scalar_quantizer/quantizers.h>
#include <faiss/impl/scalar_quantizer/scanners.h>
#include <faiss/impl/scalar_quantizer/similarities.h>
#include <faiss/impl/scalar_quantizer/sq-fp8-arm.h>
#include <faiss/index_factory.h>
#include <faiss/utils/bf16.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>
#include <faiss/utils/simd_levels.h>

namespace {

std::vector<float> make_normalized_vectors(size_t n, size_t d) {
    std::vector<float> x(n * d);
    faiss::float_randn(x.data(), x.size(), 1234);
    faiss::fvec_renorm_L2(d, n, x.data());
    return x;
}

template <int NBits>
using ScalarLloydMaxQuantizer = faiss::scalar_quantizer::
        QuantizerLloydMax<NBits, faiss::SIMDLevel::NONE>;

template <int NBits>
using ScalarLloydMaxL2DistanceComputer = faiss::scalar_quantizer::DCTemplate<
        ScalarLloydMaxQuantizer<NBits>,
        faiss::scalar_quantizer::SimilarityL2<faiss::SIMDLevel::NONE>,
        faiss::SIMDLevel::NONE>;

template <int NBits>
using ScalarLloydMaxL2Scanner = faiss::scalar_quantizer::IVFSQScannerL2<
        ScalarLloydMaxL2DistanceComputer<NBits>>;

faiss::ScalarQuantizer make_trained_lloyd_max_sq(
        size_t d,
        faiss::ScalarQuantizer::QuantizerType qtype) {
    const size_t n = 128;
    std::vector<float> x = make_normalized_vectors(n, d);
    faiss::ScalarQuantizer sq(d, qtype);
    sq.train(n, x.data());
    return sq;
}

struct ScopedSIMDLevel {
    faiss::SIMDLevel original_level;

    explicit ScopedSIMDLevel(faiss::SIMDLevel level)
            : original_level(faiss::SIMDConfig::get_level()) {
        faiss::SIMDConfig::set_level(level);
    }

    ~ScopedSIMDLevel() {
        faiss::SIMDConfig::set_level(original_level);
    }
};

std::vector<faiss::SIMDLevel> available_lloyd_max_simd_levels() {
    std::vector<faiss::SIMDLevel> levels;
    for (faiss::SIMDLevel level :
         {faiss::SIMDLevel::AVX512,
          faiss::SIMDLevel::AVX2,
          faiss::SIMDLevel::ARM_NEON}) {
        if (faiss::SIMDConfig::is_simd_level_available(level)) {
            levels.push_back(level);
        }
    }
    return levels;
}

// SIMD levels with scalar-quantizer kernels that can be checked for parity
// against the scalar (NONE) path. Unlike dispatch tests, parity tests do not
// require dimension restrictions, so RISCV_RVV (no alignment constraints)
// is included here.
std::vector<faiss::SIMDLevel> available_sq_parity_simd_levels() {
    std::vector<faiss::SIMDLevel> levels;
    for (faiss::SIMDLevel level :
         {faiss::SIMDLevel::AVX512,
          faiss::SIMDLevel::AVX2,
          faiss::SIMDLevel::ARM_NEON,
          faiss::SIMDLevel::RISCV_RVV}) {
        if (faiss::SIMDConfig::is_simd_level_available(level)) {
            levels.push_back(level);
        }
    }
    return levels;
}

std::vector<faiss::SIMDLevel> available_fp8_test_levels() {
    auto levels = available_sq_parity_simd_levels();
    if (faiss::SIMDConfig::is_simd_level_available(faiss::SIMDLevel::NONE)) {
        levels.push_back(faiss::SIMDLevel::NONE);
    }
    if (levels.empty()) {
        levels.push_back(faiss::SIMDConfig::get_level());
    }
    return levels;
}

template <int NBits>
void expect_lloyd_max_simd_dispatch_for_compatible_dim(
        faiss::SIMDLevel level,
        faiss::ScalarQuantizer::QuantizerType qtype) {
    ScopedSIMDLevel scoped(level);
    const size_t d = 32;
    faiss::ScalarQuantizer sq = make_trained_lloyd_max_sq(d, qtype);

    std::unique_ptr<faiss::ScalarQuantizer::SQuantizer> quantizer(
            sq.select_quantizer());
    ASSERT_NE(quantizer, nullptr);

    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(
            sq.get_distance_computer(faiss::METRIC_L2));
    ASSERT_NE(dc, nullptr);

    std::unique_ptr<faiss::InvertedListScanner> scanner(
            sq.select_InvertedListScanner(
                    faiss::METRIC_L2, nullptr, false, nullptr, false));
    ASSERT_NE(scanner, nullptr);

    auto* quantizer_raw = quantizer.get();
    auto* dc_raw = dc.get();
    auto* scanner_raw = scanner.get();

    EXPECT_NE(typeid(*quantizer_raw), typeid(ScalarLloydMaxQuantizer<NBits>));
    EXPECT_NE(typeid(*dc_raw), typeid(ScalarLloydMaxL2DistanceComputer<NBits>));
    EXPECT_NE(typeid(*scanner_raw), typeid(ScalarLloydMaxL2Scanner<NBits>));
}

template <int NBits>
void expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim(
        faiss::SIMDLevel level,
        size_t d,
        faiss::ScalarQuantizer::QuantizerType qtype) {
    ScopedSIMDLevel scoped(level);
    faiss::ScalarQuantizer sq = make_trained_lloyd_max_sq(d, qtype);

    std::unique_ptr<faiss::ScalarQuantizer::SQuantizer> quantizer(
            sq.select_quantizer());
    ASSERT_NE(quantizer, nullptr);

    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(
            sq.get_distance_computer(faiss::METRIC_L2));
    ASSERT_NE(dc, nullptr);

    std::unique_ptr<faiss::InvertedListScanner> scanner(
            sq.select_InvertedListScanner(
                    faiss::METRIC_L2, nullptr, false, nullptr, false));
    ASSERT_NE(scanner, nullptr);

    auto* quantizer_raw = quantizer.get();
    auto* dc_raw = dc.get();
    auto* scanner_raw = scanner.get();

    EXPECT_EQ(typeid(*quantizer_raw), typeid(ScalarLloydMaxQuantizer<NBits>));
    EXPECT_EQ(typeid(*dc_raw), typeid(ScalarLloydMaxL2DistanceComputer<NBits>));
    EXPECT_EQ(typeid(*scanner_raw), typeid(ScalarLloydMaxL2Scanner<NBits>));
}

// Random data never lands exactly on a boundary, so the distance-path parity
// checks cannot catch a SIMD encoder whose tie-break differs from the scalar
// upper_bound (x == b encodes to the upper bin). Encode the boundaries
// themselves and require byte-identical codes.
void check_lloyd_max_boundary_encode_parity(
        faiss::SIMDLevel level,
        faiss::ScalarQuantizer::QuantizerType qtype) {
    ScopedSIMDLevel scoped(level);
    const size_t d = 32;
    faiss::ScalarQuantizer sq = make_trained_lloyd_max_sq(d, qtype);

    const size_t k = (sq.trained.size() + 1) / 2;
    const float* boundaries = sq.trained.data() + k;
    std::vector<float> x(d);
    for (size_t i = 0; i < d; i++) {
        x[i] = boundaries[i % (k - 1)];
    }
    x[d - 2] = 0.0f;
    x[d - 1] = -0.0f;

    std::unique_ptr<faiss::ScalarQuantizer::SQuantizer> scalar_quant(
            faiss::scalar_quantizer::sq_select_quantizer<
                    faiss::SIMDLevel::NONE>(qtype, d, sq.trained));
    std::unique_ptr<faiss::ScalarQuantizer::SQuantizer> simd_quant(
            sq.select_quantizer());
    ASSERT_NE(scalar_quant, nullptr);
    ASSERT_NE(simd_quant, nullptr);

    std::vector<uint8_t> ref(sq.code_size, 0), out(sq.code_size, 0);
    scalar_quant->encode_vector(x.data(), ref.data());
    simd_quant->encode_vector(x.data(), out.data());
    EXPECT_EQ(ref, out);
}

// Parity between a SIMD level and the scalar (NONE) path for one quantizer
// type, metric and dimension. For SIMD distance computers that round the query
// to bf16, pass bf16_query_tolerance. The scalar path then gets the rounded
// query, so only the summation order differs and the tolerance is tighter. The
// distances must also be within bf16_query_tolerance of the scalar distances
// for the float query.
void check_sq_distance_path_parity(
        faiss::SIMDLevel level,
        faiss::ScalarQuantizer::QuantizerType qtype,
        faiss::MetricType metric,
        size_t d,
        float bf16_query_tolerance = 0) {
    ScopedSIMDLevel scoped(level);
    const size_t n = 64;
    std::vector<float> xb = make_normalized_vectors(n, d);
    std::vector<float> xq = make_normalized_vectors(1, d);
    std::vector<float> xq_ref = xq;
    if (bf16_query_tolerance > 0) {
        for (float& x : xq_ref) {
            x = faiss::decode_bf16(faiss::encode_bf16(x));
        }
    }

    faiss::ScalarQuantizer sq(d, qtype);
    sq.train(n, xb.data());

    std::vector<uint8_t> codes(sq.code_size * n, 0);
    sq.compute_codes(xb.data(), codes.data(), n);

    // fp16/bf16/fp8 codes are raw float bit patterns: arbitrary bytes can
    // decode to NaN, so only codes produced by compute_codes are checked for
    // those.
    const bool arbitrary_bytes_ok = qtype != faiss::ScalarQuantizer::QT_fp16 &&
            qtype != faiss::ScalarQuantizer::QT_bf16 &&
            qtype != faiss::ScalarQuantizer::QT_fp8_e4m3;

    std::vector<uint8_t> zero_code(sq.code_size, 0);
    std::vector<uint8_t> max_code(sq.code_size, 0xff);
    std::vector<const uint8_t*> query_codes = {
            codes.data(),
            codes.data() + sq.code_size,
            codes.data() + 2 * sq.code_size,
            codes.data() + 3 * sq.code_size};
    if (arbitrary_bytes_ok) {
        query_codes.push_back(zero_code.data());
        query_codes.push_back(max_code.data());
    }

    std::unique_ptr<faiss::ScalarQuantizer::SQuantizer> scalar_quant(
            faiss::scalar_quantizer::sq_select_quantizer<
                    faiss::SIMDLevel::NONE>(qtype, d, sq.trained));
    std::unique_ptr<faiss::ScalarQuantizer::SQuantizer> simd_quant(
            sq.select_quantizer());
    ASSERT_NE(scalar_quant, nullptr);
    ASSERT_NE(simd_quant, nullptr);

    for (const uint8_t* code : query_codes) {
        std::vector<float> ref(d), out(d);
        scalar_quant->decode_vector(code, ref.data());
        simd_quant->decode_vector(code, out.data());
        for (size_t j = 0; j < d; j++) {
            EXPECT_NEAR(
                    ref[j], out[j], 1e-5 * std::max(1.0f, std::fabs(ref[j])));
        }
    }

    const float rel_tolerance = bf16_query_tolerance > 0 ? 1e-5f : 5e-3f;
    auto expect_distance_near = [&](float ref, float out) {
        EXPECT_NEAR(ref, out, rel_tolerance * std::max(1.0f, std::fabs(ref)));
    };

    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> scalar_dc(
            faiss::scalar_quantizer::sq_select_distance_computer<
                    faiss::SIMDLevel::NONE>(metric, qtype, d, sq.trained));
    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> simd_dc(
            sq.get_distance_computer(metric));
    ASSERT_NE(scalar_dc, nullptr);
    ASSERT_NE(simd_dc, nullptr);

    scalar_dc->set_query(xq_ref.data());
    simd_dc->set_query(xq.data());

    for (const uint8_t* code : query_codes) {
        expect_distance_near(
                scalar_dc->query_to_code(code), simd_dc->query_to_code(code));
    }

    float scalar_dis[4], simd_dis[4];
    scalar_dc->query_to_codes_batch_4(
            query_codes[0],
            query_codes[1],
            query_codes[2],
            query_codes[3],
            scalar_dis[0],
            scalar_dis[1],
            scalar_dis[2],
            scalar_dis[3]);
    simd_dc->query_to_codes_batch_4(
            query_codes[0],
            query_codes[1],
            query_codes[2],
            query_codes[3],
            simd_dis[0],
            simd_dis[1],
            simd_dis[2],
            simd_dis[3]);
    const bool is_uniform = qtype == faiss::ScalarQuantizer::QT_8bit_uniform ||
            qtype == faiss::ScalarQuantizer::QT_4bit_uniform;
    for (int k = 0; k < 4; k++) {
        expect_distance_near(scalar_dis[k], simd_dis[k]);
        if (is_uniform) {
            expect_distance_near(
                    simd_dis[k], simd_dc->query_to_code(query_codes[k]));
        } else if (level == faiss::SIMDLevel::AVX2 && !arbitrary_bytes_ok) {
            const float single = simd_dc->query_to_code(query_codes[k]);
            EXPECT_EQ(std::memcmp(&simd_dis[k], &single, sizeof(float)), 0);
        } else {
            EXPECT_EQ(simd_dis[k], simd_dc->query_to_code(query_codes[k]));
        }
    }

    if (bf16_query_tolerance > 0) {
        std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> float_dc(
                faiss::scalar_quantizer::sq_select_distance_computer<
                        faiss::SIMDLevel::NONE>(metric, qtype, d, sq.trained));
        float_dc->set_query(xq.data());
        for (const uint8_t* code : query_codes) {
            EXPECT_NEAR(
                    float_dc->query_to_code(code),
                    simd_dc->query_to_code(code),
                    bf16_query_tolerance);
        }
    }

    std::vector<uint8_t> bundle(4 * sq.code_size, 0);
    for (int k = 0; k < 4; k++) {
        std::memcpy(
                bundle.data() + k * sq.code_size, query_codes[k], sq.code_size);
    }
    scalar_dc->codes = bundle.data();
    scalar_dc->code_size = sq.code_size;
    simd_dc->codes = bundle.data();
    simd_dc->code_size = sq.code_size;

    const std::array<std::pair<faiss::idx_t, faiss::idx_t>, 4> pairs = {{
            {0, 1},
            {0, 2},
            {1, 3},
            {2, 3},
    }};
    for (const auto& [lhs, rhs] : pairs) {
        expect_distance_near(
                scalar_dc->symmetric_dis(lhs, rhs),
                simd_dc->symmetric_dis(lhs, rhs));
    }

    std::unique_ptr<faiss::InvertedListScanner> scalar_scanner(
            faiss::scalar_quantizer::sq_select_InvertedListScanner<
                    faiss::SIMDLevel::NONE>(
                    qtype,
                    metric,
                    d,
                    sq.code_size,
                    sq.trained,
                    nullptr,
                    false,
                    nullptr,
                    false));
    std::unique_ptr<faiss::InvertedListScanner> simd_scanner(
            sq.select_InvertedListScanner(
                    metric, nullptr, false, nullptr, false));
    ASSERT_NE(scalar_scanner, nullptr);
    ASSERT_NE(simd_scanner, nullptr);

    scalar_scanner->set_query(xq_ref.data());
    simd_scanner->set_query(xq.data());
    scalar_scanner->set_list(0, 0.0f);
    simd_scanner->set_list(0, 0.0f);

    for (const uint8_t* code : query_codes) {
        expect_distance_near(
                scalar_scanner->distance_to_code(code),
                simd_scanner->distance_to_code(code));
    }
}

// Verify every code value (0..2^bits-1) in each of the 8 lanes of an 8-dim
// block, with the single-code buffer sized to exact sq.code_size (4 bytes for
// 4-bit, 6 bytes for 6-bit) so an 8-byte over-read faults under ASAN.
void check_subbyte_codec_all_lanes(
        faiss::SIMDLevel level,
        faiss::ScalarQuantizer::QuantizerType qtype,
        int bits,
        faiss::MetricType metric) {
    ScopedSIMDLevel scoped(level);
    constexpr size_t d = 8;
    const int num_levels = 1 << bits;

    faiss::ScalarQuantizer sq(d, qtype);
    if (qtype == faiss::ScalarQuantizer::QT_4bit_uniform) {
        sq.trained = {-1.0f, 2.0f};
    } else {
        sq.trained.resize(2 * d);
        for (size_t j = 0; j < d; j++) {
            sq.trained[j] = -0.5f - 0.1f * static_cast<float>(j);
            sq.trained[d + j] = 1.2f + 0.15f * static_cast<float>(j);
        }
    }

    std::unique_ptr<faiss::ScalarQuantizer::SQuantizer> scalar_quant(
            faiss::scalar_quantizer::sq_select_quantizer<
                    faiss::SIMDLevel::NONE>(qtype, d, sq.trained));
    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> scalar_dc(
            faiss::scalar_quantizer::sq_select_distance_computer<
                    faiss::SIMDLevel::NONE>(metric, qtype, d, sq.trained));
    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> simd_dc(
            sq.get_distance_computer(metric));
    ASSERT_NE(scalar_quant, nullptr);
    ASSERT_NE(scalar_dc, nullptr);
    ASSERT_NE(simd_dc, nullptr);

    std::vector<float> xq(d);
    for (size_t j = 0; j < d; j++) {
        xq[j] = 0.25f * static_cast<float>(j + 1);
    }
    scalar_dc->set_query(xq.data());
    simd_dc->set_query(xq.data());

    for (int v = 0; v < num_levels; v++) {
        std::vector<float> x(d);
        for (size_t j = 0; j < d; j++) {
            const int code_val =
                    (v + static_cast<int>(j) * 7) & (num_levels - 1);
            const float unit =
                    (static_cast<float>(code_val) + 0.5f) / (num_levels - 1);
            const float vmin =
                    (qtype == faiss::ScalarQuantizer::QT_4bit_uniform)
                    ? sq.trained[0]
                    : sq.trained[j];
            const float vdiff =
                    (qtype == faiss::ScalarQuantizer::QT_4bit_uniform)
                    ? sq.trained[1]
                    : sq.trained[d + j];
            x[j] = vmin + unit * vdiff;
        }
        // Allocate exact code_size bytes so a wider read is out-of-bounds.
        std::vector<uint8_t> exact_code(sq.code_size, 0);
        scalar_quant->encode_vector(x.data(), exact_code.data());
        for (size_t j = 0; j < d; j++) {
            const int code_val =
                    (v + static_cast<int>(j) * 7) & (num_levels - 1);
            const float expected_unit =
                    (static_cast<float>(code_val) + 0.5f) / (num_levels - 1);
            const float actual_unit = (bits == 4)
                    ? faiss::scalar_quantizer::Codec4bit<
                              faiss::SIMDLevel::NONE>::
                              decode_component(exact_code.data(), j)
                    : faiss::scalar_quantizer::Codec6bit<
                              faiss::SIMDLevel::NONE>::
                              decode_component(exact_code.data(), j);
            EXPECT_FLOAT_EQ(actual_unit, expected_unit);
        }

        EXPECT_NEAR(
                scalar_dc->query_to_code(exact_code.data()),
                simd_dc->query_to_code(exact_code.data()),
                1e-5f);
    }
}

// The IVF scanner scores most codes of an inverted list four at a time and
// the rest one at a time, so the batch must return exactly the single-code
// distances. Both are also checked against the inner product with the
// decoded vectors, which bounds the rounding of the precomputed QT_8bit form
// much tighter than the parity check against the scalar path.
void check_sq8_ip_batch_matches_single(faiss::SIMDLevel level, size_t d) {
    ScopedSIMDLevel scoped(level);
    const size_t n = 64;
    std::vector<float> xb = make_normalized_vectors(n, d);
    std::vector<float> xq(d);
    faiss::float_randn(xq.data(), d, 4321);
    faiss::fvec_renorm_L2(d, 1, xq.data());

    faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_8bit);
    sq.train(n, xb.data());
    std::vector<uint8_t> codes(sq.code_size * n);
    sq.compute_codes(xb.data(), codes.data(), n);
    std::vector<float> decoded(n * d);
    sq.decode(codes.data(), decoded.data(), n);

    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(
            sq.get_distance_computer(faiss::METRIC_INNER_PRODUCT));
    ASSERT_NE(dc, nullptr);
    dc->set_query(xq.data());

    const size_t cs = sq.code_size;
    for (size_t i = 0; i < n; i += 4) {
        const uint8_t* c = codes.data() + i * cs;
        float dis[4];
        dc->query_to_codes_batch_4(
                c,
                c + cs,
                c + 2 * cs,
                c + 3 * cs,
                dis[0],
                dis[1],
                dis[2],
                dis[3]);
        for (size_t k = 0; k < 4; k++) {
            EXPECT_EQ(dis[k], dc->query_to_code(c + k * cs));
            double ref = 0;
            for (size_t j = 0; j < d; j++) {
                ref += double(xq[j]) * decoded[(i + k) * d + j];
            }
            EXPECT_NEAR(dis[k], ref, 1e-5);
        }
    }
}

void check_tqmse_roundtrip(
        size_t d,
        faiss::ScalarQuantizer::QuantizerType qtype) {
    const size_t n = 128;
    std::vector<float> x = make_normalized_vectors(n, d);
    faiss::ScalarQuantizer sq(d, qtype);

    sq.train(n, x.data());

    std::vector<uint8_t> codes(sq.code_size * n, 0);
    sq.compute_codes(x.data(), codes.data(), n);

    std::vector<float> decoded(n * d);
    sq.decode(codes.data(), decoded.data(), n);

    for (float v : decoded) {
        EXPECT_TRUE(std::isfinite(v));
        EXPECT_LE(v, 1.0f);
        EXPECT_GE(v, -1.0f);
    }
}

void check_eden_roundtrip(
        size_t d,
        faiss::ScalarQuantizer::QuantizerType qtype) {
    const size_t n = 128;
    std::vector<float> x = make_normalized_vectors(n, d);
    faiss::ScalarQuantizer sq(d, qtype);

    sq.train(0, nullptr);

    std::vector<uint8_t> codes(sq.code_size * n, 0);
    sq.compute_codes(x.data(), codes.data(), n);

    std::vector<float> decoded(n * d);
    sq.decode(codes.data(), decoded.data(), n);

    for (float v : decoded) {
        EXPECT_TRUE(std::isfinite(v));
    }
}

} // namespace

TEST(ScalarQuantizer, RSQuantilesClamping) {
    int d = 8;
    int n = 100;

    std::vector<float> x(d * n);
    for (size_t i = 0; i < x.size(); i++) {
        x[i] = static_cast<float>(i % 100);
    }

    faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_8bit);
    sq.rangestat = faiss::ScalarQuantizer::RS_quantiles;

    sq.rangestat_arg = 0.05f;
    ASSERT_NO_THROW(sq.train(n, x.data()));

    sq.rangestat_arg = 0.0f;
    ASSERT_NO_THROW(sq.train(n, x.data()));

    sq.rangestat_arg = -0.1f;
    ASSERT_NO_THROW(sq.train(n, x.data()));

    sq.rangestat_arg = 0.8f;
    ASSERT_NO_THROW(sq.train(n, x.data()));

    sq.rangestat_arg = 0.5f;
    ASSERT_NO_THROW(sq.train(n, x.data()));
}

TEST(ScalarQuantizer, MinimalTraining) {
    std::vector<float> x = {1.0f, 2.0f, 3.0f, 4.0f};
    using SQ = faiss::ScalarQuantizer;
    for (auto qt : {
                 SQ::QT_4bit,
                 SQ::QT_4bit_uniform,
                 SQ::QT_6bit,
                 SQ::QT_8bit,
                 SQ::QT_8bit_uniform,
         }) {
        SCOPED_TRACE(qt);
        for (size_t d : {1, 2}) {
            faiss::IndexScalarQuantizer index(d, qt);
            index.sq.rangestat = SQ::RS_minmax;
            EXPECT_THROW(index.train(0, x.data()), faiss::FaissException);
            EXPECT_THROW(index.train(1, nullptr), faiss::FaissException);
            EXPECT_NO_THROW(index.train(1, x.data()));
        }
    }
}

TEST(ScalarQuantizer, RVVDirect8bitEncodingMatchesTruncation) {
    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::RISCV_RVV)) {
        GTEST_SKIP() << "RVV is not available";
    }
    ScopedSIMDLevel scoped(faiss::SIMDLevel::RISCV_RVV);
    // Negative fractions greater than -1 truncate to the valid code zero.
    // Inputs outside (-1, 256) have no portable scalar conversion contract.
    const std::vector<float> values = {
            std::nextafter(-1.0f, 0.0f),
            -0.75f,
            -0.0f,
            std::nextafter(0.0f, -1.0f),
            0.0f,
            std::nextafter(0.0f, 1.0f),
            std::nextafter(1.0f, 0.0f),
            1.0f,
            std::nextafter(1.0f, 2.0f),
            127.75f,
            128.5f,
            254.999f,
            255.0f,
            std::nextafter(256.0f, 0.0f)};
    for (size_t d : {0, 1, 15, 16, 17, 31, 32, 33, 65, 769}) {
        SCOPED_TRACE(d);
        const size_t n = 3;
        std::vector<float> input(d * n + 1);
        std::vector<uint8_t> expected(d * n + 32, 0xa5);
        for (size_t i = 0; i < d * n; ++i) {
            input[i] = values[i % values.size()];
            expected[16 + i] = static_cast<uint8_t>(input[i]);
        }
        std::vector<uint8_t> actual(d * n + 32, 0xa5);
        faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_8bit_direct);
        sq.compute_codes(input.data(), actual.data() + 16, n);
        EXPECT_EQ(actual, expected);
    }
}

TEST(TestSQ0bit, CoarseOnlySearch) {
    int d = 64;
    int nlist = 8;
    int nb = 1000;
    int nq = 10;
    int k = 5;

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> distrib(0.0f, 1.0f);
    std::vector<float> xb(nb * d), xq(nq * d);
    for (int i = 0; i < nb * d; i++) {
        xb[i] = distrib(rng);
    }
    for (int i = 0; i < nq * d; i++) {
        xq[i] = distrib(rng);
    }

    faiss::IndexFlatL2 quantizer(d);
    faiss::IndexIVFScalarQuantizer index(
            &quantizer,
            d,
            nlist,
            faiss::ScalarQuantizer::QT_0bit,
            faiss::METRIC_L2,
            false);
    EXPECT_EQ(index.code_size, 0);

    index.train(nb, xb.data());
    index.add(nb, xb.data());

    index.nprobe = nlist;
    std::vector<float> distances(nq * k);
    std::vector<faiss::idx_t> labels(nq * k);
    index.search(nq, xq.data(), k, distances.data(), labels.data());

    std::vector<float> coarse_dis(nq * nlist);
    std::vector<faiss::idx_t> coarse_ids(nq * nlist);
    quantizer.search(
            nq, xq.data(), nlist, coarse_dis.data(), coarse_ids.data());

    for (int q = 0; q < nq; q++) {
        float ivf_dis = distances[q * k];
        bool found = false;
        for (int j = 0; j < nlist; j++) {
            if (std::abs(ivf_dis - coarse_dis[q * nlist + j]) < 1e-5) {
                found = true;
                break;
            }
        }
        EXPECT_TRUE(found) << "IVF distance " << ivf_dis
                           << " not found in coarse distances for query " << q;
    }
}

TEST(TestSQ0bit, InnerProduct) {
    int d = 64;
    int nlist = 4;
    int nb = 500;
    int nq = 5;
    int k = 3;

    std::mt19937 rng2(43);
    std::uniform_real_distribution<float> distrib2(0.0f, 1.0f);
    std::vector<float> xb(nb * d), xq(nq * d);
    for (int i = 0; i < nb * d; i++) {
        xb[i] = distrib2(rng2);
    }
    for (int i = 0; i < nq * d; i++) {
        xq[i] = distrib2(rng2);
    }

    faiss::IndexFlatIP quantizer(d);
    faiss::IndexIVFScalarQuantizer index(
            &quantizer,
            d,
            nlist,
            faiss::ScalarQuantizer::QT_0bit,
            faiss::METRIC_INNER_PRODUCT,
            false);

    index.train(nb, xb.data());
    index.add(nb, xb.data());

    index.nprobe = nlist;
    std::vector<float> distances(nq * k);
    std::vector<faiss::idx_t> labels(nq * k);
    index.search(nq, xq.data(), k, distances.data(), labels.data());

    for (int q = 0; q < nq; q++) {
        EXPECT_GE(labels[q * k], 0);
    }
}

TEST(ScalarQuantizer, EDENEncodeDecode) {
    check_eden_roundtrip(32, faiss::ScalarQuantizer::QT_1bit_eden);
    check_eden_roundtrip(32, faiss::ScalarQuantizer::QT_2bit_eden);
    check_eden_roundtrip(32, faiss::ScalarQuantizer::QT_3bit_eden);
    check_eden_roundtrip(32, faiss::ScalarQuantizer::QT_4bit_eden);
    check_eden_roundtrip(32, faiss::ScalarQuantizer::QT_5bit_eden);
    check_eden_roundtrip(32, faiss::ScalarQuantizer::QT_6bit_eden);
    check_eden_roundtrip(32, faiss::ScalarQuantizer::QT_7bit_eden);
    check_eden_roundtrip(32, faiss::ScalarQuantizer::QT_8bit_eden);
}

TEST(ScalarQuantizer, TQMSENonSimdDims) {
    check_tqmse_roundtrip(7, faiss::ScalarQuantizer::QT_1bit_tqmse);
    check_tqmse_roundtrip(9, faiss::ScalarQuantizer::QT_2bit_tqmse);
    check_tqmse_roundtrip(11, faiss::ScalarQuantizer::QT_3bit_tqmse);
    check_tqmse_roundtrip(13, faiss::ScalarQuantizer::QT_4bit_tqmse);
    check_tqmse_roundtrip(33, faiss::ScalarQuantizer::QT_8bit_tqmse);
}

TEST(ScalarQuantizer, LloydMaxSimdDispatchSelection) {
    const std::vector<faiss::SIMDLevel> levels =
            available_lloyd_max_simd_levels();
    if (levels.empty()) {
        GTEST_SKIP() << "No SIMD level available for Lloyd-Max dispatch tests";
    }

    using SQ = faiss::ScalarQuantizer;
    for (faiss::SIMDLevel level : levels) {
        SCOPED_TRACE(faiss::to_string(level));
        expect_lloyd_max_simd_dispatch_for_compatible_dim<1>(
                level, SQ::QT_1bit_tqmse);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<1>(
                level, SQ::QT_1bit_eden);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<2>(
                level, SQ::QT_2bit_tqmse);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<2>(
                level, SQ::QT_2bit_eden);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<3>(
                level, SQ::QT_3bit_tqmse);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<3>(
                level, SQ::QT_3bit_eden);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<4>(
                level, SQ::QT_4bit_tqmse);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<4>(
                level, SQ::QT_4bit_eden);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<8>(
                level, SQ::QT_8bit_tqmse);
        expect_lloyd_max_simd_dispatch_for_compatible_dim<8>(
                level, SQ::QT_8bit_eden);

        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<1>(
                level, 7, SQ::QT_1bit_tqmse);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<1>(
                level, 7, SQ::QT_1bit_eden);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<2>(
                level, 9, SQ::QT_2bit_tqmse);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<2>(
                level, 9, SQ::QT_2bit_eden);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<3>(
                level, 11, SQ::QT_3bit_tqmse);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<3>(
                level, 11, SQ::QT_3bit_eden);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<4>(
                level, 13, SQ::QT_4bit_tqmse);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<4>(
                level, 13, SQ::QT_4bit_eden);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<8>(
                level, 33, SQ::QT_8bit_tqmse);
        expect_lloyd_max_simd_dispatch_fallback_for_incompatible_dim<8>(
                level, 33, SQ::QT_8bit_eden);
    }
}

TEST(ScalarQuantizer, FP8TrainingScale) {
    for (size_t d : {3, 4, 5, 6, 7, 8, 9, 16, 17, 20, 31, 32, 33}) {
        for (size_t peak : {size_t(0), d / 4, d / 2, 3 * d / 4, d - 1}) {
            SCOPED_TRACE(testing::Message() << "d=" << d << " peak=" << peak);
            std::vector<float> input(2 * d, 2.0f);
            input[peak] = -4.0f;
            input[d + peak] = 10.0f;
            const size_t nan_column = (peak + (d == 8 ? 4 : 1)) % d;
            input[nan_column] = std::numeric_limits<float>::quiet_NaN();

            faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_fp8_e4m3);
            sq.train(2, input.data());

            EXPECT_EQ(sq.trained[0], 1.0f / 64.0f);
            EXPECT_EQ(sq.trained[1 + peak], 3.0f);
        }
    }
}

TEST(ScalarQuantizer, FP8TinyScales) {
    for (auto level : available_fp8_test_levels()) {
        ScopedSIMDLevel scoped(level);
        for (size_t d : {size_t(7), size_t(16), size_t(48)}) {
            for (float magnitude :
                 {0.0f,
                  std::numeric_limits<float>::denorm_min(),
                  1e-38f,
                  std::numeric_limits<float>::min(),
                  1e-35f}) {
                SCOPED_TRACE(
                        testing::Message() << faiss::to_string(level) << " d="
                                           << d << " magnitude=" << magnitude);
                std::vector<float> tiny(2 * d, 0.0f);
                tiny[0] = magnitude;
                tiny[d] = -magnitude;
                faiss::ScalarQuantizer trained(
                        d, faiss::ScalarQuantizer::QT_fp8_e4m3);
                trained.train(2, tiny.data());
                ASSERT_GT(trained.trained[0], 0.0f);
                ASSERT_TRUE(std::isfinite(1.0f / trained.trained[0]));
                std::vector<uint8_t> encoded(2 * d);
                std::vector<float> decoded(2 * d);
                trained.compute_codes(tiny.data(), encoded.data(), 2);
                trained.decode(encoded.data(), decoded.data(), 2);
                for (float x : decoded) {
                    ASSERT_TRUE(std::isfinite(x));
                }

                // Use ordinary database values to expose invalid query codes
                // even when tiny-query squared norms underflow to zero.
                faiss::ScalarQuantizer sq(
                        d, faiss::ScalarQuantizer::QT_fp8_e4m3);
                sq.trained.assign(d + 1, 0.0f);
                sq.trained[0] = 1.0f;
                std::vector<float> database(d, 1.0f);
                std::vector<uint8_t> code(d);
                sq.compute_codes(database.data(), code.data(), 1);
                for (auto metric :
                     {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
                    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer>
                            dc(sq.get_distance_computer(metric));
                    dc->set_query(tiny.data());
                    const float single = dc->query_to_code(code.data());
                    ASSERT_TRUE(std::isfinite(single));
                    if (metric == faiss::METRIC_L2) {
                        EXPECT_EQ(single, float(d));
                    } else {
                        EXPECT_NEAR(
                                single,
                                magnitude,
                                magnitude * 0.125f +
                                        std::numeric_limits<float>::min() /
                                                512);
                    }
                    float batch[4];
                    dc->query_to_codes_batch_4(
                            code.data(),
                            code.data(),
                            code.data(),
                            code.data(),
                            batch[0],
                            batch[1],
                            batch[2],
                            batch[3]);
                    for (float x : batch) {
                        EXPECT_EQ(x, single);
                    }
                }
            }
        }
    }
}

TEST(ScalarQuantizer, FP8SingleBatchExactParity) {
    std::mt19937 rng(123);
    std::uniform_real_distribution<float> delta(-0.1f, 0.1f);
    for (auto level : available_fp8_test_levels()) {
        ScopedSIMDLevel scoped(level);
        for (size_t d : {1, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 96, 97}) {
            for (float scale : {0.01f, 1.0f, 4096.0f}) {
                faiss::ScalarQuantizer sq(
                        d, faiss::ScalarQuantizer::QT_fp8_e4m3);
                sq.trained.assign(d + 1, scale * 0.25f);
                sq.trained[0] = scale;
                std::vector<float> database(4 * d), query(d);
                std::vector<uint8_t> codes(4 * d);
                for (float& x : database) {
                    x = scale * (1.0f + delta(rng));
                }
                sq.compute_codes(database.data(), codes.data(), 4);
                for (auto metric :
                     {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
                    SCOPED_TRACE(
                            testing::Message()
                            << faiss::to_string(level) << " d=" << d
                            << " scale=" << scale << " metric=" << metric);
                    std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer>
                            dc(sq.get_distance_computer(metric));
                    for (size_t repeat = 0; repeat < 64; ++repeat) {
                        for (size_t j = 0; j < d; ++j) {
                            query[j] = database[j] + scale * delta(rng);
                        }
                        dc->set_query(query.data());
                        float batch[4];
                        dc->query_to_codes_batch_4(
                                codes.data(),
                                codes.data() + d,
                                codes.data() + 2 * d,
                                codes.data() + 3 * d,
                                batch[0],
                                batch[1],
                                batch[2],
                                batch[3]);
                        for (size_t j = 0; j < 4; ++j) {
                            ASSERT_TRUE(std::isfinite(batch[j]));
                            EXPECT_EQ(
                                    batch[j],
                                    dc->query_to_code(codes.data() + j * d));
                        }
                    }
                }
            }
        }
    }
}

// QT_fp8_e4m3: compare each available SIMD path against the scalar path.
// Cover short vectors and boundaries around full and partial FP8 blocks.
TEST(ScalarQuantizer, FP8DistancePathParity) {
    const std::vector<faiss::SIMDLevel> levels =
            available_sq_parity_simd_levels();
    if (levels.empty()) {
        GTEST_SKIP() << "No SIMD level available for FP8 parity tests";
    }
    const std::vector<size_t> dims = {
            1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 96, 97, 100, 768};
    for (faiss::SIMDLevel level : levels) {
        for (size_t d : dims) {
            for (auto metric :
                 {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
                SCOPED_TRACE(
                        testing::Message() << faiss::to_string(level) << " d="
                                           << d << " metric=" << metric);
                check_sq_distance_path_parity(
                        level, faiss::ScalarQuantizer::QT_fp8_e4m3, metric, d);
            }
        }
    }
}

TEST(ScalarQuantizer, FP8NativeDispatch) {
#if defined(__aarch64__)
    using faiss::scalar_quantizer::sq_fp8_arm_distance_computer;
    using faiss::scalar_quantizer::sq_fp8_arm_InvertedListScanner;
    using SQDistanceComputer = faiss::ScalarQuantizer::SQDistanceComputer;

    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::ARM_NEON)) {
        GTEST_SKIP() << "Arm NEON unavailable";
    }

    ScopedSIMDLevel scoped(faiss::SIMDLevel::ARM_NEON);
    for (size_t d :
         {1, 7, 15, 16, 17, 31, 32, 33, 47, 48, 49, 63, 96, 97, 100, 768}) {
        faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_fp8_e4m3);
        for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
            SCOPED_TRACE(
                    testing::Message() << "d=" << d << " metric=" << metric);
            std::unique_ptr<SQDistanceComputer> dc(
                    sq.get_distance_computer(metric));
            std::unique_ptr<faiss::InvertedListScanner> scanner(
                    sq.select_InvertedListScanner(
                            metric, nullptr, false, nullptr));
            ASSERT_NE(dc, nullptr);
            ASSERT_NE(scanner, nullptr);

            std::unique_ptr<SQDistanceComputer> direct_dc(
                    sq_fp8_arm_distance_computer(metric, d, sq.trained));
            std::unique_ptr<faiss::InvertedListScanner> direct_scanner(
                    sq_fp8_arm_InvertedListScanner(
                            metric,
                            d,
                            sq.code_size,
                            sq.trained,
                            nullptr,
                            false,
                            nullptr,
                            false));
            ASSERT_EQ(bool(direct_dc), bool(direct_scanner));
            if (direct_dc) {
                EXPECT_EQ(typeid(*dc), typeid(*direct_dc));
                EXPECT_EQ(typeid(*scanner), typeid(*direct_scanner));
            } else {
                std::unique_ptr<SQDistanceComputer> scalar_dc(
                        faiss::scalar_quantizer::sq_select_distance_computer<
                                faiss::SIMDLevel::NONE>(
                                metric, sq.qtype, d, sq.trained));
                std::unique_ptr<faiss::InvertedListScanner> scalar_scanner(
                        faiss::scalar_quantizer::sq_select_InvertedListScanner<
                                faiss::SIMDLevel::NONE>(
                                sq.qtype,
                                metric,
                                d,
                                sq.code_size,
                                sq.trained,
                                nullptr,
                                false,
                                nullptr,
                                false));
                ASSERT_NE(scalar_dc, nullptr);
                ASSERT_NE(scalar_scanner, nullptr);
                EXPECT_NE(typeid(*dc), typeid(*scalar_dc));
                EXPECT_NE(typeid(*scanner), typeid(*scalar_scanner));

                std::vector<float> query(d);
                std::vector<uint8_t> code(d);
                for (size_t i = 0; i < d; ++i) {
                    query[i] = float(int(i % 33) - 16) * 0.017f;
                    code[i] = uint8_t(i % 127);
                }
                dc->set_query(query.data());
                scalar_dc->set_query(query.data());
                scanner->set_query(query.data());
                scanner->set_list(0, 0);
                scalar_scanner->set_query(query.data());
                scalar_scanner->set_list(0, 0);
                EXPECT_EQ(
                        dc->query_to_code(code.data()),
                        scalar_dc->query_to_code(code.data()));
                EXPECT_EQ(
                        scanner->distance_to_code(code.data()),
                        scalar_scanner->distance_to_code(code.data()));
            }
        }
    }
#else
    GTEST_SKIP() << "Native Arm FP8 dispatch requires AArch64";
#endif
}

TEST(ScalarQuantizer, FP8NativeL2TailDistance) {
#if defined(__aarch64__)
    using SQDistanceComputer = faiss::ScalarQuantizer::SQDistanceComputer;
    using faiss::scalar_quantizer::sq_fp8_arm_distance_computer;

    std::unique_ptr<SQDistanceComputer> native(
            sq_fp8_arm_distance_computer(faiss::METRIC_L2, 16, {}));
    if (!native) {
        GTEST_SKIP() << "Native Arm FP8 distance computer unavailable";
    }

    for (size_t d : {17, 49, 97}) {
        SCOPED_TRACE(d);
        faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_fp8_e4m3);
        sq.trained.assign(d + 1, 0.0f);
        sq.trained[0] = 1.0f;
        std::unique_ptr<SQDistanceComputer> dc(
                sq_fp8_arm_distance_computer(faiss::METRIC_L2, d, sq.trained));
        ASSERT_NE(dc, nullptr);

        // The common first component sets the query scale to 1. Both it
        // and all tail values are exactly representable in E4M3.
        std::vector<float> query(d, 0.0f);
        query.front() = 448.0f;
        query.back() = 1.0f;
        std::vector<float> database(4 * d);
        for (size_t j = 0; j < 4; ++j) {
            std::copy(query.begin(), query.end(), database.begin() + j * d);
            database[(j + 1) * d - 1] += static_cast<float>(j);
        }
        std::vector<uint8_t> codes(4 * d);
        sq.compute_codes(database.data(), codes.data(), 4);

        dc->set_query(query.data());
        float batch[4];
        dc->query_to_codes_batch_4(
                codes.data(),
                codes.data() + d,
                codes.data() + 2 * d,
                codes.data() + 3 * d,
                batch[0],
                batch[1],
                batch[2],
                batch[3]);
        for (size_t j = 0; j < 4; ++j) {
            const float expected = static_cast<float>(j * j);
            EXPECT_EQ(dc->query_to_code(codes.data() + j * d), expected);
            EXPECT_EQ(batch[j], expected);
        }
    }
#else
    GTEST_SKIP() << "Native Arm FP8 distance requires AArch64";
#endif
}

TEST(ScalarQuantizer, LloydMaxSimdDistancePathParity) {
    const std::vector<faiss::SIMDLevel> levels =
            available_sq_parity_simd_levels();
    if (levels.empty()) {
        GTEST_SKIP() << "No SIMD level available for Lloyd-Max parity tests";
    }

    for (faiss::SIMDLevel level : levels) {
        SCOPED_TRACE(faiss::to_string(level));
        for (auto qtype :
             {faiss::ScalarQuantizer::QT_1bit_tqmse,
              faiss::ScalarQuantizer::QT_2bit_tqmse,
              faiss::ScalarQuantizer::QT_3bit_tqmse,
              faiss::ScalarQuantizer::QT_4bit_tqmse,
              faiss::ScalarQuantizer::QT_8bit_tqmse,
              faiss::ScalarQuantizer::QT_1bit_eden,
              faiss::ScalarQuantizer::QT_2bit_eden,
              faiss::ScalarQuantizer::QT_3bit_eden,
              faiss::ScalarQuantizer::QT_4bit_eden,
              faiss::ScalarQuantizer::QT_8bit_eden}) {
            SCOPED_TRACE(static_cast<int>(qtype));
            check_sq_distance_path_parity(level, qtype, faiss::METRIC_L2, 32);
            check_sq_distance_path_parity(
                    level, qtype, faiss::METRIC_INNER_PRODUCT, 32);
        }
    }
}

TEST(ScalarQuantizer, LloydMaxSimdBoundaryEncodeParity) {
    const std::vector<faiss::SIMDLevel> levels =
            available_sq_parity_simd_levels();
    if (levels.empty()) {
        GTEST_SKIP() << "No SIMD level available for Lloyd-Max parity tests";
    }

    for (faiss::SIMDLevel level : levels) {
        SCOPED_TRACE(faiss::to_string(level));
        for (auto qtype :
             {faiss::ScalarQuantizer::QT_1bit_tqmse,
              faiss::ScalarQuantizer::QT_2bit_tqmse,
              faiss::ScalarQuantizer::QT_1bit_eden,
              faiss::ScalarQuantizer::QT_2bit_eden}) {
            SCOPED_TRACE(static_cast<int>(qtype));
            check_lloyd_max_boundary_encode_parity(level, qtype);
        }
    }
}

TEST(ScalarQuantizer, FourAndSixBitSimdDistancePathParity) {
    const std::vector<faiss::SIMDLevel> levels =
            available_sq_parity_simd_levels();
    if (levels.empty()) {
        GTEST_SKIP() << "No SIMD level available for 4-bit/6-bit parity tests";
    }

    for (faiss::SIMDLevel level : levels) {
        for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
            check_subbyte_codec_all_lanes(
                    level, faiss::ScalarQuantizer::QT_4bit, 4, metric);
            check_subbyte_codec_all_lanes(
                    level, faiss::ScalarQuantizer::QT_4bit_uniform, 4, metric);
            check_subbyte_codec_all_lanes(
                    level, faiss::ScalarQuantizer::QT_6bit, 6, metric);
            for (auto qtype :
                 {faiss::ScalarQuantizer::QT_4bit,
                  faiss::ScalarQuantizer::QT_6bit,
                  faiss::ScalarQuantizer::QT_4bit_uniform}) {
                for (size_t d : {8, 16, 24, 64, 128}) {
                    SCOPED_TRACE(
                            testing::Message()
                            << faiss::to_string(level)
                            << " qtype=" << static_cast<int>(qtype)
                            << " metric=" << metric << " d=" << d);
                    check_sq_distance_path_parity(level, qtype, metric, d);
                }
            }
        }
    }
}

// d = 24 and 72 are multiples of 8 but not 16: AVX512 falls back to AVX2.
// From d = 384 the loops have four accumulators per code. d = 400 adds one
// remainder block at AVX512 and two at AVX2. d = 456 falls back to AVX2 and
// adds one there.
TEST(ScalarQuantizer, SQ8InnerProductSimdDistancePathParity) {
    struct RestoreFlag {
        bool original = faiss::SIMDConfig::sq_avx512_4_accumulators;
        ~RestoreFlag() {
            faiss::SIMDConfig::sq_avx512_4_accumulators = original;
        }
    } restore_flag;
    faiss::SIMDConfig::sq_avx512_4_accumulators = true;
    const std::vector<faiss::SIMDLevel> levels =
            available_sq_parity_simd_levels();
    if (levels.empty()) {
        GTEST_SKIP() << "No SIMD level available for SQ8 parity tests";
    }

    for (faiss::SIMDLevel level : levels) {
        for (size_t d : {8, 16, 24, 64, 72, 128, 384, 400, 456}) {
            SCOPED_TRACE(
                    testing::Message()
                    << faiss::to_string(level) << " d=" << d);
            check_sq_distance_path_parity(
                    level,
                    faiss::ScalarQuantizer::QT_8bit,
                    faiss::METRIC_INNER_PRODUCT,
                    d);
            check_sq8_ip_batch_matches_single(level, d);
        }
    }
}

// Dimensions straddle VLMAX = VLEN / 4 (e32m8) for VLEN 128 to 2048.
// QT_fp16 is in RVVFP16DistancePathParity.
TEST(ScalarQuantizer, RVVDistancePathParity) {
    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::RISCV_RVV)) {
        GTEST_SKIP() << "RISCV_RVV not available on this machine";
    }

    const std::vector<faiss::ScalarQuantizer::QuantizerType> qtypes = {
            faiss::ScalarQuantizer::QT_8bit,
            faiss::ScalarQuantizer::QT_4bit,
            faiss::ScalarQuantizer::QT_6bit,
            faiss::ScalarQuantizer::QT_8bit_uniform,
            faiss::ScalarQuantizer::QT_4bit_uniform,
            faiss::ScalarQuantizer::QT_bf16,
            faiss::ScalarQuantizer::QT_8bit_direct,
            faiss::ScalarQuantizer::QT_8bit_direct_signed,
            faiss::ScalarQuantizer::QT_1bit_eden,
            faiss::ScalarQuantizer::QT_2bit_eden,
            faiss::ScalarQuantizer::QT_3bit_eden,
            faiss::ScalarQuantizer::QT_4bit_eden,
            faiss::ScalarQuantizer::QT_8bit_eden,
            // The QT_*_tqmse types currently alias QuantizerLloydMax, so
            // they share the EDEN RVV kernels; listing them makes that
            // dispatch coverage explicit for every metric and distance API.
            faiss::ScalarQuantizer::QT_1bit_tqmse,
            faiss::ScalarQuantizer::QT_2bit_tqmse,
            faiss::ScalarQuantizer::QT_3bit_tqmse,
            faiss::ScalarQuantizer::QT_4bit_tqmse,
            faiss::ScalarQuantizer::QT_8bit_tqmse,
    };
    const std::vector<size_t> dims = {
            1,
            7,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            256,
            257,
            511,
            512,
            513};
    const std::vector<faiss::MetricType> metrics = {
            faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT};

    for (auto qtype : qtypes) {
        for (size_t d : dims) {
            for (auto metric : metrics) {
                SCOPED_TRACE(
                        testing::Message()
                        << "qtype=" << static_cast<int>(qtype) << " d=" << d
                        << " metric=" << metric);
                check_sq_distance_path_parity(
                        faiss::SIMDLevel::RISCV_RVV, qtype, metric, d);
            }
        }
    }
}

// Separate test: the RVV FP16 kernel needs Zvfhmin (SIGILL without it).
TEST(ScalarQuantizer, RVVFP16DistancePathParity) {
    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::RISCV_RVV)) {
        GTEST_SKIP() << "RISCV_RVV not available on this machine";
    }

    const std::vector<size_t> dims = {
            1,
            7,
            31,
            32,
            33,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            256,
            257,
            511,
            512,
            513};
    const std::vector<faiss::MetricType> metrics = {
            faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT};

    for (size_t d : dims) {
        for (auto metric : metrics) {
            SCOPED_TRACE(
                    testing::Message() << "d=" << d << " metric=" << metric);
            check_sq_distance_path_parity(
                    faiss::SIMDLevel::RISCV_RVV,
                    faiss::ScalarQuantizer::QT_fp16,
                    metric,
                    d);
        }
    }
}

// The 16-bit float quantizers at AVX2 and AVX512 select one accumulator or
// four per code from d and SIMDConfig::sq_avx512_4_accumulators. d = 111 has a
// 15-lane masked tail, d = 120 runs the AVX2 one-accumulator loop, and d = 568
// runs the 64-wide loop, three remainder blocks and an 8-lane tail.
TEST(ScalarQuantizer, Float16AccumulatorLoopParity) {
    struct RestoreFlag {
        bool original = faiss::SIMDConfig::sq_avx512_4_accumulators;
        ~RestoreFlag() {
            faiss::SIMDConfig::sq_avx512_4_accumulators = original;
        }
    } restore_flag;
    faiss::SIMDConfig::sq_avx512_4_accumulators = true;
    for (faiss::SIMDLevel level :
         {faiss::SIMDLevel::AVX512,
          faiss::SIMDLevel::AVX2,
          faiss::SIMDLevel::ARM_NEON}) {
        if (!faiss::SIMDConfig::is_simd_level_available(level)) {
            continue;
        }
        for (auto qtype :
             {faiss::ScalarQuantizer::QT_fp16,
              faiss::ScalarQuantizer::QT_bf16,
              faiss::ScalarQuantizer::QT_8bit_uniform,
              faiss::ScalarQuantizer::QT_8bit}) {
            for (auto metric :
                 {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
                for (size_t d : {16, 111, 120, 399, 568}) {
                    if (d == 399 &&
                        (level != faiss::SIMDLevel::AVX2 ||
                         (qtype != faiss::ScalarQuantizer::QT_fp16 &&
                          qtype != faiss::ScalarQuantizer::QT_bf16))) {
                        continue;
                    }
                    if (level == faiss::SIMDLevel::ARM_NEON && d % 8 != 0) {
                        continue;
                    }
                    SCOPED_TRACE(
                            testing::Message()
                            << "level=" << static_cast<int>(level)
                            << " qtype=" << static_cast<int>(qtype)
                            << " metric=" << metric << " d=" << d);
                    check_sq_distance_path_parity(level, qtype, metric, d);
                }
            }
        }
    }
}

// Numeric parity alone does not catch a fallback to the scalar kernels.
TEST(ScalarQuantizer, Float16AVX2AnyDimDispatch) {
    if (!faiss::SIMDConfig::is_simd_level_available(faiss::SIMDLevel::AVX2)) {
        GTEST_SKIP() << "AVX2 not available on this machine";
    }
    using faiss::scalar_quantizer::sq_select_distance_computer;
    using faiss::scalar_quantizer::sq_select_InvertedListScanner;
    ScopedSIMDLevel scoped(faiss::SIMDLevel::AVX2);
    constexpr size_t d = 111;
    constexpr auto metric = faiss::METRIC_L2;
    for (auto qtype :
         {faiss::ScalarQuantizer::QT_fp16, faiss::ScalarQuantizer::QT_bf16}) {
        SCOPED_TRACE(static_cast<int>(qtype));
        faiss::ScalarQuantizer sq(d, qtype);
        std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(
                sq.get_distance_computer(metric));
        std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> scalar_dc(
                sq_select_distance_computer<faiss::SIMDLevel::NONE>(
                        metric, qtype, d, sq.trained));
        std::unique_ptr<faiss::InvertedListScanner> scanner(
                sq.select_InvertedListScanner(
                        metric, nullptr, false, nullptr, false));
        std::unique_ptr<faiss::InvertedListScanner> scalar_scanner(
                sq_select_InvertedListScanner<faiss::SIMDLevel::NONE>(
                        qtype,
                        metric,
                        d,
                        sq.code_size,
                        sq.trained,
                        nullptr,
                        false,
                        nullptr,
                        false));
        const auto* dc_raw = dc.get();
        const auto* scalar_dc_raw = scalar_dc.get();
        const auto* scanner_raw = scanner.get();
        const auto* scalar_scanner_raw = scalar_scanner.get();
        EXPECT_NE(typeid(*dc_raw), typeid(*scalar_dc_raw));
        EXPECT_NE(typeid(*scanner_raw), typeid(*scalar_scanner_raw));
    }
}

// d == 0 early returns in the RVV DCTemplate loops must give exactly 0
// without reading the query or the codes.
TEST(ScalarQuantizer, RVVZeroDimDistancePathParity) {
    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::RISCV_RVV)) {
        GTEST_SKIP() << "RISCV_RVV not available on this machine";
    }
    ScopedSIMDLevel scoped(faiss::SIMDLevel::RISCV_RVV);

    // trained layouts each quantizer expects at d == 0: non-uniform
    // templates take 2 * d (empty) values, uniform templates take {vmin,
    // vdiff}, LloydMax takes 2^k - 1 centroids/boundaries, and the raw
    // codecs (fp16/bf16/direct) ignore trained entirely.
    const std::vector<std::pair<
            faiss::ScalarQuantizer::QuantizerType,
            std::vector<float>>>
            cases = {
                    {faiss::ScalarQuantizer::QT_8bit, {}},
                    {faiss::ScalarQuantizer::QT_4bit, {}},
                    {faiss::ScalarQuantizer::QT_6bit, {}},
                    {faiss::ScalarQuantizer::QT_8bit_uniform, {0.0f, 1.0f}},
                    {faiss::ScalarQuantizer::QT_4bit_uniform, {0.0f, 1.0f}},
                    {faiss::ScalarQuantizer::QT_fp16, {}},
                    {faiss::ScalarQuantizer::QT_bf16, {}},
                    {faiss::ScalarQuantizer::QT_8bit_direct, {}},
                    {faiss::ScalarQuantizer::QT_8bit_direct_signed, {}},
                    {faiss::ScalarQuantizer::QT_1bit_eden,
                     std::vector<float>(3, 0.0f)},
                    {faiss::ScalarQuantizer::QT_2bit_eden,
                     std::vector<float>(7, 0.0f)},
                    {faiss::ScalarQuantizer::QT_3bit_eden,
                     std::vector<float>(15, 0.0f)},
                    {faiss::ScalarQuantizer::QT_4bit_eden,
                     std::vector<float>(31, 0.0f)},
                    {faiss::ScalarQuantizer::QT_8bit_eden,
                     std::vector<float>(511, 0.0f)},
            };
    const std::vector<faiss::MetricType> metrics = {
            faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT};

    uint8_t dummy_code[8] = {};

    for (const auto& [qtype, trained] : cases) {
        for (auto metric : metrics) {
            SCOPED_TRACE(
                    testing::Message() << "qtype=" << static_cast<int>(qtype)
                                       << " metric=" << metric);

            faiss::ScalarQuantizer sq(0, qtype);
            sq.trained = trained;

            std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer>
                    scalar_dc(
                            faiss::scalar_quantizer::
                                    sq_select_distance_computer<
                                            faiss::SIMDLevel::NONE>(
                                            metric, qtype, 0, sq.trained));
            std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> simd_dc(
                    sq.get_distance_computer(metric));
            ASSERT_NE(scalar_dc, nullptr);
            ASSERT_NE(simd_dc, nullptr);

            scalar_dc->set_query(nullptr);
            simd_dc->set_query(nullptr);

            EXPECT_FLOAT_EQ(scalar_dc->query_to_code(dummy_code), 0.0f);
            EXPECT_FLOAT_EQ(simd_dc->query_to_code(dummy_code), 0.0f);

            float scalar_dis[4], simd_dis[4];
            scalar_dc->query_to_codes_batch_4(
                    dummy_code,
                    dummy_code,
                    dummy_code,
                    dummy_code,
                    scalar_dis[0],
                    scalar_dis[1],
                    scalar_dis[2],
                    scalar_dis[3]);
            simd_dc->query_to_codes_batch_4(
                    dummy_code,
                    dummy_code,
                    dummy_code,
                    dummy_code,
                    simd_dis[0],
                    simd_dis[1],
                    simd_dis[2],
                    simd_dis[3]);
            for (int k = 0; k < 4; k++) {
                EXPECT_FLOAT_EQ(scalar_dis[k], 0.0f);
                EXPECT_FLOAT_EQ(simd_dis[k], 0.0f);
            }

            scalar_dc->codes = dummy_code;
            scalar_dc->code_size = 0;
            simd_dc->codes = dummy_code;
            simd_dc->code_size = 0;
            EXPECT_FLOAT_EQ(scalar_dc->symmetric_dis(0, 1), 0.0f);
            EXPECT_FLOAT_EQ(simd_dc->symmetric_dis(0, 1), 0.0f);
        }
    }
}

// The ARM_SVE_BF16 QT_bf16 distance computers round the query to bf16 and
// predicate their last block, so they take any d. Rounding a unit query to
// bf16 moves it by at most r = 2^-8. With ||c|| <= 1 + r for the codes, that
// changes <q, c> by at most r (1 + r), and ||q - c||^2 by at most
// 2 r (||q|| + ||c||) + r^2 = r (4 + 3 r).
TEST(ScalarQuantizer, SVEBF16DistancePathParity) {
    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::ARM_SVE_BF16)) {
        GTEST_SKIP() << "ARM_SVE_BF16 not available on this machine";
    }

    const float r = 1.0f / 256;
    for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        const float bound =
                metric == faiss::METRIC_L2 ? r * (4 + 3 * r) : r * (1 + r);
        for (size_t d : {1, 7, 13, 24, 33, 64, 65, 100, 128, 257, 768}) {
            SCOPED_TRACE(
                    testing::Message() << "metric=" << metric << " d=" << d);
            check_sq_distance_path_parity(
                    faiss::SIMDLevel::ARM_SVE_BF16,
                    faiss::ScalarQuantizer::QT_bf16,
                    metric,
                    d,
                    bound + 1e-5f);
        }
    }
}

// The ARM_SVE_BF16 QT_bf16 distance computers keep a bf16 copy of the query,
// while the generic ones read the float query on each call, so changing the
// float query after set_query shows which one was selected. The other
// quantizer types fall back to ARM_NEON.
TEST(ScalarQuantizer, SVEBF16DispatchSelection) {
    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::ARM_SVE_BF16)) {
        GTEST_SKIP() << "ARM_SVE_BF16 not available on this machine";
    }

    for (size_t d : {1, 7, 13, 33, 64, 257}) {
        const std::vector<float> xb = make_normalized_vectors(2, d);
        faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_bf16);
        sq.train(2, xb.data());
        std::vector<uint8_t> code(sq.code_size);
        sq.compute_codes(xb.data(), code.data(), 1);

        ScopedSIMDLevel scoped(faiss::SIMDLevel::ARM_SVE_BF16);
        for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
            SCOPED_TRACE(
                    testing::Message() << "metric=" << metric << " d=" << d);
            std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(
                    sq.get_distance_computer(metric));
            std::unique_ptr<faiss::InvertedListScanner> scanner(
                    sq.select_InvertedListScanner(
                            metric, nullptr, false, nullptr, false));
            ASSERT_NE(dc, nullptr);
            ASSERT_NE(scanner, nullptr);

            std::vector<float> xq(xb.begin() + d, xb.end());
            dc->set_query(xq.data());
            scanner->set_query(xq.data());
            scanner->set_list(0, 0.0f);
            const float dc_dis = dc->query_to_code(code.data());
            const float scanner_dis = scanner->distance_to_code(code.data());
            std::fill(xq.begin(), xq.end(), 0.0f);
            EXPECT_EQ(dc_dis, dc->query_to_code(code.data()));
            EXPECT_EQ(scanner_dis, scanner->distance_to_code(code.data()));
        }
    }

    const size_t d = 64;
    const std::vector<float> xb = make_normalized_vectors(64, d);
    for (auto qtype :
         {faiss::ScalarQuantizer::QT_8bit,
          faiss::ScalarQuantizer::QT_4bit,
          faiss::ScalarQuantizer::QT_8bit_uniform,
          faiss::ScalarQuantizer::QT_4bit_uniform,
          faiss::ScalarQuantizer::QT_fp16,
          faiss::ScalarQuantizer::QT_8bit_direct,
          faiss::ScalarQuantizer::QT_6bit}) {
        SCOPED_TRACE(static_cast<int>(qtype));
        faiss::ScalarQuantizer sq(d, qtype);
        sq.train(64, xb.data());
        auto selected = [&](faiss::SIMDLevel level) {
            ScopedSIMDLevel scoped(level);
            std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(
                    sq.get_distance_computer(faiss::METRIC_L2));
            std::unique_ptr<faiss::InvertedListScanner> scanner(
                    sq.select_InvertedListScanner(
                            faiss::METRIC_L2, nullptr, false, nullptr, false));
            auto* dc_raw = dc.get();
            auto* scanner_raw = scanner.get();
            return std::string(typeid(*dc_raw).name()) + " " +
                    typeid(*scanner_raw).name();
        };
        EXPECT_EQ(
                selected(faiss::SIMDLevel::ARM_SVE_BF16),
                selected(faiss::SIMDLevel::ARM_NEON));
    }
}

// The ARM_SVE_BF16 L2 distance computer expands
// ||q - c||^2 = ||q||^2 + ||c||^2 - 2 <q, c>. It sums ||q||^2 like ||c||^2,
// so a query that encodes to the code is at distance exactly 0, and it clamps
// near-duplicates whose expansion rounds below 0.
TEST(ScalarQuantizer, SVEBF16L2ExactMatch) {
    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::ARM_SVE_BF16)) {
        GTEST_SKIP() << "ARM_SVE_BF16 not available on this machine";
    }
    ScopedSIMDLevel scoped(faiss::SIMDLevel::ARM_SVE_BF16);

    const size_t n = 8;
    for (size_t d : {1, 7, 13, 33, 64, 257, 768}) {
        for (float scale : {1.0f, 100.0f}) {
            SCOPED_TRACE(testing::Message() << "d=" << d << " scale=" << scale);
            std::vector<float> xb = make_normalized_vectors(n, d);
            for (float& x : xb) {
                x *= scale;
            }
            faiss::ScalarQuantizer sq(d, faiss::ScalarQuantizer::QT_bf16);
            sq.train(n, xb.data());
            std::vector<uint8_t> codes(sq.code_size * n);
            sq.compute_codes(xb.data(), codes.data(), n);
            std::unique_ptr<faiss::ScalarQuantizer::SQDistanceComputer> dc(
                    sq.get_distance_computer(faiss::METRIC_L2));
            ASSERT_NE(dc, nullptr);
            dc->codes = codes.data();
            dc->code_size = sq.code_size;

            for (size_t i = 0; i < n; i++) {
                EXPECT_EQ(dc->symmetric_dis(i, i), 0.0f);
                dc->set_query(xb.data() + i * d);
                EXPECT_EQ(
                        dc->query_to_code(codes.data() + i * sq.code_size),
                        0.0f);

                // The decoded code, with one component moved by one bf16 step.
                std::vector<uint16_t> nudged(d);
                std::memcpy(
                        nudged.data(), codes.data() + i * sq.code_size, 2 * d);
                nudged[i % d]++;
                std::vector<float> xq(d);
                for (size_t j = 0; j < d; j++) {
                    xq[j] = faiss::decode_bf16(nudged[j]);
                }
                dc->set_query(xq.data());
                for (size_t j = 0; j < n; j++) {
                    EXPECT_GE(
                            dc->query_to_code(codes.data() + j * sq.code_size),
                            0.0f);
                }
            }
        }
    }
}

// End-to-end search at ARM_SVE_BF16. Without an ID selector, the scanner scores
// most codes four at a time, and with one, one at a time, so both searches must
// return the same results. Each query is a database vector, so it finds itself
// first, at L2 distance 0.
TEST(ScalarQuantizer, SVEBF16Search) {
    if (!faiss::SIMDConfig::is_simd_level_available(
                faiss::SIMDLevel::ARM_SVE_BF16)) {
        GTEST_SKIP() << "ARM_SVE_BF16 not available on this machine";
    }
    ScopedSIMDLevel scoped(faiss::SIMDLevel::ARM_SVE_BF16);

    const size_t d = 61;
    const size_t nb = 257;
    const size_t nq = 16;
    const size_t k = 10;
    const std::vector<float> xb = make_normalized_vectors(nb, d);
    faiss::IDSelectorAll sel;
    faiss::SearchParameters params;
    params.sel = &sel;

    for (auto metric : {faiss::METRIC_L2, faiss::METRIC_INNER_PRODUCT}) {
        SCOPED_TRACE(testing::Message() << "metric=" << metric);
        faiss::IndexScalarQuantizer index(
                d, faiss::ScalarQuantizer::QT_bf16, metric);
        index.train(nb, xb.data());
        index.add(nb, xb.data());

        std::vector<float> dis(nq * k), dis_sel(nq * k);
        std::vector<faiss::idx_t> ids(nq * k), ids_sel(nq * k);
        index.search(nq, xb.data(), k, dis.data(), ids.data());
        index.search(nq, xb.data(), k, dis_sel.data(), ids_sel.data(), &params);
        EXPECT_EQ(dis, dis_sel);
        EXPECT_EQ(ids, ids_sel);
        for (size_t q = 0; q < nq; q++) {
            EXPECT_EQ(ids[q * k], static_cast<faiss::idx_t>(q));
            if (metric == faiss::METRIC_L2) {
                EXPECT_EQ(dis[q * k], 0.0f);
            }
        }
    }
}
