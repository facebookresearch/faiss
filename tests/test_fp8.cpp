/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <cfenv>
#include <cmath>
#include <cstdint>
#include <limits>

#include <faiss/utils/fp8.h>

namespace {

// Independent reference for the E4M3 value of a code.
double reference_e4m3(uint8_t v) {
    const int exp = (v >> 3) & 0xf;
    const int man = v & 0x7;
    double mag;
    if (exp == 0) {
        mag = std::ldexp(man, -9);
    } else if (exp == 0xf && man == 0x7) {
        return std::numeric_limits<double>::quiet_NaN();
    } else {
        mag = std::ldexp(8 + man, exp - 10);
    }
    return (v & 0x80) ? -mag : mag;
}

} // namespace

TEST(FP8E4M3, DecodeAllCodes) {
    for (int c = 0; c < 256; c++) {
        const uint8_t v = static_cast<uint8_t>(c);
        const double ref = reference_e4m3(v);
        const float got = faiss::decode_fp8_e4m3(v);
        if (std::isnan(ref)) {
            EXPECT_TRUE(std::isnan(got)) << c;
        } else {
            EXPECT_EQ(static_cast<double>(got), ref) << c;
        }
    }
    EXPECT_EQ(faiss::decode_fp8_e4m3(0x7e), faiss::fp8_e4m3_max);
    EXPECT_EQ(faiss::decode_fp8_e4m3(0x08), 0.015625f);    // smallest normal
    EXPECT_EQ(faiss::decode_fp8_e4m3(0x01), 0.001953125f); // 2^-9
}

TEST(FP8E4M3, FiniteCodesRoundTrip) {
    for (int c = 0; c < 256; c++) {
        const uint8_t v = static_cast<uint8_t>(c);
        if ((v & 0x7f) == 0x7f) {
            continue; // NaN
        }
        EXPECT_EQ(faiss::encode_fp8_e4m3(faiss::decode_fp8_e4m3(v)), v) << c;
    }
}

TEST(FP8E4M3, TiesRoundToEven) {
    // midpoints between consecutive non-negative finite values, including
    // the subnormal range and the subnormal/normal boundary
    for (int c = 0; c < 0x7e; c++) {
        const double lo = reference_e4m3(static_cast<uint8_t>(c));
        const double hi = reference_e4m3(static_cast<uint8_t>(c + 1));
        const float mid = static_cast<float>((lo + hi) / 2);
        ASSERT_EQ(static_cast<double>(mid), (lo + hi) / 2) << c;
        const uint8_t even = (c % 2 == 0) ? c : c + 1;
        EXPECT_EQ(faiss::encode_fp8_e4m3(mid), even) << c;
        EXPECT_EQ(faiss::encode_fp8_e4m3(-mid), even | 0x80) << c;
    }
}

TEST(FP8E4M3, NearestValue) {
    // just above and below each midpoint go to the nearer value
    for (int c = 0; c < 0x7e; c++) {
        const float lo = faiss::decode_fp8_e4m3(static_cast<uint8_t>(c));
        const float hi = faiss::decode_fp8_e4m3(static_cast<uint8_t>(c + 1));
        const float mid = (lo + hi) / 2;
        EXPECT_EQ(faiss::encode_fp8_e4m3(std::nextafter(mid, 0.0f)), c);
        EXPECT_EQ(faiss::encode_fp8_e4m3(std::nextafter(mid, 1e9f)), c + 1);
    }
}

TEST(FP8E4M3, RoundingModeDoesNotChangeEncoding) {
    const int original = std::fegetround();
    ASSERT_NE(original, -1);
    for (int mode : {FE_UPWARD, FE_DOWNWARD, FE_TOWARDZERO}) {
        const int status = std::fesetround(mode);
        EXPECT_EQ(status, 0);
        if (status != 0) {
            continue;
        }
        for (int c = 0; c < 0x7e; ++c) {
            const float lo = reference_e4m3(static_cast<uint8_t>(c));
            const float hi = reference_e4m3(static_cast<uint8_t>(c + 1));
            const float mid = (lo + hi) * 0.5f;
            const float below = std::nextafter(mid, lo);
            const float above = std::nextafter(mid, hi);
            const int even = c + (c & 1);
            SCOPED_TRACE(
                    testing::Message() << "mode=" << mode << " code=" << c);
            EXPECT_EQ(faiss::encode_fp8_e4m3(below), c);
            EXPECT_EQ(faiss::encode_fp8_e4m3(mid), even);
            EXPECT_EQ(faiss::encode_fp8_e4m3(above), c + 1);
            EXPECT_EQ(faiss::encode_fp8_e4m3(-below), c | 0x80);
            EXPECT_EQ(faiss::encode_fp8_e4m3(-mid), even | 0x80);
            EXPECT_EQ(faiss::encode_fp8_e4m3(-above), (c + 1) | 0x80);
        }
    }
    EXPECT_EQ(std::fesetround(original), 0);
}

TEST(FP8E4M3, SaturationAndSpecialValues) {
    const float inf = std::numeric_limits<float>::infinity();
    EXPECT_EQ(faiss::encode_fp8_e4m3(448.0f), 0x7e);
    EXPECT_EQ(faiss::encode_fp8_e4m3(470.0f), 0x7e);
    EXPECT_EQ(faiss::encode_fp8_e4m3(1e30f), 0x7e);
    EXPECT_EQ(faiss::encode_fp8_e4m3(inf), 0x7e);
    EXPECT_EQ(faiss::encode_fp8_e4m3(-inf), 0xfe);
    EXPECT_EQ(
            faiss::encode_fp8_e4m3(std::numeric_limits<float>::quiet_NaN()),
            0x7f);
    EXPECT_EQ(faiss::encode_fp8_e4m3(0.0f), 0x00);
    EXPECT_EQ(faiss::encode_fp8_e4m3(-0.0f), 0x80);
    EXPECT_EQ(faiss::encode_fp8_e4m3(1e-30f), 0x00);
}
