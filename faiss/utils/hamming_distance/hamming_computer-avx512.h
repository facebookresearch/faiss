/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef HAMMING_COMPUTER_AVX512_H
#define HAMMING_COMPUTER_AVX512_H

// AVX512 HammingComputer and GenHammingComputer specializations.
// Types without custom AVX512 code inherit from the NONE specializations
// in hamming_computer-generic.h. HammingComputer64 and
// HammingComputerDefault use scalar popcount here; the VPOPCNTDQ fast
// path lives in hamming_computer-avx512_vpopcnt.h (AVX512_VPOPCNT level).
// GenHammingComputer classes leverage SSE/AVX2 intrinsics.

#include <cassert>
#include <cstdint>

#include <faiss/impl/platform_macros.h>
#include <faiss/utils/hamming_distance/hamming_computer-generic.h>

#include <immintrin.h>

namespace faiss {

/***************************************************************************
 * AVX512 inheriting specializations for types without custom AVX512 code.
 * These explicitly inherit the scalar (NONE) implementation so that
 * every SIMDLevel has a concrete specialization.
 ***************************************************************************/

#define FAISS_INHERIT_HAMMING(Class)                                     \
    template <>                                                          \
    struct Class##_tpl<SIMDLevel::AVX512>                                \
            : detail::Class##_scalar<SIMDLevel::AVX512> {                \
        using detail::Class##_scalar<SIMDLevel::AVX512>::Class##_scalar; \
    }

FAISS_INHERIT_HAMMING(HammingComputer16);
FAISS_INHERIT_HAMMING(HammingComputer20);
FAISS_INHERIT_HAMMING(HammingComputer32);
FAISS_INHERIT_HAMMING(GenHammingComputer8);

#undef FAISS_INHERIT_HAMMING

/***************************************************************************
 * Custom AVX512 specializations.
 ***************************************************************************/

template <>
struct HammingComputer64_tpl<SIMDLevel::AVX512> {
    uint64_t a0, a1, a2, a3, a4, a5, a6, a7;
    const uint64_t* a;

    HammingComputer64_tpl() {}

    HammingComputer64_tpl(const uint8_t* a8, int code_size) {
        set(a8, code_size);
    }

    void set(const uint8_t* a8, FAISS_MAYBE_UNUSED int code_size) {
        assert(code_size == 64);
        a = reinterpret_cast<const uint64_t*>(a8);
        a0 = a[0];
        a1 = a[1];
        a2 = a[2];
        a3 = a[3];
        a4 = a[4];
        a5 = a[5];
        a6 = a[6];
        a7 = a[7];
    }

    inline int hamming(const uint8_t* b8) const {
        const uint64_t* b = reinterpret_cast<const uint64_t*>(b8);
        return popcount64(b[0] ^ a0) + popcount64(b[1] ^ a1) +
                popcount64(b[2] ^ a2) + popcount64(b[3] ^ a3) +
                popcount64(b[4] ^ a4) + popcount64(b[5] ^ a5) +
                popcount64(b[6] ^ a6) + popcount64(b[7] ^ a7);
    }

    inline static constexpr int get_code_size() {
        return 64;
    }
};

template <>
struct HammingComputerDefault_tpl<SIMDLevel::AVX512> {
    const uint8_t* a8;
    int quotient8;
    int remainder8;

    HammingComputerDefault_tpl() {}

    HammingComputerDefault_tpl(const uint8_t* a8_in, int code_size) {
        set(a8_in, code_size);
    }

    void set(const uint8_t* a8_2, int code_size) {
        this->a8 = a8_2;
        quotient8 = code_size / 8;
        remainder8 = code_size % 8;
    }

    /// No VPOPCNTDQ at this level: count the bits of each nibble with a
    /// 16-entry table (vpshufb), then sum the bytes per 64-bit lane (vpsadbw).
    /// The partial last block is a masked load, so no byte past the code is
    /// read.
    int hamming(const uint8_t* b8) const {
        const int code_size = quotient8 * 8 + remainder8;
        const __m512i lut = _mm512_broadcast_i32x4(
                _mm_setr_epi8(0, 1, 1, 2, 1, 2, 2, 3, 1, 2, 2, 3, 2, 3, 3, 4));
        const __m512i low4 = _mm512_set1_epi8(0x0f);
        const auto count = [&](__m512i x) {
            const __m512i lo = _mm512_and_si512(x, low4);
            const __m512i hi = _mm512_and_si512(_mm512_srli_epi16(x, 4), low4);
            const __m512i c = _mm512_add_epi8(
                    _mm512_shuffle_epi8(lut, lo), _mm512_shuffle_epi8(lut, hi));
            return _mm512_sad_epu8(c, _mm512_setzero_si512());
        };
        __m512i accu = _mm512_setzero_si512();
        int i = 0;
        for (; i + 64 <= code_size; i += 64) {
            accu = _mm512_add_epi64(
                    accu,
                    count(_mm512_xor_si512(
                            _mm512_loadu_si512(a8 + i),
                            _mm512_loadu_si512(b8 + i))));
        }
        if (i < code_size) {
            const __mmask64 mask = _bzhi_u64(~uint64_t(0), code_size - i);
            accu = _mm512_add_epi64(
                    accu,
                    count(_mm512_xor_si512(
                            _mm512_maskz_loadu_epi8(mask, a8 + i),
                            _mm512_maskz_loadu_epi8(mask, b8 + i))));
        }
        return static_cast<int>(_mm512_reduce_add_epi64(accu));
    }

    inline int get_code_size() const {
        return quotient8 * 8 + remainder8;
    }
};

namespace detail {

// I'm not sure whether this version is faster of slower, tbh
// todo: test on different CPUs
template <SIMDLevel SL>
struct GenHammingComputer16_x86 {
    __m128i a;

    GenHammingComputer16_x86(
            const uint8_t* a8,
            FAISS_MAYBE_UNUSED int code_size) {
        assert(code_size == 16);
        a = _mm_loadu_si128((const __m128i_u*)a8);
    }

    inline int hamming(const uint8_t* b8) const {
        const __m128i b = _mm_loadu_si128((const __m128i_u*)b8);
        const __m128i cmp = _mm_cmpeq_epi8(a, b);
        const auto movemask = _mm_movemask_epi8(cmp);
        return 16 - popcount32(movemask);
    }

    inline static constexpr int get_code_size() {
        return 16;
    }
};

template <SIMDLevel SL>
struct GenHammingComputer32_x86 {
    __m256i a;

    GenHammingComputer32_x86(
            const uint8_t* a8,
            FAISS_MAYBE_UNUSED int code_size) {
        assert(code_size == 32);
        a = _mm256_loadu_si256((const __m256i_u*)a8);
    }

    inline int hamming(const uint8_t* b8) const {
        const __m256i b = _mm256_loadu_si256((const __m256i_u*)b8);
        const __m256i cmp = _mm256_cmpeq_epi8(a, b);
        const uint32_t movemask = _mm256_movemask_epi8(cmp);
        return 32 - popcount32(movemask);
    }

    inline static constexpr int get_code_size() {
        return 32;
    }
};

// A specialized version might be needed for the very long
// GenHamming code_size. In such a case, one may accumulate
// counts using _mm256_sub_epi8 and then compute a horizontal
// sum (using _mm256_sad_epu8, maybe, in blocks of no larger
// than 256 * 32 bytes).

template <SIMDLevel SL>
struct GenHammingComputerM8_x86 {
    const uint64_t* a;
    int n;

    GenHammingComputerM8_x86(const uint8_t* a8, int code_size) {
        assert(code_size % 8 == 0);
        a = (uint64_t*)a8;
        n = code_size / 8;
    }

    int hamming(const uint8_t* b8) const {
        const uint64_t* b = (uint64_t*)b8;
        int accu = 0;

        int i = 0;
        int n4 = (n / 4) * 4;
        for (; i < n4; i += 4) {
            const __m256i av = _mm256_loadu_si256((const __m256i_u*)(a + i));
            const __m256i bv = _mm256_loadu_si256((const __m256i_u*)(b + i));
            const __m256i cmp = _mm256_cmpeq_epi8(av, bv);
            const uint32_t movemask = _mm256_movemask_epi8(cmp);
            accu += 32 - popcount32(movemask);
        }

        for (; i < n; i++)
            accu += generalized_hamming_64(a[i] ^ b[i]);
        return accu;
    }

    inline int get_code_size() const {
        return n * 8;
    }
};

} // namespace detail

template <>
struct GenHammingComputer16_tpl<SIMDLevel::AVX512>
        : detail::GenHammingComputer16_x86<SIMDLevel::AVX512> {
    using detail::GenHammingComputer16_x86<
            SIMDLevel::AVX512>::GenHammingComputer16_x86;
};

template <>
struct GenHammingComputer32_tpl<SIMDLevel::AVX512>
        : detail::GenHammingComputer32_x86<SIMDLevel::AVX512> {
    using detail::GenHammingComputer32_x86<
            SIMDLevel::AVX512>::GenHammingComputer32_x86;
};

template <>
struct GenHammingComputerM8_tpl<SIMDLevel::AVX512>
        : detail::GenHammingComputerM8_x86<SIMDLevel::AVX512> {
    using detail::GenHammingComputerM8_x86<
            SIMDLevel::AVX512>::GenHammingComputerM8_x86;
};

} // namespace faiss

#endif
