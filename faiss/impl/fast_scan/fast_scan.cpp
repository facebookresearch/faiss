/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/fast_scan/LookupTableScaler.h>
#include <faiss/impl/fast_scan/decompose_qbs.h>
#include <faiss/impl/fast_scan/fast_scan.h>
#include <faiss/impl/fast_scan/simd_result_handlers.h>
#include <faiss/impl/simd_dispatch.h>

#include <algorithm>
#include <array>

namespace faiss {

void SIMDResultHandlerToFloat::end() {
    normalizers = nullptr;
    scan_cnt = 0;
}

using namespace simd_result_handlers;

/***************************************************************
 * Packing functions for codes
 ***************************************************************/

namespace {

/* extract the column starting at (i, j)
 * from packed matrix src of size (m, n)*/
template <typename T, class TA>
void get_matrix_column(
        T* src,
        size_t m,
        size_t n,
        int64_t i,
        int64_t j,
        TA& dest) {
    for (int64_t k = 0; k < static_cast<int64_t>(dest.size()); k++) {
        if (k + i >= 0 && k + i < static_cast<int64_t>(m)) {
            dest[k] = src[(k + i) * n + j];
        } else {
            dest[k] = 0;
        }
    }
}

} // anonymous namespace

template <>
size_t pq4_pack_codes_columns<SIMDLevel::NONE>(
        const uint8_t*,
        size_t,
        size_t,
        size_t,
        size_t,
        size_t,
        uint8_t*) {
    return 0;
}

void pq4_pack_codes(
        const uint8_t* codes,
        size_t ntotal,
        size_t M,
        size_t nb,
        size_t bbs,
        size_t nsq,
        uint8_t* blocks,
        size_t code_stride) {
    // Determine stride: use custom if provided, otherwise use legacy
    // calculation
    size_t actual_stride = (code_stride == 0) ? (M + 1) / 2 : code_stride;

    // Input validation for custom stride
    if (code_stride != 0) {
        FAISS_THROW_IF_NOT_MSG(
                code_stride >= (M + 1) / 2,
                "Custom stride must be >= minimum code size");
    }

    FAISS_THROW_IF_NOT(bbs % 32 == 0);
    FAISS_THROW_IF_NOT(nb % bbs == 0);
    FAISS_THROW_IF_NOT(nsq % 2 == 0);

    if (nb == 0) {
        return;
    }
    // The SIMD part packs the first columns, and the loop below packs the
    // others. Together they write every byte of the output. The SIMD part
    // uses the little-endian row order of perm0 only.
    size_t col0 = 0;
#ifndef FAISS_BIG_ENDIAN
    constexpr int PQ4_PACK_CODES_SIMD_LEVELS = (1 << int(SIMDLevel::NONE)) |
            (1 << int(SIMDLevel::AVX2)) | (1 << int(SIMDLevel::AVX512)) |
            (1 << int(SIMDLevel::ARM_NEON));
    if (nsq / 2 <= actual_stride) {
        col0 = with_selected_simd_levels<PQ4_PACK_CODES_SIMD_LEVELS>(
                [&]<SIMDLevel SL>() {
                    return pq4_pack_codes_columns<SL>(
                            codes,
                            ntotal,
                            nb,
                            bbs,
                            nsq / 2,
                            actual_stride,
                            blocks);
                });
    }
#endif
#ifdef FAISS_BIG_ENDIAN
    const uint8_t perm0[16] = {
            8, 0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7};
#else
    const uint8_t perm0[16] = {
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
#endif

    for (size_t i0 = 0; i0 < nb; i0 += bbs) {
        uint8_t* codes2 = blocks + i0 * nsq / 2 + col0 * bbs;
        for (size_t sq = 2 * col0; sq < nsq; sq += 2) {
            for (size_t i = 0; i < bbs; i += 32) {
                std::array<uint8_t, 32> c, c0, c1;
                get_matrix_column(
                        codes, ntotal, actual_stride, i0 + i, sq / 2, c);

                for (int j = 0; j < 32; j++) {
                    c0[j] = c[j] & 15;
                    c1[j] = c[j] >> 4;
                }
                for (int j = 0; j < 16; j++) {
                    uint8_t d0, d1;
                    d0 = c0[perm0[j]] | (c0[perm0[j] + 16] << 4);
                    d1 = c1[perm0[j]] | (c1[perm0[j] + 16] << 4);
                    codes2[j] = d0;
                    codes2[j + 16] = d1;
                }
                codes2 += 32;
            }
        }
    }
}

void pq4_pack_codes_range(
        const uint8_t* codes,
        size_t M,
        size_t i0,
        size_t i1,
        size_t bbs,
        size_t nsq,
        uint8_t* blocks,
        size_t code_stride,
        size_t block_stride) {
    // Determine stride: use custom if provided, otherwise use legacy
    // calculation
    size_t actual_stride = (code_stride == 0) ? (M + 1) / 2 : code_stride;

    // Input validation for custom stride
    if (code_stride != 0) {
        FAISS_THROW_IF_NOT_MSG(
                code_stride >= (M + 1) / 2,
                "Custom stride must be >= minimum code size");
    }

#ifdef FAISS_BIG_ENDIAN
    const uint8_t perm0[16] = {
            8, 0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7};
#else
    const uint8_t perm0[16] = {
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
#endif

    // range of affected blocks
    size_t block0 = i0 / bbs;
    size_t block1 = ((i1 - 1) / bbs) + 1;

    for (size_t b = block0; b < block1; b++) {
        uint8_t* codes2 = blocks + b * block_stride;
        int64_t i_base = b * bbs - i0;
        for (size_t sq = 0; sq < nsq; sq += 2) {
            for (size_t i = 0; i < bbs; i += 32) {
                std::array<uint8_t, 32> c, c0, c1;
                get_matrix_column(
                        codes, i1 - i0, actual_stride, i_base + i, sq / 2, c);

                for (int j = 0; j < 32; j++) {
                    c0[j] = c[j] & 15;
                    c1[j] = c[j] >> 4;
                }
                for (int j = 0; j < 16; j++) {
                    uint8_t d0, d1;
                    d0 = c0[perm0[j]] | (c0[perm0[j] + 16] << 4);
                    d1 = c1[perm0[j]] | (c1[perm0[j] + 16] << 4);
                    codes2[j] |= d0;
                    codes2[j + 16] |= d1;
                }
                codes2 += 32;
            }
        }
    }
}

namespace {

// get the specific address of the vector inside a block
// shift is used for determine the if the saved in bits 0..3 (false) or
// bits 4..7 (true)
size_t get_vector_specific_address(
        size_t bbs,
        size_t vector_id,
        size_t sq,
        bool& shift) {
    // Each pair of subquantizers stores one 32-byte group per 32 vectors.
    vector_id %= bbs;
    size_t address = vector_id / 32 * 32;
    shift = (vector_id % 32) >= 16;
    vector_id %= 16;

    size_t lane = vector_id < 8 ? 2 * vector_id : 2 * (vector_id - 8) + 1;
#ifdef FAISS_BIG_ENDIAN
    lane ^= 1;
#endif
    address += lane;
    if (sq & 1) {
        address += 16;
    }
    return (sq >> 1) * bbs + address;
}

} // anonymous namespace

uint8_t pq4_get_packed_element(
        const uint8_t* data,
        size_t bbs,
        size_t nsq,
        size_t vector_id,
        size_t sq) {
    // move to correct bbs-sized block
    // number of blocks * block size
    data += (vector_id / bbs) * (((nsq + 1) / 2) * bbs);
    bool shift;
    size_t address = get_vector_specific_address(bbs, vector_id, sq, shift);
    if (shift) {
        return data[address] >> 4;
    } else {
        return data[address] & 15;
    }
}

void pq4_set_packed_element(
        uint8_t* data,
        uint8_t code,
        size_t bbs,
        size_t nsq,
        size_t vector_id,
        size_t sq) {
    // move to correct bbs-sized block
    // number of blocks * block size
    data += (vector_id / bbs) * (((nsq + 1) / 2) * bbs);
    bool shift;
    size_t address = get_vector_specific_address(bbs, vector_id, sq, shift);
    if (shift) {
        data[address] = (code << 4) | (data[address] & 15);
    } else {
        data[address] = code | (data[address] & ~15);
    }
}

/***************************************************************
 * CodePackerPQ4 implementation
 ***************************************************************/

CodePackerPQ4::CodePackerPQ4(size_t nsq_in, size_t bbs) {
    nsq = nsq_in;
    nvec = bbs;
    code_size = (nsq * 4 + 7) / 8;
    block_size = ((nsq + 1) / 2) * bbs;
}

void CodePackerPQ4::pack_1(
        const uint8_t* flat_code,
        size_t offset,
        uint8_t* block) const {
    size_t bbs = nvec;
    if (offset >= nvec) {
        block += (offset / nvec) * block_size;
        offset = offset % nvec;
    }
    for (size_t i = 0; i < code_size; i++) {
        uint8_t code = flat_code[i];
        pq4_set_packed_element(block, code & 15, bbs, nsq, offset, 2 * i);
        pq4_set_packed_element(block, code >> 4, bbs, nsq, offset, 2 * i + 1);
    }
}

void CodePackerPQ4::unpack_1(
        const uint8_t* block,
        size_t offset,
        uint8_t* flat_code) const {
    size_t bbs = nvec;
    if (offset >= nvec) {
        block += (offset / nvec) * block_size;
        offset = offset % nvec;
    }
    for (size_t i = 0; i < code_size; i++) {
        uint8_t code0, code1;
        code0 = pq4_get_packed_element(block, bbs, nsq, offset, 2 * i);
        code1 = pq4_get_packed_element(block, bbs, nsq, offset, 2 * i + 1);
        flat_code[i] = code0 | (code1 << 4);
    }
}

CodePacker* CodePackerPQ4::clone() const {
    return new CodePackerPQ4(*this);
}

/***************************************************************
 * Packing functions for Look-Up Tables (LUT)
 ***************************************************************/

void pq4_pack_LUT(int nq, int nsq, const uint8_t* src, uint8_t* dest) {
    for (int q = 0; q < nq; q++) {
        for (int sq = 0; sq < nsq; sq += 2) {
            memcpy(dest + (sq / 2 * nq + q) * 32,
                   src + (q * nsq + sq) * 16,
                   16);
            memcpy(dest + (sq / 2 * nq + q) * 32 + 16,
                   src + (q * nsq + sq + 1) * 16,
                   16);
        }
    }
}

int pq4_pack_LUT_qbs(int qbs, int nsq, const uint8_t* src, uint8_t* dest) {
    FAISS_THROW_IF_NOT(nsq % 2 == 0);
    size_t dim12 = 16 * nsq;
    int i0 = 0;
    int qi = qbs;
    while (qi) {
        int nq = qi & 15;
        qi >>= 4;
        pq4_pack_LUT(nq, nsq, src + i0 * dim12, dest + i0 * dim12);
        i0 += nq;
    }
    return i0;
}

namespace {

void pack_LUT_1_q_map(
        int nq,
        const int* q_map,
        int nsq,
        const uint8_t* src,
        uint8_t* dest) {
    for (int qi = 0; qi < nq; qi++) {
        // The LUTs of all queries and probes can exceed 2^31 bytes.
        const uint8_t* src_q = src + static_cast<size_t>(q_map[qi]) * nsq * 16;
        for (int sq = 0; sq < nsq; sq += 2) {
            memcpy(dest + (sq / 2 * nq + qi) * 32, src_q + sq * 16, 16);
            memcpy(dest + (sq / 2 * nq + qi) * 32 + 16,
                   src_q + (sq + 1) * 16,
                   16);
        }
    }
}

} // anonymous namespace

int pq4_pack_LUT_qbs_q_map(
        int qbs,
        int nsq,
        const uint8_t* src,
        const int* q_map,
        uint8_t* dest) {
    FAISS_THROW_IF_NOT(nsq % 2 == 0);
    size_t dim12 = 16 * nsq;
    int i0 = 0;
    int qi = qbs;
    while (qi) {
        int nq = qi & 15;
        qi >>= 4;
        pack_LUT_1_q_map(nq, q_map + i0, nsq, src, dest + i0 * dim12);
        i0 += nq;
    }
    return i0;
}

int pq4_qbs_to_nq(int qbs) {
    int i0 = 0;
    int qi = qbs;
    while (qi) {
        int nq = qi & 15;
        qi >>= 4;
        i0 += nq;
    }
    return i0;
}

int pq4_preferred_qbs(int n) {
    // from timings in P141901742, P141902828
    static int map[12] = {
            0, 1, 2, 3, 0x13, 0x23, 0x33, 0x223, 0x233, 0x333, 0x2233, 0x2333};
    if (n <= 11) {
        return map[n];
    } else if (n <= 24) {
        // override qbs: all first stages with 3 steps
        // then 1 stage with the rest
        int nbit = 4 * (n / 3); // nbits with only 3s
        int qbs = 0x33333333 & ((1 << nbit) - 1);
        qbs |= (n % 3) << nbit;
        return qbs;
    } else {
        FAISS_THROW_FMT("number of queries %d too large", n);
    }
}

} // namespace faiss

/***************************************************************
 * FastScanCodeScanner: NONE specialization + dispatch wrapper.
 *
 * The NONE specialization provides the scalar fallback.
 * Per-SIMD specializations (AVX2, AVX512, ARM_NEON) are in
 * impl-avx2.cpp, impl-avx512.cpp, impl-neon.cpp respectively.
 ***************************************************************/

#define THE_LEVEL_TO_DISPATCH SIMDLevel::NONE
#include <faiss/impl/fast_scan/dispatching.h>        // IWYU pragma: keep
#include <faiss/impl/fast_scan/rabitq_dispatching.h> // IWYU pragma: keep
#undef THE_LEVEL_TO_DISPATCH

namespace faiss {

using namespace simd_result_handlers;

/***************************************************************
 * accumulate_to_mem: NONE specialization + runtime dispatch.
 ***************************************************************/

template <>
void accumulate_to_mem_impl<SIMDLevel::NONE>(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        uint16_t* accu) {
    StoreResultHandler<SIMDLevel::NONE> handler(accu, ntotal2);
    DummyScaler<SIMDLevel::NONE> scaler;
    accumulate<SIMDLevel::NONE>(
            nq, ntotal2, nsq, codes, LUT, handler, scaler, 32 * nsq / 2);
}

void accumulate_to_mem(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        uint16_t* accu) {
    FAISS_THROW_IF_NOT(ntotal2 % 32 == 0);
    with_simd_level([&]<SIMDLevel SL>() {
        accumulate_to_mem_impl<SL>(nq, ntotal2, nsq, codes, LUT, accu);
    });
}

/***************************************************************
 * accumulate_hacc: NONE specialization + runtime dispatch.
 ***************************************************************/

template <>
void accumulate_hacc_impl<SIMDLevel::NONE>(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        int32_t* accu) {
    // byte j of a 16-byte half holds the codes of elements perm0[j] (low
    // nibble) and perm0[j] + 16 (high nibble), as packed by pq4_pack_codes
#ifdef FAISS_BIG_ENDIAN
    const uint8_t perm0[16] = {
            8, 0, 9, 1, 10, 2, 11, 3, 12, 4, 13, 5, 14, 6, 15, 7};
#else
    const uint8_t perm0[16] = {
            0, 8, 1, 9, 2, 10, 3, 11, 4, 12, 5, 13, 6, 14, 7, 15};
#endif
    const size_t block_stride = 32 * size_t(nsq) / 2;
    for (int q = 0; q < nq; q++) {
        const uint8_t* lut_lo = LUT + size_t(q) * 2 * 16 * nsq;
        const uint8_t* lut_hi = lut_lo + 16 * size_t(nsq);
        for (size_t b = 0; b < ntotal2 / 32; b++) {
            const uint8_t* block = codes + b * block_stride;
            int32_t* out = accu + q * ntotal2 + b * 32;
            std::fill(out, out + 32, 0);
            for (int sq = 0; sq < nsq; sq++) {
                const uint8_t* c = block + (sq / 2) * 32 + (sq % 2) * 16;
                const uint8_t* lo = lut_lo + 16 * sq;
                const uint8_t* hi = lut_hi + 16 * sq;
                for (int j = 0; j < 16; j++) {
                    const int c0 = c[j] & 15, c1 = c[j] >> 4;
                    out[perm0[j]] += lo[c0] + (int32_t(hi[c0]) << 8);
                    out[perm0[j] + 16] += lo[c1] + (int32_t(hi[c1]) << 8);
                }
            }
        }
    }
}

void accumulate_hacc(
        int nq,
        size_t ntotal2,
        int nsq,
        const uint8_t* codes,
        const uint8_t* LUT,
        int32_t* accu) {
    FAISS_THROW_IF_NOT(ntotal2 % 32 == 0);
    FAISS_THROW_IF_NOT(nsq % 2 == 0);
    FAISS_THROW_IF_NOT_FMT(
            nsq <= 32768,
            "accumulate_hacc: nsq=%d > 32768 would overflow the int32 sums",
            nsq);
    with_selected_simd_levels<FAST_SCAN_HACC_SIMD_LEVELS>([&]<SIMDLevel SL>() {
        accumulate_hacc_impl<SL>(nq, ntotal2, nsq, codes, LUT, accu);
    });
}

} // namespace faiss

namespace faiss {

std::unique_ptr<FastScanCodeScanner> make_fast_scan_knn_scanner(
        bool is_max,
        int impl,
        size_t nq,
        size_t ntotal,
        int64_t k,
        float* distances,
        int64_t* ids,
        const IDSelector* sel,
        bool with_id_map) {
    return with_simd_level([&]<SIMDLevel SL>() {
        return make_fast_scan_scanner_impl<SL>(
                is_max, impl, nq, ntotal, k, distances, ids, sel, with_id_map);
    });
}

std::unique_ptr<FastScanCodeScanner> make_range_scanner(
        bool is_max,
        RangeSearchResult& rres,
        float radius,
        size_t ntotal,
        const IDSelector* sel) {
    return with_simd_level([&]<SIMDLevel SL>() {
        return make_range_scanner_impl<SL>(is_max, rres, radius, ntotal, sel);
    });
}

std::unique_ptr<FastScanCodeScanner> make_partial_range_scanner(
        bool is_max,
        RangeSearchPartialResult& pres,
        float radius,
        size_t ntotal,
        size_t q0,
        size_t q1,
        const IDSelector* sel) {
    return with_simd_level([&]<SIMDLevel SL>() {
        return make_partial_range_scanner_impl<SL>(
                is_max, pres, radius, ntotal, q0, q1, sel);
    });
}

std::unique_ptr<FastScanCodeScanner> rabitq_make_knn_scanner(
        const IndexRaBitQFastScan* index,
        bool is_max,
        size_t nq,
        int64_t k,
        float* distances,
        int64_t* ids,
        const IDSelector* sel,
        const FastScanDistancePostProcessing& context,
        bool is_multi_bit) {
    return with_simd_level([&]<SIMDLevel SL>() {
        return rabitq_make_knn_scanner_impl<SL>(
                index,
                is_max,
                nq,
                k,
                distances,
                ids,
                sel,
                context,
                is_multi_bit);
    });
}

std::unique_ptr<FastScanCodeScanner> rabitq_ivf_make_knn_scanner(
        bool is_max,
        const IndexIVFRaBitQFastScan* index,
        size_t nq,
        size_t k,
        float* distances,
        int64_t* ids,
        const IDSelector* sel,
        const FastScanDistancePostProcessing* context,
        bool multi_bit) {
    return with_simd_level([&]<SIMDLevel SL>() {
        return rabitq_ivf_make_knn_scanner_impl<SL>(
                is_max, index, nq, k, distances, ids, sel, context, multi_bit);
    });
}

std::unique_ptr<FastScanCodeScanner> rabitq_ivf_make_single_query_scanner(
        bool is_max,
        const IndexIVFRaBitQFastScan* index,
        ResultHandlerUnordered<float, int64_t>& result_handler,
        const IDSelector* sel,
        const FastScanDistancePostProcessing* context,
        bool multi_bit) {
    return with_simd_level([&]<SIMDLevel SL>() {
        return rabitq_ivf_make_single_query_scanner_impl<SL>(
                is_max, index, result_handler, sel, context, multi_bit);
    });
}

} // namespace faiss
