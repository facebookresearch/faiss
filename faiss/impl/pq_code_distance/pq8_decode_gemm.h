/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <faiss/IndexIVFPQ.h>

namespace faiss {
namespace pq_code_distance {

/// Cached BF16 and FP16 copies of the 8-bit ProductQuantizer codebooks.
struct Pq8DecodeGemmCodebooks {
    size_t M = 0;
    size_t dsub = 0;
    size_t d_pad = 0;
    const float* centroids_ptr = nullptr;
    size_t centroids_size = 0;
    std::vector<uint16_t> cb_bf16; // [M * 256 * dsub]
    std::vector<uint16_t> cb_fp16; // [M * 256 * dsub]
};

struct Pq8DecodeGemmScratch {
    std::vector<uint16_t> b_vnni;
    std::vector<float> b_fp32;
    std::vector<float> c_acc;
};

/// Reusable per-search scratch buffers checked out atomically from IndexIVFPQ
/// so repeated batch searches avoid mmap/munmap page-fault storms on large
/// candidate score buffers while remaining lock-free for concurrent searches.
struct Pq8DecodeGemmWorkspace {
    std::unique_ptr<float[]> cand_scores;
    size_t cand_scores_cap = 0;
    std::vector<uint16_t> q_lowp;
    std::vector<int> bucket_counts;
    std::vector<size_t> slot_offsets;
    std::vector<size_t> q_cand_base;
    std::vector<int> active_lists;
    std::vector<int> bucket_offsets;
    std::vector<int> write_pos;
    std::vector<int> bucket_q;
    std::vector<float*> bucket_out_ptr;
    std::vector<float> bucket_coarse_dis;
    std::vector<uint8_t> need_lut;
    std::vector<int> lut_queries;
    std::vector<int> q_to_lut_slot;
    std::vector<float> q_luts;

    float* ensure_cand_scores(size_t needed) {
        if (needed > cand_scores_cap) {
            // Allocate uninitialized float[] (no single-threaded zero-fill;
            // every live slot is written in parallel during Pass 1).
            cand_scores.reset(new float[needed]);
            cand_scores_cap = needed;
        }
        return cand_scores.get();
    }
};

struct Pq8DecodeGemmAccess {
    static std::shared_ptr<const Pq8DecodeGemmCodebooks> get_codebooks(
            const IndexIVFPQ& index) {
        return index.get_or_build_decode_gemm_codebooks();
    }
    static std::shared_ptr<Pq8DecodeGemmWorkspace> checkout_workspace(
            const IndexIVFPQ& index) {
        return index.checkout_decode_gemm_workspace();
    }
    static void checkin_workspace(
            const IndexIVFPQ& index,
            std::shared_ptr<Pq8DecodeGemmWorkspace> ws) {
        index.checkin_decode_gemm_workspace(std::move(ws));
    }
};

// Compile-time and runtime ISA capability queries (exposed internally for
// dispatch and unit testing).
bool pq8_decode_gemm_avx512_compiled();
bool pq8_decode_gemm_avx512_bf16_compiled();
bool pq8_decode_gemm_amx_bf16_compiled();
bool pq8_decode_gemm_amx_fp16_compiled();

bool pq8_decode_gemm_avx512_fma_available();
bool pq8_decode_gemm_avx512_bf16_available();
bool pq8_decode_gemm_amx_bf16_available();
bool pq8_decode_gemm_amx_fp16_available();

uint16_t pq8_f32_to_bf16_rne(float f);
float pq8_bf16_to_f32(uint16_t b);

std::shared_ptr<const Pq8DecodeGemmCodebooks> build_pq8_decode_gemm_codebooks(
        const ProductQuantizer& pq);

bool can_use_pq8_decode_gemm(
        const IndexIVFPQ& index,
        idx_t n,
        bool store_pairs,
        const IVFSearchParameters* params);

void pq8_decode_gemm_search_preassigned(
        const IndexIVFPQ& index,
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* keys,
        const float* coarse_dis,
        bool coarse_dis_is_exact_ip,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* ivf_stats);

// Portable scalar reference/fallback kernel (always compiled on all platforms).
void convert_queries_to_lowp_scalar(
        bool is_fp16,
        size_t n,
        size_t d,
        size_t d_pad,
        const float* queries_fp32,
        uint16_t* q_lowp);

void scan_list_pq8_scalar(
        bool is_fp16,
        const uint8_t* codes,
        size_t list_len,
        int m,
        int dsub,
        int d_pad,
        const uint16_t* cb_lowp,
        int b_l,
        const uint16_t* const* q_ptrs,
        const float* offs,
        float* const* out_ptrs);

// Optional x86_64 SIMD / AMX kernels (defined in separate per-ISA TUs when
// compiled in by CMake).
void convert_queries_to_lowp_avx512(
        bool is_fp16,
        size_t n,
        size_t d,
        size_t d_pad,
        const float* queries_fp32,
        uint16_t* q_lowp);

void scan_list_pq8_avx512(
        bool is_fp16,
        bool use_avx512_bf16_dp,
        const uint8_t* codes,
        size_t list_len,
        int m,
        int dsub,
        int d_pad,
        const uint16_t* cb_lowp,
        int b_l,
        const uint16_t* const* q_ptrs,
        const float* offs,
        float* const* out_ptrs,
        Pq8DecodeGemmScratch& scratch);

void scan_list_pq8_amx_bf16(
        const uint8_t* codes,
        size_t list_len,
        int m,
        int dsub,
        int d_pad,
        const uint16_t* cb_bf16,
        int b_l,
        const uint16_t* const* q_ptrs,
        const float* offs,
        float* const* out_ptrs,
        Pq8DecodeGemmScratch& scratch);

void scan_list_pq8_amx_fp16(
        const uint8_t* codes,
        size_t list_len,
        int m,
        int dsub,
        int d_pad,
        const uint16_t* cb_fp16,
        int b_l,
        const uint16_t* const* q_ptrs,
        const float* offs,
        float* const* out_ptrs,
        Pq8DecodeGemmScratch& scratch);

} // namespace pq_code_distance
} // namespace faiss
