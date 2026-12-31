/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Portable orchestration, runtime CPU capability & Linux AMX tile-permission
// detection, CSR inverted-list bucketing, shared-code LUT fallback, and
// top-k result collection for IndexIVFPQ::decode_gemm_mode.

#include <faiss/impl/pq_code_distance/pq8_decode_gemm.h>

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdint>
#include <cstring>
#include <exception>
#include <limits>
#include <numeric>
#include <vector>

#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/ProductQuantizer.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/invlists/DirectMap.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/distances_dispatch.h>
#include <faiss/utils/fp16.h>
#include <faiss/utils/utils.h>

#if defined(__x86_64__)
#include <cpuid.h>
#endif
#if defined(__x86_64__) && defined(__linux__)
#include <sys/syscall.h>
#include <unistd.h>
#endif

#ifndef FAISS_PQ8_AVX512_COMPILED
#define FAISS_PQ8_AVX512_COMPILED 0
#endif
#ifndef FAISS_PQ8_AVX512_BF16_COMPILED
#define FAISS_PQ8_AVX512_BF16_COMPILED 0
#endif
#ifndef FAISS_PQ8_AMX_BF16_COMPILED
#define FAISS_PQ8_AMX_BF16_COMPILED 0
#endif
#ifndef FAISS_PQ8_AMX_FP16_COMPILED
#define FAISS_PQ8_AMX_FP16_COMPILED 0
#endif

namespace faiss {
namespace pq_code_distance {

namespace {

struct CpuCaps {
    bool avx512_fma = false;
    bool avx512_bf16 = false;
    bool amx_bf16 = false;
    bool amx_fp16 = false;
};

#if defined(__x86_64__)
uint64_t xgetbv0() {
    uint32_t lo, hi;
    asm volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    return (uint64_t{hi} << 32) | lo;
}
#endif

CpuCaps detect_caps() {
    CpuCaps caps;
#if defined(__x86_64__)
    if (__get_cpuid_max(0, nullptr) < 7) {
        return caps;
    }
    unsigned int a = 0, b = 0, c = 0, d = 0;
    __cpuid(1, a, b, c, d);
    if (!(c & (1u << 27))) {
        return caps; // OSXSAVE
    }
    const bool has_fma_f16c =
            (c & (1u << 12)) && (c & (1u << 28)) && (c & (1u << 29));
    const uint64_t xcr0 = xgetbv0();
    __cpuid_count(7, 0, a, b, c, d);
    const unsigned int max_subleaf = a;
    // AVX512F (bit 16), AVX512BW (bit 30), AVX512VL (bit 31) + XMM/YMM/ZMM XCR0
    caps.avx512_fma = has_fma_f16c && (b & (1u << 16)) && (b & (1u << 30)) &&
            (b & (1u << 31)) && ((xcr0 & 0xe6) == 0xe6);
    const bool tile = caps.avx512_fma && (d & (1u << 24)) &&
            ((xcr0 & 0x60000) == 0x60000);
    if (max_subleaf >= 1) {
        __cpuid_count(7, 1, a, b, c, d);
        caps.avx512_bf16 = caps.avx512_fma && ((a & (1u << 5)) != 0);
        caps.amx_fp16 = tile && ((a & (1u << 21)) != 0);
        caps.amx_bf16 = tile && ((a & (1u << 22)) != 0);
    }
#endif
    return caps;
}

const CpuCaps& cpu_caps() {
    static const CpuCaps caps = detect_caps();
    return caps;
}

bool thread_tile_permission() {
#if defined(__x86_64__) && defined(__linux__)
    static thread_local const bool permitted = [] {
        constexpr unsigned long request_perm = 0x1023; // ARCH_REQ_XCOMP_PERM
        constexpr unsigned long get_perm = 0x1022;     // ARCH_GET_XCOMP_PERM
        constexpr unsigned long tiledata = 18;         // XFEATURE_XTILEDATA
        if (syscall(SYS_arch_prctl, request_perm, tiledata) != 0) {
            return false;
        }
        unsigned long mask = 0;
        return syscall(SYS_arch_prctl, get_perm, &mask) == 0 &&
                ((mask & (1ul << tiledata)) != 0);
    }();
    return permitted;
#else
    return false;
#endif
}

struct EffectiveParams {
    IVFPQDecodeGemmMode mode = IVFPQDecodeGemmMode::NONE;
    int min_queries = 4;
    int polysemous_ht = 0;
    size_t scan_table_threshold = 0;
};

EffectiveParams resolve_params(
        const IndexIVFPQ& index,
        const IVFSearchParameters* params) {
    EffectiveParams out;
    out.mode = index.decode_gemm_mode;
    out.min_queries = index.decode_gemm_min_queries;
    out.polysemous_ht = index.polysemous_ht;
    out.scan_table_threshold = index.scan_table_threshold;
    if (const auto* ivfpq_params =
                dynamic_cast<const IVFPQSearchParameters*>(params)) {
        out.mode = ivfpq_params->decode_gemm_mode;
        out.min_queries = ivfpq_params->decode_gemm_min_queries;
        out.polysemous_ht = ivfpq_params->polysemous_ht;
        out.scan_table_threshold = ivfpq_params->scan_table_threshold;
    }
    FAISS_THROW_IF_NOT_MSG(
            out.mode == IVFPQDecodeGemmMode::NONE ||
                    out.mode == IVFPQDecodeGemmMode::BF16 ||
                    out.mode == IVFPQDecodeGemmMode::FP16,
            "Invalid IVFPQDecodeGemmMode");
    return out;
}

// 4-query shared-code PQ8 lookup-table scan for inverted lists hit by fewer
// than decode_gemm_min_queries queries.
void scan_list_pq8_4q(
        const uint8_t* codes,
        size_t list_len,
        int m,
        const float* const lut_ptrs[4],
        const float offset_f[4],
        float* const out_ptrs[4]) {
    const float* l0 = lut_ptrs[0];
    const float* l1 = lut_ptrs[1];
    const float* l2 = lut_ptrs[2];
    const float* l3 = lut_ptrs[3];
    const float o0 = offset_f[0];
    const float o1 = offset_f[1];
    const float o2 = offset_f[2];
    const float o3 = offset_f[3];
    float* p0 = out_ptrs[0];
    float* p1 = out_ptrs[1];
    float* p2 = out_ptrs[2];
    float* p3 = out_ptrs[3];

    for (size_t i = 0; i < list_len; ++i) {
        const uint8_t* c = codes + i * m;
        float s0a = o0, s0b = 0.0f;
        float s1a = o1, s1b = 0.0f;
        float s2a = o2, s2b = 0.0f;
        float s3a = o3, s3b = 0.0f;

        int j = 0;
        for (; j + 4 <= m; j += 4) {
            size_t b0 = static_cast<size_t>(j) * 256 + c[j];
            size_t b1 = static_cast<size_t>(j + 1) * 256 + c[j + 1];
            size_t b2 = static_cast<size_t>(j + 2) * 256 + c[j + 2];
            size_t b3 = static_cast<size_t>(j + 3) * 256 + c[j + 3];
            s0a += l0[b0] + l0[b1];
            s0b += l0[b2] + l0[b3];
            s1a += l1[b0] + l1[b1];
            s1b += l1[b2] + l1[b3];
            s2a += l2[b0] + l2[b1];
            s2b += l2[b2] + l2[b3];
            s3a += l3[b0] + l3[b1];
            s3b += l3[b2] + l3[b3];
        }
        for (; j < m; ++j) {
            size_t b0 = static_cast<size_t>(j) * 256 + c[j];
            s0a += l0[b0];
            s1a += l1[b0];
            s2a += l2[b0];
            s3a += l3[b0];
        }
        p0[i] = s0a + s0b;
        p1[i] = s1a + s1b;
        p2[i] = s2a + s2b;
        p3[i] = s3a + s3b;
    }
}

void scan_list_pq8_1q(
        const uint8_t* codes,
        size_t list_len,
        int m,
        const float* l0,
        float o0,
        float* p0) {
    for (size_t i = 0; i < list_len; ++i) {
        const uint8_t* c = codes + i * m;
        float s0a = o0, s0b = 0.0f;
        int j = 0;
        for (; j + 4 <= m; j += 4) {
            s0a += l0[static_cast<size_t>(j) * 256 + c[j]] +
                    l0[static_cast<size_t>(j + 1) * 256 + c[j + 1]];
            s0b += l0[static_cast<size_t>(j + 2) * 256 + c[j + 2]] +
                    l0[static_cast<size_t>(j + 3) * 256 + c[j + 3]];
        }
        for (; j < m; ++j) {
            s0a += l0[static_cast<size_t>(j) * 256 + c[j]];
        }
        p0[i] = s0a + s0b;
    }
}

void pq8_decode_gemm_search_chunk(
        const IndexIVFPQ& index,
        const Pq8DecodeGemmCodebooks& codebooks,
        Pq8DecodeGemmWorkspace& ws,
        bool is_fp16,
        int eff_min_q,
        idx_t chunk_n,
        const float* x,
        idx_t k,
        idx_t cur_nprobe,
        const idx_t* keys,
        const float* coarse_dis,
        bool coarse_dis_is_exact_ip,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        bool do_heap_init,
        void* inverted_list_context,
        const std::vector<size_t>& list_sizes,
        size_t& out_nlistv,
        size_t& out_ndis,
        size_t& out_nheap) {
    using HeapForIP = CMin<float, idx_t>;

    const size_t d = index.d;
    const size_t m = index.pq.M;
    const size_t dsub = index.pq.dsub;
    const size_t d_pad = codebooks.d_pad;
    const size_t nlist = index.nlist;
    const uint16_t* cb_lowp =
            is_fp16 ? codebooks.cb_fp16.data() : codebooks.cb_bf16.data();

    // 1. Convert query chunk [chunk_n, d] to BF16 or FP16 [chunk_n, d_pad].
    ws.q_lowp.resize(static_cast<size_t>(chunk_n) * d_pad);
    uint16_t* q_lowp = ws.q_lowp.data();
#if FAISS_PQ8_AVX512_COMPILED
    if (pq8_decode_gemm_avx512_fma_available()) {
        convert_queries_to_lowp_avx512(
                is_fp16, static_cast<size_t>(chunk_n), d, d_pad, x, q_lowp);
    } else
#endif
    {
        convert_queries_to_lowp_scalar(
                is_fp16, static_cast<size_t>(chunk_n), d, d_pad, x, q_lowp);
    }

    // 2. Build CSR group-by-list index and pre-compute disjoint per-(q, probe)
    // candidate score offsets.
    ws.bucket_counts.assign(nlist, 0);
    ws.slot_offsets.resize(
            static_cast<size_t>(chunk_n) * static_cast<size_t>(cur_nprobe));
    ws.q_cand_base.resize(static_cast<size_t>(chunk_n) + 1);
    ws.q_cand_base[0] = 0;

    int* bucket_counts = ws.bucket_counts.data();
    size_t* slot_offsets = ws.slot_offsets.data();
    size_t* q_cand_base = ws.q_cand_base.data();

    size_t nlistv = 0;
    for (idx_t q = 0; q < chunk_n; ++q) {
        size_t q_off = 0;
        const idx_t* q_keys = keys + q * cur_nprobe;
        for (idx_t p = 0; p < cur_nprobe; ++p) {
            slot_offsets[static_cast<size_t>(q * cur_nprobe + p)] = q_off;
            const idx_t key = q_keys[p];
            if (key < 0) {
                continue;
            }
            const size_t lsz = list_sizes[static_cast<size_t>(key)];
            if (lsz == 0) {
                continue;
            }
            bucket_counts[static_cast<size_t>(key)]++;
            q_off += lsz;
            nlistv++;
        }
        q_cand_base[static_cast<size_t>(q) + 1] =
                q_cand_base[static_cast<size_t>(q)] + q_off;
    }

    const size_t total_cands = q_cand_base[static_cast<size_t>(chunk_n)];
    out_nlistv += nlistv;
    out_ndis += total_cands;

    ws.active_lists.clear();
    ws.active_lists.reserve(nlist);
    ws.bucket_offsets.resize(nlist + 1);
    int total_probes = 0;
    for (size_t l = 0; l < nlist; ++l) {
        ws.bucket_offsets[l] = total_probes;
        if (bucket_counts[l] > 0) {
            ws.active_lists.push_back(static_cast<int>(l));
            total_probes += bucket_counts[l];
        }
    }
    ws.bucket_offsets[nlist] = total_probes;

    float* cand_scores =
            (total_cands > 0) ? ws.ensure_cand_scores(total_cands) : nullptr;
    if (total_cands > 0 && !ws.active_lists.empty()) {
        ws.write_pos = ws.bucket_offsets;
        ws.bucket_q.resize(static_cast<size_t>(total_probes));
        ws.bucket_out_ptr.resize(static_cast<size_t>(total_probes));
        ws.bucket_coarse_dis.resize(static_cast<size_t>(total_probes));

        for (idx_t q = 0; q < chunk_n; ++q) {
            const idx_t* q_keys = keys + q * cur_nprobe;
            const float* q_cdis = coarse_dis + q * cur_nprobe;
            float* q_score_base =
                    cand_scores + q_cand_base[static_cast<size_t>(q)];
            for (idx_t p = 0; p < cur_nprobe; ++p) {
                const idx_t key = q_keys[p];
                if (key < 0 || list_sizes[static_cast<size_t>(key)] == 0) {
                    continue;
                }
                const int pos = ws.write_pos[static_cast<size_t>(key)]++;
                ws.bucket_q[static_cast<size_t>(pos)] = static_cast<int>(q);
                ws.bucket_out_ptr[static_cast<size_t>(pos)] = q_score_base +
                        slot_offsets[static_cast<size_t>(q * cur_nprobe + p)];
                ws.bucket_coarse_dis[static_cast<size_t>(pos)] =
                        index.by_residual ? q_cdis[p] : 0.0f;
            }
        }

        // Build FP32 inner-product LUTs only for queries that hit at least one
        // small list (b_l < eff_min_q).
        ws.need_lut.assign(static_cast<size_t>(chunk_n), 0);
        for (int l : ws.active_lists) {
            const int cnt = bucket_counts[static_cast<size_t>(l)];
            if (cnt < eff_min_q) {
                const int off = ws.bucket_offsets[static_cast<size_t>(l)];
                for (int j = 0; j < cnt; ++j) {
                    ws.need_lut[static_cast<size_t>(
                            ws.bucket_q[static_cast<size_t>(off + j)])] = 1;
                }
            }
        }

        ws.lut_queries.clear();
        ws.q_to_lut_slot.assign(static_cast<size_t>(chunk_n), -1);
        for (idx_t q = 0; q < chunk_n; ++q) {
            if (ws.need_lut[static_cast<size_t>(q)]) {
                ws.q_to_lut_slot[static_cast<size_t>(q)] =
                        static_cast<int>(ws.lut_queries.size());
                ws.lut_queries.push_back(static_cast<int>(q));
            }
        }

        const size_t lut_stride = m * 256;
        ws.q_luts.resize(ws.lut_queries.size() * lut_stride);
        if (!ws.lut_queries.empty()) {
            const int n_lut_q = static_cast<int>(ws.lut_queries.size());
#pragma omp parallel for schedule(static) if (n_lut_q >= 4)
            for (int idx_q = 0; idx_q < n_lut_q; ++idx_q) {
                const int q = ws.lut_queries[static_cast<size_t>(idx_q)];
                index.pq.compute_inner_prod_table(
                        x + static_cast<size_t>(q) * d,
                        ws.q_luts.data() +
                                static_cast<size_t>(idx_q) * lut_stride);
            }
        }

        // Schedule heaviest active lists first to minimize OpenMP tail latency.
        std::sort(
                ws.active_lists.begin(),
                ws.active_lists.end(),
                [&](int a, int b) {
                    const uint64_t wa =
                            static_cast<uint64_t>(
                                    list_sizes[static_cast<size_t>(a)]) *
                            static_cast<uint64_t>(
                                    bucket_counts[static_cast<size_t>(a)]);
                    const uint64_t wb =
                            static_cast<uint64_t>(
                                    list_sizes[static_cast<size_t>(b)]) *
                            static_cast<uint64_t>(
                                    bucket_counts[static_cast<size_t>(b)]);
                    return wa > wb;
                });

        // 3. Pass 1: parallel scan across active inverted lists.
        const int n_active = static_cast<int>(ws.active_lists.size());
        const bool need_reconstruct_ip =
                index.by_residual && !coarse_dis_is_exact_ip;
        const bool can_avx512_fma = pq8_decode_gemm_avx512_fma_available();
        const bool can_avx512_bf16 = pq8_decode_gemm_avx512_bf16_available();

        std::exception_ptr ex;
        std::atomic<bool> interrupt{false};

#pragma omp parallel if (n_active > 1 && omp_get_max_threads() >= 2)
        {
            try {
                const bool can_amx = is_fp16
                        ? pq8_decode_gemm_amx_fp16_available()
                        : pq8_decode_gemm_amx_bf16_available();
                Pq8DecodeGemmScratch scratch;
                std::vector<const uint16_t*> q_ptrs;
                std::vector<float> offs;
                std::vector<float*> out_ptrs;
                std::vector<float> centroid_buf(need_reconstruct_ip ? d : 0);

#pragma omp for schedule(dynamic, 1)
                for (int ai = 0; ai < n_active; ++ai) {
                    if (interrupt.load(std::memory_order_relaxed)) {
                        continue;
                    }
                    try {
                        const int l = ws.active_lists[static_cast<size_t>(ai)];
                        const size_t list_len =
                                list_sizes[static_cast<size_t>(l)];
                        const int off =
                                ws.bucket_offsets[static_cast<size_t>(l)];
                        const int b_l = bucket_counts[static_cast<size_t>(l)];

                        InvertedLists::ScopedCodes scodes(index.invlists, l);
                        const uint8_t* codes = scodes.get();

                        offs.resize(static_cast<size_t>(b_l));
                        if (!index.by_residual) {
                            std::fill(offs.begin(), offs.end(), 0.0f);
                        } else if (coarse_dis_is_exact_ip) {
                            std::memcpy(
                                    offs.data(),
                                    ws.bucket_coarse_dis.data() + off,
                                    static_cast<size_t>(b_l) * sizeof(float));
                        } else {
                            index.quantizer->reconstruct(
                                    l, centroid_buf.data());
                            for (int j = 0; j < b_l; ++j) {
                                const int q = ws.bucket_q[static_cast<size_t>(
                                        off + j)];
                                offs[static_cast<size_t>(j)] =
                                        fvec_inner_product_dispatch(
                                                x + static_cast<size_t>(q) * d,
                                                centroid_buf.data(),
                                                d);
                            }
                        }

                        if (b_l >= eff_min_q) {
                            q_ptrs.resize(static_cast<size_t>(b_l));
                            out_ptrs.resize(static_cast<size_t>(b_l));
                            for (int j = 0; j < b_l; ++j) {
                                const int q = ws.bucket_q[static_cast<size_t>(
                                        off + j)];
                                q_ptrs[static_cast<size_t>(j)] =
                                        q_lowp + static_cast<size_t>(q) * d_pad;
                                out_ptrs[static_cast<size_t>(j)] =
                                        ws.bucket_out_ptr[static_cast<size_t>(
                                                off + j)];
                            }

                            if (can_amx) {
                                if (is_fp16) {
#if FAISS_PQ8_AMX_FP16_COMPILED
                                    scan_list_pq8_amx_fp16(
                                            codes,
                                            list_len,
                                            static_cast<int>(m),
                                            static_cast<int>(dsub),
                                            static_cast<int>(d_pad),
                                            cb_lowp,
                                            b_l,
                                            q_ptrs.data(),
                                            offs.data(),
                                            out_ptrs.data(),
                                            scratch);
#endif
                                } else {
#if FAISS_PQ8_AMX_BF16_COMPILED
                                    scan_list_pq8_amx_bf16(
                                            codes,
                                            list_len,
                                            static_cast<int>(m),
                                            static_cast<int>(dsub),
                                            static_cast<int>(d_pad),
                                            cb_lowp,
                                            b_l,
                                            q_ptrs.data(),
                                            offs.data(),
                                            out_ptrs.data(),
                                            scratch);
#endif
                                }
                            } else if (can_avx512_fma) {
#if FAISS_PQ8_AVX512_COMPILED
                                scan_list_pq8_avx512(
                                        is_fp16,
                                        can_avx512_bf16,
                                        codes,
                                        list_len,
                                        static_cast<int>(m),
                                        static_cast<int>(dsub),
                                        static_cast<int>(d_pad),
                                        cb_lowp,
                                        b_l,
                                        q_ptrs.data(),
                                        offs.data(),
                                        out_ptrs.data(),
                                        scratch);
#endif
                            } else {
                                scan_list_pq8_scalar(
                                        is_fp16,
                                        codes,
                                        list_len,
                                        static_cast<int>(m),
                                        static_cast<int>(dsub),
                                        static_cast<int>(d_pad),
                                        cb_lowp,
                                        b_l,
                                        q_ptrs.data(),
                                        offs.data(),
                                        out_ptrs.data());
                            }
                        } else {
                            int j = 0;
                            for (; j + 4 <= b_l; j += 4) {
                                const float* lptrs[4];
                                float loffs[4];
                                float* optrs[4];
                                for (int u = 0; u < 4; ++u) {
                                    const int q =
                                            ws.bucket_q[static_cast<size_t>(
                                                    off + j + u)];
                                    const int slot =
                                            ws.q_to_lut_slot
                                                    [static_cast<size_t>(q)];
                                    lptrs[u] = ws.q_luts.data() +
                                            static_cast<size_t>(slot) *
                                                    lut_stride;
                                    loffs[u] = offs[static_cast<size_t>(j + u)];
                                    optrs[u] = ws.bucket_out_ptr[static_cast<
                                            size_t>(off + j + u)];
                                }
                                scan_list_pq8_4q(
                                        codes,
                                        list_len,
                                        static_cast<int>(m),
                                        lptrs,
                                        loffs,
                                        optrs);
                            }
                            for (; j < b_l; ++j) {
                                const int q = ws.bucket_q[static_cast<size_t>(
                                        off + j)];
                                const int slot =
                                        ws.q_to_lut_slot[static_cast<size_t>(
                                                q)];
                                scan_list_pq8_1q(
                                        codes,
                                        list_len,
                                        static_cast<int>(m),
                                        ws.q_luts.data() +
                                                static_cast<size_t>(slot) *
                                                        lut_stride,
                                        offs[static_cast<size_t>(j)],
                                        ws.bucket_out_ptr[static_cast<size_t>(
                                                off + j)]);
                            }
                        }

                        if ((ai & 63) == 0) {
                            InterruptCallback::check();
                        }
                    } catch (...) {
                        omp_capture_exception(ex, [&] { interrupt = true; });
                    }
                }
            } catch (...) {
                omp_capture_exception(ex, [&] { interrupt = true; });
            }
        }

        omp_rethrow_if_exception(ex);
    }

    (void)inverted_list_context;

    // 4. Pass 2: parallel top-k collection per query in deterministic probe
    // order, using ReservoirTopN when k >= distance_compute_min_k_reservoir
    // (and do_heap_init is true), or standard binary heap otherwise.
    const bool use_reservoir = do_heap_init &&
            static_cast<size_t>(k) >=
                    static_cast<size_t>(
                            std::max(1, distance_compute_min_k_reservoir));
    const size_t reservoir_cap =
            (2 * static_cast<size_t>(k) + 15) & ~size_t(15);

    size_t nheap = 0;
    std::exception_ptr ex2;
    std::atomic<bool> interrupt2{false};

#pragma omp parallel if (chunk_n > 1 && omp_get_max_threads() >= 2) \
        reduction(+ : nheap)
    {
        try {
            std::vector<float> res_vals(use_reservoir ? reservoir_cap : 0);
            std::vector<idx_t> res_ids(use_reservoir ? reservoir_cap : 0);

#pragma omp for schedule(static)
            for (idx_t q = 0; q < chunk_n; ++q) {
                if (interrupt2.load(std::memory_order_relaxed)) {
                    continue;
                }
                try {
                    float* simi = distances + q * k;
                    idx_t* idxi = labels + q * k;
                    const idx_t* q_keys = keys + q * cur_nprobe;
                    const float* q_scores =
                            cand_scores + q_cand_base[static_cast<size_t>(q)];

                    if (use_reservoir) {
                        ReservoirTopN<HeapForIP> res(
                                static_cast<size_t>(k),
                                reservoir_cap,
                                res_vals.data(),
                                res_ids.data());
                        for (idx_t p = 0; p < cur_nprobe; ++p) {
                            const idx_t key = q_keys[p];
                            if (key < 0) {
                                continue;
                            }
                            const size_t lsz =
                                    list_sizes[static_cast<size_t>(key)];
                            if (lsz == 0) {
                                continue;
                            }
                            const float* sc = q_scores +
                                    slot_offsets[static_cast<size_t>(
                                            q * cur_nprobe + p)];
                            if (store_pairs) {
                                for (size_t j = 0; j < lsz; ++j) {
                                    const float dis = sc[j];
                                    if (HeapForIP::cmp(res.threshold, dis)) {
                                        res.add(dis, lo_build(key, j));
                                        nheap++;
                                    }
                                }
                            } else {
                                InvertedLists::ScopedIds sids(
                                        index.invlists, key);
                                const idx_t* ids = sids.get();
                                for (size_t j = 0; j < lsz; ++j) {
                                    const float dis = sc[j];
                                    if (HeapForIP::cmp(res.threshold, dis)) {
                                        res.add(dis, ids[j]);
                                        nheap++;
                                    }
                                }
                            }
                        }
                        res.to_result(simi, idxi);
                    } else {
                        if (do_heap_init) {
                            heap_heapify<HeapForIP>(k, simi, idxi);
                        }
                        float thresh = simi[0];
                        for (idx_t p = 0; p < cur_nprobe; ++p) {
                            const idx_t key = q_keys[p];
                            if (key < 0) {
                                continue;
                            }
                            const size_t lsz =
                                    list_sizes[static_cast<size_t>(key)];
                            if (lsz == 0) {
                                continue;
                            }
                            const float* sc = q_scores +
                                    slot_offsets[static_cast<size_t>(
                                            q * cur_nprobe + p)];
                            if (store_pairs) {
                                for (size_t j = 0; j < lsz; ++j) {
                                    const float dis = sc[j];
                                    if (HeapForIP::cmp(thresh, dis)) {
                                        heap_replace_top<HeapForIP>(
                                                k,
                                                simi,
                                                idxi,
                                                dis,
                                                lo_build(key, j));
                                        thresh = simi[0];
                                        nheap++;
                                    }
                                }
                            } else {
                                InvertedLists::ScopedIds sids(
                                        index.invlists, key);
                                const idx_t* ids = sids.get();
                                for (size_t j = 0; j < lsz; ++j) {
                                    const float dis = sc[j];
                                    if (HeapForIP::cmp(thresh, dis)) {
                                        heap_replace_top<HeapForIP>(
                                                k, simi, idxi, dis, ids[j]);
                                        thresh = simi[0];
                                        nheap++;
                                    }
                                }
                            }
                        }
                        if (do_heap_init) {
                            heap_reorder<HeapForIP>(k, simi, idxi);
                        }
                    }
                } catch (...) {
                    omp_capture_exception(ex2, [&] { interrupt2 = true; });
                }
            }
        } catch (...) {
            omp_capture_exception(ex2, [&] { interrupt2 = true; });
        }
    }

    omp_rethrow_if_exception(ex2);
    out_nheap += nheap;
}

} // namespace

bool pq8_decode_gemm_avx512_compiled() {
    return FAISS_PQ8_AVX512_COMPILED != 0;
}

bool pq8_decode_gemm_avx512_bf16_compiled() {
    return FAISS_PQ8_AVX512_BF16_COMPILED != 0;
}

bool pq8_decode_gemm_amx_bf16_compiled() {
    return FAISS_PQ8_AMX_BF16_COMPILED != 0;
}

bool pq8_decode_gemm_amx_fp16_compiled() {
    return FAISS_PQ8_AMX_FP16_COMPILED != 0;
}

bool pq8_decode_gemm_avx512_fma_available() {
    return pq8_decode_gemm_avx512_compiled() && cpu_caps().avx512_fma;
}

bool pq8_decode_gemm_avx512_bf16_available() {
    return pq8_decode_gemm_avx512_bf16_compiled() && cpu_caps().avx512_bf16;
}

bool pq8_decode_gemm_amx_bf16_available() {
    return pq8_decode_gemm_amx_bf16_compiled() && cpu_caps().amx_bf16 &&
            thread_tile_permission();
}

bool pq8_decode_gemm_amx_fp16_available() {
    return pq8_decode_gemm_amx_fp16_compiled() && cpu_caps().amx_fp16 &&
            thread_tile_permission();
}

uint16_t pq8_f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, sizeof(u));
    if (((u >> 23) & 0xFFu) == 0xFFu && (u & 0x7FFFFFu) != 0) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    const uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
}

float pq8_bf16_to_f32(uint16_t b) {
    const uint32_t u = static_cast<uint32_t>(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, sizeof(f));
    return f;
}

std::shared_ptr<const Pq8DecodeGemmCodebooks> build_pq8_decode_gemm_codebooks(
        const ProductQuantizer& pq) {
    auto cb = std::make_shared<Pq8DecodeGemmCodebooks>();
    cb->M = pq.M;
    cb->dsub = pq.dsub;
    cb->d_pad = ((pq.d + 31) / 32) * 32;
    cb->centroids_ptr = pq.centroids.data();
    cb->centroids_size = pq.centroids.size();

    const size_t total = pq.M * 256 * pq.dsub;
    FAISS_THROW_IF_NOT(pq.ksub == 256 && pq.centroids.size() == total);
    cb->cb_bf16.resize(total);
    cb->cb_fp16.resize(total);

    const float* src = pq.centroids.data();
    uint16_t* dst_bf16 = cb->cb_bf16.data();
    uint16_t* dst_fp16 = cb->cb_fp16.data();
    for (size_t i = 0; i < total; ++i) {
        const float v = src[i];
        dst_bf16[i] = pq8_f32_to_bf16_rne(v);
        dst_fp16[i] = encode_fp16(v);
    }
    return cb;
}

void convert_queries_to_lowp_scalar(
        bool is_fp16,
        size_t n,
        size_t d,
        size_t d_pad,
        const float* queries_fp32,
        uint16_t* q_lowp) {
#pragma omp parallel for schedule(static) if (n >= 8)
    for (int64_t q = 0; q < static_cast<int64_t>(n); ++q) {
        const float* src = queries_fp32 + static_cast<size_t>(q) * d;
        uint16_t* dst = q_lowp + static_cast<size_t>(q) * d_pad;
        if (is_fp16) {
            for (size_t j = 0; j < d; ++j) {
                dst[j] = encode_fp16(src[j]);
            }
        } else {
            for (size_t j = 0; j < d; ++j) {
                dst[j] = pq8_f32_to_bf16_rne(src[j]);
            }
        }
        for (size_t j = d; j < d_pad; ++j) {
            dst[j] = 0;
        }
    }
}

void scan_list_pq8_scalar(
        bool is_fp16,
        const uint8_t* codes,
        size_t list_len,
        int m,
        int dsub,
        int /*d_pad*/,
        const uint16_t* cb_lowp,
        int b_l,
        const uint16_t* const* q_ptrs,
        const float* offs,
        float* const* out_ptrs) {
    if (list_len == 0 || b_l == 0) {
        return;
    }
    const size_t d = static_cast<size_t>(m) * static_cast<size_t>(dsub);
    std::vector<float> q_f32(static_cast<size_t>(b_l) * d);
    for (int q = 0; q < b_l; ++q) {
        const uint16_t* qs = q_ptrs[q];
        float* qd = q_f32.data() + static_cast<size_t>(q) * d;
        if (is_fp16) {
            for (size_t j = 0; j < d; ++j) {
                qd[j] = decode_fp16(qs[j]);
            }
        } else {
            for (size_t j = 0; j < d; ++j) {
                qd[j] = pq8_bf16_to_f32(qs[j]);
            }
        }
    }

    std::vector<float> x_dec(d);
    for (size_t i = 0; i < list_len; ++i) {
        const uint8_t* cr = codes + i * static_cast<size_t>(m);
        for (int j = 0; j < m; ++j) {
            const uint16_t* src = cb_lowp +
                    (static_cast<size_t>(j) * 256 + cr[j]) *
                            static_cast<size_t>(dsub);
            float* dst = x_dec.data() + static_cast<size_t>(j) * dsub;
            if (is_fp16) {
                for (int s = 0; s < dsub; ++s) {
                    dst[s] = decode_fp16(src[s]);
                }
            } else {
                for (int s = 0; s < dsub; ++s) {
                    dst[s] = pq8_bf16_to_f32(src[s]);
                }
            }
        }
        for (int q = 0; q < b_l; ++q) {
            const float* qd = q_f32.data() + static_cast<size_t>(q) * d;
            float acc = offs[q];
            for (size_t dim = 0; dim < d; ++dim) {
                acc += x_dec[dim] * qd[dim];
            }
            out_ptrs[q][i] = acc;
        }
    }
}

bool can_use_pq8_decode_gemm(
        const IndexIVFPQ& index,
        idx_t n,
        bool store_pairs,
        const IVFSearchParameters* params) {
    const EffectiveParams eff = resolve_params(index, params);
    if (eff.mode == IVFPQDecodeGemmMode::NONE) {
        return false;
    }
    const int eff_min_q = std::max(1, eff.min_queries);
    if (n <= 0 || n < static_cast<idx_t>(eff_min_q)) {
        return false;
    }
    if (!index.is_trained || index.invlists == nullptr ||
        index.invlists->use_iterator) {
        return false;
    }
    if (index.metric_type != METRIC_INNER_PRODUCT) {
        return false;
    }
    if (index.pq.nbits != 8 || index.pq.ksub != 256 || index.pq.M == 0 ||
        index.pq.dsub == 0 || index.code_size != index.pq.M) {
        return false;
    }
    if (eff.polysemous_ht != 0 || eff.scan_table_threshold != 0) {
        return false;
    }
    const idx_t cur_max_codes = params ? params->max_codes : index.max_codes;
    const IDSelector* sel = params ? params->sel : nullptr;
    if (cur_max_codes != 0 || sel != nullptr) {
        return false;
    }
    (void)store_pairs;
    return true;
}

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
        IndexIVFStats* ivf_stats) {
    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_NOT_MSG(index.is_trained, "IVF index is not trained");
    FAISS_THROW_IF_NOT_MSG(index.invlists, "IVF index has no inverted lists");

    idx_t cur_nprobe = params ? params->nprobe : index.nprobe;
    cur_nprobe = std::min(static_cast<idx_t>(index.nlist), cur_nprobe);
    FAISS_THROW_IF_NOT(cur_nprobe > 0);

    const EffectiveParams eff = resolve_params(index, params);
    const bool is_fp16 = (eff.mode == IVFPQDecodeGemmMode::FP16);
    const int eff_min_q = std::max(1, eff.min_queries);
    const bool do_heap_init =
            !(index.parallel_mode & index.PARALLEL_MODE_NO_HEAP_INIT);
    void* inverted_list_context =
            params ? params->inverted_list_context : nullptr;

    // Validate list IDs upfront (same contract as IndexIVF::search_preassigned)
    // and snapshot non-empty list sizes once.
    std::vector<size_t> list_sizes(index.nlist, 0);
    std::vector<uint8_t> list_seen(index.nlist, 0);
    const size_t total_key_slots =
            static_cast<size_t>(n) * static_cast<size_t>(cur_nprobe);
    for (size_t idx = 0; idx < total_key_slots; ++idx) {
        const idx_t key = keys[idx];
        if (key < 0) {
            continue;
        }
        FAISS_THROW_IF_NOT_FMT(
                key < static_cast<idx_t>(index.nlist),
                "Invalid key=%" PRId64 " nlist=%zd\n",
                key,
                index.nlist);
        const size_t ukey = static_cast<size_t>(key);
        if (!list_seen[ukey]) {
            list_seen[ukey] = 1;
            if (!index.invlists->is_empty(key, inverted_list_context)) {
                list_sizes[ukey] = index.invlists->list_size(key);
            }
        }
    }

    const auto codebooks = Pq8DecodeGemmAccess::get_codebooks(index);

    std::shared_ptr<Pq8DecodeGemmWorkspace> ws =
            Pq8DecodeGemmAccess::checkout_workspace(index);
    if (!ws) {
        ws = std::make_shared<Pq8DecodeGemmWorkspace>();
    }
    struct WorkspaceReturnGuard {
        const IndexIVFPQ& idx;
        std::shared_ptr<Pq8DecodeGemmWorkspace> ws_ptr;
        ~WorkspaceReturnGuard() {
            if (ws_ptr) {
                // Keep kMaxCachedFloats well above kMaxCandFloats so skewed
                // real-world inverted lists above mean list length stay cached.
                constexpr size_t kMaxCachedFloats = 1024ULL * 1024 * 1024;
                if (ws_ptr->cand_scores_cap <= kMaxCachedFloats) {
                    Pq8DecodeGemmAccess::checkin_workspace(
                            idx, std::move(ws_ptr));
                }
            }
        }
    } ws_guard{index, ws};

    // Target ~1.5 GiB (384M floats) per chunk so skewed list distributions stay
    // comfortably below the 4 GiB workspace cache cap while keeping per-list
    // query multiplicity high.
    constexpr size_t kMaxCandFloats = 384ULL * 1024 * 1024;
    const size_t avg_list = std::max<size_t>(
            1,
            static_cast<size_t>(index.ntotal) /
                    std::max<size_t>(1, index.nlist));
    const size_t est_cands_per_q =
            std::max<size_t>(1, avg_list * static_cast<size_t>(cur_nprobe));
    const idx_t max_chunk_n = std::max<idx_t>(
            64, static_cast<idx_t>(kMaxCandFloats / est_cands_per_q));

    size_t total_nlistv = 0;
    size_t total_ndis = 0;
    size_t total_nheap = 0;

    for (idx_t q0 = 0; q0 < n; q0 += max_chunk_n) {
        const idx_t chunk_n = std::min(max_chunk_n, n - q0);
        pq8_decode_gemm_search_chunk(
                index,
                *codebooks,
                *ws,
                is_fp16,
                eff_min_q,
                chunk_n,
                x + q0 * index.d,
                k,
                cur_nprobe,
                keys + q0 * cur_nprobe,
                coarse_dis + q0 * cur_nprobe,
                coarse_dis_is_exact_ip,
                distances + q0 * k,
                labels + q0 * k,
                store_pairs,
                do_heap_init,
                inverted_list_context,
                list_sizes,
                total_nlistv,
                total_ndis,
                total_nheap);
    }

    IndexIVFStats local_stats;
    local_stats.nq = static_cast<size_t>(n);
    local_stats.nlist = total_nlistv;
    local_stats.ndis = total_ndis;
    local_stats.nheap_updates = total_nheap;
    (ivf_stats ? ivf_stats : &indexIVF_stats)->add(local_stats);
}

#if !FAISS_PQ8_AVX512_COMPILED
void convert_queries_to_lowp_avx512(
        bool /*is_fp16*/,
        size_t /*n*/,
        size_t /*d*/,
        size_t /*d_pad*/,
        const float* /*queries_fp32*/,
        uint16_t* /*q_lowp*/) {
    FAISS_THROW_MSG("PQ8 AVX-512 kernel was not compiled in this build");
}

void scan_list_pq8_avx512(
        bool /*is_fp16*/,
        bool /*use_avx512_bf16_dp*/,
        const uint8_t* /*codes*/,
        size_t /*list_len*/,
        int /*m*/,
        int /*dsub*/,
        int /*d_pad*/,
        const uint16_t* /*cb_lowp*/,
        int /*b_l*/,
        const uint16_t* const* /*q_ptrs*/,
        const float* /*offs*/,
        float* const* /*out_ptrs*/,
        Pq8DecodeGemmScratch& /*scratch*/) {
    FAISS_THROW_MSG("PQ8 AVX-512 kernel was not compiled in this build");
}
#endif

#if !FAISS_PQ8_AMX_BF16_COMPILED
void scan_list_pq8_amx_bf16(
        const uint8_t* /*codes*/,
        size_t /*list_len*/,
        int /*m*/,
        int /*dsub*/,
        int /*d_pad*/,
        const uint16_t* /*cb_bf16*/,
        int /*b_l*/,
        const uint16_t* const* /*q_ptrs*/,
        const float* /*offs*/,
        float* const* /*out_ptrs*/,
        Pq8DecodeGemmScratch& /*scratch*/) {
    FAISS_THROW_MSG("PQ8 AMX-BF16 kernel was not compiled in this build");
}
#endif

#if !FAISS_PQ8_AMX_FP16_COMPILED
void scan_list_pq8_amx_fp16(
        const uint8_t* /*codes*/,
        size_t /*list_len*/,
        int /*m*/,
        int /*dsub*/,
        int /*d_pad*/,
        const uint16_t* /*cb_fp16*/,
        int /*b_l*/,
        const uint16_t* const* /*q_ptrs*/,
        const float* /*offs*/,
        float* const* /*out_ptrs*/,
        Pq8DecodeGemmScratch& /*scratch*/) {
    FAISS_THROW_MSG("PQ8 AMX-FP16 kernel was not compiled in this build");
}
#endif

} // namespace pq_code_distance
} // namespace faiss
