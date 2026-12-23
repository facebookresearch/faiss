/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <gtest/gtest.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <memory>
#include <random>
#include <thread>
#include <unordered_set>
#include <vector>

#include <faiss/IVFlib.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFPQ.h>
#include <faiss/clone_index.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/io.h>
#include <faiss/impl/pq_code_distance/pq8_decode_gemm.h>
#include <faiss/index_io.h>

using namespace faiss;

namespace {

std::vector<float> make_random_vectors(
        size_t n,
        size_t d,
        uint32_t seed,
        bool normalize = true) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> dist(0.0f, 1.0f);
    std::vector<float> x(n * d);
    for (size_t i = 0; i < n; ++i) {
        float norm2 = 0.0f;
        for (size_t j = 0; j < d; ++j) {
            float v = dist(rng);
            x[i * d + j] = v;
            norm2 += v * v;
        }
        if (normalize && norm2 > 0.0f) {
            float inv = 1.0f / std::sqrt(norm2);
            for (size_t j = 0; j < d; ++j) {
                x[i * d + j] *= inv;
            }
        }
    }
    return x;
}

double compute_recall_overlap(
        idx_t nq,
        idx_t k,
        const idx_t* ref_labels,
        const idx_t* test_labels) {
    size_t hits = 0;
    size_t total = 0;
    for (idx_t q = 0; q < nq; ++q) {
        std::unordered_set<idx_t> ref_set;
        for (idx_t j = 0; j < k; ++j) {
            idx_t id = ref_labels[q * k + j];
            if (id >= 0) {
                ref_set.insert(id);
            }
        }
        total += ref_set.size();
        for (idx_t j = 0; j < k; ++j) {
            idx_t id = test_labels[q * k + j];
            if (id >= 0 && ref_set.count(id) > 0) {
                hits++;
            }
        }
    }
    return total == 0 ? 1.0 : static_cast<double>(hits) / total;
}

void verify_sorted_and_valid_ids(
        idx_t nq,
        idx_t k,
        idx_t nb,
        const float* distances,
        const idx_t* labels) {
    for (idx_t q = 0; q < nq; ++q) {
        for (idx_t j = 0; j < k; ++j) {
            const idx_t id = labels[q * k + j];
            ASSERT_TRUE(id == -1 || (id >= 0 && id < nb))
                    << "q=" << q << " j=" << j << " id=" << id;
            if (j + 1 < k && labels[q * k + j + 1] != -1) {
                ASSERT_NE(id, -1);
                ASSERT_GE(distances[q * k + j], distances[q * k + j + 1])
                        << "Non-descending IP order at q=" << q << " j=" << j;
            }
        }
    }
}

} // namespace

TEST(IVFPQDecodeGemm, KernelCrossCheckAllDsubAndShapes) {
    using namespace faiss::pq_code_distance;

    struct Shape {
        int m;
        int dsub;
    };
    // Covers all 7 vectorized decode fast paths {32, 16, 8, 4, 3, 2, 1},
    // non-power-of-two generic dsub {5, 6, 12}, and dimensions not divisible
    // by 32.
    const std::vector<Shape> shapes = {
            {3, 32},
            {3, 16},
            {4, 16},
            {7, 8},
            {17, 4},
            {16, 4},
            {11, 3},
            {32, 3},
            {35, 2},
            {45, 1},
            {64, 1},
            {13, 5},
            {11, 6},
            {7, 12},
    };
    const std::vector<int> query_counts = {1, 4, 15, 16, 17, 32, 33, 49};
    const std::vector<size_t> list_lens = {1, 15, 16, 17, 32, 33, 67};

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::uniform_int_distribution<int> cdist(0, 255);

    for (const auto& sh : shapes) {
        const int m = sh.m;
        const int dsub = sh.dsub;
        const int d = m * dsub;
        const int d_pad = ((d + 31) / 32) * 32;

        ProductQuantizer pq(d, m, 8);
        pq.centroids.resize(static_cast<size_t>(m) * 256 * dsub);
        for (float& v : pq.centroids) {
            v = fdist(rng);
        }
        auto cb = build_pq8_decode_gemm_codebooks(pq);

        const size_t max_len = 67;
        const int max_bl = 49;
        std::vector<uint8_t> codes(max_len * m);
        for (uint8_t& c : codes) {
            c = static_cast<uint8_t>(cdist(rng));
        }
        std::vector<float> queries(static_cast<size_t>(max_bl) * d);
        for (float& v : queries) {
            v = fdist(rng);
        }
        std::vector<float> offs(max_bl);
        for (float& v : offs) {
            v = fdist(rng);
        }

        for (bool is_fp16 : {false, true}) {
            std::vector<uint16_t> q_lowp_scalar(
                    static_cast<size_t>(max_bl) * d_pad, 0);
            convert_queries_to_lowp_scalar(
                    is_fp16,
                    max_bl,
                    d,
                    d_pad,
                    queries.data(),
                    q_lowp_scalar.data());

            if (pq8_decode_gemm_avx512_fma_available()) {
                std::vector<uint16_t> q_lowp_avx(
                        static_cast<size_t>(max_bl) * d_pad, 0);
                convert_queries_to_lowp_avx512(
                        is_fp16,
                        max_bl,
                        d,
                        d_pad,
                        queries.data(),
                        q_lowp_avx.data());
                ASSERT_EQ(q_lowp_scalar, q_lowp_avx)
                        << "Query conversion mismatch for is_fp16=" << is_fp16
                        << " d=" << d;
            }

            const uint16_t* cb_ptr =
                    is_fp16 ? cb->cb_fp16.data() : cb->cb_bf16.data();

            for (int b_l : query_counts) {
                std::vector<const uint16_t*> q_ptrs(b_l);
                for (int q = 0; q < b_l; ++q) {
                    q_ptrs[q] = q_lowp_scalar.data() +
                            static_cast<size_t>(q) * d_pad;
                }

                for (size_t list_len : list_lens) {
                    std::vector<float> ref_out(
                            static_cast<size_t>(b_l) * list_len, -999.0f);
                    std::vector<float*> ref_ptrs(b_l);
                    for (int q = 0; q < b_l; ++q) {
                        ref_ptrs[q] = ref_out.data() + q * list_len;
                    }
                    scan_list_pq8_scalar(
                            is_fp16,
                            codes.data(),
                            list_len,
                            m,
                            dsub,
                            d_pad,
                            cb_ptr,
                            b_l,
                            q_ptrs.data(),
                            offs.data(),
                            ref_ptrs.data());

                    auto check_against_ref = [&](const std::vector<float>& got,
                                                 const char* kernel_name) {
                        for (size_t idx = 0; idx < ref_out.size(); ++idx) {
                            ASSERT_NEAR(ref_out[idx], got[idx], 1e-3f)
                                    << kernel_name << " mismatch at m=" << m
                                    << " dsub=" << dsub
                                    << " is_fp16=" << is_fp16 << " b_l=" << b_l
                                    << " list_len=" << list_len
                                    << " idx=" << idx;
                        }
                    };

                    if (pq8_decode_gemm_avx512_fma_available()) {
                        std::vector<float> avx_out(
                                static_cast<size_t>(b_l) * list_len, -999.0f);
                        std::vector<float*> avx_ptrs(b_l);
                        for (int q = 0; q < b_l; ++q) {
                            avx_ptrs[q] = avx_out.data() + q * list_len;
                        }
                        Pq8DecodeGemmScratch scratch;
                        scan_list_pq8_avx512(
                                is_fp16,
                                /*use_avx512_bf16_dp=*/false,
                                codes.data(),
                                list_len,
                                m,
                                dsub,
                                d_pad,
                                cb_ptr,
                                b_l,
                                q_ptrs.data(),
                                offs.data(),
                                avx_ptrs.data(),
                                scratch);
                        check_against_ref(avx_out, "AVX512-Upcast-FMA");
                    }

                    if (!is_fp16 && pq8_decode_gemm_avx512_bf16_available()) {
                        std::vector<float> dp_out(
                                static_cast<size_t>(b_l) * list_len, -999.0f);
                        std::vector<float*> dp_ptrs(b_l);
                        for (int q = 0; q < b_l; ++q) {
                            dp_ptrs[q] = dp_out.data() + q * list_len;
                        }
                        Pq8DecodeGemmScratch scratch;
                        scan_list_pq8_avx512(
                                false,
                                /*use_avx512_bf16_dp=*/true,
                                codes.data(),
                                list_len,
                                m,
                                dsub,
                                d_pad,
                                cb_ptr,
                                b_l,
                                q_ptrs.data(),
                                offs.data(),
                                dp_ptrs.data(),
                                scratch);
                        check_against_ref(dp_out, "AVX512-BF16-DP");
                    }

                    if (!is_fp16 && pq8_decode_gemm_amx_bf16_available()) {
                        std::vector<float> amx_out(
                                static_cast<size_t>(b_l) * list_len, -999.0f);
                        std::vector<float*> amx_ptrs(b_l);
                        for (int q = 0; q < b_l; ++q) {
                            amx_ptrs[q] = amx_out.data() + q * list_len;
                        }
                        Pq8DecodeGemmScratch scratch;
                        scan_list_pq8_amx_bf16(
                                codes.data(),
                                list_len,
                                m,
                                dsub,
                                d_pad,
                                cb_ptr,
                                b_l,
                                q_ptrs.data(),
                                offs.data(),
                                amx_ptrs.data(),
                                scratch);
                        check_against_ref(amx_out, "AMX-BF16");
                    }

                    if (is_fp16 && pq8_decode_gemm_amx_fp16_available()) {
                        std::vector<float> amx_out(
                                static_cast<size_t>(b_l) * list_len, -999.0f);
                        std::vector<float*> amx_ptrs(b_l);
                        for (int q = 0; q < b_l; ++q) {
                            amx_ptrs[q] = amx_out.data() + q * list_len;
                        }
                        Pq8DecodeGemmScratch scratch;
                        scan_list_pq8_amx_fp16(
                                codes.data(),
                                list_len,
                                m,
                                dsub,
                                d_pad,
                                cb_ptr,
                                b_l,
                                q_ptrs.data(),
                                offs.data(),
                                amx_ptrs.data(),
                                scratch);
                        check_against_ref(amx_out, "AMX-FP16");
                    }
                }
            }
        }
    }
}

TEST(IVFPQDecodeGemm, EndToEndSearchAndPreassigned) {
    const size_t d = 64;
    const size_t nlist = 16;
    const size_t m = 16; // dsub = 4
    const size_t nb = 2400;
    const auto xb = make_random_vectors(nb, d, 101);
    const auto xq = make_random_vectors(80, d, 202);

    for (bool by_residual : {true, false}) {
        for (bool l2_quantizer : {false, true}) {
            std::unique_ptr<Index> quantizer;
            if (l2_quantizer) {
                quantizer = std::make_unique<IndexFlatL2>(d);
            } else {
                quantizer = std::make_unique<IndexFlatIP>(d);
            }
            IndexIVFPQ index(
                    quantizer.get(), d, nlist, m, 8, METRIC_INNER_PRODUCT);
            index.by_residual = by_residual;
            index.nprobe = 6;
            index.pq.cp.niter = 5;
            index.train(nb, xb.data());
            index.add(nb, xb.data());

            // Default NONE mode must match base IVFSearchParameters
            // bit-for-bit.
            {
                const idx_t n = 37;
                const idx_t k = 15;
                IVFSearchParameters base_p;
                base_p.nprobe = 6;
                IVFPQSearchParameters none_p;
                none_p.nprobe = 6;
                none_p.decode_gemm_mode = IVFPQDecodeGemmMode::NONE;

                std::vector<float> d0(n * k), d1(n * k);
                std::vector<idx_t> i0(n * k), i1(n * k);
                index.search(n, xq.data(), k, d0.data(), i0.data(), &base_p);
                index.search(n, xq.data(), k, d1.data(), i1.data(), &none_p);
                ASSERT_EQ(d0, d1);
                ASSERT_EQ(i0, i1);
            }

            // Test both Heap (< distance_compute_min_k_reservoir) and
            // ReservoirTopN (>= distance_compute_min_k_reservoir) across batch
            // sizes and min_queries thresholds.
            for (idx_t k : {static_cast<idx_t>(10), static_cast<idx_t>(128)}) {
                for (idx_t n :
                     {static_cast<idx_t>(1),
                      static_cast<idx_t>(3),
                      static_cast<idx_t>(19),
                      static_cast<idx_t>(64)}) {
                    std::vector<float> ref_d(n * k);
                    std::vector<idx_t> ref_i(n * k);
                    index.search(n, xq.data(), k, ref_d.data(), ref_i.data());
                    verify_sorted_and_valid_ids(
                            n, k, nb, ref_d.data(), ref_i.data());

                    for (auto mode :
                         {IVFPQDecodeGemmMode::BF16,
                          IVFPQDecodeGemmMode::FP16}) {
                        for (int min_q : {1, 4, 1000}) {
                            IVFPQSearchParameters params;
                            params.nprobe = 6;
                            params.decode_gemm_mode = mode;
                            params.decode_gemm_min_queries = min_q;

                            std::vector<float> got_d(n * k);
                            std::vector<idx_t> got_i(n * k);
                            index.search(
                                    n,
                                    xq.data(),
                                    k,
                                    got_d.data(),
                                    got_i.data(),
                                    &params);
                            verify_sorted_and_valid_ids(
                                    n, k, nb, got_d.data(), got_i.data());

                            // Top-1 score and top-k overlap check against FP32
                            // LUT baseline.
                            const float tol = (min_q == 1000) ? 1e-4f
                                    : (mode == IVFPQDecodeGemmMode::FP16)
                                    ? 1.5e-2f
                                    : 5.0e-2f;
                            for (idx_t q = 0; q < n; ++q) {
                                ASSERT_NEAR(ref_d[q * k], got_d[q * k], tol)
                                        << "Top-1 score diff too large at n="
                                        << n << " k=" << k
                                        << " by_res=" << by_residual
                                        << " l2_q=" << l2_quantizer;
                            }
                            const double overlap = compute_recall_overlap(
                                    n, k, ref_i.data(), got_i.data());
                            ASSERT_GE(overlap, (min_q == 1000) ? 0.999 : 0.93)
                                    << "Overlap too low: " << overlap;
                        }
                    }
                }
            }

            // Test ivflib::search_with_parameters and store_pairs=true in
            // search_preassigned.
            {
                const idx_t n = 25;
                const idx_t k = 12;
                IVFPQSearchParameters params;
                params.nprobe = 6;
                params.decode_gemm_mode = IVFPQDecodeGemmMode::BF16;
                params.decode_gemm_min_queries = 2;

                std::vector<float> d_ivflib(n * k), d_ref(n * k);
                std::vector<idx_t> i_ivflib(n * k), i_ref(n * k);
                ivflib::search_with_parameters(
                        &index,
                        n,
                        xq.data(),
                        k,
                        d_ivflib.data(),
                        i_ivflib.data(),
                        &params);
                index.search(n, xq.data(), k, d_ref.data(), i_ref.data());
                verify_sorted_and_valid_ids(
                        n, k, nb, d_ivflib.data(), i_ivflib.data());
                ASSERT_GE(
                        compute_recall_overlap(
                                n, k, i_ref.data(), i_ivflib.data()),
                        0.93);

                // store_pairs = true
                std::vector<idx_t> keys(n * 6);
                std::vector<float> cdis(n * 6);
                quantizer->search(n, xq.data(), 6, cdis.data(), keys.data());

                std::vector<float> dp_ref(n * k), dp_got(n * k);
                std::vector<idx_t> ip_ref(n * k), ip_got(n * k);
                index.search_preassigned(
                        n,
                        xq.data(),
                        k,
                        keys.data(),
                        cdis.data(),
                        dp_ref.data(),
                        ip_ref.data(),
                        /*store_pairs=*/true);
                index.search_preassigned(
                        n,
                        xq.data(),
                        k,
                        keys.data(),
                        cdis.data(),
                        dp_got.data(),
                        ip_got.data(),
                        /*store_pairs=*/true,
                        &params);
                ASSERT_GE(
                        compute_recall_overlap(
                                n, k, ip_ref.data(), ip_got.data()),
                        0.93);
            }
        }
    }
}

TEST(IVFPQDecodeGemm, UnsupportedConfigsTransparentFallback) {
    const size_t d = 32;
    const size_t nlist = 8;
    const size_t nb = 800;
    const idx_t nq = 20;
    const idx_t k = 10;
    const auto xb = make_random_vectors(nb, d, 303);
    const auto xq = make_random_vectors(nq, d, 404);

    // 1. METRIC_L2 falls back to exact standard L2 search.
    {
        IndexFlatL2 q_l2(d);
        IndexIVFPQ idx_l2(&q_l2, d, nlist, 8, 8, METRIC_L2);
        idx_l2.nprobe = 4;
        idx_l2.pq.cp.niter = 5;
        idx_l2.train(nb, xb.data());
        idx_l2.add(nb, xb.data());

        IVFPQSearchParameters p;
        p.nprobe = 4;
        p.decode_gemm_mode = IVFPQDecodeGemmMode::BF16;

        std::vector<float> d0(nq * k), d1(nq * k);
        std::vector<idx_t> i0(nq * k), i1(nq * k);
        idx_l2.search(nq, xq.data(), k, d0.data(), i0.data());
        idx_l2.search(nq, xq.data(), k, d1.data(), i1.data(), &p);
        ASSERT_EQ(d0, d1);
        ASSERT_EQ(i0, i1);
    }

    // 2. nbits = 4 falls back cleanly.
    {
        IndexFlatIP q_ip(d);
        IndexIVFPQ idx_pq4(&q_ip, d, nlist, 8, 4, METRIC_INNER_PRODUCT);
        idx_pq4.nprobe = 4;
        idx_pq4.pq.cp.niter = 5;
        idx_pq4.train(nb, xb.data());
        idx_pq4.add(nb, xb.data());

        IVFPQSearchParameters p;
        p.nprobe = 4;
        p.decode_gemm_mode = IVFPQDecodeGemmMode::FP16;

        std::vector<float> d0(nq * k), d1(nq * k);
        std::vector<idx_t> i0(nq * k), i1(nq * k);
        idx_pq4.search(nq, xq.data(), k, d0.data(), i0.data());
        idx_pq4.search(nq, xq.data(), k, d1.data(), i1.data(), &p);
        ASSERT_EQ(d0, d1);
        ASSERT_EQ(i0, i1);
    }

    // 3. IDSelector and max_codes fall back cleanly.
    {
        IndexFlatIP q_ip(d);
        IndexIVFPQ idx_ip(&q_ip, d, nlist, 8, 8, METRIC_INNER_PRODUCT);
        idx_ip.nprobe = 4;
        idx_ip.pq.cp.niter = 5;
        idx_ip.train(nb, xb.data());
        idx_ip.add(nb, xb.data());

        IDSelectorRange sel(100, 500);
        IVFSearchParameters base_sel;
        base_sel.nprobe = 4;
        base_sel.sel = &sel;

        IVFPQSearchParameters gemm_sel;
        gemm_sel.nprobe = 4;
        gemm_sel.sel = &sel;
        gemm_sel.decode_gemm_mode = IVFPQDecodeGemmMode::BF16;

        std::vector<float> d0(nq * k), d1(nq * k);
        std::vector<idx_t> i0(nq * k), i1(nq * k);
        idx_ip.search(nq, xq.data(), k, d0.data(), i0.data(), &base_sel);
        idx_ip.search(nq, xq.data(), k, d1.data(), i1.data(), &gemm_sel);
        ASSERT_EQ(d0, d1);
        ASSERT_EQ(i0, i1);

        IVFSearchParameters base_mc;
        base_mc.nprobe = 4;
        base_mc.max_codes = 120;

        IVFPQSearchParameters gemm_mc;
        gemm_mc.nprobe = 4;
        gemm_mc.max_codes = 120;
        gemm_mc.decode_gemm_mode = IVFPQDecodeGemmMode::FP16;

        idx_ip.search(nq, xq.data(), k, d0.data(), i0.data(), &base_mc);
        idx_ip.search(nq, xq.data(), k, d1.data(), i1.data(), &gemm_mc);
        ASSERT_EQ(d0, d1);
        ASSERT_EQ(i0, i1);
    }
}

TEST(IVFPQDecodeGemm, CloneSerializationAndRetrainCacheInvalidation) {
    const size_t d = 48;
    const size_t nlist = 8;
    const size_t m = 16; // dsub = 3
    const size_t nb = 1000;
    const idx_t nq = 24;
    const idx_t k = 10;
    const auto xb1 = make_random_vectors(nb, d, 505);
    const auto xb2 = make_random_vectors(nb, d, 606);
    const auto xq = make_random_vectors(nq, d, 707);

    IndexFlatIP q_ip(d);
    IndexIVFPQ index(&q_ip, d, nlist, m, 8, METRIC_INNER_PRODUCT);
    index.nprobe = 4;
    index.pq.cp.niter = 5;
    index.decode_gemm_mode = IVFPQDecodeGemmMode::FP16;
    index.decode_gemm_min_queries = 2;
    index.train(nb, xb1.data());
    index.add(nb, xb1.data());

    std::vector<float> d_orig(nq * k);
    std::vector<idx_t> i_orig(nq * k);
    index.search(nq, xq.data(), k, d_orig.data(), i_orig.data());

    // clone_index preserves runtime fields and rebuilds cache cleanly.
    std::unique_ptr<Index> cloned(clone_index(&index));
    std::vector<float> d_clone(nq * k);
    std::vector<idx_t> i_clone(nq * k);
    cloned->search(nq, xq.data(), k, d_clone.data(), i_clone.data());
    ASSERT_EQ(d_orig, d_clone);
    ASSERT_EQ(i_orig, i_clone);

    // Serialization round-trip preserves exact on-disk format without changes.
    VectorIOWriter writer;
    write_index(&index, &writer);
    VectorIOReader reader;
    reader.data = std::move(writer.data);
    std::unique_ptr<Index> loaded(read_index(&reader));
    auto* loaded_ivfpq = dynamic_cast<IndexIVFPQ*>(loaded.get());
    ASSERT_NE(loaded_ivfpq, nullptr);
    ASSERT_EQ(loaded_ivfpq->decode_gemm_mode, IVFPQDecodeGemmMode::NONE);
    loaded_ivfpq->nprobe = 4;
    loaded_ivfpq->decode_gemm_mode = IVFPQDecodeGemmMode::FP16;
    loaded_ivfpq->decode_gemm_min_queries = 2;

    std::vector<float> d_load(nq * k);
    std::vector<idx_t> i_load(nq * k);
    loaded_ivfpq->search(nq, xq.data(), k, d_load.data(), i_load.data());
    ASSERT_EQ(d_orig, d_load);
    ASSERT_EQ(i_orig, i_load);

    // Re-training on a different distribution must invalidate cached codebooks.
    index.reset();
    q_ip.reset();
    index.train(nb, xb2.data());
    index.add(nb, xb2.data());

    std::vector<float> d_retrained(nq * k), d_fresh(nq * k);
    std::vector<idx_t> i_retrained(nq * k), i_fresh(nq * k);
    index.search(nq, xq.data(), k, d_retrained.data(), i_retrained.data());

    IndexFlatIP q_ip2(d);
    IndexIVFPQ fresh(&q_ip2, d, nlist, m, 8, METRIC_INNER_PRODUCT);
    fresh.nprobe = 4;
    fresh.pq.cp.niter = 5;
    fresh.decode_gemm_mode = IVFPQDecodeGemmMode::FP16;
    fresh.decode_gemm_min_queries = 2;
    fresh.train(nb, xb2.data());
    fresh.add(nb, xb2.data());
    fresh.search(nq, xq.data(), k, d_fresh.data(), i_fresh.data());

    ASSERT_EQ(d_retrained, d_fresh);
    ASSERT_EQ(i_retrained, i_fresh);

    // Concurrent multi-thread search() calls on the same const IndexIVFPQ
    // instance must safely share codebooks and checkout/checkin workspaces.
    std::vector<float> d_single(nq * k);
    std::vector<idx_t> i_single(nq * k);
    fresh.search(nq, xq.data(), k, d_single.data(), i_single.data());

    constexpr int kThreads = 4;
    std::vector<std::vector<float>> d_mt(kThreads, std::vector<float>(nq * k));
    std::vector<std::vector<idx_t>> i_mt(kThreads, std::vector<idx_t>(nq * k));
    std::vector<std::thread> workers;
    for (int t = 0; t < kThreads; ++t) {
        workers.emplace_back([&, t]() {
            for (int rep = 0; rep < 3; ++rep) {
                fresh.search(nq, xq.data(), k, d_mt[t].data(), i_mt[t].data());
            }
        });
    }
    for (auto& th : workers) {
        th.join();
    }
    for (int t = 0; t < kThreads; ++t) {
        ASSERT_EQ(d_single, d_mt[t]);
        ASSERT_EQ(i_single, i_mt[t]);
    }
}
