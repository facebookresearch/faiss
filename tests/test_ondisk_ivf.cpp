/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <cstdio>
#include <cstdlib>
#include <random>
#include <thread>
#include <vector>

#include <sys/mman.h>
#include <unistd.h>

#include <pthread.h>

#include <gtest/gtest.h>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/index_io.h>
#include <faiss/invlists/OnDiskInvertedLists.h>
#include <faiss/utils/random.h>

namespace {

struct Tempfilename {
    static pthread_mutex_t mutex;

    std::string filename = "/tmp/faiss_tmp_XXXXXX";

    Tempfilename() {
        pthread_mutex_lock(&mutex);
        int fd = mkstemp(&filename[0]);
        close(fd);
        pthread_mutex_unlock(&mutex);
    }

    ~Tempfilename() {
        if (access(filename.c_str(), F_OK) == 0) {
            unlink(filename.c_str());
        }
    }

    const char* c_str() {
        return filename.c_str();
    }
};

pthread_mutex_t Tempfilename::mutex = PTHREAD_MUTEX_INITIALIZER;

} // namespace

TEST(ONDISK, test_add) {
    int d = 8;
    int nlist = 30, nq = 200, nb = 1500, k = 10;
    faiss::IndexFlatL2 quantizer(d);
    {
        std::vector<float> x(d * nlist);
        faiss::float_rand(x.data(), d * nlist, 12345);
        quantizer.add(nlist, x.data());
    }
    std::vector<float> xb(d * nb);
    faiss::float_rand(xb.data(), d * nb, 23456);

    faiss::IndexIVFFlat index(&quantizer, d, nlist);
    index.add(nb, xb.data());

    std::vector<float> xq(d * nq);
    faiss::float_rand(xq.data(), d * nq, 34567);

    std::vector<float> ref_D(nq * k);
    std::vector<faiss::idx_t> ref_I(nq * k);

    index.search(nq, xq.data(), k, ref_D.data(), ref_I.data());

    Tempfilename filename, filename2;

    {
        faiss::IndexIVFFlat index2(&quantizer, d, nlist);

        faiss::OnDiskInvertedLists ivf(
                index.nlist, index.code_size, filename.c_str());

        index2.replace_invlists(&ivf);

        index2.add(nb, xb.data());

        std::vector<float> new_D(nq * k);
        std::vector<faiss::idx_t> new_I(nq * k);

        index2.search(nq, xq.data(), k, new_D.data(), new_I.data());

        EXPECT_EQ(ref_D, new_D);
        EXPECT_EQ(ref_I, new_I);

        write_index(&index2, filename2.c_str());
    }

    {
        faiss::Index* index3 = faiss::read_index(filename2.c_str());

        std::vector<float> new_D(nq * k);
        std::vector<faiss::idx_t> new_I(nq * k);

        index3->search(nq, xq.data(), k, new_D.data(), new_I.data());

        EXPECT_EQ(ref_D, new_D);
        EXPECT_EQ(ref_I, new_I);

        delete index3;
    }
}

// WARN this test will run multithreaded only in opt mode
TEST(ONDISK, make_invlists_threaded) {
    int nlist = 100;
    int code_size = 32;
    int nadd = 1000000;

    Tempfilename filename;

    faiss::OnDiskInvertedLists ivf(nlist, code_size, filename.c_str());

    std::vector<int> list_nos(nadd);

    std::mt19937 rng;
    std::uniform_real_distribution<> distrib;
    for (int i = 0; i < nadd; i++) {
        double d = distrib(rng);
        list_nos[i] = int(nlist * d * d); // skewed distribution
    }

#pragma omp parallel
    {
        std::vector<uint8_t> code(32);
#pragma omp for
        for (int i = 0; i < nadd; i++) {
            int list_no = list_nos[i];
            int* ar = (int*)code.data();
            ar[0] = i;
            ar[1] = list_no;
            ivf.add_entry(list_no, i, code.data());
        }
    }

    int ntot = 0;
    for (int i = 0; i < nlist; i++) {
        int size = ivf.list_size(i);
        const faiss::idx_t* ids = ivf.get_ids(i);
        const uint8_t* codes = ivf.get_codes(i);
        for (int j = 0; j < size; j++) {
            faiss::idx_t id = ids[j];
            const int* ar = (const int*)&codes[code_size * j];
            EXPECT_EQ(ar[0], id);
            EXPECT_EQ(ar[1], i);
            EXPECT_EQ(list_nos[id], i);
            ntot++;
        }
    }
    EXPECT_EQ(ntot, nadd);
}

TEST(ONDISK, prefetch_disabled_and_drain) {
    int d = 16;
    int nlist = 32, nq = 64, nb = 65536, k = 5;
    faiss::IndexFlatL2 quantizer(d);
    {
        std::vector<float> x(d * nlist);
        faiss::float_rand(x.data(), d * nlist, 111);
        quantizer.add(nlist, x.data());
    }
    std::vector<float> xb(d * nb);
    faiss::float_rand(xb.data(), d * nb, 222);

    faiss::IndexIVFFlat ref_index(&quantizer, d, nlist);
    ref_index.nprobe = 16;
    ref_index.add(nb, xb.data());

    std::vector<float> xq(d * nq);
    faiss::float_rand(xq.data(), d * nq, 333);

    std::vector<float> ref_D(nq * k);
    std::vector<faiss::idx_t> ref_I(nq * k);
    ref_index.search(nq, xq.data(), k, ref_D.data(), ref_I.data());

    Tempfilename filename;
    faiss::IndexIVFFlat index(&quantizer, d, nlist);
    index.nprobe = 16;
    faiss::OnDiskInvertedLists ivf(
            index.nlist, index.code_size, filename.c_str());
    index.replace_invlists(&ivf);
    index.add(nb, xb.data());

    // 1. Concurrent single-query searches with prefetch_nthread = 0 (lock-free
    //    fast path) must match reference results.
    ivf.prefetch_nthread = 0;
    std::vector<float> new_D(nq * k);
    std::vector<faiss::idx_t> new_I(nq * k);
    constexpr int kNumThreads = 8;
    std::vector<std::thread> workers;
    workers.reserve(kNumThreads);
    for (int t = 0; t < kNumThreads; ++t) {
        workers.emplace_back([&, t]() {
            for (int q = t; q < nq; q += kNumThreads) {
                index.search(
                        1,
                        xq.data() + q * d,
                        k,
                        new_D.data() + q * k,
                        new_I.data() + q * k);
            }
        });
    }
    for (auto& w : workers) {
        w.join();
    }
    EXPECT_EQ(ref_D, new_D);
    EXPECT_EQ(ref_I, new_I);

    // 2. Draining active background threads on n == 0 and on dynamic
    //    prefetch_nthread = 0: unmapping ivf.ptr immediately after drain must
    //    not race with lingering worker threads.
    std::vector<faiss::idx_t> all_lists(nlist);
    for (int i = 0; i < nlist; ++i) {
        all_lists[i] = i;
    }

    ivf.prefetch_nthread = 8;
    ivf.prefetch_lists(all_lists.data(), nlist);
    ivf.prefetch_lists(nullptr, 0);
    ASSERT_NE(ivf.ptr, nullptr);
    ASSERT_EQ(munmap(ivf.ptr, ivf.totsize), 0);
    ivf.ptr = nullptr;
    ivf.do_mmap();

    ivf.prefetch_lists(all_lists.data(), nlist);
    ivf.prefetch_nthread = 0;
    ivf.prefetch_lists(all_lists.data(), nlist);
    ASSERT_NE(ivf.ptr, nullptr);
    ASSERT_EQ(munmap(ivf.ptr, ivf.totsize), 0);
    ivf.ptr = nullptr;
}
