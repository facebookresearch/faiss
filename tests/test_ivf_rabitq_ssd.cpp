/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Tests of fork(), DiskIOBackend and mapped-memory deserialization.
// The other IndexIVFRaBitQSSD tests are in test_ivf_rabitq_ssd.py.

#include <fcntl.h>
#include <libaio.h>
#include <omp.h>
#include <poll.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include <faiss/IndexBinaryFromFloat.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFRaBitQSSD.h>
#include <faiss/IndexPreTransform.h>
#include <faiss/IndexRefine.h>
#include <faiss/impl/FaissException.h>
#include <faiss/impl/io.h>
#include <faiss/impl/mapped_io.h>
#include <faiss/impl/zerocopy_io.h>
#include <faiss/index_io.h>
#include <faiss/invlists/DiskIOBackend.h>
#include <faiss/invlists/RaBitQSSDInvertedLists.h>

using faiss::idx_t;
using faiss::IndexIVFRaBitQSSD;
using faiss::MetricType;

namespace {

/// a temporary file name, removed at destruction
struct TempFile {
    std::string name;

    explicit TempFile(const char* suffix = "") {
        char tmpl[] = "/tmp/faiss_rabitq_ssd_XXXXXX";
        int fd = mkstemp(tmpl);
        EXPECT_GE(fd, 0);
        close(fd);
        unlink(tmpl);
        name = std::string(tmpl) + suffix;
    }

    ~TempFile() {
        unlink(name.c_str());
    }

    const char* c_str() const {
        return name.c_str();
    }
};

/// n vectors around ncenters Gaussian centers
std::vector<float> make_data(size_t n, size_t d, size_t ncenters, int seed) {
    std::mt19937 rng(seed);
    std::normal_distribution<float> normal;
    std::vector<float> centers(ncenters * d);
    for (auto& v : centers) {
        v = 2 * normal(rng);
    }
    std::vector<float> x(n * d);
    for (size_t i = 0; i < n; i++) {
        const float* c = centers.data() + (i % ncenters) * d;
        for (size_t j = 0; j < d; j++) {
            x[i * d + j] = c[j] + normal(rng);
        }
    }
    return x;
}

struct Config {
    size_t d = 128;
    size_t mem_dim = 64;
    int nb_bits = 5;
    MetricType metric = faiss::METRIC_L2;
    MetricType quantizer_metric = faiss::METRIC_L2;
    bool use_hacc = true;
    size_t nlist = 8;
    size_t nb = 1000;
};

struct TestIndex {
    TempFile file;
    std::unique_ptr<faiss::Index> quantizer;
    std::unique_ptr<IndexIVFRaBitQSSD> index;
    std::vector<float> xb;

    explicit TestIndex(const Config& cfg, int seed = 123) {
        xb = make_data(cfg.nb, cfg.d, 3 * cfg.nlist, seed);
        quantizer =
                std::make_unique<faiss::IndexFlat>(cfg.d, cfg.quantizer_metric);
        index = std::make_unique<IndexIVFRaBitQSSD>(
                quantizer.get(),
                cfg.d,
                cfg.nlist,
                cfg.mem_dim,
                cfg.nb_bits,
                cfg.metric);
        index->attach_file(file.c_str());
        index->use_hacc = cfg.use_hacc;
        index->train(cfg.nb, xb.data());
        index->add(cfg.nb, xb.data());
    }
};

/// Number of results of the second search that differ from the first: an id
/// missing from the same query of the first search, or a distance more than
/// tol away. The order of equal distances can differ between searches.
size_t n_different_results(
        const std::vector<float>& D1,
        const std::vector<idx_t>& I1,
        const std::vector<float>& D2,
        const std::vector<idx_t>& I2,
        size_t nq,
        size_t k,
        float tol = 0) {
    size_t n_diff = 0;
    for (size_t q = 0; q < nq; q++) {
        std::map<idx_t, float> dis;
        for (size_t j = 0; j < k; j++) {
            dis[I1[q * k + j]] = D1[q * k + j];
        }
        for (size_t j = 0; j < k; j++) {
            auto it = dis.find(I2[q * k + j]);
            n_diff += it == dis.end() ||
                    std::abs(it->second - D2[q * k + j]) >
                            tol * std::max(1.0f, std::abs(it->second));
        }
    }
    return n_diff;
}

void expect_same_search(
        const TestIndex& reference,
        const faiss::Index& loaded) {
    const idx_t k = reference.index->ntotal;
    std::vector<float> D_ref(k), D(k);
    std::vector<idx_t> I_ref(k), I(k);
    reference.index->search(
            1, reference.xb.data(), k, D_ref.data(), I_ref.data());
    loaded.search(1, reference.xb.data(), k, D.data(), I.data());
    EXPECT_EQ(n_different_results(D_ref, I_ref, D, I, 1, k), 0);
}

void expect_borrowed_batches(
        const IndexIVFRaBitQSSD& index,
        const void* data,
        size_t size) {
    const auto begin = reinterpret_cast<uintptr_t>(data);
    const auto* il = index.get_ssd_invlists();
    EXPECT_TRUE(il->read_only);
    for (const auto& table : il->mem_data) {
        EXPECT_FALSE(table.is_owned);
        EXPECT_EQ(table.owned_data.size(), 0);
        if (table.size() > 0) {
            const auto address = reinterpret_cast<uintptr_t>(table.data());
            EXPECT_GE(address, begin);
            EXPECT_LE(address + table.size(), begin + size);
            EXPECT_EQ(address % 4, 0);
        }
    }
}

struct PaddingWriter : faiss::BufferedIOWriter {
    using BufferedIOWriter::BufferedIOWriter;

    size_t padding_offset = 0;
    bool found_padding = false;

    size_t operator()(const void* ptr, size_t size, size_t nitems) override {
        if (!found_padding && size == 1 && nitems == 1) {
            padding_offset = ofs2;
            found_padding = true;
        }
        return BufferedIOWriter::operator()(ptr, size, nitems);
    }
};

struct StringWriter : faiss::IOWriter {
    std::string data;

    size_t operator()(const void* ptr, size_t size, size_t nitems) override {
        data.append(static_cast<const char*>(ptr), size * nitems);
        return nitems;
    }
};

std::unique_ptr<faiss::InvertedLists> read_lists(faiss::IOReader& reader) {
    uint32_t tag;
    if (reader(&tag, sizeof(tag), 1) != 1) {
        throw faiss::FaissException("missing inverted-list tag");
    }
    return std::unique_ptr<faiss::InvertedLists>(
            faiss::InvertedListsIOHook::lookup(tag)->read(&reader, 0));
}

/// Exit status of a child process, -2 if it did not exit normally, or -1 if
/// it is still running after timeout_s seconds (it is then killed).
int wait_child(pid_t pid, int timeout_s) {
    for (int i = 0; i < timeout_s * 10; i++) {
        int wstatus = 0;
        if (waitpid(pid, &wstatus, WNOHANG) == pid) {
            return WIFEXITED(wstatus) ? WEXITSTATUS(wstatus) : -2;
        }
        usleep(100000);
    }
    kill(pid, SIGKILL);
    waitpid(pid, nullptr, 0);
    return -1;
}

} // namespace

/// The tests write their files to /tmp, which must support O_DIRECT.
class IVFRaBitQSSD : public ::testing::Test {
   protected:
    void SetUp() override {
        TempFile file;
        const int fd = open(
                file.c_str(), O_CREAT | O_RDWR | O_DIRECT, S_IRUSR | S_IWUSR);
        if (fd < 0) {
            GTEST_SKIP() << "O_DIRECT not supported in /tmp";
        }
        close(fd);
    }
};

// A process forked after a search cannot use the libaio contexts that its
// parent keeps: it creates its own.
TEST_F(IVFRaBitQSSD, search_after_fork) {
    Config cfg;
    TestIndex ti(cfg);
    const size_t nq = 5;
    // with k = nb nothing is pruned
    const idx_t k = cfg.nb;
    std::vector<float> xq = make_data(nq, cfg.d, 5, 789);
    ti.index->nprobe = 4;
    std::vector<float> D_ref(nq * k), D(nq * k);
    std::vector<idx_t> I_ref(nq * k), I(nq * k);
    ti.index->search(nq, xq.data(), k, D_ref.data(), I_ref.data());

    pid_t pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        // single-threaded: OpenMP parallel regions can hang after fork()
        omp_set_num_threads(1);
        int status = 2;
        try {
            ti.index->search(nq, xq.data(), k, D.data(), I.data());
            if (n_different_results(D_ref, I_ref, D, I, nq, k) == 0) {
                status = 0;
            }
        } catch (...) {
            status = 3;
        }
        _exit(status);
    }
    // 2: different results, 3: the search threw
    EXPECT_EQ(wait_child(pid, 30), 0);

    // a child that destroys the index drops the contexts of the parent
    pid = fork();
    ASSERT_GE(pid, 0);
    if (pid == 0) {
        ti.index.reset();
        _exit(0);
    }
    // -1: the child hangs
    EXPECT_EQ(wait_child(pid, 30), 0);

    ti.index->search(nq, xq.data(), k, D.data(), I.data());
    EXPECT_EQ(n_different_results(D_ref, I_ref, D, I, nq, k), 0);
}

TEST_F(IVFRaBitQSSD, mapped_batches_keep_owner_alive) {
    Config cfg;
    TestIndex ti(cfg);
    ti.index->nprobe = cfg.nlist;
    TempFile metadata(".faiss");
    faiss::write_index(ti.index.get(), metadata.c_str());
    std::unique_ptr<faiss::Index> loaded;
    std::weak_ptr<faiss::MmappedFileMappingOwner> weak_owner;
    {
        auto owner =
                std::make_shared<faiss::MmappedFileMappingOwner>(metadata.name);
        weak_owner = owner;
        faiss::MappedFileIOReader reader(owner);
        loaded = faiss::read_index_up(&reader);
        auto* index = dynamic_cast<IndexIVFRaBitQSSD*>(loaded.get());
        ASSERT_NE(index, nullptr);
        expect_borrowed_batches(*index, owner->data(), owner->size());
        index->attach_file(ti.file.c_str());
    }
    EXPECT_FALSE(weak_owner.expired());
    expect_same_search(ti, *loaded);
    EXPECT_THROW(loaded->add(1, ti.xb.data()), faiss::FaissException);
    EXPECT_THROW(loaded->reset(), faiss::FaissException);
    EXPECT_EQ(loaded->ntotal, ti.index->ntotal);
    expect_same_search(ti, *loaded);
    faiss::VectorIOWriter writer;
    faiss::write_index(loaded.get(), &writer);
    faiss::VectorIOReader reader;
    reader.data = std::move(writer.data);
    auto copied = faiss::read_index_up(&reader);
    dynamic_cast<IndexIVFRaBitQSSD&>(*copied).attach_file(ti.file.c_str());
    expect_same_search(ti, *copied);
    loaded.reset();
    EXPECT_TRUE(weak_owner.expired());
}

TEST_F(IVFRaBitQSSD, zero_copy_with_writer_prefixes) {
    Config cfg;
    cfg.metric = cfg.quantizer_metric = faiss::METRIC_INNER_PRODUCT;
    cfg.mem_dim = 128;
    cfg.use_hacc = false;
    TestIndex ti(cfg);
    ti.index->nprobe = cfg.nlist;
    for (size_t prefix = 0; prefix < 4; prefix++) {
        SCOPED_TRACE(prefix);
        faiss::VectorIOWriter writer;
        writer.data.resize(prefix);
        {
            faiss::BufferedIOWriter buffered(&writer, 33);
            buffered.ofs2 = prefix;
            faiss::write_index(ti.index.get(), &buffered);
        }
        faiss::ZeroCopyIOReader reader(
                writer.data.data() + prefix, writer.data.size() - prefix);
        auto loaded = faiss::read_index_up(&reader);
        auto* index = dynamic_cast<IndexIVFRaBitQSSD*>(loaded.get());
        ASSERT_NE(index, nullptr);
        expect_borrowed_batches(*index, writer.data.data(), writer.data.size());
        index->attach_file(ti.file.c_str());
        expect_same_search(ti, *loaded);
    }
}

TEST_F(IVFRaBitQSSD, custom_writer_with_nested_index) {
    Config cfg;
    TestIndex ti(cfg);
    ti.index->nprobe = cfg.nlist;
    faiss::IndexPreTransform wrapped(ti.index.get());
    StringWriter writer;
    faiss::write_index(&wrapped, &writer);
    faiss::ZeroCopyIOReader reader(
            reinterpret_cast<const uint8_t*>(writer.data.data()),
            writer.data.size());
    auto loaded = faiss::read_index_up(&reader);
    auto* pre = dynamic_cast<faiss::IndexPreTransform*>(loaded.get());
    ASSERT_NE(pre, nullptr);
    auto* index = dynamic_cast<IndexIVFRaBitQSSD*>(pre->index);
    ASSERT_NE(index, nullptr);
    expect_borrowed_batches(*index, writer.data.data(), writer.data.size());
    index->attach_file(ti.file.c_str());
    expect_same_search(ti, *loaded);
}

TEST_F(IVFRaBitQSSD, secondary_index_keeps_mapped_batches_aligned) {
    Config cfg;
    TestIndex ti(cfg);
    ti.index->nprobe = cfg.nlist;
    faiss::IndexFlat base(cfg.d);
    base.add(cfg.nb, ti.xb.data());
    faiss::IndexRefine wrapped(&base, ti.index.get());
    StringWriter writer;
    faiss::write_index(&wrapped, &writer);
    faiss::ZeroCopyIOReader reader(
            reinterpret_cast<const uint8_t*>(writer.data.data()),
            writer.data.size());
    auto loaded = faiss::read_index_up(&reader);
    auto* refine = dynamic_cast<faiss::IndexRefine*>(loaded.get());
    ASSERT_NE(refine, nullptr);
    auto* index = dynamic_cast<IndexIVFRaBitQSSD*>(refine->refine_index);
    ASSERT_NE(index, nullptr);
    expect_borrowed_batches(*index, writer.data.data(), writer.data.size());
    index->attach_file(ti.file.c_str());
    expect_same_search(ti, *index);
}

TEST_F(IVFRaBitQSSD, binary_wrapper_keeps_mapped_batches_aligned) {
    Config cfg;
    TestIndex ti(cfg);
    ti.index->nprobe = cfg.nlist;
    faiss::IndexBinaryFromFloat wrapped(ti.index.get());
    StringWriter writer;
    faiss::write_index_binary(&wrapped, &writer);
    faiss::ZeroCopyIOReader reader(
            reinterpret_cast<const uint8_t*>(writer.data.data()),
            writer.data.size());
    std::unique_ptr<faiss::IndexBinary> loaded(
            faiss::read_index_binary(&reader));
    auto* ff = dynamic_cast<faiss::IndexBinaryFromFloat*>(loaded.get());
    ASSERT_NE(ff, nullptr);
    auto* index = dynamic_cast<IndexIVFRaBitQSSD*>(ff->index);
    ASSERT_NE(index, nullptr);
    expect_borrowed_batches(*index, writer.data.data(), writer.data.size());
    index->attach_file(ti.file.c_str());
    expect_same_search(ti, *index);
}

TEST_F(IVFRaBitQSSD, legacy_inverted_lists_remain_readable) {
    Config cfg;
    TestIndex ti(cfg);
    const auto* original = ti.index->get_ssd_invlists();
    faiss::VectorIOWriter writer;
    faiss::RaBitQSSDInvertedListsIOHook(true).write(original, &writer);
    auto check = [&](faiss::IOReader& reader) {
        auto loaded = read_lists(reader);
        const auto* il =
                dynamic_cast<faiss::RaBitQSSDInvertedLists*>(loaded.get());
        ASSERT_NE(il, nullptr);
        EXPECT_EQ(il->sizes, original->sizes);
        for (size_t l = 0; l < il->nlist; l++) {
            const size_t bytes = il->list_batches(l) * il->batch_bytes;
            EXPECT_TRUE(il->mem_data[l].is_owned);
            EXPECT_EQ(il->mem_data[l].size(), bytes);
            EXPECT_EQ(
                    memcmp(il->mem_data[l].data(),
                           original->mem_data[l].data(),
                           bytes),
                    0);
        }
    };
    faiss::VectorIOReader reader;
    reader.data = writer.data;
    check(reader);
    for (size_t prefix = 0; prefix < 4; prefix++) {
        SCOPED_TRACE(prefix);
        std::vector<uint8_t> data(prefix + writer.data.size());
        memcpy(data.data() + prefix, writer.data.data(), writer.data.size());
        faiss::ZeroCopyIOReader zero_copy(
                data.data() + prefix, writer.data.size());
        check(zero_copy);

        TempFile file;
        {
            faiss::FileIOWriter output(file.c_str());
            ASSERT_EQ(output(data.data(), 1, data.size()), data.size());
        }
        auto owner =
                std::make_shared<faiss::MmappedFileMappingOwner>(file.name);
        faiss::MappedFileIOReader mapped(owner);
        mapped.pos = prefix;
        check(mapped);
    }
}

TEST_F(IVFRaBitQSSD, invalid_mapped_payload_is_rejected) {
    Config cfg;
    TestIndex ti(cfg);
    faiss::VectorIOWriter writer;
    size_t padding_offset;
    {
        PaddingWriter buffered(&writer);
        faiss::RaBitQSSDInvertedListsIOHook().write(
                ti.index->invlists, &buffered);
        ASSERT_TRUE(buffered.found_padding);
        padding_offset = buffered.padding_offset;
    }
    const auto valid = writer.data;
    writer.data[padding_offset] = 4;
    faiss::VectorIOReader invalid;
    invalid.data = writer.data;
    EXPECT_THROW(read_lists(invalid), faiss::FaissException);
    faiss::ZeroCopyIOReader truncated(valid.data(), valid.size() - 1);
    EXPECT_THROW(read_lists(truncated), faiss::FaissException);
    std::vector<uint8_t> shifted(valid.size() + 1);
    memcpy(shifted.data() + 1, valid.data(), valid.size());
    faiss::ZeroCopyIOReader unaligned(shifted.data() + 1, valid.size());
    EXPECT_THROW(read_lists(unaligned), faiss::FaissException);
}

// reap with min_nr waits for a request in flight instead of returning
// nothing. The request is a poll of an empty pipe rather than a read, as a
// read can complete inside io_submit: the poll completes only when another
// thread writes to the pipe, 100 ms after reap is called.
TEST(DiskIOBackend, reap_waits) {
    int fds[2];
    ASSERT_EQ(pipe(fds), 0);
    faiss::DiskIOBackend io(4);
    void* user_data = nullptr;
    long res = 0;
    // nothing in flight: min_nr is capped and reap does not wait
    EXPECT_EQ(io.reap(&user_data, &res, 4, 1), 0);

    iocb cb;
    io_prep_poll(&cb, fds[0], POLLIN);
    int tag = 0;
    cb.data = &tag;
    iocb* cbs[] = {&cb};
    ASSERT_EQ(io_submit(io.ctx, 1, cbs), 1);
    io.n_in_flight++;
    std::thread writer([&] {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        EXPECT_EQ(write(fds[1], "x", 1), 1);
    });
    EXPECT_EQ(io.reap(&user_data, &res, 4, 1), 1);
    EXPECT_EQ(user_data, &tag);
    EXPECT_TRUE(res & POLLIN);
    writer.join();
    close(fds[0]);
    close(fds[1]);
}
