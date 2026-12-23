/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <omp.h>
#include <algorithm>
#include <atomic>
#include <cstddef>
#include <limits>
#include <map>
#include <random>
#include <set>

#include <gtest/gtest.h>

#include <faiss/Emeans.h>
#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/ClusteringHelpers.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/utils/fp16.h>
#include <faiss/utils/random.h>

namespace {

// stores all ivf lists, used to verify the context
// object is passed to the iterator
class TestContext {
   public:
    TestContext() {}

    void save_code(size_t list_no, const uint8_t* code, size_t code_size) {
        list_nos.emplace(id, list_no);
        codes.emplace(id, std::vector<uint8_t>(code_size));
        for (size_t i = 0; i < code_size; i++) {
            codes[id][i] = code[i];
        }
        id++;
    }

    std::unordered_map<faiss::idx_t, std::vector<uint8_t>> codes;
    std::unordered_map<faiss::idx_t, size_t> list_nos;
    faiss::idx_t id = 0;
    std::set<size_t> lists_probed;
};

class TestInvertedListIterator : public faiss::InvertedListsIterator {
   public:
    TestInvertedListIterator(size_t list_no_in, TestContext* context_in)
            : list_no{list_no_in}, context{context_in} {
        it = context->codes.cbegin();
        seek_next();
    }
    ~TestInvertedListIterator() override {}

    // move the cursor to the first valid entry
    void seek_next() {
        while (it != context->codes.cend() &&
               context->list_nos[it->first] != list_no) {
            it++;
        }
    }

    virtual bool is_available() const override {
        return it != context->codes.cend();
    }

    virtual void next() override {
        it++;
        seek_next();
    }

    virtual std::pair<faiss::idx_t, const uint8_t*> get_id_and_codes()
            override {
        if (it == context->codes.cend()) {
            FAISS_THROW_MSG("invalid state");
        }
        return std::make_pair(it->first, it->second.data());
    }

    size_t list_no;
    TestContext* context;
    decltype(context->codes.cbegin()) it;
};

class TestInvertedLists : public faiss::InvertedLists {
   public:
    TestInvertedLists(size_t nlist_in, size_t code_size_in)
            : faiss::InvertedLists(nlist_in, code_size_in) {
        use_iterator = true;
    }

    ~TestInvertedLists() override {}
    size_t list_size(size_t /*list_no*/) const override {
        FAISS_THROW_MSG("unexpected call");
    }

    faiss::InvertedListsIterator* get_iterator(size_t list_no, void* context)
            const override {
        auto testContext = (TestContext*)context;
        testContext->lists_probed.insert(list_no);
        return new TestInvertedListIterator(list_no, testContext);
    }

    const uint8_t* get_codes(size_t /* list_no */) const override {
        FAISS_THROW_MSG("unexpected call");
    }

    const faiss::idx_t* get_ids(size_t /* list_no */) const override {
        FAISS_THROW_MSG("unexpected call");
    }

    size_t add_entry(
            size_t list_no,
            faiss::idx_t /*theid*/,
            const uint8_t* code,
            void* context) override {
        auto testContext = (TestContext*)context;
        testContext->save_code(list_no, code, code_size);
        return 0;
    }

    size_t add_entries(
            size_t /*list_no*/,
            size_t /*n_entry*/,
            const faiss::idx_t* /*ids*/,
            const uint8_t* /*code*/) override {
        FAISS_THROW_MSG("unexpected call");
    }

    void update_entries(
            size_t /*list_no*/,
            size_t /*offset*/,
            size_t /*n_entry*/,
            const faiss::idx_t* /*ids*/,
            const uint8_t* /*code*/) override {
        FAISS_THROW_MSG("unexpected call");
    }

    void resize(size_t /*list_no*/, size_t /*new_size*/) override {
        FAISS_THROW_MSG("unexpected call");
    }
};
} // namespace

TEST(IVF, dedup_reset) {
    const float vectors[] = {0.0f, 0.0f};
    const faiss::idx_t ids[] = {403, 404};
    faiss::IndexFlatL2 quantizer(1);
    quantizer.add(1, vectors);
    faiss::IndexIVFFlatDedup index(&quantizer, 1, 1);
    ASSERT_TRUE(index.is_trained);

    index.add_with_ids(2, vectors, ids);
    ASSERT_EQ(index.ntotal, 2);
    float distances[3];
    faiss::idx_t labels[3];
    index.search(1, vectors, 2, distances, labels);
    EXPECT_EQ(
            (std::set<faiss::idx_t>{403, 404}),
            (std::set<faiss::idx_t>(labels, labels + 2)));

    // Reset must remove logical duplicates as well as physical entries.
    index.reset();
    EXPECT_EQ(index.ntotal, 0);
    EXPECT_TRUE(index.is_trained);
    EXPECT_EQ(quantizer.ntotal, 1);
    index.search(1, vectors, 2, distances, labels);
    EXPECT_EQ(labels[0], -1);
    EXPECT_EQ(labels[1], -1);
    index.reset();
    EXPECT_EQ(index.ntotal, 0);

    // Reusing the representative ID must not revive its old duplicate.
    index.add_with_ids(1, vectors, ids);
    EXPECT_EQ(index.ntotal, 1);
    index.search(1, vectors, 2, distances, labels);
    EXPECT_EQ(labels[0], 403);
    EXPECT_EQ(labels[1], -1);
    EXPECT_FLOAT_EQ(distances[0], 0.0f);

    // New duplicates must still be returned after reset.
    const faiss::idx_t new_id = 405;
    index.add_with_ids(1, vectors, &new_id);
    EXPECT_EQ(index.ntotal, 2);
    index.search(1, vectors, 3, distances, labels);
    EXPECT_EQ(
            (std::set<faiss::idx_t>{-1, 403, 405}),
            (std::set<faiss::idx_t>(labels, labels + 3)));
    EXPECT_FLOAT_EQ(distances[0], 0.0f);
    EXPECT_FLOAT_EQ(distances[1], 0.0f);
}

TEST(IVF, list_context) {
    // the context object must reach InvertedLists::add_entry and get_iterator
    constexpr int d = 32;
    constexpr int nb = 100000;
    constexpr int nlist = 100;

    std::mt19937 rng;
    std::uniform_real_distribution<> distrib;

    // disable parallism, or we need to make Context object
    // thread-safe
    omp_set_num_threads(1);

    faiss::IndexFlatL2 quantizer(d); // the other index
    faiss::IndexIVFFlat index(&quantizer, d, nlist);
    TestInvertedLists inverted_lists(nlist, index.code_size);
    index.replace_invlists(&inverted_lists);
    {
        constexpr size_t nt = 1500;
        std::vector<float> trainvecs(nt * d);
        for (size_t i = 0; i < nt * d; i++) {
            trainvecs[i] = distrib(rng);
        }
        index.verbose = true;
        index.train(nt, trainvecs.data());
    }
    TestContext context;
    std::vector<float> query_vector;
    constexpr faiss::idx_t query_vector_id = 100;
    {
        std::vector<float> database(nb * d);
        for (size_t i = 0; i < nb * d; i++) {
            database[i] = distrib(rng);
            if (i >= query_vector_id * d && i < query_vector_id * d + d) {
                query_vector.push_back(database[i]);
            }
        }
        std::vector<faiss::idx_t> coarse_idx(nb);
        index.quantizer->assign(nb, database.data(), coarse_idx.data());
        // dummy ids: TestContext assigns the real ones
        std::vector<faiss::idx_t> xids(nb, 42);
        index.add_core(
                nb, database.data(), xids.data(), coarse_idx.data(), &context);

        EXPECT_EQ(nb, context.id) << "should have added all ids";
    }
    {
        constexpr size_t num_vecs = 5;
        std::vector<float> vecs(num_vecs * d);
        for (size_t i = 0; i < num_vecs * d; i++) {
            vecs[i] = distrib(rng);
        }
        const size_t codeSize = index.sa_code_size();
        std::vector<uint8_t> encodedData(num_vecs * codeSize);
        index.sa_encode(num_vecs, vecs.data(), encodedData.data());
        std::vector<float> decodedVecs(num_vecs * d);
        index.sa_decode(num_vecs, encodedData.data(), decodedVecs.data());
        EXPECT_EQ(vecs, decodedVecs)
                << "decoded vectors should be the same as the original vectors that were encoded";
    }
    {
        constexpr faiss::idx_t k = 100;
        constexpr size_t nprobe = 10;
        std::vector<float> distances(k);
        std::vector<faiss::idx_t> labels(k);
        faiss::SearchParametersIVF params;
        params.inverted_list_context = &context;
        params.nprobe = nprobe;
        index.search(
                1,
                query_vector.data(),
                k,
                distances.data(),
                labels.data(),
                &params);
        EXPECT_EQ(nprobe, context.lists_probed.size())
                << "should probe nprobe lists";

        // check the result contains the query vector, the probablity of
        // this fail should be low
        EXPECT_TRUE(
                std::find(labels.cbegin(), labels.cend(), query_vector_id) !=
                labels.cend())
                << "should return the query vector";
    }
    // assume_sorted picks the bounded-section shortcut on an array-backed
    // list. An iterable list has no section to bound, so it must keep the
    // selector and filter per entry instead.
    for (bool assume_sorted : {false, true}) {
        SCOPED_TRACE(testing::Message() << "assume_sorted=" << assume_sorted);
        constexpr faiss::idx_t k = 100;
        constexpr size_t nprobe = 10;
        faiss::IDSelectorRange selector(nb / 2, nb, assume_sorted);
        faiss::SearchParametersIVF params;
        params.inverted_list_context = &context;
        params.nprobe = nprobe;
        params.sel = &selector;

        std::vector<float> distances(k);
        std::vector<faiss::idx_t> labels(k);
        index.search(
                1,
                query_vector.data(),
                k,
                distances.data(),
                labels.data(),
                &params);
        const size_t rejected_knn = std::count_if(
                labels.cbegin(), labels.cend(), [&](faiss::idx_t id) {
                    return id != -1 && !selector.is_member(id);
                });
        EXPECT_EQ(0, rejected_knn);

        faiss::RangeSearchResult result(1);
        index.range_search(
                1,
                query_vector.data(),
                std::numeric_limits<float>::max(),
                &result,
                &params);
        const size_t rejected_range = std::count_if(
                result.labels,
                result.labels + result.lims[1],
                [&](faiss::idx_t id) { return !selector.is_member(id); });
        EXPECT_EQ(0, rejected_range);
    }
}

namespace {

// Counts the code fetches that a scan performs, so a test can show that a list
// the range filter empties never reaches its codes.
struct CountingInvertedLists : faiss::ArrayInvertedLists {
    mutable size_t code_fetches = 0;

    CountingInvertedLists(size_t nlist_in, size_t code_size_in)
            : faiss::ArrayInvertedLists(nlist_in, code_size_in) {}

    const uint8_t* get_codes(size_t list_no) const override {
        code_fetches++;
        return faiss::ArrayInvertedLists::get_codes(list_no);
    }
};

} // namespace

TEST(IVF, sorted_range_selector_skips_setup_for_filtered_lists) {
    constexpr size_t d = 8;
    constexpr size_t nb = 1000;
    constexpr size_t nlist = 16;
    constexpr faiss::idx_t k = 10;
    constexpr faiss::idx_t range_end = 20;

    faiss::IndexFlatL2 quantizer(d);
    faiss::IndexIVFFlat index(&quantizer, d, nlist);

    std::mt19937 rng(12345);
    std::normal_distribution<float> normal(0.0f, 1.0f);
    std::vector<float> database(nb * d);
    for (float& value : database) {
        value = normal(rng);
    }
    std::vector<faiss::idx_t> ids(nb);
    for (size_t i = 0; i < nb; ++i) {
        ids[i] = static_cast<faiss::idx_t>(i); // ascending, so each list sorts
    }
    index.train(nb, database.data());

    auto* counting = new CountingInvertedLists(nlist, index.code_size);
    index.replace_invlists(counting, /*own=*/true);
    index.add_with_ids(nb, database.data(), ids.data());

    // Lists that hold no id below range_end cannot contribute a result, so the
    // scan must return before it fetches their codes.
    size_t lists_in_range = 0;
    size_t lists_non_empty = 0;
    for (size_t list_no = 0; list_no < nlist; ++list_no) {
        const size_t list_size = counting->list_size(list_no);
        if (list_size == 0) {
            continue;
        }
        lists_non_empty++;
        const faiss::idx_t* list_ids = counting->ids[list_no].data();
        if (list_ids[0] < range_end) {
            lists_in_range++;
        }
    }
    ASSERT_GT(lists_in_range, 0u);
    ASSERT_LT(lists_in_range, lists_non_empty);

    faiss::IDSelectorRange selector(0, range_end, /*assume_sorted=*/true);
    faiss::SearchParametersIVF params;
    params.nprobe = nlist;
    params.sel = &selector;

    std::vector<float> distances(k);
    std::vector<faiss::idx_t> labels(k);
    counting->code_fetches = 0;
    index.search(
            1, database.data(), k, distances.data(), labels.data(), &params);
    EXPECT_EQ(lists_in_range, counting->code_fetches);
}

struct CollectResultHandler : faiss::ResultHandler {
    bool add_result(float, faiss::idx_t) override {
        return false;
    }
};

TEST(IVF, search1_out_of_range_key) {
    int d = 4;
    int nlist = 2;
    faiss::IndexFlatL2 quantizer(d);
    faiss::IndexIVFFlat idx(&quantizer, d, nlist);
    idx.own_fields = false;

    std::vector<float> train_data(nlist * d, 0.0f);
    for (int i = 0; i < nlist * d; i++) {
        train_data[i] = static_cast<float>(i);
    }
    idx.train(nlist, train_data.data());
    idx.add(nlist, train_data.data());

    // Corrupt the quantizer by adding an extra centroid far away, so it
    // can return key == nlist (out of range) for a query near that point.
    std::vector<float> extra_centroid(d, 1e6f);
    quantizer.add(1, extra_centroid.data());

    std::vector<float> xq(d, 1e6f);
    CollectResultHandler handler;
    handler.threshold = std::numeric_limits<float>::max();

    EXPECT_THROW(idx.search1(xq.data(), handler), faiss::FaissException);
}

class CallbackTrackingIterator : public TestInvertedListIterator {
   public:
    CallbackTrackingIterator(
            size_t list_no_in,
            TestContext* context_in,
            size_t& distance_count,
            size_t& heap_count)
            : TestInvertedListIterator(list_no_in, context_in),
              distance_count_{distance_count},
              heap_count_{heap_count} {
        has_search_callbacks_ = true;
    }

    void on_distance_computed(faiss::idx_t id, float distance) override {
        EXPECT_GE(id, 0) << "vector ID should be non-negative";
        EXPECT_GE(distance, 0.0f) << "L2 distance should be non-negative";
        distance_count_++;
    }

    void on_heap_changed(faiss::idx_t new_id, faiss::idx_t evicted_id)
            override {
        EXPECT_GE(new_id, 0) << "new heap entry ID should be non-negative";
        (void)evicted_id; // may be -1 when heap not yet full
        heap_count_++;
    }

    size_t& distance_count_;
    size_t& heap_count_;
};

class CallbackTrackingInvertedLists : public TestInvertedLists {
   public:
    CallbackTrackingInvertedLists(
            size_t nlist_in,
            size_t code_size_in,
            size_t& distance_count,
            size_t& heap_count)
            : TestInvertedLists(nlist_in, code_size_in),
              distance_count_{distance_count},
              heap_count_{heap_count} {}

    faiss::InvertedListsIterator* get_iterator(size_t list_no, void* context)
            const override {
        auto testContext = (TestContext*)context;
        testContext->lists_probed.insert(list_no);
        return new CallbackTrackingIterator(
                list_no, testContext, distance_count_, heap_count_);
    }

    size_t& distance_count_;
    size_t& heap_count_;
};

TEST(IVF, search_callbacks) {
    constexpr int d = 8;
    constexpr int nb = 200;
    constexpr int nlist = 4;

    std::mt19937 rng(42);
    std::uniform_real_distribution<> distrib;

    omp_set_num_threads(1);

    faiss::IndexFlatL2 quantizer(d);
    faiss::IndexIVFFlat index(&quantizer, d, nlist);

    size_t distance_count = 0;
    size_t heap_count = 0;
    CallbackTrackingInvertedLists invlists(
            nlist, index.code_size, distance_count, heap_count);
    index.replace_invlists(&invlists);

    constexpr size_t nt = 100;
    std::vector<float> trainvecs(nt * d);
    for (size_t i = 0; i < nt * d; i++) {
        trainvecs[i] = distrib(rng);
    }
    index.train(nt, trainvecs.data());

    TestContext context;
    std::vector<float> database(nb * d);
    for (size_t i = 0; i < nb * d; i++) {
        database[i] = distrib(rng);
    }
    std::vector<faiss::idx_t> coarse_idx(nb);
    index.quantizer->assign(nb, database.data(), coarse_idx.data());
    std::vector<faiss::idx_t> xids(nb, 42);
    index.add_core(
            nb, database.data(), xids.data(), coarse_idx.data(), &context);

    constexpr faiss::idx_t k = 5;
    constexpr size_t nprobe = 2;
    std::vector<float> query(d);
    for (int i = 0; i < d; i++) {
        query[i] = distrib(rng);
    }
    std::vector<float> distances(k);
    std::vector<faiss::idx_t> labels(k);
    faiss::SearchParametersIVF params;
    params.inverted_list_context = &context;
    params.nprobe = nprobe;

    index.search(1, query.data(), k, distances.data(), labels.data(), &params);

    EXPECT_GT(distance_count, 0)
            << "on_distance_computed should fire for scored vectors";
    EXPECT_GT(heap_count, 0)
            << "on_heap_changed should fire when vectors enter the heap";
    EXPECT_GE(distance_count, heap_count)
            << "not every distance computation leads to a heap change";
}

namespace {

class LimitedEncoderIndex : public faiss::IndexIVFScalarQuantizer {
   public:
    LimitedEncoderIndex(faiss::Index* quantizer_in, int d_in, int nlist_in)
            : faiss::IndexIVFScalarQuantizer(
                      quantizer_in,
                      d_in,
                      nlist_in,
                      faiss::ScalarQuantizer::QT_8bit) {}

    faiss::idx_t train_encoder_num_vectors() const override {
        return 7;
    }

    void train_encoder(
            faiss::idx_t n,
            const float* x,
            const faiss::idx_t* assign) override {
        encoder_input.assign(x, x + n * d);
        encoder_assignments.assign(assign, assign + n);
    }

    std::vector<float> encoder_input;
    std::vector<faiss::idx_t> encoder_assignments;
};

class TrackingFp16Codec : public faiss::IndexScalarQuantizer {
   public:
    explicit TrackingFp16Codec(int d_in)
            : faiss::IndexScalarQuantizer(
                      d_in,
                      faiss::ScalarQuantizer::QuantizerType::QT_fp16) {}

    void sa_decode(faiss::idx_t n, const uint8_t* bytes, float* x)
            const override {
        decode_calls.fetch_add(1, std::memory_order_relaxed);
        max_decode_rows = std::max(max_decode_rows, static_cast<size_t>(n));
        faiss::IndexScalarQuantizer::sa_decode(n, bytes, x);
    }

    mutable std::atomic<size_t> decode_calls{0};
    mutable size_t max_decode_rows = 0;
};

std::vector<uint16_t> encode_fp16(const std::vector<float>& values) {
    std::vector<uint16_t> encoded(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        encoded[i] = faiss::encode_fp16(values[i]);
    }
    return encoded;
}

std::vector<float> decode_fp16(const std::vector<uint16_t>& values) {
    std::vector<float> decoded(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        decoded[i] = faiss::decode_fp16(values[i]);
    }
    return decoded;
}

} // namespace

TEST(IVF, train_float16_with_super_kmeans_matches_float32) {
    constexpr int d = 32;
    constexpr int n = 96;
    constexpr int nlist = 4;

    std::vector<float> input(n * d);
    for (int i = 0; i < n; ++i) {
        const float center = static_cast<float>(i % nlist) * 8.0f;
        for (int j = 0; j < d; ++j) {
            input[static_cast<size_t>(i) * d + j] = center +
                    static_cast<float>((i * 17 + j * 13) % 31) / 100.0f;
        }
    }
    auto encoded = encode_fp16(input);
    auto rounded = decode_fp16(encoded);

    faiss::IndexFlatL2 float_quantizer(d);
    faiss::IndexIVFFlat float_index(&float_quantizer, d, nlist);
    float_index.cp.seed = 1234;
    float_index.cp.niter = 3;
    float_index.cp.min_points_per_centroid = 1;
    float_index.cp.use_super_kmeans = true;
    float_index.train(n, rounded.data());

    faiss::IndexFlatL2 half_quantizer(d);
    faiss::IndexIVFFlat half_index(&half_quantizer, d, nlist);
    half_index.cp = float_index.cp;
    half_index.cp.decode_block_size = n;
    half_index.train_ex(n, encoded.data(), faiss::NumericType::Float16);

    std::vector<float> float_centroids(nlist * d);
    std::vector<float> half_centroids(nlist * d);
    float_quantizer.reconstruct_n(0, nlist, float_centroids.data());
    half_quantizer.reconstruct_n(0, nlist, half_centroids.data());
    EXPECT_EQ(half_centroids, float_centroids);

    TrackingFp16Codec codec(d);
    faiss::IndexFlatL2 encoded_quantizer(d);
    faiss::IndexIVFFlat encoded_index(&encoded_quantizer, d, nlist);
    encoded_index.cp = float_index.cp;
    EXPECT_THROW(
            encoded_index.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &codec),
            faiss::FaissException);

    faiss::IndexFlatIP ip_quantizer(d);
    faiss::IndexIVFFlat ip_index(
            &ip_quantizer, d, nlist, faiss::METRIC_INNER_PRODUCT);
    ip_index.cp = float_index.cp;
    EXPECT_THROW(
            ip_index.train_ex(n, encoded.data(), faiss::NumericType::Float16),
            faiss::FaissException);
}

TEST(IVF, encoded_training_decodes_in_bounded_batches) {
    constexpr int d = 4;
    constexpr int n = 40;
    constexpr int nlist = 2;
    constexpr size_t decode_block_size = 5;

    std::vector<float> input(n * d);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>((i * 11) % 97) / 17.0f;
    }
    auto encoded = encode_fp16(input);
    TrackingFp16Codec codec(d);
    faiss::IndexFlatL2 quantizer(d);
    faiss::IndexIVFFlat index(&quantizer, d, nlist);
    index.cp.decode_block_size = decode_block_size;
    index.cp.niter = 2;
    index.cp.min_points_per_centroid = 1;
    index.train_encoded(
            n, reinterpret_cast<const uint8_t*>(encoded.data()), &codec);

    EXPECT_TRUE(index.is_trained);
    EXPECT_GT(codec.max_decode_rows, 0);
    EXPECT_LE(codec.max_decode_rows, decode_block_size);
}

TEST(IVF, encoded_training_skips_nan_scan) {
    constexpr int d = 2;
    constexpr int n = 2;
    auto encoded = encode_fp16({0.0f, 1.0f, 2.0f, 3.0f});
    TrackingFp16Codec codec(d);
    faiss::Clustering clustering(d, n);
    faiss::IndexFlatL2 index(d);

    clustering.train_encoded(
            n, reinterpret_cast<const uint8_t*>(encoded.data()), &codec, index);

    EXPECT_EQ(codec.decode_calls.load(std::memory_order_relaxed), 1);
}

TEST(IVF, encoded_training_validates_codec) {
    constexpr int d = 4;
    constexpr int n = 4;
    constexpr int nlist = 2;
    std::vector<uint16_t> encoded(n * (d + 1), faiss::encode_fp16(1.0f));

    faiss::IndexFlatL2 quantizer(d);
    std::vector<float> centroids(nlist * d, 0.0f);
    quantizer.add(nlist, centroids.data());
    faiss::IndexIVFFlat index(&quantizer, d, nlist);
    TrackingFp16Codec wrong_dimension_codec(d + 1);

    EXPECT_THROW(
            index.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &wrong_dimension_codec),
            faiss::FaissException);
    EXPECT_THROW(
            index.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    nullptr),
            faiss::FaissException);
}

TEST(IVF, encoded_encoder_subsampling_matches_float32) {
    constexpr int d = 4;
    constexpr int n = 40;
    constexpr int nlist = 2;

    std::vector<float> input(n * d);
    for (size_t i = 0; i < input.size(); ++i) {
        input[i] = static_cast<float>((i * 23) % 127) / 29.0f;
    }
    auto encoded = encode_fp16(input);
    auto rounded = decode_fp16(encoded);

    faiss::IndexFlatL2 float_quantizer(d);
    LimitedEncoderIndex float_index(&float_quantizer, d, nlist);
    float_index.cp.seed = 1234;
    float_index.cp.niter = 2;
    float_index.cp.min_points_per_centroid = 1;
    float_index.train(n, rounded.data());

    faiss::IndexFlatL2 half_quantizer(d);
    LimitedEncoderIndex half_index(&half_quantizer, d, nlist);
    half_index.cp.seed = 1234;
    half_index.cp.niter = 2;
    half_index.cp.min_points_per_centroid = 1;
    half_index.train_ex(n, encoded.data(), faiss::NumericType::Float16);

    EXPECT_EQ(half_index.encoder_input, float_index.encoder_input);
    EXPECT_EQ(half_index.encoder_assignments, float_index.encoder_assignments);
}

namespace {

class TrackingFlatL2 : public faiss::IndexFlatL2 {
   public:
    explicit TrackingFlatL2(faiss::idx_t d_in) : faiss::IndexFlatL2(d_in) {}

    void search(
            faiss::idx_t n,
            const float* x,
            faiss::idx_t k,
            float* distances,
            faiss::idx_t* labels,
            const faiss::SearchParameters* params = nullptr) const override {
        max_search_rows = std::max(max_search_rows, static_cast<size_t>(n));
        faiss::IndexFlatL2::search(n, x, k, distances, labels, params);
    }

    void search_ex(
            faiss::idx_t n,
            const void* x,
            faiss::NumericType numeric_type,
            faiss::idx_t k,
            float* distances,
            faiss::idx_t* labels,
            const faiss::SearchParameters* params = nullptr) const override {
        max_search_rows = std::max(max_search_rows, static_cast<size_t>(n));
        if (numeric_type == faiss::NumericType::Float16) {
            fp16_search_calls++;
        }
        faiss::IndexFlatL2::search_ex(
                n, x, numeric_type, k, distances, labels, params);
    }

    mutable size_t max_search_rows = 0;
    mutable size_t fp16_search_calls = 0;
};

class InvalidAssignmentIndex : public faiss::IndexFlatL2 {
   public:
    explicit InvalidAssignmentIndex(faiss::idx_t d_in)
            : faiss::IndexFlatL2(d_in) {}

    void search_ex(
            faiss::idx_t n,
            const void* /*x*/,
            faiss::NumericType /*numeric_type*/,
            faiss::idx_t k,
            float* distances,
            faiss::idx_t* labels,
            const faiss::SearchParameters* /*params*/ =
                    nullptr) const override {
        const size_t result_size =
                static_cast<size_t>(n) * static_cast<size_t>(k);
        std::fill_n(distances, result_size, 0.0f);
        std::fill_n(labels, result_size, faiss::idx_t{-1});
    }
};

std::vector<float> make_training_data(size_t n, size_t d) {
    std::vector<float> x(n * d);
    for (size_t i = 0; i < x.size(); ++i) {
        x[i] = static_cast<float>((i * 29) % 131) / 17.0f - 3.0f;
    }
    return x;
}

faiss::ClusteringParameters small_clustering_params(int niter) {
    faiss::ClusteringParameters cp;
    cp.niter = niter;
    cp.seed = 1234;
    cp.min_points_per_centroid = 1;
    return cp;
}

} // namespace

TEST(Clustering, float16_initializers_match_with_existing_and_early_return) {
    constexpr size_t n = 24;
    constexpr size_t d = 5;
    constexpr size_t k = 3;
    auto encoded = encode_fp16(make_training_data(n, d));
    auto rounded = decode_fp16(encoded);
    const std::vector<float> existing = {-4.0f, -2.0f, 0.0f, 2.0f, 4.0f};

    for (auto method :
         {faiss::ClusteringInitMethod::KMEANS_PLUS_PLUS,
          faiss::ClusteringInitMethod::AFK_MC2}) {
        faiss::ClusteringInitialization initializer(d, k);
        initializer.method = method;
        initializer.seed = 4321;
        initializer.afkmc2_chain_length = 7;
        std::vector<float> full(k * d);
        std::vector<float> half(k * d);

        initializer.init_centroids(
                n, rounded.data(), full.data(), 1, existing.data());
        faiss::detail::init_centroids_fp16(
                initializer,
                n,
                encoded.data(),
                half.data(),
                1,
                existing.data());
        EXPECT_EQ(half, full) << "existing method=" << static_cast<int>(method);

        faiss::ClusteringInitialization single(d, 1);
        single.method = method;
        single.seed = 4321;
        std::vector<float> full_single(d);
        std::vector<float> half_single(d);
        single.init_centroids(n, rounded.data(), full_single.data());
        faiss::detail::init_centroids_fp16(
                single, n, encoded.data(), half_single.data());
        EXPECT_EQ(half_single, full_single)
                << "early return method=" << static_cast<int>(method);
    }
}

TEST(Clustering, train_ex_float16_assigns_in_bounded_batches) {
    constexpr size_t n = 50;
    constexpr size_t d = 8;
    constexpr size_t k = 3;
    auto encoded = encode_fp16(make_training_data(n, d));
    auto cp = small_clustering_params(3);
    cp.decode_block_size = 7;

    faiss::Clustering clus(d, k, cp);
    TrackingFlatL2 index(d);
    clus.train_ex(n, encoded.data(), faiss::NumericType::Float16, index);

    EXPECT_GT(index.max_search_rows, 0);
    EXPECT_LE(index.max_search_rows, cp.decode_block_size);
    // fp16 blocks reach the index through search_ex, not widened beforehand
    EXPECT_GT(index.fp16_search_calls, 0);
}

TEST(Clustering, train_ex_invalid_assignment_throws) {
    constexpr int n = 8;
    constexpr int d = 3;
    constexpr int k = 2;
    auto encoded = encode_fp16(make_training_data(n, d));
    faiss::Clustering clustering(d, k, small_clustering_params(1));
    InvalidAssignmentIndex index(d);

    EXPECT_THROW(
            clustering.train_ex(
                    n, encoded.data(), faiss::NumericType::Float16, index),
            faiss::FaissException);
}

TEST(IVF, train_float16_clustering_index_sees_bounded_batches) {
    constexpr int d = 8;
    constexpr int n = 60;
    constexpr int nlist = 3;
    auto encoded = encode_fp16(make_training_data(n, d));

    faiss::IndexFlatL2 quantizer(d);
    TrackingFlatL2 clustering_index(d);
    faiss::IndexIVFScalarQuantizer index(
            &quantizer, d, nlist, faiss::ScalarQuantizer::QT_8bit);
    index.clustering_index = &clustering_index;
    index.cp = small_clustering_params(3);
    index.cp.decode_block_size = 5;
    index.train_ex(n, encoded.data(), faiss::NumericType::Float16);

    EXPECT_EQ(quantizer.ntotal, nlist);
    EXPECT_GT(clustering_index.max_search_rows, 0);
    EXPECT_LE(clustering_index.max_search_rows, index.cp.decode_block_size);
}

void expect_bitwise_eq(
        const std::vector<float>& actual,
        const std::vector<float>& expected) {
    ASSERT_EQ(actual.size(), expected.size());
    if (!actual.empty()) {
        EXPECT_EQ(
                std::memcmp(
                        actual.data(),
                        expected.data(),
                        actual.size() * sizeof(float)),
                0);
    }
}

class CustomCodeSizeCodec : public faiss::Index {
   public:
    CustomCodeSizeCodec(int d_in, size_t code_size_in)
            : faiss::Index(d_in), code_size_(code_size_in) {
        is_trained = true;
    }

    size_t sa_code_size() const override {
        return code_size_;
    }

    void sa_encode(faiss::idx_t, const float*, uint8_t*) const override {}
    void sa_decode(faiss::idx_t, const uint8_t*, float*) const override {}
    void add(faiss::idx_t, const float*) override {}
    void search(
            faiss::idx_t,
            const float*,
            faiss::idx_t,
            float*,
            faiss::idx_t*,
            const faiss::SearchParameters*) const override {}
    void reset() override {}

   private:
    size_t code_size_;
};

TEST(Emeans, train_ex_float16_and_encoded_match_float32) {
    constexpr int d = 16;
    constexpr int n = 400;
    constexpr int k = 12;

    std::vector<float> input = make_training_data(n, d);
    // Include fp16 subnormals and negative zero.
    input[0] = std::ldexp(1.0f, -20);
    input[1] = -0.0f;
    auto encoded = encode_fp16(input);
    auto rounded = decode_fp16(encoded);

    std::vector<float> explicit_init(rounded.begin(), rounded.begin() + k * d);

    for (bool spherical : {false, true}) {
        for (bool use_init : {false, true}) {
            for (double nepochs : {0.5, 2.3}) {
                faiss::EmeansParameters params;
                params.nepochs = nepochs;
                params.seed = 31415;
                params.spherical = spherical;
                params.decode_block_size = 5; // < k to test chunked init gather

                const float* init_ptr =
                        use_init ? explicit_init.data() : nullptr;

                faiss::Emeans ref(d, k, params);
                ref.train(n, rounded.data(), init_ptr);

                faiss::Emeans fp16_em(d, k, params);
                fp16_em.train_ex(
                        n,
                        encoded.data(),
                        faiss::NumericType::Float16,
                        init_ptr);
                expect_bitwise_eq(fp16_em.centroids, ref.centroids);
                EXPECT_EQ(fp16_em.assignments, ref.assignments);
                EXPECT_EQ(fp16_em.n_splits, ref.n_splits);

                TrackingFp16Codec codec(d);
                faiss::Emeans enc_em(d, k, params);
                enc_em.train_encoded(
                        n,
                        reinterpret_cast<const uint8_t*>(encoded.data()),
                        &codec,
                        init_ptr);
                expect_bitwise_eq(enc_em.centroids, ref.centroids);
                EXPECT_EQ(enc_em.assignments, ref.assignments);
                EXPECT_EQ(enc_em.n_splits, ref.n_splits);
                EXPECT_GT(codec.decode_calls.load(), 0u);
                EXPECT_LE(codec.max_decode_rows, params.decode_block_size);
            }
        }
    }

    // decode_block_size == 1 still matches bitwise; decode_block_size == 0 is
    // permitted when no codec is used.
    {
        faiss::EmeansParameters blk1;
        blk1.nepochs = 1.0;
        blk1.seed = 123;
        blk1.decode_block_size = 1;
        faiss::Emeans ref(d, k, blk1);
        ref.train(n, rounded.data());
        TrackingFp16Codec codec(d);
        faiss::Emeans enc(d, k, blk1);
        enc.train_encoded(
                n, reinterpret_cast<const uint8_t*>(encoded.data()), &codec);
        expect_bitwise_eq(enc.centroids, ref.centroids);
        EXPECT_EQ(codec.max_decode_rows, 1u);

        faiss::EmeansParameters blk0 = blk1;
        blk0.decode_block_size = 0;
        faiss::Emeans fp16_zero_blk(d, k, blk0);
        fp16_zero_blk.train_ex(n, encoded.data(), faiss::NumericType::Float16);
        expect_bitwise_eq(fp16_zero_blk.centroids, ref.centroids);
    }
}

TEST(Emeans, train_ex_float16_and_encoded_closing_handover_parity) {
    // Place all data in 2 tight clusters, and initialize 4 of the 6 centroids
    // far away so cost-based revival splits trigger repeatedly during the last
    // pass (exercising both hand_over_rows and close_split_centroids).
    constexpr int d = 8;
    constexpr int n = 600;
    constexpr int k = 6;

    std::vector<float> input(n * d);
    for (int i = 0; i < n; ++i) {
        const float center = (i % 2 == 0) ? -10.0f : 10.0f;
        for (int j = 0; j < d; ++j) {
            input[static_cast<size_t>(i) * d + j] = center +
                    static_cast<float>(((i * 19 + j * 31) % 41) - 20) / 10.0f;
        }
    }
    auto encoded = encode_fp16(input);
    auto rounded = decode_fp16(encoded);

    std::vector<float> init(k * d, 0.0f);
    for (int j = 0; j < d; ++j) {
        init[0 * d + j] = -10.0f;
        init[1 * d + j] = 10.0f;
        init[2 * d + j] = 500.0f + static_cast<float>(j);
        init[3 * d + j] = -500.0f - static_cast<float>(j);
        init[4 * d + j] = 750.0f - static_cast<float>(j);
        init[5 * d + j] = -750.0f + static_cast<float>(j);
    }

    faiss::EmeansParameters params;
    params.nepochs = 1.0;
    params.batch_size = 40;
    params.unused_threshold = -1.0;
    params.seed = 99;
    params.decode_block_size = 29;

    faiss::Emeans ref(d, k, params);
    ref.train(n, rounded.data(), init.data());
    ASSERT_GT(ref.n_splits, 0u);
    ASSERT_FALSE(ref.split_events.empty());

    // Confirm closing handover actually changed the final centroids compared
    // to running without handover (capture_assignments = false).
    faiss::EmeansParameters no_handover_params = params;
    no_handover_params.capture_assignments = false;
    faiss::Emeans no_handover(d, k, no_handover_params);
    no_handover.train(n, rounded.data(), init.data());
    EXPECT_NE(ref.centroids, no_handover.centroids);

    faiss::Emeans fp16_em(d, k, params);
    fp16_em.train_ex(
            n, encoded.data(), faiss::NumericType::Float16, init.data());
    expect_bitwise_eq(fp16_em.centroids, ref.centroids);
    EXPECT_EQ(fp16_em.assignments, ref.assignments);
    EXPECT_EQ(fp16_em.n_splits, ref.n_splits);

    TrackingFp16Codec codec(d);
    faiss::Emeans enc_em(d, k, params);
    enc_em.train_encoded(
            n,
            reinterpret_cast<const uint8_t*>(encoded.data()),
            &codec,
            init.data());
    expect_bitwise_eq(enc_em.centroids, ref.centroids);
    EXPECT_EQ(enc_em.assignments, ref.assignments);
    EXPECT_EQ(enc_em.n_splits, ref.n_splits);
    EXPECT_LE(codec.max_decode_rows, params.decode_block_size);
    // Bounded batched decoding: far fewer calls than per-row decoding.
    EXPECT_LT(codec.decode_calls.load(), static_cast<size_t>(n) / 4);
}

TEST(Emeans, train_ex_subsampling_sparse_and_dense_match_float32) {
    constexpr int d = 8;
    constexpr int n = 1600;
    constexpr int k = 10;

    auto encoded = encode_fp16(make_training_data(n, d));
    auto rounded = decode_fp16(encoded);

    // Exercise exact sparse/dense threshold (n/16 = 100):
    // mppc=10 -> limit=100 (sparse: limit <= n/16);
    // mppc=11 -> limit=110 (dense: limit > n/16);
    // mppc=50 -> limit=500 (dense).
    for (int mppc : {10, 11, 50}) {
        faiss::EmeansParameters params;
        params.nepochs = 2.0;
        params.seed = 1234;
        params.max_points_per_centroid = mppc;

        faiss::Emeans ref(d, k, params);
        ref.train(n, rounded.data());

        faiss::Emeans fp16_em(d, k, params);
        fp16_em.train_ex(n, encoded.data(), faiss::NumericType::Float16);
        expect_bitwise_eq(fp16_em.centroids, ref.centroids);
        EXPECT_EQ(fp16_em.assignments, ref.assignments);

        // Verify exact sorted prefix of rand_perm(n, seed) contract.
        const size_t limit = static_cast<size_t>(mppc) * k;
        std::vector<int> perm(n);
        faiss::rand_perm(perm.data(), n, params.seed);
        perm.resize(limit);
        std::sort(perm.begin(), perm.end());
        std::vector<float> expected_sub(limit * d);
        for (size_t i = 0; i < limit; ++i) {
            std::copy_n(
                    rounded.data() + static_cast<size_t>(perm[i]) * d,
                    d,
                    expected_sub.data() + i * d);
        }
        faiss::EmeansParameters no_sub = params;
        no_sub.max_points_per_centroid = 0;
        faiss::Emeans direct(d, k, no_sub);
        direct.train(static_cast<faiss::idx_t>(limit), expected_sub.data());
        expect_bitwise_eq(fp16_em.centroids, direct.centroids);
        for (size_t i = 0; i < limit; ++i) {
            EXPECT_EQ(fp16_em.assignments[perm[i]], direct.assignments[i]);
        }
    }
}

TEST(Emeans, train_ex_and_encoded_validation) {
    constexpr int d = 4;
    constexpr int n = 40;
    constexpr int k = 4;

    auto encoded = encode_fp16(make_training_data(n, d));
    auto rounded = decode_fp16(encoded);
    std::vector<float> good_init(k * d, 1.0f);
    faiss::Emeans em(d, k);

    // Unsupported numeric type (even when n == 0).
    EXPECT_THROW(
            em.train_ex(0, nullptr, faiss::NumericType::UInt8),
            faiss::FaissException);
    EXPECT_THROW(
            em.train_ex(n, encoded.data(), faiss::NumericType::Int8),
            faiss::FaissException);

    // Null input with n > 0 across all entry points.
    EXPECT_THROW(
            em.train_ex(n, nullptr, faiss::NumericType::Float16),
            faiss::FaissException);
    TrackingFp16Codec good_codec(d);
    EXPECT_THROW(
            em.train_encoded(n, nullptr, &good_codec), faiss::FaissException);

    // n == 0 (with and without init_centroids) and 0 < n < k without init.
    EXPECT_THROW(
            em.train_ex(0, nullptr, faiss::NumericType::Float16),
            faiss::FaissException);
    EXPECT_THROW(
            em.train_ex(
                    0, nullptr, faiss::NumericType::Float16, good_init.data()),
            faiss::FaissException);
    EXPECT_THROW(
            em.train_ex(k - 1, encoded.data(), faiss::NumericType::Float16),
            faiss::FaissException);

    // Non-finite fp16 (NaN & Inf), including in rows outside a tiny subset.
    for (uint16_t bad_bits : {uint16_t(0x7e00), uint16_t(0x7c00)}) {
        auto bad = encoded;
        bad.back() = bad_bits;
        faiss::EmeansParameters sub_params;
        sub_params.max_points_per_centroid = 2;
        faiss::Emeans sub_em(d, k, sub_params);
        EXPECT_THROW(
                sub_em.train_ex(n, bad.data(), faiss::NumericType::Float16),
                faiss::FaissException);
    }

    // Non-finite explicit init_centroids across Float32, Float16, and codec.
    std::vector<float> bad_init(k * d, 0.0f);
    bad_init[2] = std::numeric_limits<float>::quiet_NaN();
    EXPECT_THROW(
            em.train(n, rounded.data(), bad_init.data()),
            faiss::FaissException);
    EXPECT_THROW(
            em.train_ex(
                    n,
                    encoded.data(),
                    faiss::NumericType::Float16,
                    bad_init.data()),
            faiss::FaissException);
    EXPECT_THROW(
            em.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &good_codec,
                    bad_init.data()),
            faiss::FaissException);

    // Codec validation: null, wrong dim, untrained, zero/overflow code size,
    // decode_block_size == 0.
    EXPECT_THROW(
            em.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    nullptr),
            faiss::FaissException);
    TrackingFp16Codec wrong_dim(d + 1);
    EXPECT_THROW(
            em.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &wrong_dim),
            faiss::FaissException);
    faiss::IndexScalarQuantizer untrained(
            d, faiss::ScalarQuantizer::QuantizerType::QT_8bit);
    ASSERT_FALSE(untrained.is_trained);
    EXPECT_THROW(
            em.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &untrained),
            faiss::FaissException);
    CustomCodeSizeCodec zero_code_codec(d, 0);
    EXPECT_THROW(
            em.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &zero_code_codec),
            faiss::FaissException);
    CustomCodeSizeCodec overflow_code_codec(
            d, std::numeric_limits<size_t>::max() / k + 1);
    try {
        em.train_encoded(
                k,
                reinterpret_cast<const uint8_t*>(encoded.data()),
                &overflow_code_codec);
        FAIL() << "Expected FaissException for encoded byte size overflow";
    } catch (const faiss::FaissException& e) {
        EXPECT_NE(std::string(e.what()).find("overflow"), std::string::npos)
                << e.what();
    }
    faiss::EmeansParameters zero_blk;
    zero_blk.decode_block_size = 0;
    faiss::Emeans zero_blk_em(d, k, zero_blk);
    EXPECT_THROW(
            zero_blk_em.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &good_codec),
            faiss::FaissException);
}

TEST(IVF, use_emeans_float16_and_encoded) {
    constexpr int d = 16;
    constexpr int n = 400;
    constexpr int nlist = 16;

    auto encoded = encode_fp16(make_training_data(n, d));
    auto rounded = decode_fp16(encoded);

    // 1. L2 flat quantizer (quantizer_trains_alone == 0) + spherical IP
    for (bool spherical_ip : {false, true}) {
        const faiss::MetricType metric =
                spherical_ip ? faiss::METRIC_INNER_PRODUCT : faiss::METRIC_L2;
        auto configure_ivf = [&](faiss::IndexIVFFlat& ivf) {
            ivf.cp.use_emeans = true;
            ivf.cp.emeans_nepochs = 2.0;
            ivf.cp.seed = 77;
            ivf.cp.spherical = spherical_ip;
            ivf.cp.decode_block_size = 31;
        };

        faiss::IndexFlat q_ref(d, metric);
        faiss::IndexIVFFlat ivf_ref(&q_ref, d, nlist, metric);
        configure_ivf(ivf_ref);
        ivf_ref.train(n, rounded.data());

        faiss::IndexFlat q_fp16(d, metric);
        faiss::IndexIVFFlat ivf_fp16(&q_fp16, d, nlist, metric);
        configure_ivf(ivf_fp16);
        ivf_fp16.train_ex(n, encoded.data(), faiss::NumericType::Float16);

        TrackingFp16Codec codec(d);
        faiss::IndexFlat q_enc(d, metric);
        faiss::IndexIVFFlat ivf_enc(&q_enc, d, nlist, metric);
        configure_ivf(ivf_enc);
        ivf_enc.train_encoded(
                n, reinterpret_cast<const uint8_t*>(encoded.data()), &codec);

        std::vector<float> c_ref(nlist * d), c_fp16(nlist * d),
                c_enc(nlist * d);
        q_ref.reconstruct_n(0, nlist, c_ref.data());
        q_fp16.reconstruct_n(0, nlist, c_fp16.data());
        q_enc.reconstruct_n(0, nlist, c_enc.data());
        expect_bitwise_eq(c_fp16, c_ref);
        expect_bitwise_eq(c_enc, c_ref);
        EXPECT_LE(codec.max_decode_rows, ivf_enc.cp.decode_block_size);
    }

    // 2. HNSW coarse quantizer (quantizer_trains_alone == 2) + level-0 links
    //    for both train_ex(Float16) and train_encoded(codec).
    faiss::IndexHNSWFlat q_hnsw_ref(d, 8);
    q_hnsw_ref.level_0_link_samples_per_node = 4;
    faiss::IndexIVFFlat ivf_hnsw_ref(&q_hnsw_ref, d, nlist);
    ivf_hnsw_ref.quantizer_trains_alone = 2;
    ivf_hnsw_ref.cp.use_emeans = true;
    ivf_hnsw_ref.cp.emeans_nepochs = 2.0;
    ivf_hnsw_ref.cp.seed = 77;
    ivf_hnsw_ref.train(n, rounded.data());

    faiss::IndexHNSWFlat q_hnsw_fp16(d, 8);
    q_hnsw_fp16.level_0_link_samples_per_node = 4;
    faiss::IndexIVFFlat ivf_hnsw_fp16(&q_hnsw_fp16, d, nlist);
    ivf_hnsw_fp16.quantizer_trains_alone = 2;
    ivf_hnsw_fp16.cp.use_emeans = true;
    ivf_hnsw_fp16.cp.emeans_nepochs = 2.0;
    ivf_hnsw_fp16.cp.seed = 77;
    ivf_hnsw_fp16.train_ex(n, encoded.data(), faiss::NumericType::Float16);

    TrackingFp16Codec hnsw_codec(d);
    faiss::IndexHNSWFlat q_hnsw_enc(d, 8);
    q_hnsw_enc.level_0_link_samples_per_node = 4;
    faiss::IndexIVFFlat ivf_hnsw_enc(&q_hnsw_enc, d, nlist);
    ivf_hnsw_enc.quantizer_trains_alone = 2;
    ivf_hnsw_enc.cp.use_emeans = true;
    ivf_hnsw_enc.cp.emeans_nepochs = 2.0;
    ivf_hnsw_enc.cp.seed = 77;
    ivf_hnsw_enc.cp.decode_block_size = 31;
    ivf_hnsw_enc.train_encoded(
            n, reinterpret_cast<const uint8_t*>(encoded.data()), &hnsw_codec);

    std::vector<float> h_ref(nlist * d), h_fp16(nlist * d), h_enc(nlist * d);
    q_hnsw_ref.reconstruct_n(0, nlist, h_ref.data());
    q_hnsw_fp16.reconstruct_n(0, nlist, h_fp16.data());
    q_hnsw_enc.reconstruct_n(0, nlist, h_enc.data());
    expect_bitwise_eq(h_fp16, h_ref);
    expect_bitwise_eq(h_enc, h_ref);
    EXPECT_EQ(q_hnsw_fp16.hnsw.neighbors, q_hnsw_ref.hnsw.neighbors);
    EXPECT_EQ(q_hnsw_enc.hnsw.neighbors, q_hnsw_ref.hnsw.neighbors);
    EXPECT_TRUE(ivf_hnsw_fp16.is_trained);
    EXPECT_TRUE(ivf_hnsw_enc.is_trained);

    // 3. quantizer_trains_alone == 1 still throws with use_emeans on
    // fp16/codec,
    //    and zero decode_block_size throws on train_encoded.
    faiss::IndexFlat q_alone(d, faiss::METRIC_L2);
    faiss::IndexIVFFlat ivf_alone(&q_alone, d, nlist);
    ivf_alone.quantizer_trains_alone = 1;
    ivf_alone.cp.use_emeans = true;
    EXPECT_THROW(
            ivf_alone.train_ex(n, encoded.data(), faiss::NumericType::Float16),
            faiss::FaissException);
    EXPECT_THROW(
            ivf_alone.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &hnsw_codec),
            faiss::FaissException);

    faiss::IndexFlat q_zero_blk(d, faiss::METRIC_L2);
    faiss::IndexIVFFlat ivf_zero_blk(&q_zero_blk, d, nlist);
    ivf_zero_blk.cp.use_emeans = true;
    ivf_zero_blk.cp.decode_block_size = 0;
    EXPECT_THROW(
            ivf_zero_blk.train_encoded(
                    n,
                    reinterpret_cast<const uint8_t*>(encoded.data()),
                    &hnsw_codec),
            faiss::FaissException);
}

TEST(Emeans, train_emeans_centroids_skips_export_and_keeps_handover) {
    constexpr int d = 8;
    constexpr int n = 4000;
    constexpr int k = 32;

    auto encoded = encode_fp16(make_training_data(n, d));
    auto rounded = decode_fp16(encoded);

    for (int max_pts : {0, 25}) { // non-subsampled and subsampled (limit = 800)
        faiss::EmeansParameters params;
        params.nepochs = 1.0;
        params.batch_size = 50; // small batches trigger closing-pass splits
        params.max_points_per_centroid = max_pts;
        params.seed = 1234;
        params.decode_block_size = 64;

        faiss::Emeans ref(d, k, params);
        ref.train(n, rounded.data());
        ASSERT_EQ(ref.assignments.size(), static_cast<size_t>(n));
        if (max_pts == 0) {
            EXPECT_GT(ref.n_splits, 0u);
        }

        // Float32
        faiss::Emeans f32(d, k, params);
        f32.assignments = {42, 43};
        faiss::emeans_detail::train_emeans_centroids(
                f32,
                n,
                reinterpret_cast<const uint8_t*>(rounded.data()),
                faiss::NumericType::Float32,
                nullptr);
        EXPECT_TRUE(f32.assignments.empty());
        expect_bitwise_eq(f32.centroids, ref.centroids);
        EXPECT_EQ(f32.n_splits, ref.n_splits);

        // Float16
        faiss::Emeans f16(d, k, params);
        f16.assignments = {42, 43};
        faiss::emeans_detail::train_emeans_centroids(
                f16,
                n,
                reinterpret_cast<const uint8_t*>(encoded.data()),
                faiss::NumericType::Float16,
                nullptr);
        EXPECT_TRUE(f16.assignments.empty());
        expect_bitwise_eq(f16.centroids, ref.centroids);
        EXPECT_EQ(f16.n_splits, ref.n_splits);

        // Encoded codec
        TrackingFp16Codec codec(d);
        faiss::Emeans enc(d, k, params);
        enc.assignments = {42, 43};
        faiss::emeans_detail::train_emeans_centroids(
                enc,
                n,
                reinterpret_cast<const uint8_t*>(encoded.data()),
                faiss::NumericType::Float32,
                &codec);
        EXPECT_TRUE(enc.assignments.empty());
        expect_bitwise_eq(enc.centroids, ref.centroids);
        EXPECT_EQ(enc.n_splits, ref.n_splits);
    }
}
