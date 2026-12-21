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
#include <memory>
#include <random>
#include <set>

#include <gtest/gtest.h>

#include <faiss/IndexFlat.h>
#include <faiss/IndexIVFFlat.h>
#include <faiss/IndexIVFFlatPanorama.h>
#include <faiss/IndexScalarQuantizer.h>
#include <faiss/clone_index.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/ClusteringHelpers.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/invlists/InvertedLists.h>
#include <faiss/utils/fp16.h>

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

TEST(IVF, clone_panorama_storage) {
    constexpr int d = 4;
    constexpr int nlist = 2;
    constexpr int nlevels = 2;
    constexpr size_t batch_size = 3;
    constexpr faiss::idx_t nb = 4;
    constexpr faiss::idx_t nq = 2;
    constexpr faiss::idx_t k = 2;
    const float centroids[] = {
            0.0f, 0.0f, 0.0f, 0.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    const float database[] = {
            1.0f,
            1.0f,
            1.0f,
            1.0f,
            2.0f,
            2.0f,
            2.0f,
            2.0f,
            11.0f,
            11.0f,
            11.0f,
            11.0f,
            12.0f,
            12.0f,
            12.0f,
            12.0f};
    const float queries[] = {
            1.0f, 1.0f, 1.0f, 1.0f, 11.0f, 11.0f, 11.0f, 11.0f};

    auto make_quantizer = [&]() {
        auto* quantizer = new faiss::IndexFlatL2(d);
        quantizer->add(nlist, centroids);
        return quantizer;
    };

    std::vector<float> reference_distances(nq * k);
    std::vector<faiss::idx_t> reference_labels(nq * k);
    std::unique_ptr<faiss::Index> panorama_clone;
    {
        auto original = std::make_unique<faiss::IndexIVFFlatPanorama>(
                make_quantizer(),
                d,
                nlist,
                nlevels,
                faiss::METRIC_L2,
                true,
                batch_size);
        original->own_fields = true;
        original->nprobe = nlist;
        ASSERT_TRUE(original->is_trained);
        original->add(nb, database);
        original->search(
                nq,
                queries,
                k,
                reference_distances.data(),
                reference_labels.data());
        panorama_clone.reset(faiss::clone_index(original.get()));
    }

    auto* cloned_panorama =
            dynamic_cast<faiss::IndexIVFFlatPanorama*>(panorama_clone.get());
    ASSERT_NE(cloned_panorama, nullptr);
    const auto* cloned_storage =
            dynamic_cast<const faiss::ArrayInvertedListsPanorama*>(
                    cloned_panorama->invlists);
    EXPECT_NE(cloned_storage, nullptr);

    std::vector<float> cloned_distances(nq * k);
    std::vector<faiss::idx_t> cloned_labels(nq * k);
    EXPECT_NO_THROW(cloned_panorama->search(
            nq, queries, k, cloned_distances.data(), cloned_labels.data()));
    EXPECT_EQ(cloned_labels, reference_labels);
    EXPECT_EQ(cloned_distances, reference_distances);
    if (cloned_storage) {
        EXPECT_EQ(cloned_storage->n_levels, nlevels);
        EXPECT_EQ(cloned_storage->pano.batch_size, batch_size);
    }

    // Keep the ordinary ArrayInvertedLists clone path covered as a control.
    std::vector<float> regular_reference_distances(nq * k);
    std::vector<faiss::idx_t> regular_reference_labels(nq * k);
    std::unique_ptr<faiss::Index> regular_clone;
    {
        auto original = std::make_unique<faiss::IndexIVFFlat>(
                make_quantizer(), d, nlist);
        original->own_fields = true;
        original->nprobe = nlist;
        ASSERT_TRUE(original->is_trained);
        original->add(nb, database);
        original->search(
                nq,
                queries,
                k,
                regular_reference_distances.data(),
                regular_reference_labels.data());
        regular_clone.reset(faiss::clone_index(original.get()));
    }

    auto* cloned_regular =
            dynamic_cast<faiss::IndexIVFFlat*>(regular_clone.get());
    ASSERT_NE(cloned_regular, nullptr);
    EXPECT_EQ(
            dynamic_cast<const faiss::ArrayInvertedListsPanorama*>(
                    cloned_regular->invlists),
            nullptr);
    EXPECT_NE(
            dynamic_cast<const faiss::ArrayInvertedLists*>(
                    cloned_regular->invlists),
            nullptr);
    std::vector<float> regular_cloned_distances(nq * k);
    std::vector<faiss::idx_t> regular_cloned_labels(nq * k);
    cloned_regular->search(
            nq,
            queries,
            k,
            regular_cloned_distances.data(),
            regular_cloned_labels.data());
    EXPECT_EQ(regular_cloned_labels, regular_reference_labels);
    EXPECT_EQ(regular_cloned_distances, regular_reference_distances);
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
