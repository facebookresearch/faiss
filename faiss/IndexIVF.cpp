/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/Emeans.h>
#include <faiss/IndexIVF.h>
#include <faiss/SuperKMeans.h>

#include <omp.h>
#include <atomic>
#include <cstdint>
#include <memory>

#include <algorithm>
#include <cinttypes>
#include <cstdio>
#include <limits>
#include <optional>
#include <vector>

#include <faiss/utils/random.h>
#include <faiss/utils/utils.h>

#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/IndexPiPNN.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/ClusteringHelpers.h>
#include <faiss/impl/CodePacker.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/ResultHandler.h>
#include <faiss/impl/expanded_scanners.h>
#include <faiss/impl/platform_macros.h>

namespace faiss {

using ScopedIds = InvertedLists::ScopedIds;
using ScopedCodes = InvertedLists::ScopedCodes;

/*****************************************
 * Level1Quantizer implementation
 ******************************************/

Level1Quantizer::Level1Quantizer(Index* quantizer_in, size_t nlist_in)
        : quantizer(quantizer_in), nlist(nlist_in) {
    // here we set a low # iterations because this is typically used
    // for large clusterings (nb this is not used for the MultiIndex,
    // for which quantizer_trains_alone = true)
    cp.niter = 10;
}

Level1Quantizer::Level1Quantizer() = default;

Level1Quantizer::~Level1Quantizer() {
    if (own_fields) {
        delete quantizer;
    }
}

namespace {

void add_hnsw_quantizer_links(
        IndexHNSW& hnsw,
        size_t n,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec,
        bool verbose) {
    const size_t samples = std::min(
            n,
            size_t(hnsw.level_0_link_samples_per_node) * size_t(hnsw.ntotal));
    const HNSWLevel0LinkStats stats = codec
            ? hnsw.add_level_0_links_from_sample_encoded(samples, x, codec)
            : hnsw.add_level_0_links_from_sample_ex(samples, x, numeric_type);
    if (verbose) {
        printf("HNSW quantizer level-0 links from %zd samples: %zd sinks found, "
               "%zd remaining, %zd links added, %zd replaced\n",
               samples,
               stats.n_sinks_found,
               stats.n_sinks_remaining,
               stats.n_links_added,
               stats.n_links_replaced);
    }
}

/** Trains `q1` on rows encoded by `codec` or, if codec is null, stored as
 * `numeric_type`. */
void train_q1_impl(
        Level1Quantizer& q1,
        size_t n,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec,
        bool verbose,
        MetricType metric_type) {
    Index* quantizer = q1.quantizer;
    const size_t nlist = q1.nlist;
    const ClusteringParameters& cp = q1.cp;
    Index* clustering_index = q1.clustering_index;

    auto add_quantizer_links = [&]() {
        auto* hnsw = dynamic_cast<IndexHNSW*>(quantizer);
        if (hnsw && hnsw->level_0_link_samples_per_node > 0) {
            add_hnsw_quantizer_links(*hnsw, n, x, numeric_type, codec, verbose);
        }
        auto* pipnn = dynamic_cast<IndexPiPNN*>(quantizer);
        if (pipnn && pipnn->link_samples_per_node > 0 && !pipnn->defer_build) {
            pipnn->add_links_from_sample(
                    std::min(n, pipnn->link_samples_per_node * nlist),
                    x,
                    numeric_type,
                    codec);
        }
    };

    // k-means on the training rows, with `assigner` as assignment index
    auto train_clustering = [&](Clustering& clus, Index& assigner) {
        if (codec) {
            clus.train_encoded(n, x, codec, assigner);
        } else {
            clus.train_ex(n, x, numeric_type, assigner);
        }
    };

    FAISS_THROW_IF_NOT_MSG(quantizer, "IVF quantizer must not be null");
    size_t d = quantizer->d;
    FAISS_THROW_IF_NOT_FMT(
            !codec || static_cast<size_t>(codec->d) == d,
            "Codec dimension %d not the same as quantizer dimension %d",
            codec ? codec->d : 0,
            int(d));

    auto train_emeans = [&]() {
        FAISS_THROW_IF_MSG(
                codec || numeric_type != Float32,
                "cp.use_emeans needs uncompressed float32 training data");
        FAISS_THROW_IF_MSG(
                cp.use_super_kmeans || clustering_index,
                "cp.use_emeans is incompatible with use_super_kmeans and a "
                "user-provided clustering_index");
        FAISS_THROW_IF_MSG(
                cp.nredo != 1 || cp.int_centroids || cp.frozen_centroids ||
                        cp.init_method != ClusteringInitMethod::RANDOM,
                "cp.use_emeans does not support nredo, int_centroids, "
                "frozen_centroids or a non-random init_method");
        EmeansParameters emeans_cp;
        emeans_cp.nepochs = cp.emeans_nepochs;
        emeans_cp.max_points_per_centroid = cp.max_points_per_centroid;
        emeans_cp.seed = detail::get_actual_rng_seed(cp.seed);
        emeans_cp.verbose = cp.verbose;
        emeans_cp.spherical = cp.spherical;
        Emeans clus(static_cast<int>(d), static_cast<int>(nlist), emeans_cp);
        clus.train(n, reinterpret_cast<const float*>(x));
        return clus.centroids;
    };

    if (quantizer->is_trained &&
        (static_cast<size_t>(quantizer->ntotal) == nlist)) {
        if (verbose) {
            printf("IVF quantizer does not need training.\n");
        }
    } else if (q1.quantizer_trains_alone == 1) {
        FAISS_THROW_IF_MSG(
                cp.use_emeans,
                "cp.use_emeans is not supported with quantizers that train "
                "alone (e.g. multi-index quantizers)");
        FAISS_THROW_IF_MSG(
                codec,
                "encoded training is not supported when the IVF quantizer "
                "trains alone");
        if (verbose) {
            printf("IVF quantizer trains alone...\n");
        }
        quantizer->verbose = verbose;
        quantizer->train_ex(n, x, numeric_type);
        FAISS_THROW_IF_NOT_MSG(
                static_cast<size_t>(quantizer->ntotal) == nlist,
                "nlist not consistent with quantizer size");
    } else if (q1.quantizer_trains_alone == 0) {
        if (verbose) {
            printf("Training level-1 quantizer on %zd vectors in %zdD\n", n, d);
        }

        FAISS_THROW_IF_MSG(
                cp.use_super_kmeans && clustering_index,
                "cp.use_super_kmeans is incompatible with a user-provided "
                "clustering_index: SuperKMeans assigns with its own index");
        FAISS_THROW_IF_MSG(
                cp.use_super_kmeans && codec,
                "SuperKMeans does not support encoded training data");
        FAISS_THROW_IF_MSG(
                (cp.use_super_kmeans || cp.use_emeans) &&
                        !(metric_type == METRIC_L2 ||
                          (metric_type == METRIC_INNER_PRODUCT &&
                           cp.spherical)),
                "SuperKMeans and e-means require L2 or spherical "
                "inner-product clustering");

        quantizer->reset();
        if (cp.use_emeans) {
            quantizer->add(nlist, train_emeans().data());
        } else if (cp.use_super_kmeans) {
            SuperKMeansParameters super_cp;
            static_cast<ClusteringParameters&>(super_cp) = cp;
            SuperKMeans clus(
                    static_cast<int>(d), static_cast<int>(nlist), super_cp);
            clus.train_ex(n, x, numeric_type);
            quantizer->add(nlist, clus.centroids.data());
        } else {
            Clustering clus(static_cast<int>(d), static_cast<int>(nlist), cp);
            if (clustering_index) {
                train_clustering(clus, *clustering_index);
                quantizer->add(nlist, clus.centroids.data());
            } else {
                train_clustering(clus, *quantizer);
            }
        }
        quantizer->is_trained = true;
        add_quantizer_links();
    } else if (q1.quantizer_trains_alone == 2) {
        if (verbose) {
            printf("Training L2 quantizer on %zd vectors in %zdD%s\n",
                   n,
                   d,
                   clustering_index ? "(user provided index)" : "");
        }
        // also accept spherical centroids because in that case
        // L2 and IP are equivalent
        FAISS_THROW_IF_NOT(
                metric_type == METRIC_L2 ||
                (metric_type == METRIC_INNER_PRODUCT && cp.spherical));

        Clustering clus(static_cast<int>(d), static_cast<int>(nlist), cp);
        if (cp.use_emeans) {
            clus.centroids = train_emeans();
        } else if (!clustering_index) {
            IndexFlatL2 assigner(d);
            train_clustering(clus, assigner);
        } else {
            train_clustering(clus, *clustering_index);
        }
        if (verbose) {
            printf("Adding centroids to quantizer\n");
        }
        if (!quantizer->is_trained) {
            if (verbose) {
                printf("But training it first on centroids table...\n");
            }
            quantizer->train(nlist, clus.centroids.data());
        }
        quantizer->add(nlist, clus.centroids.data());
        add_quantizer_links();
    }
}

} // namespace

void Level1Quantizer::train_q1(
        size_t n,
        const float* x,
        bool verbose,
        MetricType metric_type) {
    train_q1_ex(n, x, NumericType::Float32, verbose, metric_type);
}

void Level1Quantizer::train_q1_ex(
        size_t n,
        const void* x,
        NumericType numeric_type,
        bool verbose,
        MetricType metric_type) {
    train_q1_impl(
            *this,
            n,
            static_cast<const uint8_t*>(x),
            numeric_type,
            nullptr,
            verbose,
            metric_type);
}

void Level1Quantizer::train_q1_encoded(
        size_t n,
        const uint8_t* x,
        const Index* codec,
        bool verbose,
        MetricType metric_type) {
    train_q1_impl(
            *this, n, x, NumericType::Float32, codec, verbose, metric_type);
}

size_t Level1Quantizer::coarse_code_size() const {
    size_t nl = nlist - 1;
    size_t nbyte = 0;
    while (nl > 0) {
        nbyte++;
        nl >>= 8;
    }
    return nbyte;
}

void Level1Quantizer::encode_listno(idx_t list_no, uint8_t* code) const {
    // little endian
    size_t nl = nlist - 1;
    while (nl > 0) {
        *code++ = list_no & 0xff;
        list_no >>= 8;
        nl >>= 8;
    }
}

idx_t Level1Quantizer::decode_listno(const uint8_t* code) const {
    size_t nl = nlist - 1;
    int64_t list_no = 0;
    int nbit = 0;
    while (nl > 0) {
        list_no |= int64_t(*code++) << nbit;
        nbit += 8;
        nl >>= 8;
    }
    FAISS_THROW_IF_NOT(list_no >= 0 && static_cast<size_t>(list_no) < nlist);
    return list_no;
}

/*****************************************
 * IndexIVF implementation
 ******************************************/

IndexIVF::IndexIVF(
        Index* quantizer_in,
        size_t d_in,
        size_t nlist_in,
        size_t code_size_in,
        MetricType metric,
        bool own_invlists_in)
        : Index(d_in, metric),
          IndexIVFInterface(quantizer_in, nlist_in),
          invlists(
                  own_invlists_in
                          ? new ArrayInvertedLists(nlist_in, code_size_in)
                          : nullptr),
          own_invlists(own_invlists_in),
          code_size(code_size_in) {
    FAISS_THROW_IF_NOT(static_cast<int>(d_in) == quantizer_in->d);
    is_trained = quantizer_in->is_trained &&
            (static_cast<size_t>(quantizer_in->ntotal) == nlist_in);
    // Spherical by default if the metric is inner_product
    if (metric_type == METRIC_INNER_PRODUCT) {
        cp.spherical = true;
    }
}

IndexIVF::IndexIVF() = default;

void IndexIVF::add(idx_t n, const float* x) {
    add_with_ids(n, x, nullptr);
}

void IndexIVF::add_with_ids(idx_t n, const float* x, const idx_t* xids) {
    FAISS_THROW_IF_NOT_MSG(quantizer, "IVF quantizer must not be null");
    FAISS_THROW_IF_NOT_MSG(invlists, "IVF index has no inverted lists");
    std::unique_ptr<idx_t[]> coarse_idx(new idx_t[n]);
    quantizer->assign(n, x, coarse_idx.get());
    add_core(n, x, xids, coarse_idx.get());
}

void IndexIVF::add_sa_codes(idx_t n, const uint8_t* codes, const idx_t* xids) {
    size_t coarse_size = coarse_code_size();
    DirectMapAdd dm_adder(direct_map, n, xids);

    for (idx_t i = 0; i < n; i++) {
        const uint8_t* code = codes + (code_size + coarse_size) * i;
        idx_t list_no = decode_listno(code);
        idx_t id = xids ? xids[i] : ntotal + i;
        size_t ofs = invlists->add_entry(list_no, id, code + coarse_size);
        dm_adder.add(i, list_no, ofs);
    }
    ntotal += n;
}

void IndexIVF::add_core(
        idx_t n,
        const float* x,
        const idx_t* xids,
        const idx_t* coarse_idx,
        void* inverted_list_context) {
    // do some blocking to avoid excessive allocs
    idx_t bs = 65536;
    if (n > bs) {
        for (idx_t i0 = 0; i0 < n; i0 += bs) {
            idx_t i1 = std::min(n, i0 + bs);
            if (verbose) {
                printf("   IndexIVF::add_with_ids %" PRId64 ":%" PRId64 "\n",
                       i0,
                       i1);
            }
            add_core(
                    i1 - i0,
                    x + i0 * d,
                    xids ? xids + i0 : nullptr,
                    coarse_idx + i0,
                    inverted_list_context);
        }
        return;
    }
    FAISS_THROW_IF_NOT(coarse_idx);
    FAISS_THROW_IF_NOT(is_trained);
    direct_map.check_can_add(xids);

    size_t nadd = 0, nminus1 = 0;

    for (idx_t i = 0; i < n; i++) {
        if (coarse_idx[i] < 0) {
            nminus1++;
        }
    }

    std::unique_ptr<uint8_t[]> flat_codes(new uint8_t[n * code_size]);
    encode_vectors(n, x, coarse_idx, flat_codes.get());

    DirectMapAdd dm_adder(direct_map, n, xids);

#pragma omp parallel reduction(+ : nadd)
    {
        int nt = omp_get_num_threads();
        int rank = omp_get_thread_num();

        // each thread takes care of a subset of lists
        for (idx_t i = 0; i < n; i++) {
            idx_t list_no = coarse_idx[i];
            if (list_no >= 0 && list_no % nt == rank) {
                idx_t id = xids ? xids[i] : ntotal + i;
                size_t ofs = invlists->add_entry(
                        list_no,
                        id,
                        flat_codes.get() + i * code_size,
                        inverted_list_context);

                dm_adder.add(i, list_no, ofs);

                nadd++;
            } else if (rank == 0 && list_no == -1) {
                dm_adder.add(i, -1, 0);
            }
        }
    }

    if (verbose) {
        printf("    added %zd / %" PRId64 " vectors (%zd -1s)\n",
               nadd,
               n,
               nminus1);
    }

    ntotal += n;
}

void IndexIVF::make_direct_map(bool b) {
    if (b) {
        direct_map.set_type(DirectMap::Array, invlists, ntotal);
    } else {
        direct_map.set_type(DirectMap::NoMap, invlists, ntotal);
    }
}

void IndexIVF::set_direct_map_type(DirectMap::Type type) {
    direct_map.set_type(type, invlists, ntotal);
}

/** It is a sad fact of software that a conceptually simple function like this
 * becomes very complex when you factor in several ways of parallelizing +
 * interrupt/error handling + collecting stats + min/max collection. The
 * codepath that is used 95% of time is the one for parallel_mode = 0 */
void IndexIVF::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params_in) const {
    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_NOT_MSG(quantizer, "IVF quantizer must not be null");
    FAISS_THROW_IF_NOT_MSG(is_trained, "IVF index is not trained");
    FAISS_THROW_IF_NOT_MSG(invlists, "IVF index has no inverted lists");
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(params, "IndexIVF params have incorrect type");
    }
    const size_t cur_nprobe =
            std::min(nlist, params ? params->nprobe : this->nprobe);
    FAISS_THROW_IF_NOT(cur_nprobe > 0);

    // search function for a subset of queries
    auto sub_search_func = [this, k, cur_nprobe, params](
                                   idx_t sub_n,
                                   const float* sub_x,
                                   float* sub_distances,
                                   idx_t* sub_labels,
                                   IndexIVFStats* ivf_stats) {
        std::unique_ptr<idx_t[]> idx(new idx_t[sub_n * cur_nprobe]);
        std::unique_ptr<float[]> coarse_dis(new float[sub_n * cur_nprobe]);

        double t0 = getmillisecs();
        quantizer->search(
                sub_n,
                sub_x,
                cur_nprobe,
                coarse_dis.get(),
                idx.get(),
                params ? params->quantizer_params : nullptr);

        double t1 = getmillisecs();
        invlists->prefetch_lists(
                idx.get(), static_cast<int>(sub_n * cur_nprobe));

        search_preassigned(
                sub_n,
                sub_x,
                k,
                idx.get(),
                coarse_dis.get(),
                sub_distances,
                sub_labels,
                false,
                params,
                ivf_stats);
        double t2 = getmillisecs();
        ivf_stats->quantization_time += t1 - t0;
        ivf_stats->search_time += t2 - t0;
    };

    if ((parallel_mode & ~PARALLEL_MODE_NO_HEAP_INIT) == 0) {
        int nt = std::min(omp_get_max_threads(), int(n));
        std::vector<IndexIVFStats> stats(nt);
        std::exception_ptr ex;

#pragma omp parallel for if (nt > 1)
        for (idx_t slice = 0; slice < nt; slice++) {
            try {
                idx_t i0 = n * slice / nt;
                idx_t i1 = n * (slice + 1) / nt;
                if (i1 > i0) {
                    sub_search_func(
                            i1 - i0,
                            x + i0 * d,
                            distances + i0 * k,
                            labels + i0 * k,
                            &stats[slice]);
                }
            } catch (...) {
                omp_capture_exception(ex);
            }
        }

        omp_rethrow_if_exception(ex);

        // collect stats
        IndexIVFStats search_stats;
        for (idx_t slice = 0; slice < nt; slice++) {
            search_stats.add(stats[slice]);
        }
        indexIVF_stats.add(search_stats);
    } else {
        // handle parallelization at level below (or don't run in parallel at
        // all)
        IndexIVFStats search_stats;
        sub_search_func(n, x, distances, labels, &search_stats);
        indexIVF_stats.add(search_stats);
    }
}

namespace {

// One-query reservoir for search_preassigned. capacity is 2 * k rounded up
// to a multiple of 16, as in ReservoirBlockResultHandler. The extracted
// top-k is ReservoirTopN::to_result, so ties match the flat reservoir.
struct IVFReservoir {
    virtual ~IVFReservoir() {}
    virtual ResultHandler& handler() = 0;
    virtual void reset(float threshold) = 0;
    virtual void to_result(float* dis, idx_t* ids) = 0;
    virtual void merge_into_heap(float* heap_dis, idx_t* heap_ids) = 0;
    virtual float neutral() const = 0;
};

template <class C>
struct IVFReservoirImpl : IVFReservoir {
    size_t k;
    size_t capacity;
    std::vector<float> vals;
    std::vector<idx_t> ids;
    ReservoirTopN<C> topn;

    explicit IVFReservoirImpl(size_t k_in)
            : k(k_in),
              capacity((2 * k_in + 15) & ~15),
              vals(capacity),
              ids(capacity),
              topn(k_in, capacity, vals.data(), ids.data()) {
        FAISS_THROW_IF_NOT(k_in < capacity);
    }

    ResultHandler& handler() override {
        return topn;
    }

    void reset(float threshold) override {
        topn.i = 0;
        topn.threshold = threshold;
    }

    void to_result(float* dis, idx_t* ids_out) override {
        topn.to_result(dis, ids_out);
    }

    void merge_into_heap(float* heap_dis, idx_t* heap_ids) override {
        if (topn.i == 0) {
            return;
        }
        if (topn.i > k) {
            topn.shrink();
        }
        heap_addn<C>(k, heap_dis, heap_ids, topn.vals, topn.ids, topn.i);
    }

    float neutral() const override {
        return C::neutral();
    }
};

std::unique_ptr<IVFReservoir> make_ivf_reservoir(bool similarity, size_t k) {
    if (similarity) {
        return std::make_unique<IVFReservoirImpl<CMin<float, idx_t>>>(k);
    } else {
        return std::make_unique<IVFReservoirImpl<CMax<float, idx_t>>>(k);
    }
}

} // namespace

void IndexIVF::search_preassigned(
        idx_t n,
        const float* x,
        idx_t k,
        const idx_t* keys,
        const float* coarse_dis,
        float* distances,
        idx_t* labels,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* ivf_stats) const {
    FAISS_THROW_IF_NOT(k > 0);
    FAISS_THROW_IF_NOT_MSG(is_trained, "IVF index is not trained");
    FAISS_THROW_IF_NOT_MSG(invlists, "IVF index has no inverted lists");

    idx_t cur_nprobe = params ? params->nprobe : this->nprobe;
    cur_nprobe = std::min((idx_t)nlist, cur_nprobe);
    FAISS_THROW_IF_NOT(cur_nprobe > 0);

    const idx_t unlimited_list_size = std::numeric_limits<idx_t>::max();
    idx_t cur_max_codes = params ? params->max_codes : this->max_codes;
    const bool ensure_topk_full = params ? params->ensure_topk_full : false;

    IDSelector* sel = params ? params->sel : nullptr;
    FAISS_THROW_IF_NOT_MSG(
            !(sel && store_pairs),
            "selector and store_pairs cannot be combined");

    const IDSelectorRange* selr = dynamic_cast<const IDSelectorRange*>(sel);
    if (selr) {
        // The sorted-range shortcut bounds a section of an array-backed list,
        // so an iterable list has to keep the selector and filter per entry.
        if (selr->assume_sorted && !invlists->use_iterator) {
            sel = nullptr; // use special IDSelectorRange processing
        } else {
            selr = nullptr; // use generic processing
        }
    }

    FAISS_THROW_IF_NOT_MSG(
            !invlists->use_iterator ||
                    (cur_max_codes == 0 && store_pairs == false),
            "iterable inverted lists don't support max_codes and store_pairs");

    size_t nlistv = 0, ndis = 0, nheap = 0;

    using HeapForIP = CMin<float, idx_t>;
    using HeapForL2 = CMax<float, idx_t>;

    std::exception_ptr ex;
    std::atomic<bool> interrupt{false};

    int pmode = this->parallel_mode & ~PARALLEL_MODE_NO_HEAP_INIT;
    bool do_heap_init = !(this->parallel_mode & PARALLEL_MODE_NO_HEAP_INIT);

    FAISS_THROW_IF_NOT_MSG(
            cur_max_codes == 0 || pmode == 0 || pmode == 3,
            "max_codes supported only for parallel_mode = 0 or 3");

    FAISS_THROW_IF_NOT_MSG(
            !ensure_topk_full || pmode == 0 || pmode == 3,
            "ensure_topk_full supported only for parallel_mode = 0 or 3");

    if (cur_max_codes == 0) {
        cur_max_codes = unlimited_list_size;
    }
    // Budget used by the probe loop below. ensure_topk_full makes a small
    // max_codes budget large enough to give k post-filter candidates a chance.
    idx_t effective_max_codes =
            ensure_topk_full ? std::max(cur_max_codes, k) : cur_max_codes;

    [[maybe_unused]] bool do_parallel = omp_get_max_threads() >= 2 &&
            (pmode == 0           ? false
                     : pmode == 3 ? n > 1
                     : pmode == 1 ? cur_nprobe > 1
                                  : cur_nprobe * n > 1);

    void* inverted_list_context =
            params ? params->inverted_list_context : nullptr;

    // Same cutoff as flat search (distance_compute_min_k_reservoir).
    // Iterable lists stay on the heap so on_heap_changed sees one evicted
    // id. parallel_mode 1/2 + NO_HEAP_INIT keeps the per-list heap.
    const bool use_reservoir = (do_heap_init || pmode == 0 || pmode == 3) &&
            !invlists->use_iterator && k > 1 &&
            static_cast<size_t>(k) >=
                    static_cast<size_t>(distance_compute_min_k_reservoir);

#pragma omp parallel if (do_parallel) reduction(+ : nlistv, ndis, nheap)
    {
        // C++ exceptions that escape an OpenMP parallel region without being
        // caught inside it call std::terminate — they cannot propagate across
        // thread boundaries.  The outer try/catch covers per-thread setup
        // (scanner creation, set_query); the inner try/catch in scan_one_list
        // covers per-list operations.  Both set interrupt=true to stop further
        // work and re-throw after the parallel region exits.
        try {
            std::unique_ptr<InvertedListScanner> scanner(
                    get_InvertedListScanner(store_pairs, sel, params));
            // max_codes counts codes passing the selector, so test it first.
            scanner->sel_after_distance = params &&
                    params->sel_after_distance &&
                    cur_max_codes == unlimited_list_size;

            // one reservoir per thread; IP and L2 share the loops below
            std::unique_ptr<IVFReservoir> reservoir;
            if (use_reservoir) {
                reservoir = make_ivf_reservoir(
                        is_similarity_metric(metric_type),
                        static_cast<size_t>(k));
            }

            /*****************************************************
             * Depending on parallel_mode, there are two possible ways
             * to organize the search. Here we define local functions
             * that are in common between the two
             ******************************************************/

            // initialize + reorder a result heap

            auto init_result = [&](float* simi, idx_t* idxi) {
                if (!do_heap_init) {
                    return;
                }
                if (is_similarity_metric(metric_type)) {
                    heap_heapify<HeapForIP>(k, simi, idxi);
                } else {
                    heap_heapify<HeapForL2>(k, simi, idxi);
                }
            };

            auto add_local_results = [&](const float* local_dis,
                                         const idx_t* local_idx,
                                         float* simi,
                                         idx_t* idxi) {
                if (is_similarity_metric(metric_type)) {
                    heap_addn<HeapForIP>(
                            k, simi, idxi, local_dis, local_idx, k);
                } else {
                    heap_addn<HeapForL2>(
                            k, simi, idxi, local_dis, local_idx, k);
                }
            };

            auto reorder_result = [&](float* simi, idx_t* idxi) {
                if (!do_heap_init) {
                    return;
                }
                if (is_similarity_metric(metric_type)) {
                    heap_reorder<HeapForIP>(k, simi, idxi);
                } else {
                    heap_reorder<HeapForL2>(k, simi, idxi);
                }
            };

            // single list scan using the current scanner (with query
            // set properly) and storing results in simi and idxi
            auto scan_one_list = [&](idx_t key,
                                     float coarse_dis_i,
                                     float* simi,
                                     idx_t* idxi,
                                     idx_t list_size_max) {
                if (key < 0) {
                    // not enough centroids for multiprobe
                    return (size_t)0;
                }
                FAISS_THROW_IF_NOT_FMT(
                        key < (idx_t)nlist,
                        "Invalid key=%" PRId64 " nlist=%zd\n",
                        key,
                        nlist);

                // don't waste time on empty lists
                if (invlists->is_empty(key, inverted_list_context)) {
                    return (size_t)0;
                }

                nlistv++;
                if (invlists->use_iterator) {
                    FAISS_THROW_IF_NOT_MSG(
                            !reservoir,
                            "iterable inverted lists don't support the "
                            "reservoir");
                    scanner->set_list(key, coarse_dis_i);
                    size_t list_size = 0;
                    std::unique_ptr<InvertedListsIterator> it(
                            invlists->get_iterator(key, inverted_list_context));

                    nheap += scanner->iterate_codes(
                            it.get(), simi, idxi, k, list_size);

                    return list_size;
                } else {
                    size_t list_size = invlists->list_size(key);
                    if (list_size > static_cast<size_t>(list_size_max)) {
                        list_size = static_cast<size_t>(list_size_max);
                    }

                    std::optional<InvertedLists::ScopedIds> sids;
                    const idx_t* ids = nullptr;
                    if (!store_pairs) {
                        sids.emplace(invlists, key);
                        ids = sids->get();
                    }

                    size_t jmin = 0;
                    if (selr) { // IDSelectorRange
                        // restrict search to a section of the inverted list
                        size_t jmax;
                        selr->find_sorted_ids_bounds(
                                list_size, ids, &jmin, &jmax);
                        list_size = jmax - jmin;
                        if (list_size == 0) {
                            return (size_t)0;
                        }
                        ids += jmin;
                    }

                    scanner->set_list(key, coarse_dis_i);
                    InvertedLists::ScopedCodes scodes(invlists, key);
                    const uint8_t* codes = scodes.get() + jmin * code_size;

                    size_t old_scan_cnt = 0;
                    size_t old_heap_updates = 0;
                    if (reservoir) {
                        ResultHandler& handler = reservoir->handler();
                        old_scan_cnt = handler.stats.scan_cnt;
                        old_heap_updates = handler.stats.nheap_updates;
                        scanner->scan_codes(list_size, codes, ids, handler);
                        nheap += handler.stats.nheap_updates - old_heap_updates;
                        return handler.stats.scan_cnt - old_scan_cnt;
                    }
                    if (is_similarity_metric(metric_type)) {
                        HeapResultHandler<HeapForIP, false> handler(
                                k, simi, idxi);
                        old_scan_cnt = handler.stats.scan_cnt;
                        old_heap_updates = handler.stats.nheap_updates;
                        scanner->scan_codes(list_size, codes, ids, handler);
                        nheap += handler.stats.nheap_updates - old_heap_updates;
                        return handler.stats.scan_cnt - old_scan_cnt;
                    } else {
                        HeapResultHandler<HeapForL2, false> handler(
                                k, simi, idxi);
                        old_scan_cnt = handler.stats.scan_cnt;
                        old_heap_updates = handler.stats.nheap_updates;
                        scanner->scan_codes(list_size, codes, ids, handler);
                        nheap += handler.stats.nheap_updates - old_heap_updates;
                        return handler.stats.scan_cnt - old_scan_cnt;
                    }
                }
            };

            /****************************************************
             * Actual loops, depending on parallel_mode
             ****************************************************/

            if (pmode == 0 || pmode == 3) {
#pragma omp for
                for (idx_t i = 0; i < n; i++) {
                    if (interrupt.load(std::memory_order_relaxed)) {
                        continue;
                    }
                    try {
                        // loop over queries
                        scanner->set_query(x + i * d);
                        float* simi = distances + i * k;
                        idx_t* idxi = labels + i * k;

                        if (reservoir) {
                            // NO_HEAP_INIT: simi[0] is the worst distance
                            // already stored in the caller heap.
                            float threshold = do_heap_init
                                    ? reservoir->neutral()
                                    : simi[0];
                            reservoir->reset(threshold);
                        } else {
                            init_result(simi, idxi);
                        }

                        idx_t nscan = 0;

                        // loop over probes
                        for (idx_t ik = 0; ik < cur_nprobe; ik++) {
                            // For soft budgets, scan whole lists so
                            // IDSelector-filtered rows do not consume the
                            // remaining code budget.
                            const idx_t list_size_max = ensure_topk_full
                                    ? unlimited_list_size
                                    : effective_max_codes - nscan;
                            nscan += scan_one_list(
                                    keys[i * cur_nprobe + ik],
                                    coarse_dis[i * cur_nprobe + ik],
                                    simi,
                                    idxi,
                                    list_size_max);

                            // Early-stop check: apply max_codes after each
                            // list. nscan is the number of distances
                            // actually computed.
                            if (nscan >= effective_max_codes) {
                                break;
                            }
                        }

                        ndis += nscan;
                        if (reservoir) {
                            if (do_heap_init) {
                                reservoir->to_result(simi, idxi);
                            } else {
                                reservoir->merge_into_heap(simi, idxi);
                            }
                        } else {
                            reorder_result(simi, idxi);
                        }

                        InterruptCallback::check();
                    } catch (...) {
                        omp_capture_exception(ex, [&] { interrupt = true; });
                    }
                } // parallel for
            } else if (pmode == 1) {
                std::vector<idx_t> local_idx(k);
                std::vector<float> local_dis(k);

                for (idx_t i = 0; i < n; i++) {
                    scanner->set_query(x + i * d);
                    if (reservoir) {
                        reservoir->reset(reservoir->neutral());
                    } else {
                        init_result(local_dis.data(), local_idx.data());
                    }

#pragma omp for schedule(FAISS_OMP_DYNAMIC)
                    for (idx_t ik = 0; ik < cur_nprobe; ik++) {
                        try {
                            ndis += scan_one_list(
                                    keys[i * cur_nprobe + ik],
                                    coarse_dis[i * cur_nprobe + ik],
                                    local_dis.data(),
                                    local_idx.data(),
                                    unlimited_list_size);

                            // can't do the test on max_codes
                        } catch (...) {
                            omp_capture_exception(
                                    ex, [&] { interrupt = true; });
                        }
                    }
                    // merge thread-local results

                    float* simi = distances + i * k;
                    idx_t* idxi = labels + i * k;
#pragma omp single
                    init_result(simi, idxi);

#pragma omp barrier
#pragma omp critical
                    {
                        if (reservoir) {
                            reservoir->merge_into_heap(simi, idxi);
                        } else {
                            add_local_results(
                                    local_dis.data(),
                                    local_idx.data(),
                                    simi,
                                    idxi);
                        }
                    }
#pragma omp barrier
#pragma omp single
                    reorder_result(simi, idxi);
                }
            } else if (pmode == 2) {
                std::vector<idx_t> local_idx(k);
                std::vector<float> local_dis(k);

#pragma omp single
                for (int64_t i = 0; i < n; i++) {
                    init_result(distances + i * k, labels + i * k);
                }

#pragma omp for schedule(FAISS_OMP_DYNAMIC)
                for (int64_t ij = 0; ij < n * cur_nprobe; ij++) {
                    try {
                        size_t i = ij / cur_nprobe;

                        scanner->set_query(x + i * d);
                        if (reservoir) {
                            reservoir->reset(reservoir->neutral());
                        } else {
                            init_result(local_dis.data(), local_idx.data());
                        }
                        ndis += scan_one_list(
                                keys[ij],
                                coarse_dis[ij],
                                local_dis.data(),
                                local_idx.data(),
                                unlimited_list_size);
#pragma omp critical
                        {
                            if (reservoir) {
                                reservoir->merge_into_heap(
                                        distances + i * k, labels + i * k);
                            } else {
                                add_local_results(
                                        local_dis.data(),
                                        local_idx.data(),
                                        distances + i * k,
                                        labels + i * k);
                            }
                        }
                    } catch (...) {
                        omp_capture_exception(ex, [&] { interrupt = true; });
                    }
                }
#pragma omp single
                for (int64_t i = 0; i < n; i++) {
                    reorder_result(distances + i * k, labels + i * k);
                }
            } else {
                FAISS_THROW_FMT("parallel_mode %d not supported\n", pmode);
            }
        } catch (...) {
            omp_capture_exception(ex, [&] { interrupt = true; });
        }
    } // parallel section

    omp_rethrow_if_exception(ex);

    add_search_stats(n, nlistv, ndis, nheap, ivf_stats);
}

void IndexIVF::range_search(
        idx_t nx,
        const float* x,
        float radius,
        RangeSearchResult* result,
        const SearchParameters* params_in) const {
    FAISS_THROW_IF_NOT_MSG(quantizer, "IVF quantizer must not be null");
    FAISS_THROW_IF_NOT_MSG(is_trained, "IVF index is not trained");
    const IVFSearchParameters* params = nullptr;
    const SearchParameters* quantizer_params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(params, "IndexIVF params have incorrect type");
        quantizer_params = params->quantizer_params;
    }
    const size_t cur_nprobe =
            std::min(nlist, params ? params->nprobe : this->nprobe);
    std::unique_ptr<idx_t[]> keys(new idx_t[nx * cur_nprobe]);
    std::unique_ptr<float[]> coarse_dis(new float[nx * cur_nprobe]);

    double t0 = getmillisecs();
    quantizer->search(
            nx, x, cur_nprobe, coarse_dis.get(), keys.get(), quantizer_params);
    double quantization_time = getmillisecs() - t0;

    t0 = getmillisecs();
    invlists->prefetch_lists(keys.get(), static_cast<int>(nx * cur_nprobe));

    range_search_preassigned(
            nx, x, radius, keys.get(), coarse_dis.get(), result, false, params);

    add_search_times(quantization_time, getmillisecs() - t0);
}

void IndexIVF::range_search_preassigned(
        idx_t nx,
        const float* x,
        float radius,
        const idx_t* keys,
        const float* coarse_dis,
        RangeSearchResult* result,
        bool store_pairs,
        const IVFSearchParameters* params,
        IndexIVFStats* stats) const {
    FAISS_THROW_IF_NOT_MSG(is_trained, "IVF index is not trained");
    idx_t cur_nprobe = params ? params->nprobe : this->nprobe;
    cur_nprobe = std::min((idx_t)nlist, cur_nprobe);
    FAISS_THROW_IF_NOT(cur_nprobe > 0);

    idx_t cur_max_codes = params ? params->max_codes : this->max_codes;
    // Range-search early-stop budget. 0 disables the empty-bucket stop.
    const size_t max_empty_result_buckets =
            params ? params->max_empty_result_buckets : 0;
    IDSelector* sel = params ? params->sel : nullptr;

    FAISS_THROW_IF_NOT_MSG(
            !invlists->use_iterator ||
                    (cur_max_codes == 0 && store_pairs == false),
            "iterable inverted lists don't support max_codes and store_pairs");

    FAISS_THROW_IF_NOT_MSG(
            max_empty_result_buckets == 0 || parallel_mode == 0,
            "max_empty_result_buckets supported only for parallel_mode = 0");

    size_t nlistv = 0, ndis = 0;

    std::exception_ptr ex;

    std::vector<RangeSearchPartialResult*> all_pres(omp_get_max_threads());

    int pmode = this->parallel_mode & ~PARALLEL_MODE_NO_HEAP_INIT;
    // don't start parallel section if single query
    [[maybe_unused]] bool do_parallel = omp_get_max_threads() >= 2 &&
            (pmode == 3           ? false
                     : pmode == 0 ? nx > 1
                     : pmode == 1 ? cur_nprobe > 1
                                  : cur_nprobe * nx > 1);

    void* inverted_list_context =
            params ? params->inverted_list_context : nullptr;

#pragma omp parallel if (do_parallel) reduction(+ : nlistv, ndis)
    {
        try {
            RangeSearchPartialResult pres(result);
            std::unique_ptr<InvertedListScanner> scanner(
                    get_InvertedListScanner(store_pairs, sel, params));
            FAISS_THROW_IF_NOT(scanner.get());
            all_pres[omp_get_thread_num()] = &pres;

            // prepare the list scanning function

            auto scan_list_func = [&](size_t i,
                                      size_t ik,
                                      RangeQueryResult& qres) {
                idx_t key = keys[i * cur_nprobe + ik]; /* select the list */
                if (key < 0) {
                    return;
                }

                FAISS_THROW_IF_NOT_FMT(
                        key < (idx_t)nlist,
                        "Invalid key=%" PRId64 " at ik=%zd nlist=%zd\n",
                        key,
                        ik,
                        nlist);

                if (invlists->is_empty(key, inverted_list_context)) {
                    return;
                }

                scanner->set_list(key, coarse_dis[i * cur_nprobe + ik]);
                const size_t scan_cnt0 = qres.stats.scan_cnt;
                if (invlists->use_iterator) {
                    size_t list_size = 0;
                    std::unique_ptr<InvertedListsIterator> it(
                            invlists->get_iterator(key, inverted_list_context));

                    scanner->iterate_codes_range(
                            it.get(), radius, qres, list_size);
                    qres.stats.scan_cnt += list_size;
                } else {
                    InvertedLists::ScopedCodes scodes(invlists, key);
                    InvertedLists::ScopedIds ids(invlists, key);
                    size_t list_size = invlists->list_size(key);

                    scanner->scan_codes_range(
                            list_size, scodes.get(), ids.get(), radius, qres);
                }
                nlistv++;
                ndis += qres.stats.scan_cnt - scan_cnt0;
            };

            if (parallel_mode == 0) {
#pragma omp for
                for (idx_t i = 0; i < nx; i++) {
                    try {
                        scanner->set_query(x + i * d);
                        RangeQueryResult& qres = pres.new_result(i);

                        // Stop after enough consecutive probes add no range
                        // results. A hit resets the counter.
                        size_t prev_nres = qres.nres;
                        size_t ndup = 0;
                        for (idx_t ik = 0; ik < cur_nprobe; ik++) {
                            scan_list_func(i, ik, qres);
                            if (max_empty_result_buckets > 0) {
                                // Early-stop check: stop range search after
                                // enough consecutive empty probes.
                                ndup = (qres.nres == prev_nres) ? ndup + 1 : 0;
                                if (ndup >= max_empty_result_buckets) {
                                    break;
                                }
                                prev_nres = qres.nres;
                            }
                        }
                    } catch (...) {
                        omp_capture_exception(ex);
                    }
                }

            } else if (parallel_mode == 1) {
                for (idx_t i = 0; i < nx; i++) {
                    scanner->set_query(x + i * d);

                    RangeQueryResult& qres = pres.new_result(i);

#pragma omp for schedule(FAISS_OMP_DYNAMIC)
                    for (int64_t ik = 0; ik < cur_nprobe; ik++) {
                        try {
                            scan_list_func(i, ik, qres);
                        } catch (...) {
                            omp_capture_exception(ex);
                        }
                    }
                }
            } else if (parallel_mode == 2) {
                RangeQueryResult* qres = nullptr;

#pragma omp for schedule(FAISS_OMP_DYNAMIC)
                for (idx_t iik = 0; iik < nx * (idx_t)cur_nprobe; iik++) {
                    try {
                        idx_t i = iik / (idx_t)cur_nprobe;
                        idx_t ik = iik % (idx_t)cur_nprobe;
                        if (qres == nullptr || qres->qno != i) {
                            qres = &pres.new_result(i);
                            scanner->set_query(x + i * d);
                        }
                        scan_list_func(i, ik, *qres);
                    } catch (...) {
                        omp_capture_exception(ex);
                    }
                }
            } else {
                FAISS_THROW_FMT(
                        "parallel_mode %d not supported\n", parallel_mode);
            }
            if (parallel_mode == 0) {
                pres.finalize();
            } else {
#pragma omp barrier
#pragma omp single
                RangeSearchPartialResult::merge(all_pres, false);
#pragma omp barrier
            }
        } catch (...) {
            omp_capture_exception(ex);
        }
    }

    omp_rethrow_if_exception(ex);

    add_search_stats(nx, nlistv, ndis, 0, stats);
}

void IndexIVF::search1(
        const float* x,
        ResultHandler& handler,
        SearchParameters* params_in) const {
    const IVFSearchParameters* params = nullptr;
    const SearchParameters* quantizer_params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(params, "IndexIVF params have incorrect type");
        quantizer_params = params->quantizer_params;
    }
    const size_t cur_nprobe =
            std::min(nlist, params ? params->nprobe : this->nprobe);
    size_t nx = 1;
    std::unique_ptr<idx_t[]> keys(new idx_t[nx * cur_nprobe]);
    std::unique_ptr<float[]> coarse_dis(new float[nx * cur_nprobe]);

    double t0 = getmillisecs();
    quantizer->search(
            nx, x, cur_nprobe, coarse_dis.get(), keys.get(), quantizer_params);
    double quantization_time = getmillisecs() - t0;

    t0 = getmillisecs();
    invlists->prefetch_lists(keys.get(), static_cast<int>(nx * cur_nprobe));

    std::unique_ptr<InvertedListScanner> scanner(
            get_InvertedListScanner(false, nullptr, params));
    scanner->set_query(x);

    for (size_t i = 0; i < cur_nprobe; i++) {
        idx_t key = keys[i];
        FAISS_THROW_IF_NOT_FMT(
                key < (idx_t)nlist,
                "Invalid key=%" PRId64 " nlist=%zd\n",
                key,
                nlist);
        if (key < 0 || invlists->is_empty(key)) {
            continue;
        }

        scanner->set_list(key, coarse_dis[i]);
        InvertedLists::ScopedCodes scodes(invlists, key);
        InvertedLists::ScopedIds ids(invlists, key);
        size_t list_size = invlists->list_size(key);

        scanner->scan_codes(list_size, scodes.get(), ids.get(), handler);
    }

    add_search_times(quantization_time, getmillisecs() - t0);
}

InvertedListScanner* IndexIVF::get_InvertedListScanner(
        bool /*store_pairs*/,
        const IDSelector* /* sel */,
        const IVFSearchParameters* /* params */) const {
    FAISS_THROW_MSG("get_InvertedListScanner not implemented");
}

void IndexIVF::reconstruct(idx_t key, float* recons) const {
    idx_t lo = direct_map.get(key);
    const size_t list_no = lo_listno(lo);
    const size_t offset = lo_offset(lo);
    FAISS_THROW_IF_NOT_FMT(
            list_no < nlist,
            "IndexIVF::reconstruct: list_no %zd out of range (nlist=%zd)",
            list_no,
            nlist);
    FAISS_THROW_IF_NOT_FMT(
            offset < invlists->list_size(list_no),
            "IndexIVF::reconstruct: offset %zd out of range (list_size=%zd)",
            offset,
            invlists->list_size(list_no));
    reconstruct_from_offset(list_no, offset, recons);
}

void IndexIVF::reconstruct_n(idx_t i0, idx_t ni, float* recons) const {
    FAISS_THROW_IF_NOT(ni == 0 || (i0 >= 0 && i0 + ni <= ntotal));

    for (size_t list_no = 0; list_no < nlist; list_no++) {
        size_t list_size = invlists->list_size(list_no);
        ScopedIds idlist(invlists, list_no);

        for (size_t offset = 0; offset < list_size; offset++) {
            idx_t id = idlist[offset];
            if (!(id >= i0 && id < i0 + ni)) {
                continue;
            }

            float* reconstructed = recons + (id - i0) * d;
            reconstruct_from_offset(list_no, offset, reconstructed);
        }
    }
}

bool IndexIVF::check_ids_sorted() const {
    size_t nflip = 0;

    for (size_t i = 0; i < nlist; i++) {
        size_t list_size = invlists->list_size(i);
        InvertedLists::ScopedIds ids(invlists, i);
        for (size_t j = 0; j + 1 < list_size; j++) {
            if (ids[j + 1] < ids[j]) {
                nflip++;
            }
        }
    }
    return nflip == 0;
}

void IndexIVF::decode_vectors(
        idx_t /*n*/,
        const uint8_t* /*codes*/,
        const idx_t* /*list_nos*/,
        float* /*x*/) const {
    FAISS_THROW_MSG("decode_vectors not implemented");
}

/* standalone codec interface */
size_t IndexIVF::sa_code_size() const {
    size_t coarse_size = coarse_code_size();
    return code_size + coarse_size;
}

void IndexIVF::sa_encode(idx_t n, const float* x, uint8_t* bytes) const {
    FAISS_THROW_IF_NOT(is_trained);
    std::unique_ptr<int64_t[]> idx(new int64_t[n]);
    quantizer->assign(n, x, idx.get());
    encode_vectors(n, x, idx.get(), bytes, true);
}

void IndexIVF::search_and_reconstruct(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        float* recons,
        const SearchParameters* params_in) const {
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(params, "IndexIVF params have incorrect type");
    }
    const size_t cur_nprobe =
            std::min(nlist, params ? params->nprobe : this->nprobe);
    FAISS_THROW_IF_NOT(cur_nprobe > 0);

    std::unique_ptr<idx_t[]> idx(new idx_t[n * cur_nprobe]);
    std::unique_ptr<float[]> coarse_dis(new float[n * cur_nprobe]);

    quantizer->search(
            n,
            x,
            cur_nprobe,
            coarse_dis.get(),
            idx.get(),
            params ? params->quantizer_params : nullptr);

    invlists->prefetch_lists(idx.get(), static_cast<int>(n * cur_nprobe));

    // search_preassigned() with `store_pairs` enabled to obtain the list_no
    // and offset into `codes` for reconstruction
    search_preassigned(
            n,
            x,
            k,
            idx.get(),
            coarse_dis.get(),
            distances,
            labels,
            true /* store_pairs */,
            params);
#pragma omp parallel for if (n * k > 1000)
    for (idx_t ij = 0; ij < n * k; ij++) {
        idx_t key = labels[ij];
        float* reconstructed = recons + ij * d;
        if (key < 0) {
            // Fill with NaNs
            memset(reconstructed, -1, sizeof(*reconstructed) * d);
        } else {
            size_t list_no = lo_listno(key);
            size_t offset = lo_offset(key);

            // Update label to the actual id
            labels[ij] = invlists->get_single_id(list_no, offset);

            reconstruct_from_offset(list_no, offset, reconstructed);
        }
    }
}

void IndexIVF::search_and_return_codes(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        uint8_t* codes,
        bool include_listno,
        const SearchParameters* params_in) const {
    const IVFSearchParameters* params = nullptr;
    if (params_in) {
        params = dynamic_cast<const IVFSearchParameters*>(params_in);
        FAISS_THROW_IF_NOT_MSG(params, "IndexIVF params have incorrect type");
    }
    FAISS_THROW_IF_MSG(
            invlists->code_size == InvertedLists::INVALID_CODE_SIZE,
            "search_and_return_codes not supported for these inverted lists");
    const size_t cur_nprobe =
            std::min(nlist, params ? params->nprobe : this->nprobe);
    FAISS_THROW_IF_NOT(cur_nprobe > 0);

    std::unique_ptr<idx_t[]> idx(new idx_t[n * cur_nprobe]);
    std::unique_ptr<float[]> coarse_dis(new float[n * cur_nprobe]);

    quantizer->search(
            n,
            x,
            cur_nprobe,
            coarse_dis.get(),
            idx.get(),
            params ? params->quantizer_params : nullptr);

    invlists->prefetch_lists(idx.get(), static_cast<int>(n * cur_nprobe));

    // search_preassigned() with `store_pairs` enabled to obtain the list_no
    // and offset into `codes` for reconstruction
    search_preassigned(
            n,
            x,
            k,
            idx.get(),
            coarse_dis.get(),
            distances,
            labels,
            true /* store_pairs */,
            params);

    size_t code_size_1 = code_size;
    if (include_listno) {
        code_size_1 += coarse_code_size();
    }

#pragma omp parallel for if (n * k > 1000)
    for (idx_t ij = 0; ij < n * k; ij++) {
        idx_t key = labels[ij];
        uint8_t* code1 = codes + ij * code_size_1;

        if (key < 0) {
            // Fill with 0xff
            memset(code1, -1, code_size_1);
        } else {
            size_t list_no = lo_listno(key);
            size_t offset = lo_offset(key);
            InvertedLists::ScopedCodes cc(invlists, list_no, offset);

            labels[ij] = invlists->get_single_id(list_no, offset);

            if (include_listno) {
                encode_listno(list_no, code1);
                code1 += code_size_1 - code_size;
            }
            memcpy(code1, cc.get(), code_size);
        }
    }
}

void IndexIVF::reconstruct_from_offset(
        int64_t /*list_no*/,
        int64_t /*offset*/,
        float* /*recons*/) const {
    FAISS_THROW_MSG("reconstruct_from_offset not implemented");
}

void IndexIVF::reset() {
    direct_map.clear();
    invlists->reset();
    ntotal = 0;
}

size_t IndexIVF::remove_ids(const IDSelector& sel) {
    size_t nremove = direct_map.remove_ids(sel, invlists);
    ntotal -= nremove;
    return nremove;
}

void IndexIVF::update_vectors(int n, const idx_t* new_ids, const float* x) {
    if (direct_map.type == DirectMap::Hashtable) {
        // just remove then add
        IDSelectorArray sel(n, new_ids);
        size_t nremove = remove_ids(sel);
        FAISS_THROW_IF_NOT_MSG(
                nremove == static_cast<size_t>(n),
                "did not find all entries to remove");
        add_with_ids(n, x, new_ids);
        return;
    }

    FAISS_THROW_IF_NOT(direct_map.type == DirectMap::Array);
    // here it is more tricky because we don't want to introduce holes
    // in continuous range of ids

    FAISS_THROW_IF_NOT(is_trained);
    std::vector<idx_t> assign(n);
    quantizer->assign(n, x, assign.data());

    std::vector<uint8_t> flat_codes(n * code_size);
    encode_vectors(n, x, assign.data(), flat_codes.data());

    direct_map.update_codes(
            invlists, n, new_ids, assign.data(), flat_codes.data());
}

namespace {

/** Trains the encoder of `ivf` on training rows that are not fp32.
 *
 * Only the train_encoder_num_vectors() rows sampled for the encoder are
 * widened to fp32. `decode_rows(n, rows, out)` widens n consecutive rows of
 * `row_size` bytes.
 */
template <class DecodeRows>
void train_encoder_on_encoded_rows(
        IndexIVF& ivf,
        idx_t n,
        const uint8_t* x,
        size_t row_size,
        const DecodeRows& decode_rows) {
    const size_t d = ivf.d;
    idx_t max_nt = ivf.train_encoder_num_vectors();
    if (max_nt <= 0 || n <= max_nt) {
        max_nt = n;
    }

    std::vector<float> decoded(static_cast<size_t>(max_nt) * d);
    if (max_nt == n) {
        decode_rows(n, x, decoded.data());
    } else {
        FAISS_THROW_IF_NOT_FMT(
                n <= static_cast<idx_t>(std::numeric_limits<int>::max()),
                "Dataset too large (%" PRId64 ") for standard subsampling",
                n);
        if (ivf.verbose) {
            printf("  Input training set too big (max size is %" PRId64
                   "), sampling %" PRId64 " / %" PRId64 " vectors\n",
                   max_nt,
                   max_nt,
                   n);
        }
        std::vector<int> subset(static_cast<size_t>(n));
        rand_perm(subset.data(), n, 1234);
        for (idx_t i = 0; i < max_nt; ++i) {
            decode_rows(
                    1,
                    x + static_cast<size_t>(subset[i]) * row_size,
                    decoded.data() + static_cast<size_t>(i) * d);
        }
    }
    n = max_nt;

    if (ivf.by_residual) {
        FAISS_THROW_IF_NOT_MSG(ivf.quantizer, "IVF quantizer must not be null");
        std::vector<idx_t> assign(n);
        ivf.quantizer->assign(n, decoded.data(), assign.data());

        std::vector<float> residuals(static_cast<size_t>(n) * d);
        ivf.quantizer->compute_residual_n(
                n, decoded.data(), residuals.data(), assign.data());

        ivf.train_encoder(n, residuals.data(), assign.data());
    } else {
        ivf.train_encoder(n, decoded.data(), nullptr);
    }
}

} // namespace

void IndexIVF::train_ex(idx_t n, const void* x, NumericType numeric_type) {
    if (numeric_type != NumericType::Float16) {
        Index::train_ex(n, x, numeric_type);
        return;
    }
    FAISS_THROW_IF_NOT_MSG(x, "training data must not be null");
    if (verbose) {
        printf("Training level-1 quantizer on fp16 data\n");
    }

    train_q1_ex(n, x, numeric_type, verbose, metric_type);

    if (verbose) {
        printf("Training IVF residual\n");
    }

    const size_t dim = d;
    train_encoder_on_encoded_rows(
            *this,
            n,
            static_cast<const uint8_t*>(x),
            sizeof(uint16_t) * dim,
            [dim](idx_t ni, const uint8_t* rows, float* out) {
                fp16_to_fp32(
                        ni * dim, reinterpret_cast<const uint16_t*>(rows), out);
            });

    is_trained = true;
}

void IndexIVF::train_encoded(idx_t n, const uint8_t* x, const Index* codec) {
    FAISS_THROW_IF_NOT_MSG(codec, "encoded training requires a codec");
    FAISS_THROW_IF_NOT_MSG(x, "encoded training data must not be null");
    if (verbose) {
        printf("Training level-1 quantizer\n");
    }

    train_q1_encoded(n, x, codec, verbose, metric_type);

    if (verbose) {
        printf("Training IVF residual\n");
    }

    train_encoder_on_encoded_rows(
            *this,
            n,
            x,
            codec->sa_code_size(),
            [codec](idx_t ni, const uint8_t* rows, float* out) {
                codec->sa_decode(ni, rows, out);
            });

    is_trained = true;
}

void IndexIVF::train(idx_t n, const float* x) {
    if (verbose) {
        printf("Training level-1 quantizer\n");
    }

    train_q1(n, x, verbose, metric_type);

    if (verbose) {
        printf("Training IVF residual\n");
    }

    // optional subsampling
    idx_t max_nt = train_encoder_num_vectors();
    if (max_nt <= 0) {
        max_nt = (size_t)1 << 35;
    }

    TransformedVectors tv(
            x, fvecs_maybe_subsample(d, (size_t*)&n, max_nt, x, verbose));

    if (by_residual) {
        std::vector<idx_t> assign(n);
        quantizer->assign(n, tv.x, assign.data());

        std::vector<float> residuals(n * d);
        quantizer->compute_residual_n(n, tv.x, residuals.data(), assign.data());

        train_encoder(n, residuals.data(), assign.data());
    } else {
        train_encoder(n, tv.x, nullptr);
    }

    is_trained = true;
}

idx_t IndexIVF::train_encoder_num_vectors() const {
    return 0;
}

void IndexIVF::train_encoder(
        idx_t /*n*/,
        const float* /*x*/,
        const idx_t* /*assign*/) {
    // does nothing by default
    if (verbose) {
        printf("IndexIVF: no residual training\n");
    }
}

bool check_compatible_for_merge_expensive_check = true;

void IndexIVF::check_compatible_for_merge(const Index& otherIndex) const {
    // minimal sanity checks
    const IndexIVF* other = dynamic_cast<const IndexIVF*>(&otherIndex);
    FAISS_THROW_IF_NOT(other);
    FAISS_THROW_IF_NOT(other->d == d);
    FAISS_THROW_IF_NOT(other->nlist == nlist);
    FAISS_THROW_IF_NOT(quantizer->ntotal == other->quantizer->ntotal);
    FAISS_THROW_IF_NOT(other->code_size == code_size);
    FAISS_THROW_IF_NOT_MSG(
            typeid(*this) == typeid(*other),
            "can only merge indexes of the same type");
    FAISS_THROW_IF_NOT_MSG(
            this->direct_map.no() && other->direct_map.no(),
            "merge direct_map not implemented");

    if (check_compatible_for_merge_expensive_check) {
        std::vector<float> v(d), v2(d);
        for (size_t i = 0; i < nlist; i++) {
            quantizer->reconstruct(i, v.data());
            other->quantizer->reconstruct(i, v2.data());
            FAISS_THROW_IF_NOT_MSG(
                    v == v2, "coarse quantizers should be the same");
        }
    }
}

void IndexIVF::merge_from(Index& otherIndex, idx_t add_id) {
    check_compatible_for_merge(otherIndex);
    IndexIVF* other = static_cast<IndexIVF*>(&otherIndex);
    invlists->merge_from(other->invlists, add_id);

    ntotal += other->ntotal;
    other->ntotal = 0;
}

CodePacker* IndexIVF::get_CodePacker() const {
    return new CodePackerFlat(code_size);
}

void IndexIVF::replace_invlists(InvertedLists* il, bool own) {
    if (own_invlists) {
        delete invlists;
        invlists = nullptr;
    }
    // FAISS_THROW_IF_NOT (ntotal == 0);
    if (il) {
        FAISS_THROW_IF_NOT(il->nlist == nlist);
        FAISS_THROW_IF_NOT(
                il->code_size == code_size ||
                il->code_size == InvertedLists::INVALID_CODE_SIZE);
    }
    invlists = il;
    own_invlists = own;
}

void IndexIVF::copy_subset_to(
        IndexIVF& other,
        InvertedLists::subset_type_t subset_type,
        idx_t a1,
        idx_t a2) const {
    other.ntotal +=
            invlists->copy_subset_to(*other.invlists, subset_type, a1, a2);
}

IndexIVF::~IndexIVF() {
    if (own_invlists) {
        delete invlists;
    }
}

/*************************************************************************
 * IndexIVFStats
 *************************************************************************/

void IndexIVFStats::reset() {
    memset((void*)this, 0, sizeof(*this));
}

void IndexIVFStats::add(const IndexIVFStats& other) {
    detail::atomic_fetch_add_relaxed(nq, other.nq);
    detail::atomic_fetch_add_relaxed(nlist, other.nlist);
    detail::atomic_fetch_add_relaxed(ndis, other.ndis);
    detail::atomic_fetch_add_relaxed(nheap_updates, other.nheap_updates);
    detail::atomic_fetch_add_relaxed(
            quantization_time, other.quantization_time);
    detail::atomic_fetch_add_relaxed(search_time, other.search_time);
}

IndexIVFStats indexIVF_stats;

void add_search_stats(
        size_t nq,
        size_t nlist,
        size_t ndis,
        size_t nheap_updates,
        IndexIVFStats* stats) {
    if (stats == nullptr) {
        stats = &indexIVF_stats;
    }
    detail::atomic_fetch_add_relaxed(stats->nq, nq);
    detail::atomic_fetch_add_relaxed(stats->nlist, nlist);
    detail::atomic_fetch_add_relaxed(stats->ndis, ndis);
    detail::atomic_fetch_add_relaxed(stats->nheap_updates, nheap_updates);
}

void add_search_times(
        double quantization_time,
        double search_time,
        IndexIVFStats* stats) {
    if (stats == nullptr) {
        stats = &indexIVF_stats;
    }
    detail::atomic_fetch_add_relaxed(
            stats->quantization_time, quantization_time);
    detail::atomic_fetch_add_relaxed(stats->search_time, search_time);
}

/*************************************************************************
 * InvertedListScanner
 *************************************************************************/

// this gets expanded in expanded_scanners

size_t InvertedListScanner::scan_codes(
        size_t list_size,
        const uint8_t* codes,
        const idx_t* ids,
        ResultHandler& handler) const {
    return run_scan_codes(*this, list_size, codes, ids, handler);
}

void InvertedListScanner::distances_to_codes(
        size_t n,
        const uint8_t* codes,
        float* distances) const {
    for (size_t j = 0; j < n; j++) {
        distances[j] = distance_to_code(codes + j * code_size);
    }
}

void InvertedListScanner::set_list(idx_t list_no_in, float /* coarse_dis */) {
    this->list_no = list_no_in;
}

size_t InvertedListScanner::scan_codes(
        size_t list_size,
        const uint8_t* codes,
        const idx_t* ids,
        float* simi,
        idx_t* idxi,
        size_t k) const {
    if (!keep_max) {
        using C = CMax<float, idx_t>;
        HeapResultHandler<C, false> handler(k, simi, idxi);
        return scan_codes(list_size, codes, ids, handler);
    } else {
        using C = CMin<float, idx_t>;
        HeapResultHandler<C, false> handler(k, simi, idxi);
        return scan_codes(list_size, codes, ids, handler);
    }
}

size_t InvertedListScanner::iterate_codes(
        InvertedListsIterator* it,
        float* simi,
        idx_t* idxi,
        size_t k,
        size_t& list_size) const {
    size_t nup = 0;
    list_size = 0;

    const bool has_cb = it->has_search_callbacks_;

    if (!keep_max) {
        for (; it->is_available(); it->next()) {
            auto id_and_codes = it->get_id_and_codes();
            if (sel && !sel->is_member(id_and_codes.first)) {
                continue;
            }
            float dis = distance_to_code(id_and_codes.second);
            if (has_cb) {
                it->on_distance_computed(id_and_codes.first, dis);
            }
            if (dis < simi[0]) {
                if (has_cb) {
                    it->on_heap_changed(id_and_codes.first, idxi[0]);
                }
                maxheap_replace_top(k, simi, idxi, dis, id_and_codes.first);
                nup++;
            }
            list_size++;
        }
    } else {
        for (; it->is_available(); it->next()) {
            auto id_and_codes = it->get_id_and_codes();
            if (sel && !sel->is_member(id_and_codes.first)) {
                continue;
            }
            float dis = distance_to_code(id_and_codes.second);
            if (has_cb) {
                it->on_distance_computed(id_and_codes.first, dis);
            }
            if (dis > simi[0]) {
                if (has_cb) {
                    it->on_heap_changed(id_and_codes.first, idxi[0]);
                }
                minheap_replace_top(k, simi, idxi, dis, id_and_codes.first);
                nup++;
            }
            list_size++;
        }
    }
    return nup;
}

void InvertedListScanner::scan_codes_range(
        size_t list_size,
        const uint8_t* codes,
        const idx_t* ids,
        float radius,
        RangeQueryResult& res) const {
    if (!keep_max) {
        using C = CMax<float, idx_t>;
        RangeResultHandler<C, false> handler(&res, radius);
        scan_codes(list_size, codes, ids, handler);
        res.stats.scan_cnt += handler.stats.scan_cnt;
        res.stats.nheap_updates += handler.stats.nheap_updates;
    } else {
        using C = CMin<float, idx_t>;
        RangeResultHandler<C, false> handler(&res, radius);
        scan_codes(list_size, codes, ids, handler);
        res.stats.scan_cnt += handler.stats.scan_cnt;
        res.stats.nheap_updates += handler.stats.nheap_updates;
    }
}

void InvertedListScanner::iterate_codes_range(
        InvertedListsIterator* it,
        float radius,
        RangeQueryResult& res,
        size_t& list_size) const {
    size_t nup = 0;
    list_size = 0;
    for (; it->is_available(); it->next()) {
        auto id_and_codes = it->get_id_and_codes();
        if (sel && !sel->is_member(id_and_codes.first)) {
            continue;
        }
        float dis = distance_to_code(id_and_codes.second);
        bool keep = !keep_max
                ? dis < radius
                : dis > radius; // TODO templatize to remove this test
        if (keep) {
            res.add(dis, id_and_codes.first);
            nup++;
        }
        list_size++;
    }
    res.stats.nheap_updates += nup;
}

} // namespace faiss
