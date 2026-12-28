/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <faiss/IndexIVF.h>
#include <faiss/impl/RaBitQuantizer.h>

namespace faiss {

struct RaBitQSSDInvertedLists;

struct IVFRaBitQSSDSearchParameters : IVFSearchParameters {
    /// overrides IndexIVFRaBitQSSD::use_hacc
    bool use_hacc = true;
    /// overrides IndexIVFRaBitQSSD::drain_alpha
    float drain_alpha = 1.0f;
    /// overrides IndexIVFRaBitQSSD::qd_per_thread
    size_t qd_per_thread = 16;
};

/** IVF index whose RaBitQ codes are split between memory and an SSD
 * (RaBitQ-SSD).
 *
 * Reference: "RaBitQ-SSD: Split Codes and Pipelined I/O for SSD-Resident
 * Vector Search", Yuexuan Xu et al.
 *
 * Vectors are encoded with RaBitQuantizer relative to the center of their
 * list, with nb_bits bits per dimension: a sign bit and nb_bits - 1 extra
 * bits. The sign bits of the first mem_dim dimensions stay in memory; the
 * other sign bits, the extra bits and the vector ids are stored in a file,
 * see RaBitQSSDInvertedLists.
 *
 * The center of a list is its centroid in the coarse quantizer, times
 * centroid_scales[list_no] with METRIC_INNER_PRODUCT. With this metric,
 * IndexIVF trains the quantizer with spherical k-means, so the centroids
 * have norm 1. When the norms of the vectors are far from 1, the residuals
 * to such centroids are large and the error bound is loose. train()
 * therefore sets the scale of each list: its center is the multiple of the
 * centroid closest to the mean of the list's training vectors. The centroids
 * are not rescaled. An inner-product index must be trained even if the
 * caller filled its quantizer.
 *
 * Search. Each search thread takes one query at a time, runs the coarse
 * quantizer on it and scans the probed lists in batches of 32 vectors. For
 * each vector, FastScan over its in-memory bits gives a distance estimate and
 * a lower bound (the RaBitQ error bound). Vectors whose lower bound does not
 * exceed the current k-th distance are grouped by page, and the pages are
 * queued by their smallest lower bound. Between batches, the search re-ranks
 * the pages whose reads completed and submits the most promising queued
 * pages, keeping at most qd_per_thread reads in flight. After the last list,
 * the remaining reads are drained.
 *
 * The distance estimates assume randomly rotated vectors, as for all RaBitQ
 * indexes: use the index inside an IndexPreTransform with
 * HadamardRotation(d, seed, false).
 *
 * The index is created without inverted lists: call attach_file() before
 * adding or searching vectors. index_factory accepts
 * "IVF<nlist>,RaBitQSSD<nb_bits>_<mem_dim>", usually after the rotation:
 * "HRk,IVF<nlist>,RaBitQSSD<nb_bits>_<mem_dim>". Unlike in "RaBitQfs<b>_<n>",
 * the number after the underscore is mem_dim, not a block size.
 *
 * The index works only with RaBitQSSDInvertedLists, whose layout (sign bits
 * in memory, records in pages of a file) is the point of the index. These
 * lists hold no flat codes, so the IVF operations that move codes between
 * inverted lists are not supported: merge_from, copy_subset_to, and the
 * HStack, VStack and Slice inverted-lists wrappers.
 *
 * Not supported either: remove_ids, update_vectors, range search,
 * reconstruction, search_and_return_codes and standalone codes (sa_encode).
 * Search parameters max_codes, max_lists_num, ensure_topk_full and
 * max_empty_result_buckets throw; inverted_list_context is not used.
 * read_index leaves the file closed: call attach_file() with its path, as
 * for a new index, which opens it read-only whatever the io_flags.
 * read_index rejects IO_FLAG_SKIP_IVF_DATA and IO_FLAG_MMAP.
 */
struct IndexIVFRaBitQSSD : IndexIVF {
    /// most SSD reads a search thread can have in flight
    static constexpr size_t kMaxReadsInFlight = 200;

    /// encodes the vectors; its nb_bits is the total number of bits per
    /// dimension, in [2, 9]
    RaBitQuantizer rabitq;

    /// dimensions whose sign bits stay in memory: a multiple of 64 in [64, d]
    size_t mem_dim = 0;

    /// use 16-bit look-up tables for the in-memory scan (accumulate_hacc);
    /// if false, 8-bit tables
    bool use_hacc = true;

    /// after the last list, pages whose lower bound exceeds the
    /// drain_alpha-quantile of the current results are not read. 1 keeps
    /// the k-th distance as the threshold. Below 1, recall depends on the
    /// load: only the pages still waiting to be read when the last list is
    /// scanned are pruned this way, and more of them wait when the SSD is
    /// saturated, so recall measured at low load overestimates it at high
    /// load.
    float drain_alpha = 1.0f;

    /// SSD reads in flight per search thread, at most kMaxReadsInFlight
    size_t qd_per_thread = 16;

    /// squared norms of the centroids, needed to derive <q, c> and |q - c|
    /// from the coarse distances when the index or the quantizer uses the
    /// inner product. Set by train() and add().
    std::vector<float> centroid_norms;

    /// METRIC_INNER_PRODUCT only, empty otherwise: the codes of list l are
    /// relative to centroid_scales[l] times centroid l of the quantizer. Set
    /// by train() on an empty index. Reset the index and train it again
    /// after changing the centroids.
    std::vector<float> centroid_scales;

    /** @param quantizer  coarse quantizer, which must implement reconstruct.
     *                   Tested with IndexFlat and IndexHNSWFlat. Raise the
     *                   efSearch of an IndexHNSWFlat (e.g. to 256) before
     *                   train() and add(): with the default, some vectors
     *                   go to lists other than their nearest, which lowers
     *                   recall at any nprobe short of nlist.
     * @param d          dimensionality, a multiple of 64
     * @param nlist      number of lists
     * @param mem_dim    dimensions whose sign bits stay in memory
     * @param nb_bits    bits per dimension, in [2, 9]
     * @param metric     METRIC_L2 or METRIC_INNER_PRODUCT
     */
    IndexIVFRaBitQSSD(
            Index* quantizer,
            size_t d,
            size_t nlist,
            size_t mem_dim,
            uint8_t nb_bits,
            MetricType metric = METRIC_L2);

    IndexIVFRaBitQSSD();

    IndexIVFRaBitQSSD(const IndexIVFRaBitQSSD&) = delete;
    IndexIVFRaBitQSSD& operator=(const IndexIVFRaBitQSSD&) = delete;

    /** Store the disk-resident part in a new file (created or truncated),
     * replacing the inverted lists of an empty index. Its file system must
     * support O_DIRECT.
     *
     * For inverted lists loaded by read_index, open their existing file
     * read-only instead: the path is the caller's, so the index can be moved.
     */
    void attach_file(const char* filename);

    /// the inverted lists, or an exception if they are not of the right type
    RaBitQSSDInvertedLists* get_ssd_invlists() const;

    /// empty the index, including when inverted lists have not been attached
    void reset() override;

    /// sets centroid_norms and, for an empty METRIC_INNER_PRODUCT index,
    /// centroid_scales
    void train_encoder(idx_t n, const float* x, const idx_t* assign) override;

    void add_core(
            idx_t n,
            const float* x,
            const idx_t* xids,
            const idx_t* precomputed_idx,
            void* inverted_list_context = nullptr) override;

    /// not supported: the codes are not stored as flat codes
    void encode_vectors(
            idx_t n,
            const float* x,
            const idx_t* list_nos,
            uint8_t* codes,
            bool include_listnos = false) const override;

    /** Unlike IndexIVF::search, which runs the coarse quantizer on all the
     * queries first, each search thread runs it on its own query, so that it
     * overlaps the reads of the other threads. The queries are searched in
     * parallel whatever the parallel_mode.
     */
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

    void search_preassigned(
            idx_t n,
            const float* x,
            idx_t k,
            const idx_t* assign,
            const float* centroid_dis,
            float* distances,
            idx_t* labels,
            bool store_pairs,
            const IVFSearchParameters* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

    /// not supported
    void range_search(
            idx_t n,
            const float* x,
            float radius,
            RangeSearchResult* result,
            const SearchParameters* params = nullptr) const override;

    /// not supported
    void range_search_preassigned(
            idx_t nx,
            const float* x,
            float radius,
            const idx_t* keys,
            const float* coarse_dis,
            RangeSearchResult* result,
            bool store_pairs = false,
            const IVFSearchParameters* params = nullptr,
            IndexIVFStats* stats = nullptr) const override;

    /// not supported: the vectors are not stored, and their codes are
    /// split between memory and the file
    void reconstruct(idx_t key, float* recons) const override;

    /// not supported, see reconstruct
    void reconstruct_n(idx_t i0, idx_t ni, float* recons) const override;

    /// not supported, see reconstruct
    void search_and_reconstruct(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            float* recons,
            const SearchParameters* params = nullptr) const override;

    /// not supported, see reconstruct
    void search_and_return_codes(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            uint8_t* recons,
            bool include_listno = false,
            const SearchParameters* params = nullptr) const override;

    /// not supported, see reconstruct
    void reconstruct_from_offset(int64_t list_no, int64_t offset, float* recons)
            const override;

    /// not supported
    size_t remove_ids(const IDSelector& sel) override;

    /// not supported
    void update_vectors(int nv, const idx_t* idx, const float* v) override;

    /// not supported
    void merge_from(Index& otherIndex, idx_t add_id) override;

    /// not supported
    void copy_subset_to(
            IndexIVF& other,
            InvertedLists::subset_type_t subset_type,
            idx_t a1,
            idx_t a2) const override;

    /// recompute centroid_norms from the quantizer
    void update_centroid_norms();
};

/// Counters of IndexIVFRaBitQSSD searches, summed over all searches since
/// the last reset().
struct IndexIVFRaBitQSSDStats {
    size_t n_pages_read = 0; ///< pages read from the file
    size_t n_reranked = 0;   ///< vectors re-ranked with their full code

    void reset();
    void add(const IndexIVFRaBitQSSDStats& other);
};

FAISS_API extern IndexIVFRaBitQSSDStats indexIVFRaBitQSSD_stats;

} // namespace faiss
