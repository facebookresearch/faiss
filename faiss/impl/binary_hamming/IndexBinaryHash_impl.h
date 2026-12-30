/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

/*
 * Per-ISA implementation of Hamming distance computation for
 * IndexBinaryHash and IndexBinaryMultiHash. Included once per SIMD TU
 * with THE_SIMD_LEVEL set to the desired SIMDLevel.
 */

#pragma once

#ifndef THE_SIMD_LEVEL
#error "THE_SIMD_LEVEL must be defined before including this file"
#endif

#include <faiss/utils/hamming_distance/hamming_computer.h>

#include <algorithm>
#include <bit>
#include <vector>

#include <faiss/IndexBinaryFlat.h>
#include <faiss/IndexBinaryHash.h>
#include <faiss/impl/AuxIndexStructures.h>
#include <faiss/impl/binary_hamming/dispatch.h>
#include <faiss/utils/Heap.h>
#include <faiss/utils/hamming.h>

namespace faiss {

namespace {

/** Enumerate all bit vectors of size nbit with up to maxflip 1s */
struct FlipEnumerator {
    int nbit, nflip, maxflip;
    uint64_t mask, x;

    FlipEnumerator(int nbit_, int maxflip_) : nbit(nbit_), maxflip(maxflip_) {
        nflip = 0;
        mask = 0;
        x = 0;
    }

    bool next() {
        if (x == mask) {
            if (nflip == maxflip) {
                return false;
            }
            // increase Hamming radius
            nflip++;
            mask = (((uint64_t)1 << nflip) - 1);
            x = mask << (nbit - nflip);
            return true;
        }

        int i = __builtin_ctzll(x);

        if (i > 0) {
            x ^= (uint64_t)3 << (i - 1);
        } else {
            // nb of LSB 1s
            int n1 = __builtin_ctzll(~x);
            // clear them
            x &= ((uint64_t)(-1) << n1);
            int n2 = __builtin_ctzll(x);
            x ^= (((uint64_t)1 << (n1 + 2)) - 1) << (n2 - n1 - 1);
        }
        return true;
    }
};

struct RangeSearchResults {
    int radius;
    RangeQueryResult& qres;

    inline void add(float dis, idx_t id) {
        if (dis < radius) {
            qres.add(dis, id);
        }
    }
};

struct KnnSearchResults {
    // heap params
    idx_t k;
    int32_t* heap_sim;
    idx_t* heap_ids;

    using C = CMax<int, idx_t>;

    inline void add(float dis, idx_t id) {
        if (dis < heap_sim[0]) {
            heap_replace_top<C>(k, heap_sim, heap_ids, dis, id);
        }
    }
};

template <class HammingComputer, class SearchResults>
void search_single_query_template(
        const IndexBinaryHash& index,
        const uint8_t* q,
        SearchResults& res,
        size_t& n0,
        size_t& nlist,
        size_t& ndis) {
    size_t code_size = index.code_size;
    BitstringReader br(q, code_size);
    uint64_t qhash = br.read(index.b);
    HammingComputer hc(q, code_size);
    FlipEnumerator fe(index.b, index.nflip);

    // loop over neighbors that are at most at nflip bits
    do {
        uint64_t hash = qhash ^ fe.x;
        auto it = index.invlists.find(hash);

        if (it == index.invlists.end()) {
            continue;
        }

        const IndexBinaryHash::InvertedList& il = it->second;

        size_t nv = il.ids.size();

        if (nv == 0) {
            n0++;
        } else {
            const uint8_t* codes = il.vecs.data();
            for (size_t i = 0; i < nv; i++) {
                int dis = hc.hamming(codes);
                res.add(dis, il.ids[i]);
                codes += code_size;
            }
            ndis += nv;
            nlist++;
        }
    } while (fe.next());
}

// Multi-hash postings are dense storage ids. Accumulate sparse hits in
// a flat list, switching to a bitmap once it costs no more than the ids.
// Both paths visit each code once, in storage order.
struct MultiHashShortlist {
    const size_t nwords;
    std::vector<idx_t> sparse;
    std::vector<uint64_t> bitmap;

    explicit MultiHashShortlist(size_t ntotal) : nwords((ntotal + 63) / 64) {}

    void set_bit(size_t id) {
        bitmap[id / 64] |= uint64_t{1} << (id % 64);
    }

    void add(const std::vector<idx_t>& ids) {
        if (bitmap.empty()) {
            if (sparse.size() + ids.size() < nwords) {
                sparse.insert(sparse.end(), ids.begin(), ids.end());
                return;
            }
            bitmap.resize(nwords);
            for (auto id : sparse) {
                set_bit(id);
            }
        }
        for (auto id : ids) {
            set_bit(id);
        }
    }

    template <class F>
    void for_each(F visit) {
        if (bitmap.empty()) {
            std::sort(sparse.begin(), sparse.end());
            auto end = std::unique(sparse.begin(), sparse.end());
            std::for_each(sparse.begin(), end, visit);
            return;
        }
        for (size_t i = 0; i < nwords; ++i) {
            uint64_t bits = bitmap[i];
            while (bits) {
                visit(i * 64 + std::countr_zero(bits));
                bits &= bits - 1;
            }
        }
    }
};

template <class SearchResults>
void search_1_query_multihash(
        const IndexBinaryMultiHash& index,
        const uint8_t* xi,
        SearchResults& res,
        size_t& n0,
        size_t& nlist,
        size_t& ndis) {
    MultiHashShortlist shortlist(index.ntotal);
    int b = index.b;

    BitstringReader br(xi, index.code_size);
    for (int h = 0; h < index.nhash; h++) {
        uint64_t qhash = br.read(b);
        const IndexBinaryMultiHash::Map& map = index.maps[h];

        FlipEnumerator fe(index.b, index.nflip);
        // loop over neighbors that are at most at nflip bits
        do {
            uint64_t hash = qhash ^ fe.x;
            auto it = map.find(hash);

            if (it != map.end()) {
                shortlist.add(it->second);
                nlist++;
            } else {
                n0++;
            }
        } while (fe.next());
    }

    with_HammingComputer<THE_SIMD_LEVEL>(
            index.code_size, [&]<class HammingComputer>() {
                HammingComputer hc(xi, index.code_size);
                const uint8_t* codes = index.storage->xb.data();
                shortlist.for_each([&](idx_t id) {
                    res.add(hc.hamming(codes + id * index.code_size), id);
                    ++ndis;
                });
            });
}

} // anonymous namespace

// --- IndexBinaryHash entry points ---

template <>
void binary_hash_knn_search_fixSL<THE_SIMD_LEVEL>(
        const IndexBinaryHash& index,
        const uint8_t* q,
        idx_t k,
        int32_t* heap_sim,
        idx_t* heap_ids,
        size_t& n0,
        size_t& nlist,
        size_t& ndis) {
    KnnSearchResults res = {k, heap_sim, heap_ids};
    with_HammingComputer<THE_SIMD_LEVEL>(
            index.code_size, [&]<class HammingComputer>() {
                search_single_query_template<HammingComputer>(
                        index, q, res, n0, nlist, ndis);
            });
}

template <>
void binary_hash_range_search_fixSL<THE_SIMD_LEVEL>(
        const IndexBinaryHash& index,
        const uint8_t* q,
        int radius,
        RangeQueryResult& qres,
        size_t& n0,
        size_t& nlist,
        size_t& ndis) {
    RangeSearchResults res = {radius, qres};
    with_HammingComputer<THE_SIMD_LEVEL>(
            index.code_size, [&]<class HammingComputer>() {
                search_single_query_template<HammingComputer>(
                        index, q, res, n0, nlist, ndis);
            });
}

// --- IndexBinaryMultiHash entry points ---

template <>
void binary_multihash_knn_search_fixSL<THE_SIMD_LEVEL>(
        const IndexBinaryMultiHash& index,
        const uint8_t* q,
        idx_t k,
        int32_t* heap_sim,
        idx_t* heap_ids,
        size_t& n0,
        size_t& nlist,
        size_t& ndis) {
    KnnSearchResults res = {k, heap_sim, heap_ids};
    search_1_query_multihash(index, q, res, n0, nlist, ndis);
}

template <>
void binary_multihash_range_search_fixSL<THE_SIMD_LEVEL>(
        const IndexBinaryMultiHash& index,
        const uint8_t* q,
        int radius,
        RangeQueryResult& qres,
        size_t& n0,
        size_t& nlist,
        size_t& ndis) {
    RangeSearchResults res = {radius, qres};
    search_1_query_multihash(index, q, res, n0, nlist, ndis);
}

} // namespace faiss
