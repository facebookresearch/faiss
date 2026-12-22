/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/impl/optimal_kmeans/OptimalKMeans.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

/** Compressed intermediate tables of the optimal k-means
 * (contrib/optimal_kmeans/07_compressed.md).
 *
 * A table of 2^n entries is cut into blocks of 2^L entries. In each block, a
 * fraction of the entries is stored exactly (cost and split); every other
 * entry is replaced by a lower bound
 *
 *     off(z) + gmin[group(z)] + code[z] * step[group(z)]
 *
 * rounded down to float32, where off(z) is an offset model (one value per
 * popcount of z, plus a sum of point offsets o[j] over the bits j of z),
 * gmin and step are per group of entries and code has q bits. An entry of a
 * combination is exact when its winning split uses two exact entries; the
 * others are recomputed when needed (OptimalKMeansExactEngine).
 */

namespace faiss {

struct IOReader;
struct IOWriter;

/** Fixed layout of the blocks of 2^L entries: groups and code size.
 *
 * Group of an entry z: z is split into its sub-block t = z >> sub_bits and
 * w = z & (2^sub_bits - 1). Within a sub-block, the entries of equal popcount
 * are taken in increasing order and cut into groups of g entries. */
struct OptimalKMeansCodec {
    int L = 0;         ///< log2 of the block size
    int g = 64;        ///< entries per group
    int q = 4;         ///< bits per code: 0 (no code), 1, 2, 4 or 8
    int sub_bits = 16; ///< log2 of the sub-blocks (min(sub_bits, L) is used)

    // derived
    int sb = 0;                      ///< min(sub_bits, L)
    int L1 = 0;                      ///< low half of the offset model (L / 2)
    size_t groups_per_sub = 0;       ///< groups of a sub-block
    size_t ngroups = 0;              ///< groups of a block
    std::vector<uint32_t> class_off; ///< first group of each popcount of w
    std::vector<uint32_t> binom;     ///< binomial coefficients C(i, j), 33 x 33

    OptimalKMeansCodec() {}
    OptimalKMeansCodec(int L, int g = 64, int q = 4, int sub_bits = 16);

    /// group of entry z
    uint32_t group(uint32_t z) const;
    /// bytes of the codes of a block
    size_t code_bytes() const;
};

/** One compressed block. The exact entries are listed by offset in an
 * Elias-Fano code (low parts of ef_lbits bits packed in ef_lo, high parts in
 * unary in the bit array ef_hi). */
struct OptimalKMeansCompressedBlock {
    std::vector<double> C;      ///< offset of each popcount (L + 1)
    std::vector<float> gmin;    ///< lower end of each group
    std::vector<float> step;    ///< code step of each group (q > 0)
    std::vector<uint8_t> codes; ///< q bits per entry
    // exact entries
    uint64_t k = 0;                   ///< number of exact entries
    int ef_lbits = 0;                 ///< low bits of the Elias-Fano code
    std::vector<uint32_t> ef_lo;      ///< packed low parts (+ 1 padding word)
    std::vector<uint64_t> ef_hi;      ///< unary high parts (+ 1 padding word)
    std::vector<uint32_t> ef_samples; ///< start of every 64th bucket in ef_hi
    std::vector<float> e_cost;        ///< costs of the exact entries
    std::vector<uint64_t> e_split;    ///< splits of the exact entries
    /// all the costs of the block are >= +0: the bounds are clamped to >= 0
    bool clamp = false;
    uint64_t ncert = 0; ///< certified entries (the exact ones are among them)

    /// index of entry z among the exact entries, or -1
    int64_t find(uint32_t z) const;
    /// offsets of the exact entries (decoded Elias-Fano list)
    std::vector<uint32_t> exact_offsets() const;
    /// memory used by the block
    size_t nbytes() const;

    /// serialization (without e_split)
    void write(IOWriter* f) const;
    void read(IOReader* f);
};

struct OptimalKMeansDiskCacheState;

/** Memory budget of the blocks of levels stored on disk (09_disk_cache.md),
 * shared by the levels of a run: the blocks loaded from their files (or
 * just encoded) stay in memory until the budget is exceeded, then the
 * oldest ones are released. */
struct OptimalKMeansDiskCache {
    explicit OptimalKMeansDiskCache(size_t max_bytes = size_t(64) << 30);

    size_t max_bytes;

    size_t bytes() const;      ///< blocks in memory
    size_t peak_bytes() const; ///< maximum of bytes()
    uint64_t loads() const;    ///< blocks read from their files

    std::shared_ptr<OptimalKMeansDiskCacheState> state;
};

struct OptimalKMeansLevelStorage;

/** A compressed table: the combination a + b -> c, 2^n entries in blocks
 * of 2^codec.L. The blocks are filled by optimal_kmeans_encode_block
 * (concurrent calls for different blocks are allowed). */
struct OptimalKMeansCompressedLevel {
    int c = 0, a = 0, b = 0;
    int n = 0, L = 0;
    OptimalKMeansCodec codec;
    std::vector<double> o; ///< point offsets of the offset model (L)
    /// the 2^(n - L) blocks, if the level is in RAM
    std::vector<OptimalKMeansCompressedBlock> blocks;

    OptimalKMeansCompressedLevel() {}
    OptimalKMeansCompressedLevel(
            int c,
            int a,
            int b,
            int n,
            const OptimalKMeansCodec& codec);

    /// point offsets of the level, before the first block is encoded
    void set_offsets(const double* o);

    /** Store the blocks in files of the directory dir (it must exist) instead
     * of RAM: block s in dir/b<s>.blk, the splits of its exact entries in
     * dir/b<s>.spl. The blocks are loaded on demand, within the budget of
     * the cache. Before the first block is stored. */
    void set_disk_cache(const char* dir, OptimalKMeansDiskCache* cache);
    std::string dir; ///< empty: the level is in RAM

    /// store block s (called by optimal_kmeans_encode_block; blk is moved)
    void store_block(uint64_t s, OptimalKMeansCompressedBlock& blk);

#ifndef SWIG
    /** Block s (read from its file if needed). The block stays valid while
     * the pointer is held, even if the cache releases it. */
    std::shared_ptr<const OptimalKMeansCompressedBlock> get_block(
            uint64_t s) const;
#endif
    /** Release block s from memory (disk mode, no-op in RAM mode): the
     * combinations do not read it any more. It is read again from its file
     * if needed (final step). */
    void drop_block(uint64_t s);

    /// split of the exact entry i of block s
    uint64_t exact_split(uint64_t s, int64_t i) const;

    /** Block s with the splits of its exact entries, serialized (to send it
     * to another machine, 10_distributed.md). */
    void serialize_block(uint64_t s, std::vector<uint8_t>& data) const;
    /// store block s from the nbytes of data of serialize_block
    void store_serialized_block(uint64_t s, size_t nbytes, const uint8_t* data);
    /// sum of the point offsets of the bits of z (low half + high half)
    double low_sum(uint32_t z) const;

    /// stored value of entry Y (the cost if exact, else a lower bound)
    float lower(uint64_t Y, bool* exact = nullptr) const;
    bool is_exact(uint64_t Y) const;

    size_t nbytes() const;
    uint64_t nexact() const;
    uint64_t ncert() const;
    /// every block is clamped (all costs >= +0)
    bool nonneg() const;

    /// tables of low_sum (low and high halves of z)
    std::vector<double> tlo, thi;
    /// per block, set by store_block: exact entries, certified entries,
    /// bytes, clamp flag
    std::vector<uint64_t> block_k, block_ncert, block_nbytes;
    std::vector<uint8_t> block_clamp;
    std::shared_ptr<OptimalKMeansLevelStorage> storage; ///< disk mode
};

/** Lower bound of an entry from its offset, group bounds and code. */
float optimal_kmeans_lower_bound(
        double off,
        float gmin,
        float step,
        int code,
        int q,
        bool clamp);

/** Compress the block s of level `level` from its combination result
 * (cost, split: 2^L entries).
 *
 * @param in_a, in_b   input levels of the combination, for the
 *                     certification; nullptr: T1 (every entry exact)
 * @param f            fraction of the entries stored exactly (chosen among
 *                     the certified entries)
 * @param final_other  optional, for the last stored level: the other term of
 *                     the final candidates, final_other[z] = B[U ^ S] for
 *                     the entry S = (s << L) | z (U: the full set, B: the
 *                     other table of the final combination). The exact
 *                     entries are then those with the smallest final
 *                     candidate value cost[z] + final_other[z], instead of
 *                     the smallest residuals per popcount.
 */
void optimal_kmeans_encode_block(
        OptimalKMeansCompressedLevel* level,
        uint64_t s,
        const float* cost,
        const uint64_t* split,
        const OptimalKMeansCompressedLevel* in_a,
        const OptimalKMeansCompressedLevel* in_b,
        double f,
        const float* final_other = nullptr);

/** Decoded values of block s (2^L floats) and optionally the mask of the
 * exact entries. */
void optimal_kmeans_decode_block(
        const OptimalKMeansCompressedLevel& level,
        uint64_t s,
        float* out,
        uint8_t* exact = nullptr);

/** Parameters of the exact recomputation. */
struct OptimalKMeansExactEngineParams {
    /// candidates of a row kept in memory at a time (larger rows take
    /// several passes)
    size_t max_candidates = size_t(1) << 22;
    /// memory of the decoded blocks (rows over large sets decode whole
    /// blocks)
    size_t cache_bytes = size_t(16) << 30;
    /// threads of the rows over large sets (0: OpenMP default)
    int nthreads = 0;

    OptimalKMeansExactEngineParams() {}
};

struct OptimalKMeansExactEngineState;

/** Exact values of the entries of compressed levels: rows over the level
 * below, branch and bound with the stored lower bounds, recursive down to
 * T1. The values computed are memoized. */
struct OptimalKMeansExactEngine {
    /// t1: the single-cluster costs; levels in blocks of 2^L entries
    OptimalKMeansExactEngine(
            const OptimalKMeansCost1* t1,
            int n,
            int L,
            const OptimalKMeansExactEngineParams& params =
                    OptimalKMeansExactEngineParams());
    ~OptimalKMeansExactEngine();

    /// make a level available (not owned; it must be complete and stay
    /// valid while the engine is used)
    void add_level(const OptimalKMeansCompressedLevel* level);

    /** Row min over L subset of Y of (A[L] + B[Y ^ L], L), exact, with A
     * the table of level a and B of level b (level 1 is T1). */
    void row(uint64_t Y, int a, int b, float* cost, uint64_t* split);

    /// exact cost and split of entry Y of level c
    void value(int c, uint64_t Y, float* cost, uint64_t* split);

    /// rows recomputed in level c so far
    uint64_t rows(int c) const;

    OptimalKMeansExactEngineParams params;
    std::shared_ptr<OptimalKMeansExactEngineState> state;
};

} // namespace faiss
