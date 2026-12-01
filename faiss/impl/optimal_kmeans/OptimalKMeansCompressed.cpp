/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

// Compressed levels of the optimal k-means (contrib/optimal_kmeans/
// 07_compressed.md). Compiled with -ffp-contract=off (faiss/CMakeLists.txt):
// the lower bounds are computed with the same double operations here and in
// the CUDA decoder.

#include <faiss/impl/optimal_kmeans/OptimalKMeansCompressed.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/io.h>
#include <faiss/impl/io_macros.h>
#include <faiss/impl/platform_macros.h>
#include <faiss/impl/zerocopy_io.h>
#include <faiss/utils/popcount.h>

#include <omp.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <future>
#include <limits>
#include <list>
#include <mutex>
#include <shared_mutex>
#include <unordered_map>

namespace faiss {

namespace {

constexpr float F_INF = std::numeric_limits<float>::infinity();

inline int popc(uint64_t x) {
    return popcount64(x);
}

inline int get_code(const uint8_t* codes, int q, uint32_t z) {
    if (!q) {
        return 0;
    }
    const int per = 8 / q;
    return (codes[z / per] >> (q * (z % per))) & ((1 << q) - 1);
}

/// group of the entries of a block visited in increasing order
struct GroupIterator {
    const OptimalKMeansCodec& c;
    uint32_t cnt[33];

    explicit GroupIterator(const OptimalKMeansCodec& c_in) : c(c_in) {}

    uint32_t next(uint32_t z) {
        const uint32_t submask = (uint32_t(1) << c.sb) - 1;
        if ((z & submask) == 0) {
            memset(cnt, 0, sizeof(cnt));
        }
        const int j = popc(z & submask);
        return uint32_t((z >> c.sb) * c.groups_per_sub) + c.class_off[j] +
                cnt[j]++ / uint32_t(c.g);
    }
};

/*********************************************************
 * Elias-Fano code of the sorted offsets of the exact entries
 *********************************************************/

int ef_lbits(uint64_t k, int L) {
    int lbits = 0;
    if (k > 0) {
        const double u = std::ldexp(1.0, L) / double(k);
        while (lbits < L && std::ldexp(1.0, lbits + 1) <= u) {
            lbits++;
        }
    }
    return lbits;
}

// number of bits of the unary array
uint64_t ef_nbits(uint64_t k, int L, int lbits) {
    return k + (uint64_t(1) << (L - lbits)) + 1;
}

// bits q .. q + 63 of the unary array
inline uint64_t get64(const std::vector<uint64_t>& hi, uint64_t q) {
    const uint64_t w = q >> 6;
    const int sh = int(q & 63);
    if (w >= hi.size()) {
        return 0;
    }
    uint64_t x = hi[w] >> sh;
    if (sh && w + 1 < hi.size()) {
        x |= hi[w + 1] << (64 - sh);
    }
    return x;
}

// position of the r-th set bit of w (r >= 1)
inline int select_in_word(uint64_t w, int r) {
    for (int i = 1; i < r; i++) {
        w &= w - 1;
    }
    return __builtin_ctzll(w);
}

inline uint32_t ef_low(const std::vector<uint32_t>& lo, uint64_t i, int lbits) {
    if (!lbits) {
        return 0;
    }
    const uint64_t off = i * lbits, w = off >> 5, sh = off & 31;
    uint64_t x = lo[w] >> sh;
    if (sh + lbits > 32) {
        x |= uint64_t(lo[w + 1]) << (32 - sh);
    }
    return uint32_t(x) & ((uint32_t(1) << lbits) - 1);
}

void ef_encode(
        const std::vector<uint32_t>& v,
        int L,
        OptimalKMeansCompressedBlock& b) {
    const uint64_t k = v.size();
    const int lbits = ef_lbits(k, L);
    b.k = k;
    b.ef_lbits = lbits;
    b.ef_lo.assign((k * lbits + 31) / 32 + 1, 0);
    const uint64_t nbits = ef_nbits(k, L, lbits);
    b.ef_hi.assign((nbits + 63) / 64 + 1, 0);
    const uint32_t mask = lbits ? (uint32_t(1) << lbits) - 1 : 0;
    for (uint64_t i = 0; i < k; i++) {
        if (lbits) {
            const uint64_t off = i * lbits, w = off >> 5, sh = off & 31;
            const uint64_t low = v[i] & mask;
            b.ef_lo[w] |= uint32_t(low << sh);
            if (sh + lbits > 32) {
                b.ef_lo[w + 1] |= uint32_t(low >> (32 - sh));
            }
        }
        const uint64_t p = (uint64_t(v[i]) >> lbits) + i;
        b.ef_hi[p >> 6] |= uint64_t(1) << (p & 63);
    }
    // samples: bucket h starts right after the h-th zero of the unary array
    b.ef_samples.assign(1, 0);
    uint64_t zeros = 0, next = 64;
    for (uint64_t q = 0; q < nbits; q += 64) {
        uint64_t z = ~get64(b.ef_hi, q);
        if (nbits - q < 64) {
            z &= (uint64_t(1) << (nbits - q)) - 1;
        }
        const uint64_t c = popc(z);
        while (zeros + c >= next) {
            b.ef_samples.push_back(
                    uint32_t(q + select_in_word(z, int(next - zeros)) + 1));
            next += 64;
        }
        zeros += c;
    }
}

} // namespace

/*********************************************************
 * Codec
 *********************************************************/

OptimalKMeansCodec::OptimalKMeansCodec(
        int L_in,
        int g_in,
        int q_in,
        int sub_bits_in)
        : L(L_in), g(g_in), q(q_in), sub_bits(sub_bits_in) {
    FAISS_THROW_IF_NOT_FMT(L >= 3 && L <= 30, "L = %d out of range", L);
    FAISS_THROW_IF_NOT_FMT(g >= 1, "g = %d out of range", g);
    FAISS_THROW_IF_NOT_FMT(
            q == 0 || q == 1 || q == 2 || q == 4 || q == 8,
            "q = %d: must be 0, 1, 2, 4 or 8",
            q);
    FAISS_THROW_IF_NOT(sub_bits >= 1);
    sb = std::min(sub_bits, L);
    L1 = L / 2;
    binom.assign(33 * 33, 0);
    for (int i = 0; i <= 32; i++) {
        for (int j = 0; j <= 32; j++) {
            binom[i * 33 + j] = j == 0 ? 1
                    : i == 0
                    ? 0
                    : binom[(i - 1) * 33 + j - 1] + binom[(i - 1) * 33 + j];
        }
    }
    class_off.assign(sb + 2, 0);
    uint64_t acc = 0;
    for (int j = 0; j <= sb; j++) {
        class_off[j] = uint32_t(acc);
        acc += (uint64_t(binom[sb * 33 + j]) + g - 1) / g;
    }
    class_off[sb + 1] = uint32_t(acc);
    groups_per_sub = acc;
    ngroups = groups_per_sub << (L - sb);
}

uint32_t OptimalKMeansCodec::group(uint32_t z) const {
    const uint32_t w = z & ((uint32_t(1) << sb) - 1);
    // rank of w among the sb-bit words of the same popcount (increasing
    // order): sum of C(position, i) over its i-th set bit
    uint32_t rank = 0, m = w;
    int j = 0;
    while (m) {
        const int p = __builtin_ctz(m);
        m &= m - 1;
        j++;
        rank += binom[p * 33 + j];
    }
    return uint32_t((z >> sb) * groups_per_sub) + class_off[j] +
            rank / uint32_t(g);
}

size_t OptimalKMeansCodec::code_bytes() const {
    return (size_t(1) << L) * q / 8;
}

/*********************************************************
 * Blocks and levels
 *********************************************************/

int64_t OptimalKMeansCompressedBlock::find(uint32_t z) const {
    if (!k) {
        return -1;
    }
    const int lbits = ef_lbits;
    const uint64_t h = z >> lbits;
    const uint32_t zl = lbits ? z & ((uint32_t(1) << lbits) - 1) : 0;
    if ((h >> 6) >= ef_samples.size()) {
        return -1;
    }
    uint64_t q = ef_samples[h >> 6];
    int need = int(h & 63); // zeros to skip
    while (need > 0) {
        const uint64_t w = ~get64(ef_hi, q);
        const int c = popc(w);
        if (c >= need) {
            q += select_in_word(w, need) + 1;
            break;
        }
        need -= c;
        q += 64;
    }
    // the elements of bucket h, in increasing order
    for (uint64_t i = q - h; i < k; i++, q++) {
        if (!(get64(ef_hi, q) & 1)) {
            return -1;
        }
        const uint32_t lw = ef_low(ef_lo, i, lbits);
        if (lw == zl) {
            return int64_t(i);
        }
        if (lw > zl) {
            return -1;
        }
    }
    return -1;
}

std::vector<uint32_t> OptimalKMeansCompressedBlock::exact_offsets() const {
    std::vector<uint32_t> out(k);
    uint64_t i = 0;
    for (size_t w = 0; w < ef_hi.size() && i < k; w++) {
        uint64_t bits = ef_hi[w];
        while (bits && i < k) {
            const uint64_t p = w * 64 + __builtin_ctzll(bits);
            bits &= bits - 1;
            out[i] = uint32_t(
                    ((p - i) << ef_lbits) | ef_low(ef_lo, i, ef_lbits));
            i++;
        }
    }
    return out;
}

size_t OptimalKMeansCompressedBlock::nbytes() const {
    return C.size() * 8 + gmin.size() * 4 + step.size() * 4 + codes.size() +
            ef_lo.size() * 4 + ef_hi.size() * 8 + ef_samples.size() * 4 +
            e_cost.size() * 4 + e_split.size() * 8;
}

void OptimalKMeansCompressedBlock::write(IOWriter* f) const {
    uint32_t magic = 0x424d4b4f; // "OKMB"
    WRITE1(magic);
    WRITEVECTOR(C);
    WRITEVECTOR(gmin);
    WRITEVECTOR(step);
    WRITEVECTOR(codes);
    WRITE1(k);
    WRITE1(ef_lbits);
    WRITEVECTOR(ef_lo);
    WRITEVECTOR(ef_hi);
    WRITEVECTOR(ef_samples);
    WRITEVECTOR(e_cost);
    uint8_t cl = clamp;
    WRITE1(cl);
    WRITE1(ncert);
}

void OptimalKMeansCompressedBlock::read(IOReader* f) {
    uint32_t magic;
    READ1(magic);
    FAISS_THROW_IF_NOT_MSG(magic == 0x424d4b4f, "not a compressed block");
    READVECTOR(C);
    READVECTOR(gmin);
    READVECTOR(step);
    READVECTOR(codes);
    READ1(k);
    READ1(ef_lbits);
    READVECTOR(ef_lo);
    READVECTOR(ef_hi);
    READVECTOR(ef_samples);
    READVECTOR(e_cost);
    READ1_BOOL(clamp);
    READ1(ncert);
    e_split.clear();
}

/*********************************************************
 * Levels on disk
 *********************************************************/

struct OptimalKMeansDiskCacheState {
    std::mutex mu;
    size_t bytes = 0, peak = 0;
    uint64_t loads = 0;
    struct Entry {
        std::weak_ptr<OptimalKMeansLevelStorage> storage;
        uint64_t s;
        size_t nbytes;
    };
    std::list<Entry> fifo; // blocks in memory, oldest first
};

/// the blocks of a level in memory (disk mode)
struct OptimalKMeansLevelStorage {
    std::string dir;
    OptimalKMeansDiskCache* cache = nullptr;
    std::vector<std::shared_ptr<const OptimalKMeansCompressedBlock>> resident;
    /// entry of block s in the FIFO of the cache, if queued[s] (both under
    /// the mutex of the cache)
    std::vector<std::list<OptimalKMeansDiskCacheState::Entry>::iterator>
            fifo_pos;
    std::vector<uint8_t> queued;
    std::mutex stripes[256];

    std::mutex& stripe(uint64_t s) {
        return stripes[s & 255];
    }
    std::string path(uint64_t s, const char* ext) const {
        return dir + "/b" + std::to_string(s) + ext;
    }
};

namespace {

// block s of the storage is in memory: count it in the cache and release the
// oldest blocks beyond the budget (their readers keep them alive)
void cache_insert(
        const std::shared_ptr<OptimalKMeansLevelStorage>& st,
        uint64_t s,
        size_t nbytes) {
    OptimalKMeansDiskCacheState& cs = *st->cache->state;
    std::vector<std::pair<std::shared_ptr<OptimalKMeansLevelStorage>, uint64_t>>
            evict;
    {
        std::lock_guard<std::mutex> g(cs.mu);
        st->fifo_pos[s] = cs.fifo.insert(cs.fifo.end(), {st, s, nbytes});
        st->queued[s] = 1;
        cs.bytes += nbytes;
        cs.peak = std::max(cs.peak, cs.bytes);
        while (cs.bytes > st->cache->max_bytes && cs.fifo.size() > 1) {
            auto e = cs.fifo.front();
            cs.fifo.pop_front();
            cs.bytes -= e.nbytes;
            if (auto st2 = e.storage.lock()) {
                st2->queued[e.s] = 0;
                evict.emplace_back(st2, e.s);
            }
        }
    }
    for (auto& [st2, s2] : evict) {
        std::shared_ptr<const OptimalKMeansCompressedBlock> old;
        std::lock_guard<std::mutex> g(st2->stripe(s2));
        old.swap(st2->resident[s2]); // freed when the last reader is done
    }
}

} // namespace

OptimalKMeansDiskCache::OptimalKMeansDiskCache(size_t max_bytes_in)
        : max_bytes(max_bytes_in),
          state(std::make_shared<OptimalKMeansDiskCacheState>()) {}

size_t OptimalKMeansDiskCache::bytes() const {
    std::lock_guard<std::mutex> g(state->mu);
    return state->bytes;
}

size_t OptimalKMeansDiskCache::peak_bytes() const {
    std::lock_guard<std::mutex> g(state->mu);
    return state->peak;
}

uint64_t OptimalKMeansDiskCache::loads() const {
    std::lock_guard<std::mutex> g(state->mu);
    return state->loads;
}

OptimalKMeansCompressedLevel::OptimalKMeansCompressedLevel(
        int c_in,
        int a_in,
        int b_in,
        int n_in,
        const OptimalKMeansCodec& codec_in)
        : c(c_in), a(a_in), b(b_in), n(n_in), L(codec_in.L), codec(codec_in) {
    FAISS_THROW_IF_NOT_FMT(
            n >= L && n <= 40, "n = %d out of range (L = %d)", n, L);
    const size_t nb = size_t(1) << (n - L);
    blocks.resize(nb);
    block_k.assign(nb, 0);
    block_ncert.assign(nb, 0);
    block_nbytes.assign(nb, 0);
    block_clamp.assign(nb, 1);
}

void OptimalKMeansCompressedLevel::set_offsets(const double* o_in) {
    o.assign(o_in, o_in + L);
    const int L1 = codec.L1, L2 = L - L1;
    tlo.assign(size_t(1) << L1, 0.0);
    thi.assign(size_t(1) << L2, 0.0);
    // sums over the bits in increasing order
    for (int j = 0; j < L1; j++) {
        for (size_t i = 0; i < (size_t(1) << j); i++) {
            tlo[(size_t(1) << j) + i] = tlo[i] + o[j];
        }
    }
    for (int j = 0; j < L2; j++) {
        for (size_t i = 0; i < (size_t(1) << j); i++) {
            thi[(size_t(1) << j) + i] = thi[i] + o[L1 + j];
        }
    }
}

void OptimalKMeansCompressedLevel::set_disk_cache(
        const char* dir_in,
        OptimalKMeansDiskCache* cache) {
    FAISS_THROW_IF_NOT(dir_in && cache);
    dir = dir_in;
    storage = std::make_shared<OptimalKMeansLevelStorage>();
    storage->dir = dir;
    storage->cache = cache;
    storage->resident.resize(block_k.size());
    storage->fifo_pos.resize(block_k.size());
    storage->queued.assign(block_k.size(), 0);
    blocks.clear();
    blocks.shrink_to_fit();
}

void OptimalKMeansCompressedLevel::store_block(
        uint64_t s,
        OptimalKMeansCompressedBlock& blk) {
    FAISS_THROW_IF_NOT(s < block_k.size());
    block_k[s] = blk.k;
    block_ncert[s] = blk.ncert;
    block_clamp[s] = blk.clamp;
    if (!storage) {
        block_nbytes[s] = blk.nbytes();
        blocks[s] = std::move(blk);
        return;
    }
    {
        FileIOWriter fw(storage->path(s, ".spl").c_str());
        IOWriter* f = &fw;
        WRITEANDCHECK(blk.e_split.data(), blk.e_split.size());
    }
    blk.e_split.clear();
    blk.e_split.shrink_to_fit();
    {
        FileIOWriter fw(storage->path(s, ".blk").c_str());
        blk.write(&fw);
    }
    block_nbytes[s] = blk.nbytes();
    auto p = std::make_shared<const OptimalKMeansCompressedBlock>(
            std::move(blk));
    {
        std::lock_guard<std::mutex> g(storage->stripe(s));
        storage->resident[s] = p;
    }
    cache_insert(storage, s, block_nbytes[s]);
}

void OptimalKMeansCompressedLevel::drop_block(uint64_t s) {
    FAISS_THROW_IF_NOT(s < block_k.size());
    if (!storage) {
        return;
    }
    OptimalKMeansDiskCacheState& cs = *storage->cache->state;
    {
        std::lock_guard<std::mutex> g(cs.mu);
        if (storage->queued[s]) {
            cs.bytes -= storage->fifo_pos[s]->nbytes;
            cs.fifo.erase(storage->fifo_pos[s]);
            storage->queued[s] = 0;
        }
    }
    std::shared_ptr<const OptimalKMeansCompressedBlock> old;
    std::lock_guard<std::mutex> g(storage->stripe(s));
    old.swap(storage->resident[s]); // freed when the last reader is done
}

std::shared_ptr<const OptimalKMeansCompressedBlock>
OptimalKMeansCompressedLevel::get_block(uint64_t s) const {
    if (!storage) {
        // aliasing pointer without ownership: no reference counting
        return std::shared_ptr<const OptimalKMeansCompressedBlock>(
                std::shared_ptr<const OptimalKMeansCompressedBlock>(),
                &blocks[s]);
    }
    OptimalKMeansLevelStorage& st = *storage;
    {
        std::lock_guard<std::mutex> g(st.stripe(s));
        if (st.resident[s]) {
            return st.resident[s];
        }
    }
    auto blk = std::make_shared<OptimalKMeansCompressedBlock>();
    {
        FileIOReader fr(st.path(s, ".blk").c_str());
        blk->read(&fr);
    }
    std::shared_ptr<const OptimalKMeansCompressedBlock> p = blk;
    {
        std::lock_guard<std::mutex> g(st.stripe(s));
        if (st.resident[s]) { // loaded by another thread in the meantime
            return st.resident[s];
        }
        st.resident[s] = p;
    }
    {
        std::lock_guard<std::mutex> g(st.cache->state->mu);
        st.cache->state->loads++;
    }
    cache_insert(storage, s, p->nbytes());
    return p;
}

uint64_t OptimalKMeansCompressedLevel::exact_split(uint64_t s, int64_t i)
        const {
    if (!storage) {
        return blocks[s].e_split.at(i);
    }
    FileIOReader fr(storage->path(s, ".spl").c_str());
    FAISS_THROW_IF_NOT(fseek(fr.f, long(i) * 8, SEEK_SET) == 0);
    uint64_t v;
    IOReader* f = &fr;
    READ1(v);
    return v;
}

void OptimalKMeansCompressedLevel::serialize_block(
        uint64_t s,
        std::vector<uint8_t>& data) const {
    FAISS_THROW_IF_NOT(s < block_k.size());
    VectorIOWriter vw;
    IOWriter* f = &vw;
    const auto blk = get_block(s);
    blk->write(f);
    if (!storage) {
        WRITEVECTOR(blk->e_split);
    } else {
        std::vector<uint64_t> e_split(blk->k);
        FileIOReader fr(storage->path(s, ".spl").c_str());
        IOReader* r = &fr;
        if (blk->k) {
            size_t ret = (*r)(e_split.data(), 8, blk->k);
            FAISS_THROW_IF_NOT_FMT(
                    ret == blk->k, "cannot read the splits of block %zd", s);
        }
        WRITEVECTOR(e_split);
    }
    data.swap(vw.data);
}

void OptimalKMeansCompressedLevel::store_serialized_block(
        uint64_t s,
        size_t nbytes,
        const uint8_t* data) {
    ZeroCopyIOReader zr(data, nbytes);
    IOReader* f = &zr;
    OptimalKMeansCompressedBlock blk;
    blk.read(f);
    READVECTOR(blk.e_split);
    FAISS_THROW_IF_NOT(blk.e_split.size() == blk.k);
    store_block(s, blk);
}

double OptimalKMeansCompressedLevel::low_sum(uint32_t z) const {
    return tlo[z & ((uint32_t(1) << codec.L1) - 1)] + thi[z >> codec.L1];
}

float OptimalKMeansCompressedLevel::lower(uint64_t Y, bool* exact) const {
    const auto p = get_block(Y >> L);
    const OptimalKMeansCompressedBlock& blk = *p;
    const uint32_t z = uint32_t(Y & ((uint64_t(1) << L) - 1));
    const int64_t ix = blk.find(z);
    if (exact) {
        *exact = ix >= 0;
    }
    if (ix >= 0) {
        return blk.e_cost[ix];
    }
    const uint32_t g = codec.group(z);
    return optimal_kmeans_lower_bound(
            blk.C[popc(z)] + low_sum(z),
            blk.gmin[g],
            codec.q ? blk.step[g] : 0.f,
            get_code(blk.codes.data(), codec.q, z),
            codec.q,
            blk.clamp);
}

bool OptimalKMeansCompressedLevel::is_exact(uint64_t Y) const {
    return get_block(Y >> L)->find(uint32_t(Y & ((uint64_t(1) << L) - 1))) >= 0;
}

size_t OptimalKMeansCompressedLevel::nbytes() const {
    size_t s = 0;
    for (auto v : block_nbytes) {
        s += v;
    }
    return s;
}

uint64_t OptimalKMeansCompressedLevel::nexact() const {
    uint64_t s = 0;
    for (auto v : block_k) {
        s += v;
    }
    return s;
}

uint64_t OptimalKMeansCompressedLevel::ncert() const {
    uint64_t s = 0;
    for (auto v : block_ncert) {
        s += v;
    }
    return s;
}

bool OptimalKMeansCompressedLevel::nonneg() const {
    for (auto v : block_clamp) {
        if (!v) {
            return false;
        }
    }
    return true;
}

float optimal_kmeans_lower_bound(
        double off,
        float gmin,
        float step,
        int code,
        int q,
        bool clamp) {
    double lb = off + double(gmin);
    if (q) {
        lb = lb + double(code) * double(step);
    }
    float f = float(lb); // rounded down below
    if (double(f) > lb) {
        f = std::nextafter(f, -F_INF);
    }
    if (clamp) {
        f = f > 0 ? f : 0.0f;
    }
    return f;
}

/*********************************************************
 * Encoding and decoding
 *********************************************************/

void optimal_kmeans_encode_block(
        OptimalKMeansCompressedLevel* level,
        uint64_t s,
        const float* cost,
        const uint64_t* split,
        const OptimalKMeansCompressedLevel* in_a,
        const OptimalKMeansCompressedLevel* in_b,
        double f,
        const float* final_other) {
    const OptimalKMeansCodec& c = level->codec;
    const int L = c.L, q = c.q;
    const uint32_t S = uint32_t(1) << L;
    FAISS_THROW_IF_NOT_MSG(
            level->o.size() == size_t(L), "set_offsets was not called");
    FAISS_THROW_IF_NOT(s < level->block_k.size());
    OptimalKMeansCompressedBlock blk;

    // certification: the winning split uses two exact entries. The input
    // blocks are taken once per block (they may be loaded from disk).
    std::vector<uint8_t> cert(S);
    uint64_t ncert = 0;
    {
        using BlockPtr = std::shared_ptr<const OptimalKMeansCompressedBlock>;
        std::unordered_map<uint64_t, BlockPtr> ba, bb;
        auto exact = [&](const OptimalKMeansCompressedLevel* lv,
                         std::unordered_map<uint64_t, BlockPtr>& m,
                         uint64_t Y) {
            if (!lv) {
                return true;
            }
            auto it = m.find(Y >> L);
            if (it == m.end()) {
                it = m.emplace(Y >> L, lv->get_block(Y >> L)).first;
            }
            return it->second->find(uint32_t(Y & (S - 1))) >= 0;
        };
        for (uint32_t z = 0; z < S; z++) {
            const uint64_t Sx = (s << L) | z, l = split[z];
            const bool ok = exact(in_a, ba, l) && exact(in_b, bb, Sx ^ l);
            cert[z] = ok;
            ncert += ok;
        }
    }
    blk.ncert = ncert;

    // offsets: C per popcount = mean of (cost - low sum) over the finite
    // costs (+inf if there are none)
    std::vector<double> sum(L + 1, 0.0), cnt(L + 1, 0.0), r(S);
    for (uint32_t z = 0; z < S; z++) {
        const double low = level->low_sum(z);
        r[z] = low;
        if (std::isfinite(cost[z])) {
            sum[popc(z)] += double(cost[z]) - low;
            cnt[popc(z)] += 1;
        }
    }
    blk.C.resize(L + 1);
    for (int p = 0; p <= L; p++) {
        blk.C[p] = cnt[p] > 0 ? sum[p] / cnt[p]
                              : std::numeric_limits<double>::infinity();
    }
    // residuals (NaN for infinite costs)
    for (uint32_t z = 0; z < S; z++) {
        r[z] = std::isfinite(cost[z])
                ? double(cost[z]) - (blk.C[popc(z)] + r[z])
                : std::numeric_limits<double>::quiet_NaN();
    }

    // exact subset, among the certified entries
    std::vector<uint8_t> E(S, 0);
    if (f > 0 && !final_other) {
        // per popcount class: the smallest residuals
        std::vector<std::vector<uint32_t>> cand(L + 1);
        for (uint32_t z = 0; z < S; z++) {
            if (cert[z] && !std::isnan(r[z])) {
                cand[popc(z)].push_back(z);
            }
        }
        for (int p = 0; p <= L; p++) {
            const uint64_t size = c.binom[L * 33 + p];
            const uint64_t kq =
                    std::min<uint64_t>(size, uint64_t(std::ceil(f * size)));
            auto& v = cand[p];
            if (v.size() > kq) {
                std::nth_element(
                        v.begin(),
                        v.begin() + kq,
                        v.end(),
                        [&](uint32_t x, uint32_t y) {
                            return r[x] < r[y] || (r[x] == r[y] && x < y);
                        });
                v.resize(kq);
            }
            for (uint32_t z : v) {
                E[z] = 1;
            }
        }
    } else if (f > 0) {
        // smallest final candidate values
        std::vector<double> score(S);
        std::vector<uint32_t> cand;
        for (uint32_t z = 0; z < S; z++) {
            score[z] = double(cost[z]) + double(final_other[z]);
            if (cert[z] && std::isfinite(score[z])) {
                cand.push_back(z);
            }
        }
        const uint64_t kq =
                std::min<uint64_t>(S, uint64_t(std::ceil(f * double(S))));
        if (cand.size() > kq) {
            std::nth_element(
                    cand.begin(),
                    cand.begin() + kq,
                    cand.end(),
                    [&](uint32_t x, uint32_t y) {
                        return score[x] < score[y] ||
                                (score[x] == score[y] && x < y);
                    });
            cand.resize(kq);
        }
        for (uint32_t z : cand) {
            E[z] = 1;
        }
    }

    // group bounds of the other entries
    const size_t G = c.ngroups;
    std::vector<double> mn(G, std::numeric_limits<double>::infinity()),
            mx(G, -std::numeric_limits<double>::infinity());
    {
        GroupIterator gi(c);
        for (uint32_t z = 0; z < S; z++) {
            const uint32_t g = gi.next(z);
            if (!E[z] && !std::isnan(r[z])) {
                mn[g] = std::min(mn[g], r[z]);
                mx[g] = std::max(mx[g], r[z]);
            }
        }
    }
    blk.gmin.resize(G);
    if (q) {
        blk.step.resize(G);
    }
    for (size_t g = 0; g < G; g++) {
        if (!std::isfinite(mn[g])) { // no entry
            mn[g] = mx[g] = 0;
        }
        float g32 = float(mn[g]);
        if (double(g32) > mn[g]) {
            g32 = std::nextafter(g32, -F_INF);
        }
        blk.gmin[g] = g32;
        if (q) {
            const double st = (mx[g] - double(g32)) / double((1 << q) - 1);
            float s32 = float(st);
            if (double(s32) > st) {
                s32 = std::nextafter(s32, -F_INF);
            }
            blk.step[g] = s32 > 0 ? s32 : 0.f;
        }
    }
    std::vector<uint8_t> code(S, 0);
    if (q) {
        GroupIterator gi(c);
        for (uint32_t z = 0; z < S; z++) {
            const uint32_t g = gi.next(z);
            if (E[z] || std::isnan(r[z])) {
                continue;
            }
            const double sg = double(blk.step[g]);
            if (sg > 0) {
                const double cd = std::floor((r[z] - double(blk.gmin[g])) / sg);
                if (std::isfinite(cd)) {
                    code[z] =
                            uint8_t(std::min<double>(
                                    std::max<double>(cd, 0), (1 << q) - 1));
                }
            }
        }
    }
    blk.clamp = true;
    for (uint32_t z = 0; z < S; z++) {
        if (std::signbit(cost[z])) {
            blk.clamp = false;
            break;
        }
    }
    // rounding safety: every bound <= the cost it replaces
    for (int it = 0;; it++) {
        FAISS_THROW_IF_NOT_MSG(it < 256, "could not round the bounds");
        bool bad_any = false;
        std::vector<uint8_t> gbad(G, 0);
        GroupIterator gi(c);
        for (uint32_t z = 0; z < S; z++) {
            const uint32_t g = gi.next(z);
            if (E[z]) {
                continue;
            }
            const float lb = optimal_kmeans_lower_bound(
                    blk.C[popc(z)] + level->low_sum(z),
                    blk.gmin[g],
                    q ? blk.step[g] : 0.f,
                    code[z],
                    q,
                    blk.clamp);
            if (lb > cost[z]) {
                bad_any = true;
                if (q && code[z] > 0) {
                    code[z]--;
                } else {
                    gbad[g] = 1;
                }
            }
        }
        if (!bad_any) {
            break;
        }
        for (size_t g = 0; g < G; g++) {
            if (gbad[g]) {
                blk.gmin[g] = std::nextafter(blk.gmin[g], -F_INF);
            }
        }
    }
    if (q) {
        const int per = 8 / q;
        blk.codes.assign(c.code_bytes(), 0);
        for (uint32_t z = 0; z < S; z++) {
            blk.codes[z / per] |= uint8_t(code[z] << (q * (z % per)));
        }
    }
    std::vector<uint32_t> e_off;
    for (uint32_t z = 0; z < S; z++) {
        if (E[z]) {
            e_off.push_back(z);
            blk.e_cost.push_back(cost[z]);
            blk.e_split.push_back(split[z]);
        }
    }
    ef_encode(e_off, L, blk);
    level->store_block(s, blk);
}

void optimal_kmeans_decode_block(
        const OptimalKMeansCompressedLevel& level,
        uint64_t s,
        float* out,
        uint8_t* exact) {
    const OptimalKMeansCodec& c = level.codec;
    FAISS_THROW_IF_NOT(s < level.block_k.size());
    const auto p = level.get_block(s);
    const OptimalKMeansCompressedBlock& blk = *p;
    const uint32_t S = uint32_t(1) << c.L;
    FAISS_THROW_IF_NOT_MSG(blk.C.size() == size_t(c.L + 1), "empty block");
    GroupIterator gi(c);
    for (uint32_t z = 0; z < S; z++) {
        const uint32_t g = gi.next(z);
        out[z] = optimal_kmeans_lower_bound(
                blk.C[popc(z)] + level.low_sum(z),
                blk.gmin[g],
                c.q ? blk.step[g] : 0.f,
                get_code(blk.codes.data(), c.q, z),
                c.q,
                blk.clamp);
    }
    if (exact) {
        memset(exact, 0, S);
    }
    const std::vector<uint32_t> eo = blk.exact_offsets();
    for (uint64_t i = 0; i < blk.k; i++) {
        out[eo[i]] = blk.e_cost[i];
        if (exact) {
            exact[eo[i]] = 1;
        }
    }
}

/*********************************************************
 * Exact recomputation
 *********************************************************/

namespace {

constexpr int MEMO_SHARDS = 256;
constexpr int PAR_BITS = 16; // rows with >= 2^PAR_BITS candidates use tasks
constexpr int MAX_LEVEL = 65;

/** parallel loop over [0, n) as OpenMP tasks (nested loops are balanced
 * over the threads of the enclosing parallel region); serial without
 * OpenMP 4.5 */
template <class F>
void parallel_for(size_t n, F& f) {
#if defined(_OPENMP) && _OPENMP >= 201511
#pragma omp taskloop grainsize(1) shared(f)
    for (size_t i = 0; i < n; i++) {
        f(i);
    }
#else
    for (size_t i = 0; i < n; i++) {
        f(i);
    }
#endif
}

struct Memo {
    struct Shard {
        std::unordered_map<uint64_t, std::pair<float, uint64_t>> m;
        std::shared_mutex mu;
    };
    Shard shards[MEMO_SHARDS];
    // lock-free filter of the memoized entries (one bit per hash): most
    // lookups are misses
    static constexpr int FILT_BITS = 26;
    std::unique_ptr<std::atomic<uint64_t>[]> filt{
            new std::atomic<uint64_t>[size_t(1) << (FILT_BITS - 6)]()};
    std::atomic<uint64_t> rows{0};

    Shard& shard(uint64_t Y) {
        return shards[(Y * 0x9E3779B97F4A7C15ull) >> 56];
    }
    static uint64_t fh(uint64_t Y) {
        return (Y * 0xD6E8FEB86659FD93ull) >> (64 - FILT_BITS);
    }
    bool maybe(uint64_t Y) const {
        const uint64_t h = fh(Y);
        return (filt[h >> 6].load(std::memory_order_acquire) >> (h & 63)) & 1;
    }
    void mark(uint64_t Y) {
        const uint64_t h = fh(Y);
        filt[h >> 6].fetch_or(
                uint64_t(1) << (h & 63), std::memory_order_release);
    }
    bool get(uint64_t Y, std::pair<float, uint64_t>& v) {
        if (!maybe(Y)) {
            return false;
        }
        Shard& sh = shard(Y);
        std::shared_lock<std::shared_mutex> g(sh.mu);
        auto it = sh.m.find(Y);
        if (it == sh.m.end()) {
            return false;
        }
        v = it->second;
        return true;
    }
    void put(uint64_t Y, std::pair<float, uint64_t> v) {
        Shard& sh = shard(Y);
        std::unique_lock<std::shared_mutex> g(sh.mu);
        sh.m[Y] = v;
        mark(Y); // after the insertion: a reader that sees the bit finds it
    }
};

/// a decoded block
struct Dense {
    std::vector<float> v;
    std::vector<uint8_t> ex; // empty: every entry exact
    size_t bytes() const {
        return 4 * v.size() + ex.size();
    }
};

bool lex_less(float c1, uint64_t l1, float c2, uint64_t l2) {
    return c1 < c2 || (c1 == c2 && l1 < l2);
}

} // namespace

struct OptimalKMeansExactEngineState {
    const OptimalKMeansCost1* t1 = nullptr;
    int n = 0, L = 0, nthreads = 1;
    size_t max_candidates = 0, cache_max = 4;
    const OptimalKMeansCompressedLevel* levels[MAX_LEVEL] = {};
    std::unique_ptr<Memo> memo[MAX_LEVEL];

    // LRU cache of decoded blocks
    std::mutex cache_mutex;
    using LruList = std::list<std::pair<uint64_t, std::shared_ptr<Dense>>>;
    LruList lru;
    std::unordered_map<uint64_t, LruList::iterator> where;
    std::unordered_map<uint64_t, std::shared_future<std::shared_ptr<Dense>>>
            inflight;

    uint64_t mask() const {
        return (uint64_t(1) << L) - 1;
    }

    const OptimalKMeansCompressedLevel& level(int c) const {
        FAISS_THROW_IF_NOT_FMT(
                c > 1 && c < MAX_LEVEL && levels[c],
                "level %d not registered",
                c);
        return *levels[c];
    }

    // block blk of level c, decoded (one decoder per block)
    std::shared_ptr<Dense> dense(int c, uint64_t blk) {
        const uint64_t key = (uint64_t(c) << 48) | blk;
        std::promise<std::shared_ptr<Dense>> prom;
        {
            std::unique_lock<std::mutex> g(cache_mutex);
            auto it = where.find(key);
            if (it != where.end()) {
                lru.splice(lru.begin(), lru, it->second);
                return it->second->second;
            }
            auto fi = inflight.find(key);
            if (fi != inflight.end()) {
                auto fut = fi->second;
                g.unlock();
                return fut.get();
            }
            inflight[key] = prom.get_future().share();
        }
        auto d = std::make_shared<Dense>();
        const size_t size = size_t(1) << L;
        d->v.resize(size);
        if (c == 1) {
            // 64 sub-ranges in parallel
            const int sub = L >= 12 ? 6 : 0;
            const size_t len = size >> sub;
            auto part = [&](size_t i) {
                const uint64_t lo = (blk << L) + i * len;
                t1->range(lo, lo + len, d->v.data() + i * len);
            };
            parallel_for(size_t(1) << sub, part);
        } else {
            d->ex.resize(size);
            optimal_kmeans_decode_block(
                    level(c), blk, d->v.data(), d->ex.data());
        }
        std::lock_guard<std::mutex> g(cache_mutex);
        lru.emplace_front(key, d);
        where[key] = lru.begin();
        while (lru.size() > cache_max) {
            where.erase(lru.back().first);
            lru.pop_back();
        }
        inflight.erase(key);
        prom.set_value(d);
        return d;
    }

    // stored value of entry Y of level c and whether it is exact
    std::pair<float, bool> lower(int c, uint64_t Y) {
        if (c == 1) {
            return {t1->entry(Y), true};
        }
        bool ex;
        const float v = level(c).lower(Y, &ex);
        if (ex) {
            return {v, true};
        }
        std::pair<float, uint64_t> m;
        if (memo[c]->get(Y, m)) {
            return {m.first, true};
        }
        return {v, false};
    }

    // exact (cost, split) of entry Y of level c
    std::pair<float, uint64_t> value(int c, uint64_t Y) {
        if (c == 1) {
            return {t1->entry(Y), 0};
        }
        const OptimalKMeansCompressedLevel& lv = level(c);
        {
            const auto b = lv.get_block(Y >> L);
            const int64_t ix = b->find(uint32_t(Y & mask()));
            if (ix >= 0) { // (the split is only needed by the backtracking)
                return {b->e_cost[ix], lv.exact_split(Y >> L, ix)};
            }
        }
        std::pair<float, uint64_t> r;
        if (memo[c]->get(Y, r)) {
            return r;
        }
        memo[c]->rows++;
        // large rows use the threads
        r = row(Y, lv.a, lv.b, popc(Y) >= PAR_BITS);
        memo[c]->put(Y, r);
        return r;
    }

    struct Cand {
        float c;
        uint64_t l;
    };

    // enumerate the candidates l = P | x of row Y (A = level a, B = level b),
    // x subset of free (low bits of Y), P fixed: fn(cost, l, exact)
    template <class F>
    void chunk(uint64_t Y, int a, int b, uint64_t P, uint64_t free, F&& fn) {
        const uint64_t Ylo = Y & mask();
        if (popc(Ylo) >= L - 6) { // large: decode both blocks
            auto A = dense(a, P >> L), B = dense(b, (Y ^ P) >> L);
            const uint64_t plo = P & mask();
            for (uint64_t x = 0;;) {
                const uint64_t la = plo | x, r = Ylo ^ la;
                const float cv = A->v[la] + B->v[r];
                const bool ex = (A->ex.empty() || A->ex[la]) &&
                        (B->ex.empty() || B->ex[r]);
                fn(cv, P | x, ex);
                if (x == free) {
                    break;
                }
                x = (x - free) & free;
            }
        } else {
            for (uint64_t x = 0;;) {
                const uint64_t l = P | x;
                auto va = lower(a, l), vb = lower(b, Y ^ l);
                fn(va.first + vb.first, l, va.second && vb.second);
                if (x == free) {
                    break;
                }
                x = (x - free) & free;
            }
        }
    }

    // the chunks of row Y are the subsets P of Y minus free: the high bits,
    // plus top low bits when parallel, for enough chunks (of at least
    // 2^CHUNK_BITS candidates: smaller tasks cost more than they run)
    uint64_t free_bits(uint64_t Y, bool parallel) const {
        constexpr int CHUNK_BITS = 12;
        uint64_t free = Y & mask();
        if (parallel && nthreads > 1) {
            int nch = popc(Y >> L);
            while (nch < 63 && (uint64_t(1) << nch) < uint64_t(8 * nthreads) &&
                   popc(free) > CHUNK_BITS) {
                free &= ~(uint64_t(1) << (63 - __builtin_clzll(free)));
                nch++;
            }
        }
        return free;
    }

    template <class F>
    void for_chunks(uint64_t Y, uint64_t free, bool parallel, F&& per_chunk) {
        const uint64_t fixed = Y & ~free;
        std::vector<uint64_t> ps;
        for (uint64_t x = 0;;) {
            ps.push_back(x);
            if (x == fixed) {
                break;
            }
            x = (x - fixed) & fixed;
        }
        auto fn = [&](size_t i) { per_chunk(i, ps[i]); };
        if (!parallel || ps.size() == 1 || nthreads <= 1) {
            for (size_t i = 0; i < ps.size(); i++) {
                fn(i);
            }
        } else {
            parallel_for(ps.size(), fn);
        }
    }

    // exact value of candidate cd of row Y, refined one side at a time (the
    // other stored value is a lower bound); +inf if it cannot beat (pc, pl)
    float refine(
            uint64_t Y,
            int a,
            int b,
            const Cand& cd,
            bool phave,
            float pc,
            uint64_t pl) {
        auto la = lower(a, cd.l), lb = lower(b, Y ^ cd.l);
        const float va = la.second ? la.first : value(a, cd.l).first;
        if (phave && !lb.second && !lex_less(va + lb.first, cd.l, pc, pl)) {
            return F_INF;
        }
        const float vb = lb.second ? lb.first : value(b, Y ^ cd.l).first;
        return va + vb;
    }

    std::pair<float, uint64_t> row(uint64_t Y, int a, int b, bool parallel) {
        const uint64_t NONE = ~uint64_t(0);
        // pass 1: best exact candidate
        const uint64_t free = free_bits(Y, parallel);
        const size_t nch = size_t(1) << popc(Y & ~free);
        std::vector<Cand> best1(nch, Cand{F_INF, NONE});
        for_chunks(Y, free, parallel, [&](size_t i, uint64_t P) {
            Cand bc{F_INF, NONE};
            chunk(Y, a, b, P, free, [&](float cv, uint64_t l, bool ex) {
                if (ex && lex_less(cv, l, bc.c, bc.l)) {
                    bc = Cand{cv, l};
                }
            });
            best1[i] = bc;
        });
        float bc = F_INF;
        uint64_t bl = NONE;
        for (auto& cd : best1) {
            if (lex_less(cd.c, cd.l, bc, bl)) {
                bc = cd.c;
                bl = cd.l;
            }
        }
        bool have = bl != NONE;
        auto cmp = [](const Cand& x, const Cand& y) {
            return lex_less(x.c, x.l, y.c, y.l);
        };
        // next passes: the non-exact candidates below the best value, by
        // increasing lower bound, at most max_candidates per pass
        bool lower_set = false;
        Cand low{0, 0};
        while (true) {
            const float bc0 = bc;
            const uint64_t bl0 = bl;
            const bool have0 = have;
            // a chunk that keeps too many candidates is cut at a threshold;
            // the pass handles the candidates below the smallest threshold
            // and the next pass starts there
            std::vector<std::vector<Cand>> parts(nch);
            const size_t ccap = std::min<size_t>(
                    max_candidates,
                    std::max<size_t>(
                            4 * max_candidates / nch,
                            std::min<size_t>(32768, max_candidates)));
            std::vector<Cand> cuts(nch, Cand{F_INF, NONE});
            std::vector<uint8_t> was_cut(nch, 0);
            for_chunks(Y, free, parallel, [&](size_t i, uint64_t P) {
                auto& v = parts[i];
                chunk(Y, a, b, P, free, [&](float cv, uint64_t l, bool ex) {
                    if (ex || (have0 && !lex_less(cv, l, bc0, bl0)) ||
                        (lower_set && lex_less(cv, l, low.c, low.l)) ||
                        (was_cut[i] &&
                         !lex_less(cv, l, cuts[i].c, cuts[i].l))) {
                        return;
                    }
                    v.push_back(Cand{cv, l});
                    if (v.size() > 2 * ccap) {
                        std::nth_element(
                                v.begin(), v.begin() + ccap, v.end(), cmp);
                        cuts[i] = v[ccap];
                        was_cut[i] = 1;
                        v.resize(ccap);
                    }
                });
            });
            bool truncated = false;
            Cand thr{F_INF, NONE};
            for (size_t i = 0; i < nch; i++) {
                if (was_cut[i] && (!truncated || cmp(cuts[i], thr))) {
                    thr = cuts[i];
                    truncated = true;
                }
            }
            std::vector<Cand> all;
            for (auto& p : parts) {
                for (auto& cd : p) {
                    if (!truncated || cmp(cd, thr)) {
                        all.push_back(cd);
                    }
                }
            }
            parts.clear();
            if (all.size() > max_candidates) {
                std::nth_element(
                        all.begin(),
                        all.begin() + max_candidates,
                        all.end(),
                        cmp);
                thr = all[max_candidates];
                truncated = true;
                all.resize(max_candidates);
            }
            std::sort(all.begin(), all.end(), cmp);
            auto update = [&](float v, uint64_t l) {
                if (v != F_INF && (!have || lex_less(v, l, bc, bl))) {
                    bc = v;
                    bl = l;
                    have = true;
                }
            };
            if (!parallel || nthreads <= 1) {
                for (auto& cd : all) {
                    if (have && !lex_less(cd.c, cd.l, bc, bl)) {
                        break;
                    }
                    update(refine(Y, a, b, cd, have, bc, bl), cd.l);
                }
            } else {
                refine_parallel(Y, a, b, all, have, bc, bl, update);
            }
            if (!truncated) {
                break;
            }
            lower_set = true;
            low = thr;
            if (have && !lex_less(low.c, low.l, bc, bl)) {
                break;
            }
        }
        return {bc, bl};
    }

    // the sorted candidates refined by batches in parallel, against the best
    // value at the start of the batch
    template <class U>
    void refine_parallel(
            uint64_t Y,
            int a,
            int b,
            const std::vector<Cand>& all,
            bool& have,
            float& bc,
            uint64_t& bl,
            U& update) {
        size_t pos = 0, B = size_t(nthreads);
        // a candidate with a large sub-row is refined alone (its row uses
        // the threads)
        auto big = [&](const Cand& cd) {
            return (popc(cd.l) >= PAR_BITS && !lower(a, cd.l).second) ||
                    (popc(Y ^ cd.l) >= PAR_BITS && !lower(b, Y ^ cd.l).second);
        };
        while (pos < all.size()) {
            if (have && !lex_less(all[pos].c, all[pos].l, bc, bl)) {
                break;
            }
            if (big(all[pos])) {
                update(refine(Y, a, b, all[pos], have, bc, bl), all[pos].l);
                pos++;
                continue;
            }
            size_t end = pos;
            while (end < all.size() && end < pos + B && !big(all[end])) {
                end++;
            }
            // small total work (sum of the sub-row sizes): serially, with
            // the current best value
            double work = 0;
            for (size_t j = pos; j < end; j++) {
                const Cand& cd = all[j];
                if (!lower(a, cd.l).second) {
                    work += std::ldexp(1.0, popc(cd.l));
                }
                if (!lower(b, Y ^ cd.l).second) {
                    work += std::ldexp(1.0, popc(Y ^ cd.l));
                }
            }
            if (work < double(1 << 17)) {
                for (; pos < end; pos++) {
                    const Cand& cd = all[pos];
                    if (have && !lex_less(cd.c, cd.l, bc, bl)) {
                        break;
                    }
                    update(refine(Y, a, b, cd, have, bc, bl), cd.l);
                }
                continue;
            }
            std::vector<float> res(end - pos, F_INF);
            const bool phave = have;
            const float pc = bc;
            const uint64_t pl = bl;
            auto fn = [&](size_t jj) {
                const Cand& cd = all[pos + jj];
                if (phave && !lex_less(cd.c, cd.l, pc, pl)) {
                    return;
                }
                res[jj] = refine(Y, a, b, cd, phave, pc, pl);
            };
            parallel_for(end - pos, fn);
            for (size_t j = pos; j < end; j++) {
                const Cand& cd = all[j];
                if (have && !lex_less(cd.c, cd.l, bc, bl)) {
                    break;
                }
                update(res[j - pos], cd.l);
            }
            pos = end;
            B = std::min<size_t>(B * 2, 16 * size_t(nthreads));
        }
    }
};

OptimalKMeansExactEngine::OptimalKMeansExactEngine(
        const OptimalKMeansCost1* t1,
        int n,
        int L,
        const OptimalKMeansExactEngineParams& params_in)
        : params(params_in) {
    FAISS_THROW_IF_NOT(t1 && t1->n == n);
    FAISS_THROW_IF_NOT_FMT(
            L >= 1 && L <= n && n <= 40, "n = %d, L = %d out of range", n, L);
    state = std::make_shared<OptimalKMeansExactEngineState>();
    OptimalKMeansExactEngineState& s = *state;
    s.t1 = t1;
    s.n = n;
    s.L = L;
    s.nthreads = params.nthreads > 0 ? params.nthreads : omp_get_max_threads();
    s.max_candidates = std::max<size_t>(params.max_candidates, 1);
    s.cache_max = std::max<size_t>(4, params.cache_bytes / ((size_t(5) << L)));
}

OptimalKMeansExactEngine::~OptimalKMeansExactEngine() {}

void OptimalKMeansExactEngine::add_level(
        const OptimalKMeansCompressedLevel* level) {
    FAISS_THROW_IF_NOT(level);
    FAISS_THROW_IF_NOT_FMT(
            level->c > 1 && level->c < MAX_LEVEL, "level %d", level->c);
    FAISS_THROW_IF_NOT(level->n == state->n && level->L == state->L);
    state->levels[level->c] = level;
    state->memo[level->c].reset(new Memo());
}

namespace {

// run fn in a parallel region of nthreads threads, from one thread (the
// others run the tasks)
template <class F>
void run_parallel(int nthreads, F&& fn) {
#if defined(_OPENMP) && _OPENMP >= 201511
#pragma omp parallel num_threads(nthreads)
#pragma omp single
    fn();
#else
    (void)nthreads;
    fn();
#endif
}

// level c and the levels below it are registered (exceptions cannot leave
// the OpenMP tasks)
void check_levels(const OptimalKMeansExactEngineState& s, int c) {
    if (c == 1) {
        return;
    }
    const OptimalKMeansCompressedLevel& lv = s.level(c);
    check_levels(s, lv.a);
    check_levels(s, lv.b);
}

} // namespace

void OptimalKMeansExactEngine::row(
        uint64_t Y,
        int a,
        int b,
        float* cost,
        uint64_t* split) {
    check_levels(*state, a);
    check_levels(*state, b);
    FAISS_THROW_IF_NOT((Y >> state->n) == 0);
    std::pair<float, uint64_t> r;
    run_parallel(state->nthreads, [&]() { r = state->row(Y, a, b, true); });
    *cost = r.first;
    *split = r.second;
}

void OptimalKMeansExactEngine::value(
        int c,
        uint64_t Y,
        float* cost,
        uint64_t* split) {
    check_levels(*state, c);
    FAISS_THROW_IF_NOT((Y >> state->n) == 0);
    std::pair<float, uint64_t> r;
    run_parallel(state->nthreads, [&]() { r = state->value(c, Y); });
    *cost = r.first;
    *split = r.second;
}

uint64_t OptimalKMeansExactEngine::rows(int c) const {
    return c > 1 && c < MAX_LEVEL && state->memo[c]
            ? state->memo[c]->rows.load()
            : 0;
}

} // namespace faiss
