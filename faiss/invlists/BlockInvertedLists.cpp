/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/index_io.h>
#include <faiss/invlists/BlockInvertedLists.h>

#include <memory>

#include <faiss/impl/CodePacker.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>

#include <faiss/impl/io.h>
#include <faiss/impl/io_macros.h>

namespace faiss {

BlockInvertedLists::BlockInvertedLists(
        size_t nlist_in,
        size_t n_per_block_in,
        size_t block_size_in)
        : InvertedLists(nlist_in, InvertedLists::INVALID_CODE_SIZE),
          n_per_block(n_per_block_in),
          block_size(block_size_in) {
    ids.resize(nlist_in);
    codes.resize(nlist_in);
}

BlockInvertedLists::BlockInvertedLists(
        size_t nlist_in,
        const CodePacker* packer_in)
        : InvertedLists(nlist_in, InvertedLists::INVALID_CODE_SIZE),
          n_per_block(packer_in->nvec),
          block_size(packer_in->block_size),
          packer(packer_in) {
    ids.resize(nlist_in);
    codes.resize(nlist_in);
}

BlockInvertedLists::BlockInvertedLists()
        : InvertedLists(0, InvertedLists::INVALID_CODE_SIZE) {}

size_t BlockInvertedLists::add_entries(
        size_t list_no,
        size_t n_entry,
        const idx_t* ids_in,
        const uint8_t* code) {
    if (n_entry == 0) {
        return 0;
    }
    FAISS_THROW_IF_NOT(list_no < nlist);
    FAISS_THROW_IF_NOT(n_per_block > 0);
    FAISS_THROW_IF_NOT(block_size > 0);
    size_t o = ids[list_no].size();
    if (o % n_per_block == 0) {
        // copy whole blocks
        size_t o_block = o / n_per_block;
        size_t n_new_block = (n_entry + n_per_block - 1) / n_per_block;
        ids[list_no].resize(o + n_entry);
        codes[list_no].resize((o_block + n_new_block) * block_size);
        memcpy(&codes[list_no][o_block * block_size],
               code,
               n_new_block * block_size);
    } else {
        FAISS_THROW_IF_NOT_MSG(packer, "missing code packer");
        resize(list_no, o + n_entry);
        std::vector<uint8_t> buffer(packer->code_size);
        for (size_t i = 0; i < n_entry; i++) {
            packer->unpack_1(code, i, buffer.data());
            packer->pack_1(buffer.data(), i + o, codes[list_no].data());
        }
    }
    memcpy(&ids[list_no][o], ids_in, sizeof(ids_in[0]) * n_entry);
    return o;
}

size_t BlockInvertedLists::add_entry(
        size_t list_no,
        idx_t theid,
        const uint8_t* code,
        void* /*inverted_list_context*/) {
    FAISS_THROW_IF_NOT(list_no < nlist);
    FAISS_THROW_IF_NOT_MSG(packer, "missing code packer");
    size_t o = ids[list_no].size();
    resize(list_no, o + 1);
    uint8_t* block = codes[list_no].data() + (o / n_per_block) * block_size;
    packer->pack_1(code, o % n_per_block, block);
    ids[list_no][o] = theid;
    return o;
}

size_t BlockInvertedLists::list_size(size_t list_no) const {
    assert(list_no < nlist);
    return ids[list_no].size();
}

const uint8_t* BlockInvertedLists::get_codes(size_t list_no) const {
    assert(list_no < nlist);
    return codes[list_no].get();
}

size_t BlockInvertedLists::remove_ids(const IDSelector& sel) {
    idx_t nremove = 0;
#pragma omp parallel for reduction(+ : nremove)
    for (idx_t i = 0; i < static_cast<idx_t>(nlist); i++) {
        std::vector<uint8_t> buffer(packer->code_size);
        idx_t l = ids[i].size(), j = 0;
        while (j < l) {
            if (sel.is_member(ids[i][j])) {
                l--;
                ids[i][j] = ids[i][l];
                packer->unpack_1(codes[i].data(), l, buffer.data());
                packer->pack_1(buffer.data(), j, codes[i].data());
            } else {
                j++;
            }
        }
        idx_t orig_size = ids[i].size();
        resize(i, l);
        nremove += orig_size - l;
    }

    return nremove;
}

const idx_t* BlockInvertedLists::get_ids(size_t list_no) const {
    assert(list_no < nlist);
    return ids[list_no].data();
}

const uint8_t* BlockInvertedLists::get_single_code(
        size_t list_no,
        size_t offset) const {
    FAISS_THROW_IF_NOT(list_no < nlist);
    FAISS_THROW_IF_NOT(offset < ids[list_no].size());
    FAISS_THROW_IF_NOT_MSG(packer, "missing code packer");
    auto code = std::make_unique<uint8_t[]>(packer->code_size);
    const uint8_t* block =
            codes[list_no].data() + (offset / n_per_block) * block_size;
    packer->unpack_1(block, offset % n_per_block, code.get());
    return code.release();
}

void BlockInvertedLists::release_codes(size_t list_no, const uint8_t* codes_in)
        const {
    // get_codes returns the list itself, get_single_code a new buffer
    if (codes_in != codes[list_no].get()) {
        delete[] codes_in;
    }
}

void BlockInvertedLists::resize(size_t list_no, size_t new_size) {
    ids[list_no].resize(new_size);
    size_t prev_nbytes = codes[list_no].size();
    size_t n_block = (new_size + n_per_block - 1) / n_per_block;
    size_t new_nbytes = n_block * block_size;
    codes[list_no].resize(new_nbytes);
    if (prev_nbytes < new_nbytes) {
        // set new elements to 0
        memset(codes[list_no].data() + prev_nbytes,
               0,
               new_nbytes - prev_nbytes);
    }
}

void BlockInvertedLists::update_entries(
        size_t,
        size_t,
        size_t,
        const idx_t*,
        const uint8_t*) {
    FAISS_THROW_MSG("not implemented");
}

BlockInvertedLists::~BlockInvertedLists() {
    delete packer;
}

/**************************************************
 * IO hook implementation
 **************************************************/

BlockInvertedListsIOHook::BlockInvertedListsIOHook()
        : InvertedListsIOHook("ilbl", typeid(BlockInvertedLists).name()) {}

void BlockInvertedListsIOHook::write(const InvertedLists* ils_in, IOWriter* f)
        const {
    uint32_t h = fourcc("ilbl");
    WRITE1(h);
    const BlockInvertedLists* il =
            dynamic_cast<const BlockInvertedLists*>(ils_in);
    WRITE1(il->nlist);
    WRITE1(il->code_size);
    WRITE1(il->n_per_block);
    WRITE1(il->block_size);

    for (size_t i = 0; i < il->nlist; i++) {
        WRITEVECTOR(il->ids[i]);
        WRITEVECTOR(il->codes[i]);
    }
}

InvertedLists* BlockInvertedListsIOHook::read(IOReader* f, int /* io_flags */)
        const {
    auto il = std::make_unique<BlockInvertedLists>();
    READ1(il->nlist);
    {
        auto limit_ = get_deserialization_loop_limit();
        if (limit_ > 0) {
            FAISS_THROW_IF_NOT_FMT(
                    static_cast<size_t>(il->nlist) <= limit_,
                    "BlockInvertedLists nlist=%zd exceeds "
                    "deserialization_loop_limit of %zd",
                    static_cast<size_t>(il->nlist),
                    limit_);
        }
    }
    READ1(il->code_size);
    READ1(il->n_per_block);
    READ1(il->block_size);

    {
        auto limit = get_deserialization_loop_limit();
        if (limit > 0) {
            FAISS_THROW_IF_NOT_FMT(
                    il->nlist <= limit,
                    "BlockInvertedLists nlist=%zd exceeds "
                    "deserialization_loop_limit of %zd",
                    il->nlist,
                    limit);
        }
    }

    FAISS_THROW_IF_NOT_FMT(
            il->n_per_block > 0,
            "invalid BlockInvertedLists n_per_block %zd (must be > 0)",
            il->n_per_block);
    FAISS_THROW_IF_NOT_FMT(
            il->block_size > 0,
            "invalid BlockInvertedLists block_size %zd (must be > 0)",
            il->block_size);

    il->ids.resize(il->nlist);
    il->codes.resize(il->nlist);

    for (size_t i = 0; i < il->nlist; i++) {
        READVECTOR(il->ids[i]);
        READVECTOR(il->codes[i]);
        size_t n_ids = il->ids[i].size();
        size_t n_block = (n_ids + il->n_per_block - 1) / il->n_per_block;
        size_t expected_codes_size = mul_no_overflow(
                n_block, il->block_size, "BlockInvertedLists codes");
        FAISS_THROW_IF_NOT_FMT(
                il->codes[i].size() == expected_codes_size,
                "BlockInvertedLists list %zd: codes size %zd does not "
                "match expected %zd (ids=%zd, n_per_block=%zd, "
                "block_size=%zd)",
                i,
                il->codes[i].size(),
                expected_codes_size,
                n_ids,
                il->n_per_block,
                il->block_size);
    }

    return il.release();
}

} // namespace faiss
