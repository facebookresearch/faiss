/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/IndexBinary.h>

namespace faiss {

/** Build an index with the sequence of processing steps described in
 *  the string.
 *
 *  In the patterns below, braces mark numeric parameters; the braces
 *  themselves are not part of an actual description:
 *
 *  - "HNSW{M},Flat": HNSW graph index with M neighbors per node and
 *    flat (uncompressed) storage, e.g. "HNSW32,Flat".
 *  - "IVF{nlist},Flat": inverted-file index with nlist inverted
 *    lists and flat storage, e.g. "IVF3k,Flat" (nlist = 3072; the
 *    "k" suffix multiplies the value by 1024).
 *  - "IVF{nlist},PQ{M}x{nbits}": inverted-file index whose vectors
 *    are product-quantized with M subquantizers and nbits bits per
 *    subquantizer index, e.g. "IVF50,PQ28x4fs_64" (the trailing
 *    "fs_64" selects the fast-scan variant).
 *
 *  See the index-factory wiki page for the full factory-string
 *  syntax:
 *  https://github.com/facebookresearch/faiss/wiki/The-index-factory
 *
 *  @param d dimension of the vectors to index
 *  @param description factory string describing the index
 *  @param metric distance metric used by the index
 *  @param own_invlists whether to maintain the inverted lists within
 *         the Faiss index (only applicable to IndexIVF*)
 */
Index* index_factory(
        int d,
        const char* description,
        MetricType metric = METRIC_L2,
        // Whether to maintain inverted list within faiss index (only applicable
        // to IndexIVF*)
        bool own_invlists = true);

/// set to > 0 to get more logs from index_factory
FAISS_API extern int index_factory_verbose;

IndexBinary* index_binary_factory(
        int d,
        const char* description,
        bool own_invlists = true);

} // namespace faiss
