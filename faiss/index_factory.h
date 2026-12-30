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
