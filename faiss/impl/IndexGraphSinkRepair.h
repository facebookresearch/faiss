/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <faiss/Index.h>
#include <faiss/impl/GraphSinkRepair.h>
#include <faiss/impl/platform_macros.h>

namespace faiss::detail {

FAISS_API GraphSinkRepairCallbacks make_index_graph_sink_callbacks(
        const Index& index,
        const Index& storage,
        idx_t n,
        const uint8_t* x,
        NumericType numeric_type,
        const Index* codec,
        const SearchParameters* search_params);

} // namespace faiss::detail
