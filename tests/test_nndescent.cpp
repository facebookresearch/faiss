/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <numeric>
#include <vector>

#include <faiss/IndexNNDescent.h>
#include <faiss/impl/FaissAssert.h>
#include <gtest/gtest.h>

namespace faiss {
namespace {

struct AddOnceStorage : IndexFlatL2 {
    using IndexFlatL2::IndexFlatL2;

    void add(idx_t n, const float* x) override {
        FAISS_THROW_IF_MSG(ntotal > 0, "read-only storage");
        IndexFlatL2::add(n, x);
    }
};

// the graph stays valid if the storage rejects more vectors
TEST(NNDescent, RejectedAdd) {
    std::vector<float> xb(700);
    std::iota(xb.begin(), xb.end(), 0.0f);
    AddOnceStorage storage(1);
    IndexNNDescent index(&storage, 4);
    index.add(xb.size(), xb.data());
    EXPECT_THROW(index.add(1, xb.data()), FaissException);

    const float xq = 333.0f;
    idx_t label;
    float distance;
    index.nndescent.search_L = 20;
    index.search(1, &xq, 1, &distance, &label);
    EXPECT_EQ(label, 333);
}

} // namespace
} // namespace faiss
