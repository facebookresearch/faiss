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

struct DistanceOnlyStorage : IndexFlatL2 {
    using IndexFlatL2::IndexFlatL2;

    void reconstruct(idx_t, float*) const override {
        FAISS_THROW_MSG("reconstruct is not supported");
    }
};

TEST(NNDescent, DistanceOnlyStorage) {
    std::vector<float> xb(700);
    std::iota(xb.begin(), xb.end(), 0.0f);
    DistanceOnlyStorage storage(1);
    IndexNNDescent index(&storage, 4);
    index.add(xb.size(), xb.data());

    const float xq = 333.0f;
    idx_t label;
    float distance;
    index.nndescent.search_L = 20;
    index.search(1, &xq, 1, &distance, &label);
    EXPECT_EQ(label, 333);
    EXPECT_EQ(distance, 0.0f);
}

} // namespace
} // namespace faiss
