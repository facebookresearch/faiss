# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import torch

from faiss.contrib.e_means import cute as backend


class TestBf16Pitch(unittest.TestCase):
    def test_large_meta_allocations_keep_legal_layouts(self):
        # Near-2**31 address admission cannot be exercised with an economical real allocation.
        rows = 2**31 // 16
        backend._check_padded_span('rows', rows, 1)
        value = backend._aligned_operand(rows, 1, 'meta', torch.bfloat16)
        self.assertEqual(tuple(value.shape), (rows, 1))
        self.assertLess(rows * value.stride(0), 2**31)
        with self.assertRaisesRegex(ValueError, 'signed int32'):
            backend._check_padded_span('rows', 2**31 // 8, 1)


if __name__ == '__main__':
    unittest.main()
