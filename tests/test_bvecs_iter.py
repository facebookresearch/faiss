# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from faiss.contrib.vecs_io import bvecs_iter


def write_records(path, vectors):
    with path.open("wb") as f:
        for vector in vectors:
            f.write(struct.pack("<i", len(vector)))
            f.write(bytes(vector))


class TestBvecsIter(unittest.TestCase):

    def test_mismatched_dimensions_divisible_size(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.bvecs"
            write_records(path, [[10, 20], list(range(1, 9))])
            with self.assertRaisesRegex(
                ValueError, "record 1: expected 2, got 8"
            ):
                list(bvecs_iter(path, batch_size=100))

    def test_mismatch_in_later_batch(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.bvecs"
            write_records(path, [[10, 20], list(range(1, 9))])
            batches = bvecs_iter(path, batch_size=1)
            np.testing.assert_array_equal(next(batches), [[10, 20]])
            with self.assertRaisesRegex(
                ValueError, "record 1: expected 2, got 8"
            ):
                next(batches)

    def test_truncated_header(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.bvecs"
            for raw in (b"", b"\x02\x00"):
                with self.subTest(raw=raw):
                    path.write_bytes(raw)
                    with self.assertRaisesRegex(
                        ValueError, "incomplete dimension header"
                    ):
                        list(bvecs_iter(path))

    def test_invalid_dimension(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.bvecs"
            for dim in (0, -1):
                with self.subTest(dim=dim):
                    path.write_bytes(struct.pack("<i", dim))
                    with self.assertRaisesRegex(
                        ValueError, f"invalid dimension {dim}"
                    ):
                        list(bvecs_iter(path))

    def test_truncated_record(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.bvecs"
            write_records(path, [[1, 2], [3, 4]])
            with path.open("r+b") as f:
                f.truncate(11)
            with self.assertRaisesRegex(ValueError, "incomplete record"):
                list(bvecs_iter(path))

    def test_valid_multiple_batches(self):
        vectors = np.arange(21, dtype=np.uint8).reshape(7, 3)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "vectors.bvecs"
            write_records(path, vectors)
            batches = list(bvecs_iter(path, batch_size=3))
            self.assertEqual([len(b) for b in batches], [3, 3, 1])
            np.testing.assert_array_equal(np.vstack(batches), vectors)
            for batch in batches:
                self.assertIsInstance(batch, np.memmap)
                self.assertEqual(batch.dtype, np.uint8)
