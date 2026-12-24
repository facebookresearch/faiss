# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import struct
import tempfile
import unittest
from pathlib import Path

import numpy as np

from faiss.contrib.vecs_io import bvecs_iter_chunked


def write_chunk(folder, number, vectors):
    path = Path(folder) / f"chunk_{number:04d}.bvecs"
    with path.open("wb") as f:
        for vector in vectors:
            f.write(struct.pack("<i", len(vector)))
            f.write(bytes(vector))
    return path


class TestBvecsChunked(unittest.TestCase):

    def test_mismatched_chunk_dimension_divisible_size(self):
        with tempfile.TemporaryDirectory() as folder:
            write_chunk(folder, 0, [[10, 20]])
            write_chunk(folder, 1, [[1, 2, 3, 4, 5, 6, 7, 8]])
            with self.assertRaisesRegex(
                ValueError, r"chunk_0001\.bvecs.*expected 2, got 8"
            ):
                list(bvecs_iter_chunked(folder, batch_size=10))

    def test_mismatched_chunk_dimension_nondivisible_size(self):
        with tempfile.TemporaryDirectory() as folder:
            write_chunk(folder, 0, [[10, 20]])
            write_chunk(folder, 1, [[1, 2, 3]])
            with self.assertRaisesRegex(
                ValueError, r"chunk_0001\.bvecs.*expected 2, got 3"
            ):
                list(bvecs_iter_chunked(folder, batch_size=10))

    def test_mismatched_record_dimension(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_chunk(folder, 0, [[1, 2], [3, 4]])
            with path.open("r+b") as f:
                f.seek(6)
                f.write(struct.pack("<i", 3))
            batches = bvecs_iter_chunked(folder, batch_size=1)
            np.testing.assert_array_equal(next(batches), [[1, 2]])
            with self.assertRaisesRegex(
                ValueError, r"chunk_0000\.bvecs.*expected 2"
            ):
                next(batches)

    def test_truncated_record(self):
        with tempfile.TemporaryDirectory() as folder:
            path = write_chunk(folder, 0, [[1, 2], [3, 4]])
            with path.open("r+b") as f:
                f.truncate(11)
            with self.assertRaisesRegex(
                ValueError, r"chunk_0000\.bvecs.*incomplete record"
            ):
                list(bvecs_iter_chunked(folder))

    def test_truncated_header(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "chunk_0000.bvecs").write_bytes(b"\x02\x00")
            with self.assertRaisesRegex(
                ValueError, r"chunk_0000\.bvecs.*incomplete dimension header"
            ):
                list(bvecs_iter_chunked(folder))

    def test_invalid_dimension(self):
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "chunk_0000.bvecs").write_bytes(
                struct.pack("<i", -1)
            )
            with self.assertRaisesRegex(
                ValueError, r"chunk_0000\.bvecs.*invalid dimension -1"
            ):
                list(bvecs_iter_chunked(folder))

    def test_valid_batches_across_chunks(self):
        vectors = np.arange(27, dtype=np.uint8).reshape(9, 3)
        with tempfile.TemporaryDirectory() as folder:
            write_chunk(folder, 0, vectors[:2])
            write_chunk(folder, 1, vectors[2:3])
            write_chunk(folder, 2, vectors[3:])
            batches = list(bvecs_iter_chunked(folder, batch_size=4))
            self.assertEqual([len(b) for b in batches], [4, 4, 1])
            np.testing.assert_array_equal(np.vstack(batches), vectors)

    def test_valid_batch_stays_memory_mapped(self):
        with tempfile.TemporaryDirectory() as folder:
            write_chunk(folder, 0, [[1, 2, 3], [4, 5, 6]])
            batch = next(bvecs_iter_chunked(folder, batch_size=2))
            self.assertIsInstance(batch, np.memmap)
            np.testing.assert_array_equal(batch, [[1, 2, 3], [4, 5, 6]])
