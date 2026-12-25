# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import datetime
import tempfile
import unittest
import numpy as np
import torch
import torch.distributed as dist
from faiss.contrib.e_means import DistributedEmeans, DistributedNumpyEmeans


def _real_case(rank, address, numpy_state):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=address,
        timeout=datetime.timedelta(seconds=240),
    )
    try:
        size, share = 2**24 + 2, 2**23 + 1
        initial = np.array([[0], [1]], dtype="float32")
        options = dict(
            nepochs=1,
            batch_size=size,
            alpha0=1,
            seed=7,
            unused_threshold=0,
            assignment_chunk_size=1 << 18,
        )
        cls = DistributedNumpyEmeans if numpy_state else DistributedEmeans
        model = cls(
            1,
            2,
            group=dist.group.WORLD,
            transport="dense",
            **options,
            **({} if numpy_state else {"quantizer": None}),
        )
        model.begin(
            size, initial.copy() if numpy_state else torch.from_numpy(initial.copy())
        )
        rows = np.full((share, 1), np.float32(0.1), dtype="float32")
        values = rows if numpy_state else torch.from_numpy(rows)
        cut = share // 3 if rank == 0 else share // 2
        partial = model.accumulate(values[:cut])
        assert partial["sums"] is None and partial["counts"] is None
        model.accumulate(values[:0])
        stats = model.accumulate(values[cut:])
        assert stats["n"] == share
        model.update(stats)
        def host(x):
            return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else x
        np.testing.assert_array_equal(
            host(stats["sums"])[:, 0], [size * float(np.float32(0.1)), 0]
        )
        np.testing.assert_array_equal(host(stats["counts"]), [size, 0])
        model.end_epoch()
        actual = host(model.finalize())
        np.testing.assert_allclose(
            actual, [[np.float32(0.1)], [1]], rtol=0, atol=np.spacing(np.float32(0.1))
        )
        np.testing.assert_array_equal(rows, np.full_like(rows, np.float32(0.1)))
    finally:
        dist.destroy_process_group()


class TestPrecisionBoundary(unittest.TestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "Gloo required"
    )
    def test_real_before_loss_statistics_and_final_mean(self):
        for numpy_state in (False, True):
            with (
                self.subTest(numpy=numpy_state),
                tempfile.TemporaryDirectory() as directory,
            ):
                torch.multiprocessing.spawn(
                    _real_case,
                    args=("file://" + directory + "/group", numpy_state),
                    nprocs=2,
                    join=True,
                )
