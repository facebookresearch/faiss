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
from faiss.contrib.e_means import (
    EmeansBalanced,
    DistributedEmeans,
    DistributedEmeansBalanced,
    DistributedNumpyEmeansBalanced,
)
from faiss.contrib.e_means import NumpyEmeansBalanced, QuantizedEmeans

NCCL_GPU = (
    dist.is_available()
    and dist.is_nccl_available()
    and torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() >= (8, 0)
)


def _balanced_worker(rank, world, address, backend, numpy_state=False, large=False):
    cuda = backend == "nccl"
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend,
        rank=rank,
        world_size=world,
        init_method=address,
        timeout=datetime.timedelta(seconds=240),
    )
    group = dist.new_group([1, 2]) if world == 3 else dist.group.WORLD
    try:
        if world == 3 and rank == 0:
            # Keep WORLD alive while the subgroup initializes and runs.
            dist.barrier()
            return
        member = dist.get_rank(group)
        device = torch.device("cuda", rank) if cuda else torch.device("cpu")
        def array(x):
            return x.cpu().numpy() if numpy_state else x
        if large:
            values = ([0] * 76800 + [4] * 76800 + [9] * 76800 + [-4] * 31744) * 2
            rows = torch.tensor(
                [[x, x] for x in values], dtype=torch.float32, device=device
            )
            initial = torch.tensor(
                [[0, 0], [4, 4], [9, 9], [-4, -4]], dtype=torch.float32, device=device
            )
            options = dict(
                nepochs=1,
                polish_epochs=0,
                batch_size=len(rows),
                alpha0=1,
                cap_factor=1,
                cap_anneal=False,
                unused_threshold=0,
            )
            reference = NumpyEmeansBalanced(2, 4, **options)
            reference.begin(len(rows), initial.cpu().numpy())
            expected = reference.step_batch(rows.cpu().numpy())
            reference.end_epoch()
            reference.finalize()
            cls = (
                DistributedNumpyEmeansBalanced
                if numpy_state
                else DistributedEmeansBalanced
            )
            model = cls(
                2,
                4,
                group=group,
                **options,
            )
            model.begin(len(rows), array(initial))
            actual = model.step_batch(array(rows.chunk(2)[member]))
            model.end_epoch()
            model.finalize()
            np.testing.assert_array_equal(
                torch.as_tensor(actual).cpu().numpy(),
                np.array_split(expected, 2)[member],
            )
            np.testing.assert_array_equal(
                torch.as_tensor(model.centroids).cpu().numpy(), reference.centroids
            )
            assert model.cap_stats["moved"] > 0 and model.cap_stats["evicted"] > 0
        else:
            initial = torch.tensor(
                [[1, 1], [4, 4], [9, 9], [100, 100]], dtype=torch.float32, device=device
            )
            values = [1] * 9 + [4] * 3 + [9] * 2 + [-4] * 2
            skew = torch.tensor(
                [[x, x] for x in values], dtype=torch.float32, device=device
            )
            options = dict(
                nepochs=2,
                polish_epochs=1,
                batch_size=16,
                alpha0=0.5,
                cap_anneal=False,
                donor_rule="largest",
            )
            cls = (
                DistributedNumpyEmeansBalanced
                if numpy_state
                else DistributedEmeansBalanced
            )
            ref_cls = NumpyEmeansBalanced if numpy_state else EmeansBalanced
            extra = {} if numpy_state else dict(cuda_graphs=False)
            model = cls(2, 4, group=group, **options, **extra)
            reference = ref_cls(2, 4, **options, **extra)
            model.begin(128, array(initial))
            reference.begin(128, array(initial))
            for _ in range(2):
                for _ in range(8):
                    expected = reference.step_batch(array(skew))
                    actual = model.step_batch(array(skew.chunk(2)[member]))
                    torch.testing.assert_close(
                        torch.as_tensor(actual, device=device),
                        torch.as_tensor(expected, device=device).chunk(2)[member],
                        rtol=0,
                        atol=0,
                    )
                model.end_epoch()
                reference.end_epoch()
            model.finalize()
            reference.finalize()
            for a, b in (
                (model.centroids, reference.centroids),
                (model.bias, reference.bias),
                (model.obj, reference.obj),
            ):
                torch.testing.assert_close(
                    torch.as_tensor(a, device=device),
                    torch.as_tensor(b, device=device),
                    rtol=0,
                    atol=0,
                )
            assert (
                model.n_splits == reference.n_splits
                and model.n_inplace == reference.n_inplace
            )
            assert model.n_splits + model.n_inplace > 0 and model.cap_stats["moved"] > 0
            if not cuda:
                one_pass = dict(options, nepochs=1, polish_epochs=0)
                fresh = cls(2, 4, group=group, **one_pass, **extra)
                fresh.begin(16, array(initial))
                local = skew.chunk(2)[member]
                try:
                    fresh.step_batch(array(local[:-1] if member == 0 else local))
                except (ValueError, RuntimeError):
                    pass
                else:
                    raise AssertionError("unequal public shares were accepted")
                fresh.step_batch(array(local))
                fresh.end_epoch()
                fresh.finalize()
            if not numpy_state:
                try:
                    cls(2, 4, group=group, cuda_graphs=True, **options).begin(
                        128, initial
                    )
                except ValueError:
                    pass
                else:
                    raise AssertionError("distributed CUDA graphs were accepted")
        if world == 3:
            dist.barrier()
    finally:
        if world == 3 and rank in (1, 2):
            dist.destroy_process_group(group)
        dist.destroy_process_group()


def _ordinary_worker(rank, address):
    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=address,
        timeout=datetime.timedelta(seconds=120),
    )
    try:
        rows = torch.tensor([[0], [2], [10], [12]] * 4, dtype=torch.float32)
        initial = torch.tensor([[0], [10]], dtype=torch.float32)
        for transport in ("dense", "sparse"):
            options = dict(
                nepochs=1, batch_size=8, alpha0=1, unused_threshold=0, quantizer=None
            )
            model = DistributedEmeans(
                1, 2, group=dist.group.WORLD, transport=transport, **options
            )
            reference = QuantizedEmeans(1, 2, **options)
            model.begin(16, initial)
            reference.begin(16, initial)
            for begin in (0, 8):
                whole = rows[begin : begin + 8]
                local = whole.chunk(2)[rank]
                partial = model.accumulate(local[:2])
                assert partial["sums"] is None
                model.update(model.accumulate(local[2:]))
                reference.update(reference.accumulate(whole))
            model.end_epoch()
            reference.end_epoch()
            torch.testing.assert_close(
                model.finalize(), reference.finalize(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                model.assign(rows)[1], reference.assign(rows)[1], rtol=0, atol=0
            )
    finally:
        dist.destroy_process_group()


def _wide_worker(rank, address, backend):
    cuda = backend == "nccl"
    if cuda:
        torch.cuda.set_device(rank)
    dist.init_process_group(
        backend,
        rank=rank,
        world_size=2,
        init_method=address,
        timeout=datetime.timedelta(seconds=240),
    )
    try:
        device = torch.device("cuda", rank) if cuda else torch.device("cpu")
        share = 2**24
        rows = torch.empty(share, 1, device=device)
        rows.fill_(1 if rank == 0 else 99)
        if rank == 1:
            rows[0] = 1
        model = DistributedEmeansBalanced(
            1,
            2,
            group=dist.group.WORLD,
            nepochs=1,
            polish_epochs=0,
            batch_size=2 * share,
            alpha0=1,
            u=1,
            cap_mode=None,
            unused_threshold=0,
        )
        model.begin(
            2 * share, torch.tensor([[0], [100]], device=device, dtype=torch.float32)
        )
        model.step_batch(rows)
        model.end_epoch()
        model.finalize()
        torch.testing.assert_close(
            model.centroids,
            torch.tensor([[1], [99]], device=device, dtype=torch.float32),
            rtol=0,
            atol=0,
        )
        torch.testing.assert_close(
            model.bias, torch.tensor([-(2**-24), 2**-24], device=device), rtol=0, atol=0
        )
    finally:
        dist.destroy_process_group()


def _position_worker(rank, address):
    # A public row batch beyond 2**32 cannot fit in CI memory.
    from faiss.contrib.e_means.balanced_distributed import _boundaries

    dist.init_process_group(
        "gloo",
        rank=rank,
        world_size=2,
        init_method=address,
        timeout=datetime.timedelta(seconds=120),
    )
    try:
        model = DistributedEmeansBalanced(
            1, 1, group=dist.group.WORLD, nepochs=1, polish_epochs=0, batch_size=8
        )
        model.begin(8, torch.zeros(1, 1))
        positions = torch.arange(4, dtype=torch.int64) + 2**32 + rank * 4
        records = torch.stack(
            (torch.zeros_like(positions), torch.zeros_like(positions), positions), 1
        )
        boundary = _boundaries(
            records,
            torch.tensor([8]),
            5,
            dist.group.WORLD,
            model._root_rank,
            model._agree,
        )
        assert boundary.tolist() == [[0, 2**32 + 4]]
    finally:
        dist.destroy_process_group()


class TestDistributed(unittest.TestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "Gloo required"
    )
    def test_public_balanced_batches_and_subgroup(self):
        for numpy_state in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                torch.multiprocessing.spawn(
                    _balanced_worker,
                    args=(3, "file://" + directory + "/group", "gloo", numpy_state),
                    nprocs=3,
                    join=True,
                )

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "Gloo required"
    )
    def test_public_large_global_cap(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _balanced_worker,
                args=(2, "file://" + directory + "/group", "gloo", False, True),
                nprocs=2,
                join=True,
            )

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "Gloo required"
    )
    def test_public_ordinary_transport(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _ordinary_worker,
                args=("file://" + directory + "/group",),
                nprocs=2,
                join=True,
            )

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "Gloo required"
    )
    def test_public_global_wide_bias(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _wide_worker,
                args=("file://" + directory + "/group", "gloo"),
                nprocs=2,
                join=True,
            )

    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "Gloo required"
    )
    def test_int64_position_order(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _position_worker,
                args=("file://" + directory + "/group",),
                nprocs=2,
                join=True,
            )

    @unittest.skipUnless(
        NCCL_GPU and torch.cuda.device_count() >= 2, "NCCL and two SM80+ GPUs required"
    )
    def test_public_cuda_balanced_and_global_cap(self):
        for large in (False, True):
            with tempfile.TemporaryDirectory() as directory:
                torch.multiprocessing.spawn(
                    _balanced_worker,
                    args=(2, "file://" + directory + "/group", "nccl", False, large),
                    nprocs=2,
                    join=True,
                )

    @unittest.skipUnless(
        NCCL_GPU and torch.cuda.device_count() >= 2, "NCCL and two SM80+ GPUs required"
    )
    def test_public_cuda_global_wide_bias(self):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(
                _wide_worker,
                args=("file://" + directory + "/group", "nccl"),
                nprocs=2,
                join=True,
            )
