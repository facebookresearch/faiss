# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Small independent laws for caller-driven replicated floating revival."""
import datetime
import gc
import tempfile
import unittest

import numpy as np
import torch
import torch.distributed as dist

from faiss.contrib.e_means import DistributedEmeans, DistributedNumpyEmeans, NumpyEmeans
from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer


def _host(value):
    return value.detach().cpu().numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


def _agree(value, group):
    tensor = torch.from_numpy(value) if isinstance(value, np.ndarray) else value
    copies = [torch.empty_like(tensor) for _ in range(dist.get_world_size(group))]
    dist.all_gather(copies, tensor, group=group)
    for other in copies:
        torch.testing.assert_close(tensor, other, rtol=0, atol=0)


class _DecodedCast(CastQuantizer):
    def decode(self, codes):
        return super().decode(codes) + .125


def _caller_case(group, device, transport, *, numpy_state=False, dtype=torch.float32,
                 centered=False, custom_decode=False, mixed=False, epochs=1, calibrated=False,
                 reference_group=None):
    rank = dist.get_rank(group)
    initial_cpu = np.array([[100.], [200.], [0.], [300.], [400.], [500.], [600.], [2.]], dtype='float32')
    initial = initial_cpu.copy() if numpy_state else torch.from_numpy(initial_cpu).to(device)
    options = dict(nepochs=epochs, batch_size=4, alpha0=.5, seed=7, assignment_chunk_size=1)
    q = None
    if centered or custom_decode:
        q = (_DecodedCast if custom_decode else CastQuantizer)(1, torch.bfloat16, center=True)
        q.train(torch.full((2, 1), 100., device=device))
    if calibrated:
        q = Int8Quantizer(1)
        q.train(initial)
    input_dtype = torch.int8 if calibrated else torch.float32 if q is not None else dtype
    if numpy_state:
        model = DistributedNumpyEmeans(1, 8, group=group, transport=transport, **options)
        reference = NumpyEmeans(1, 8, **options)
    else:
        model = DistributedEmeans(1, 8, group=group, transport=transport, quantizer=q, **options)
        reference = (DistributedEmeans(1, 8, group=reference_group, transport=transport, quantizer=q, **options)
                     if calibrated else QuantizedEmeans(1, 8, quantizer=q, **options))
    caller_initial = initial + 1000 * rank
    saved_initial = _host(caller_initial).copy()
    population = 28 if epochs == 2.5 else 26  # Includes a real global tail.
    model.begin(population, caller_initial)
    reference.begin(population, initial)
    np.testing.assert_array_equal(_host(caller_initial), saved_initial)
    empty = np.empty((0, 1), dtype='float32') if numpy_state else torch.empty((0, 1), dtype=input_dtype, device=device)
    model.accumulate(empty)
    reference.accumulate(empty)
    for _epoch, epoch_n in enumerate(model.recipe['epoch_rows']):
        for _step, begin in enumerate(range(0, epoch_n, 4)):
            full_cpu = np.array([[0.], [.5], [2.], [2.5]], dtype='float32')
            n = min(4, epoch_n - begin)
            full = full_cpu[:n] if numpy_state else torch.from_numpy(full_cpu[:n]).to(device=device, dtype=torch.float32 if calibrated else input_dtype)
            if calibrated:
                full = q.compute_codes(full)
            local = full[rank * (n // 2):(rank + 1) * (n // 2)]
            if calibrated:
                before = _host(full).copy()
                values = _host(q.decode(local)).astype('float64')
                centers = _host(q.decode(q.compute_codes(model.current_centroids()))).astype('float64')
                labels = ((values[:, None] - centers[None]) ** 2).sum(2).argmin(1)
                expected_sums = np.zeros((8, 1), dtype='float64')
                np.add.at(expected_sums, labels, values)
                expected_counts = np.bincount(labels, minlength=8)
            if rank == 0 and len(local) > 1:
                partial = model.accumulate(local[:1])
                assert partial['sums'] is None
                model.accumulate(empty)
                stats = model.accumulate(local[1:])
            else:
                stats = model.accumulate(local)
            if calibrated:
                np.testing.assert_allclose(_host(stats['sums']), expected_sums, rtol=1e-5, atol=1e-5)
                np.testing.assert_array_equal(_host(stats['counts']), expected_counts)
            reference_stats = reference.accumulate(full)
            # S/N are caller-owned copies. Removal remains the documented
            # borrowed model provenance object, consumed by the shared EMA.
            stats = dict(stats, **{name: value.copy() if isinstance(value, np.ndarray) else value.clone() if isinstance(value, torch.Tensor) else value
                                   for name, value in stats.items() if name in ('sums', 'counts', 'objective')})
            saved_sums, saved_counts = _host(stats['sums']).copy(), _host(stats['counts']).copy()
            if mixed:
                assert not numpy_state
                stats = dict(stats, sums=stats['sums'].double().requires_grad_(),
                             counts=stats['counts'].double().requires_grad_(),
                             objective=stats['objective'].clone().requires_grad_())
                reference_stats = dict(reference_stats, sums=reference_stats['sums'].double(),
                                       counts=reference_stats['counts'].double())
            model.update(stats)
            reference.update(reference_stats)
            np.testing.assert_array_equal(_host(stats['sums']), saved_sums)
            np.testing.assert_array_equal(_host(stats['counts']), saved_counts)
            _agree(model.current_centroids(), group)
            if calibrated:
                np.testing.assert_array_equal(_host(full), before)
        model.end_epoch()
        reference.end_epoch()
    assert model.n_splits == reference.n_splits and model.n_splits > 0
    actual, expected = _host(model.finalize()), _host(reference.finalize())
    # The singleton distributed reference shares the documented replica stream.
    # Floating local references can exchange donor/child IDs with the RNG's sign.
    np.testing.assert_allclose(actual if calibrated else np.sort(actual, axis=0),
                               expected if calibrated else np.sort(expected, axis=0), rtol=1e-5, atol=1e-5)
    np.testing.assert_allclose(_host(model.obj), _host(reference.obj), rtol=1e-5, atol=1e-5)


def _worker(rank, world, rendezvous, cuda=False, subgroup=False):
    torch.set_num_threads(1)
    if cuda:
        torch.cuda.set_device(rank)
    device = torch.device('cuda', rank) if cuda else torch.device('cpu')
    dist.init_process_group('nccl' if cuda else 'gloo', init_method=rendezvous,
                            rank=rank, world_size=world, timeout=datetime.timedelta(seconds=120))
    group = dist.new_group([1, 2]) if subgroup else dist.group.WORLD
    try:
        if not subgroup or rank in (1, 2):
            for transport in ('dense', 'sparse', 'auto'):
                _caller_case(group, device, transport, epochs=2.5 if subgroup else 1)
                if not cuda:
                    _caller_case(group, device, transport, numpy_state=True)
                    _caller_case(group, device, transport, mixed=True)
            if cuda:
                for dtype in (torch.float16, torch.bfloat16):
                    _caller_case(group, device, 'sparse', dtype=dtype)
                _caller_case(group, device, 'dense', dtype=torch.bfloat16, centered=True)
                _caller_case(group, device, 'dense', dtype=torch.bfloat16, custom_decode=True)
                if torch.cuda.get_device_capability(device) in ((8, 0), (9, 0), (10, 0)):
                    # Every process creates groups in the same order; each owns one.
                    singletons = [dist.new_group([r]) for r in range(world)]
                    try:
                        _caller_case(group, device, 'sparse', calibrated=True, epochs=2.5,
                                     reference_group=singletons[rank])
                    finally:
                        dist.destroy_process_group(singletons[rank])
        dist.barrier()
    finally:
        # Release test-owned cycles before the caller-owned group joins Gloo work.
        gc.collect()
        if subgroup:
            dist.destroy_process_group(group)
        del group
        dist.destroy_process_group()


class TestReplicatedFloating(unittest.TestCase):
    def spawn(self, *, cuda=False, subgroup=False):
        with tempfile.TemporaryDirectory() as directory:
            torch.multiprocessing.spawn(_worker, args=(3 if subgroup else 2, 'file://' + directory + '/group', cuda, subgroup),
                                        nprocs=3 if subgroup else 2, join=True)

    def test_cpu_gloo_global_cost_and_typed_transports(self):
        self.spawn()

    def test_cpu_gloo_nonzero_global_root_and_fractional_budget(self):
        self.spawn(subgroup=True)

    @unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip and dist.is_nccl_available()
                         and torch.cuda.device_count() >= 2 and torch.cuda.get_device_capability() >= (8, 0),
                         'two NVIDIA SM80+ GPUs/NCCL required for BF16 arms')
    def test_two_gpu_nccl_native_cast_and_centered_cost(self):
        self.spawn(cuda=True)
