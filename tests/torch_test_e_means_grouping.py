# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Focused optional-import, grouping, capture and storage-ownership checks."""

import importlib.util
import importlib.metadata
from pathlib import Path
import subprocess
import sys
import unittest
from unittest import mock
import warnings

import torch

PATH = Path(importlib.util.find_spec(
    'faiss.contrib.e_means.e_means_grouping').origin).resolve()
spec = importlib.util.spec_from_file_location('owned_e_means_grouping', PATH)
grouping = importlib.util.module_from_spec(spec)
spec.loader.exec_module(grouping)


class TestGroupingCPU(unittest.TestCase):
    def test_import_without_torch_numpy_or_cuda(self):
        code = '''import builtins, importlib.util, sys, warnings
original = builtins.__import__
def guarded(name, *args, **kwargs):
    if name.split('.')[0] in ('torch', 'numpy', 'cuda'):
        raise AssertionError('eager optional import: ' + name)
    return original(name, *args, **kwargs)
builtins.__import__ = guarded
with warnings.catch_warnings(record=True) as seen:
    warnings.simplefilter('always')
    spec = importlib.util.spec_from_file_location('isolated_grouping', sys.argv[1])
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
assert not seen
'''
        subprocess.run([sys.executable, '-c', code, str(PATH)], check=True)

    def test_provider_present_absent_warn_once_and_broken_propagates(self):
        # Missing CCCL is the named exception; a broken installed provider must fail.
        try:
            grouping._grouping_provider.cache_clear()
            missing = ModuleNotFoundError('no cuda.compute', name='cuda.compute')
            with mock.patch.object(grouping.importlib, 'import_module', side_effect=missing), \
                 mock.patch.object(grouping.importlib.metadata, 'version',
                                   side_effect=importlib.metadata.PackageNotFoundError), \
                 warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter('always')
                self.assertEqual(grouping.selected_grouping_provider(warn=True), 'torch')
                self.assertEqual(len(seen), 1)
            grouping._grouping_provider.cache_clear()
            broken = ImportError('installed CCCL ABI failure')
            with mock.patch.object(grouping.importlib, 'import_module', side_effect=broken), \
                 self.assertRaises(ImportError) as caught:
                grouping.selected_grouping_provider(warn=True)
            self.assertIs(caught.exception, broken)
        finally:
            grouping._grouping_provider.cache_clear()


    def test_host_group_count_and_cpu_input_guards(self):
        keys = torch.zeros(4, dtype=torch.int32)
        for count in (True, 1.5, torch.tensor(2)):
            with self.assertRaises(TypeError):
                grouping.prepare_grouping(keys, count)
        for count in (0, -1, 2**31):
            with self.assertRaises(ValueError):
                grouping.prepare_grouping(keys, count)
        for values in (keys, keys.long(), keys.reshape(2, 2), keys[:0]):
            with self.assertRaises(ValueError):
                grouping.prepare_grouping(values, 2)


@unittest.skipUnless(torch.cuda.is_available(), 'requires CUDA')
class TestGroupingCUDA(unittest.TestCase):
    def check_reference(self, handle, values, groups, device):
        order = handle.order.cpu().tolist()
        expected_offsets = [sum(value < group for value in values) for group in range(groups + 1)]
        self.assertEqual(sorted(order), list(range(len(values))))
        ordered_keys = [values[index] for index in order]
        self.assertTrue(all(left <= right for left, right in zip(ordered_keys, ordered_keys[1:])))
        self.assertEqual(handle.offsets.cpu().tolist(), expected_offsets)
        self.assertEqual(handle.order.dtype, torch.int32)
        self.assertEqual(handle.offsets.dtype, torch.uint64)
        self.assertEqual(tuple(handle.order.shape), (len(values),))
        self.assertEqual(tuple(handle.offsets.shape), (groups + 1,))
        self.assertEqual(handle.order.device, device)
        self.assertEqual(handle.offsets.device, device)
        self.assertTrue(handle.order.is_contiguous() and handle.offsets.is_contiguous())

    def test_ties_empty_groups_and_current_stream(self):
        values, groups = [2, 0, 2, 3, 0], 5
        backing = torch.tensor([99] + values + [99], dtype=torch.int32, device='cuda')
        keys = backing[1:-1]
        handle = grouping.prepare_grouping(keys, groups)
        self.assertEqual(handle.provider, grouping.selected_grouping_provider())
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            order, offsets = grouping.launch_grouping(handle)
        stream.synchronize()
        self.check_reference(handle, values, groups, keys.device)

        groups, count = 17, 257
        values = [i % groups for i in range(count)]
        keys = torch.tensor(values, dtype=torch.int32, device='cuda')
        handle = grouping.prepare_grouping(keys, groups)
        grouping.launch_grouping(handle)
        self.check_reference(handle, values, groups, keys.device)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            grouping.launch_grouping(handle)
        for values in ([groups - 1] * count, [(3 * i + 2) % groups for i in range(count)]):
            keys.copy_(torch.tensor(values, dtype=torch.int32, device='cuda'))
            graph.replay()
            self.check_reference(handle, values, groups, keys.device)
        graph.reset()


if __name__ == '__main__':
    unittest.main()
