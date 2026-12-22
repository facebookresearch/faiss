# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""NVIDIA compute capability, distinguished from ROCm devices.

On ROCm builds of PyTorch, ``torch.cuda.get_device_capability`` returns the
AMD architecture number instead (CDNA GPUs such as gfx90a and gfx942 report
major 9; an RX 9060 XT, gfx1200, reports (12, 0)). Comparisons written for NVIDIA SM
versions, such as ``>= (8, 0)`` or ``[0] == 9``, then match AMD GPUs. Every
check that means "this NVIDIA SM" goes through ``nvidia_capability``.
"""

import torch


def is_rocm():
    """Whether this PyTorch build targets ROCm (HIP) rather than CUDA."""
    return getattr(torch.version, "hip", None) is not None


def nvidia_capability(device=None):
    """The NVIDIA SM ``(major, minor)`` of a CUDA device, or None on ROCm.

    On CUDA builds this is exactly ``torch.cuda.get_device_capability(device)``,
    uncached, so behavior and tests that mock that function are unchanged.
    """
    if is_rocm():
        return None
    return torch.cuda.get_device_capability(device)
