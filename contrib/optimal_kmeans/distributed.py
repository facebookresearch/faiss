# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Communication between the machines of a distributed run (flag
``distributed``, chapter 10): broadcasts of byte buffers and of picklable
objects with torch.distributed, in the default process group (initialized by
the caller, one process per machine, not per GPU)."""

import numpy as np
import torch
import torch.distributed as dist


class Comm:

    def __init__(self, chunk_bytes=256 << 20, device=None):
        if not dist.is_available() or not dist.is_initialized():
            raise RuntimeError(
                "the flag distributed needs torch.distributed to be initialized "
                "(torch.distributed.init_process_group), one process per machine")
        self.rank, self.world = dist.get_rank(), dist.get_world_size()
        self.backend = dist.get_backend()
        # NCCL only moves GPU memory: the bytes are staged through a GPU buffer
        self.device = (torch.device("cuda", device if device is not None
                                    else torch.cuda.current_device())
                       if self.backend == "nccl" else torch.device("cpu"))
        self.chunk = chunk_bytes
        self.buf = None

    def thread_setup(self):
        """To call in a thread that issues collectives."""
        if self.device.type == "cuda":
            torch.cuda.set_device(self.device)

    def broadcast_bytes(self, out, src):
        """Broadcast the uint8 array out (the same size on every rank) from
        rank src, in place."""
        flat = out.reshape(-1).view(np.uint8)
        for i in range(0, len(flat), self.chunk):
            part = torch.from_numpy(flat[i:i + self.chunk])
            if self.device.type == "cpu":
                dist.broadcast(part, src)
                continue
            if self.buf is None:
                self.buf = torch.empty(self.chunk, dtype=torch.uint8, device=self.device)
            buf = self.buf[:len(part)]
            if self.rank == src:
                buf.copy_(part)
            dist.broadcast(buf, src)
            if self.rank != src:
                part.copy_(buf)
        return out

    def broadcast_object(self, obj, src):
        objs = [obj if self.rank == src else None]
        dist.broadcast_object_list(objs, src, device=self.device)
        return objs[0]

    def all_gather_object(self, obj):
        out = [None] * self.world
        if self.device.type == "cuda":
            with torch.cuda.device(self.device):
                dist.all_gather_object(out, obj)
        else:
            dist.all_gather_object(out, obj)
        return out

    def release(self):
        """Free the GPU staging buffer."""
        self.buf = None
