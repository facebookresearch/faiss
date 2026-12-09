# 10. Several machines (flag `distributed`)

With the flag `distributed`, the version of chapters 8 – 9 runs on several machines, with
one process per machine, not one per GPU: each process drives all the GPUs of its machine
(option `devices`, chapter 8). Each machine computes a share of the output blocks of every
combination on its GPUs; the encoded blocks are then sent to all the others, so that every
machine has the full levels (in RAM, or on its local disk with `disk_cache`). The result is
the same, and every process returns it.

```python
import os
import torch.distributed as dist
# one process per machine: RANK and WORLD_SIZE from SLURM (MASTER_ADDR and
# MASTER_PORT are set by the job script below)
os.environ.setdefault("RANK", os.environ.get("SLURM_PROCID", "0"))
os.environ.setdefault("WORLD_SIZE", os.environ.get("SLURM_NTASKS", "1"))
dist.init_process_group("nccl")
cost, assign = optimal_kmeans(xt, k, version="multigpu,distributed")
cost, assign = optimal_kmeans(xt, k, version="multigpu,distributed,disk_cache",
                              options={"cache_dir": "/scratch"})
```

All the processes call `optimal_kmeans` with the same arguments. The process group is
created by the caller. With SLURM, one process per machine is one task per node, which gets
all the GPUs of the node:

```bash
#SBATCH --nodes=2
#SBATCH --ntasks-per-node=1
#SBATCH --gpus-per-node=8
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
export MASTER_PORT=29500
srun python run.py
```

With `torchrun`, the equivalent is `--nproc-per-node=1` (`torchrun --nnodes=2
--nproc-per-node=1 ... run.py`). Several processes on one machine work only if each one is
given its own GPUs with `devices` (this is what the test does), and each of them stores a
full copy of the levels, so this is not recommended.

With the NCCL backend the bytes are staged through a GPU buffer, so that they go over the
fast network of the GPUs; with gloo they go over TCP.

The paper reports runs on one machine of 8 H100 GPUs (appendix O.3, "Performance": 3 h for
n = 38, k = 9, 9 h for n = 39); several machines reduce the time of the combinations, and the
memory per machine stays that of a single-machine run.

## 10.1 The share of each machine

The output blocks of a combination are dealt to the ranks (`blocks.rank_orders`): rank
0 starts with the blocks of the offsets fit, and the other blocks, in the order of chapter
7.3, are dealt in chunks of 8 neighbor blocks, round robin (neighbor blocks share their input
blocks, and the chunks spread the expensive blocks of every popcount over the ranks). For
the last stored level of a final combination c + c, a block and its complement M ^ s go to
the same rank.

Rank 0 fits the point offsets of the level on its first blocks and broadcasts them; the other
ranks keep their first output blocks until they arrive.

## 10.2 Exchange of the blocks

`OptimalKMeansCompressedLevel::serialize_block` gives the bytes of a block with the splits
of its exact entries (the format of the block files of chapter 9), and
`store_serialized_block` stores a received block, in RAM or on disk. `stats` gives the
time spent in the exchange per rank (`x_header_s`, `x_concat_s`, `x_bcast_s`,
`gpu_done_s`: end of the GPU work, `x_end_s`: end of the exchange).

The blocks are exchanged during the combination by one thread per process, the only one
that calls collective operations (`distributed.Comm`, broadcasts only). It runs in rounds:
in each round, every rank in turn broadcasts the list of the blocks it has encoded since its
last turn, then their bytes (at most 1 GB per turn; a rank waits until it has at least 32
blocks, or all its remaining ones, so that the rounds do not cost more than the data). The
received blocks are stored by the pool of encoder threads while the next ones arrive. The
combination ends when every rank has sent all its blocks.

Every process then has the same levels; each one runs the final row and the backtracking
(chapter 7.4) and returns the same result. The counters of `stats` are summed over the
ranks, the timings are given per rank.

## 10.3 Parameters

The options of `"multigpu"` (and of `disk_cache`). `devices` lists the GPUs of each machine.

## 10.4 Speed

Machines of 8 H100 GPUs and 128 CPU threads, NCCL over InfiniBand, n = 36 points of deep1b,
k = 8 (`disk_cache_bytes` = 64 GiB for the disk version):

| | 1 machine | 2 machines |
|---|---|---|
| levels in RAM | 457 s | 358 s |
| levels on disk | 472 s | 427 s |

On 2 machines in RAM, the GPU work of the two combinations takes 88 s and 110 s (156 s and
206 s on one machine), then the ranks wait for the last blocks of the others: each
combination exchanges 130 GB (each rank sends its half of the level to the other), at about
1 GB/s (broadcasts staged through a GPU buffer, plus the copies of the batches). The final row
(90 s) runs on every machine and does not get faster with more machines.

## 10.5 Tests

`faiss/gpu/test/torch_test_optimal_kmeans_gpu.py`, `test_distributed_*`: two processes on one
machine (gloo backend, one GPU each or the same GPU), in RAM and with `disk_cache`, against
`"C,pruned"`; `tests/test_optimal_kmeans.py`, `test_serialize`: blocks serialized and
stored in RAM and on disk.
