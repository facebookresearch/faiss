# 8. Several GPUs (version `"multigpu"`)

This chapter runs the compressed version of chapter 7 on all the GPUs of a machine. The
compressed levels stay in the RAM of the machine, shared by the GPUs; each GPU combines
output blocks with its own block cache. The result is the same.

```python
cost, assign = optimal_kmeans(xt, k, version="multigpu")                  # all the GPUs
cost, assign = optimal_kmeans(xt, k, version="multigpu", options={"devices": [0, 1, 2, 3]})
```

The paper ran OptiKM in this way on a machine with 8 H100 GPUs (appendix O.3,
"Performance").

## 8.1 One worker per GPU

`compressed.GpuWorker` holds the objects of one GPU: its Faiss GPU resources, its
`GpuOptimalKMeansCombiner`, its `GpuOptimalKMeansBlockLoader`, its block cache and its
accumulators. A combination starts one Python thread per worker; the threads take the
output blocks from a shared queue, in the order of chapter 7 (the blocks of the offsets fit,
then by decreasing popcount), so that the GPUs stay busy until the end even though the
blocks have very different costs. SWIG releases the GIL during the calls to the C++ and
CUDA code and torch during its copies, so the threads run in parallel. Each thread uses the
torch stream of its device for the Faiss work (`using_stream`).

Everything after the GPU work is shared:

* the output blocks go to one pool of encoder threads, with one limit of pending blocks
  (`max_pending_bytes`);
* the offsets of a level are fitted on its first `fit_blocks` blocks, whichever GPUs
  computed them (sorted by block number, so the offsets do not depend on the timing);
* for the last stored level of a final combination c + c, a block waits for its complement
  M ^ s, which may be computed by another GPU;
* the final row and the backtracking run on the CPU (chapter 7.4).

A GPU reads the input blocks it needs from the RAM and decodes them into its own cache, so
the caches of the GPUs are independent; they hold the same T1 blocks.

`"GPU,compressed"` is the same code with a single worker.

## 8.2 Parameters

The options of `"GPU,compressed"` (chapter 7.5), with `devices` (the list of GPUs, default:
all the visible ones) instead of `device`. The same GPU can appear several times (several
workers on one GPU; the tests use it on machines with one GPU).

## 8.3 Speed

A machine with 8 H100 GPUs and 128 CPU threads, n points of deep1b, default options:

| n | k | 1 GPU | 2 GPUs | 4 GPUs | 8 GPUs |
|---|---|---|---|---|---|
| 32 | 8 | 44 s | 30 s | 25 s | 26 s |
| 32 | 9 | 85 s | | | 33 s |
| 36 | 8 | 1723 s | | | 457 s |

At n = 36, k = 8, the two combinations take 156 s and 206 s on 8 GPUs (659 s and 974 s
on one); the final row (86 s) runs on the CPU. With few blocks (n = 32), the CPU becomes the
limit beyond 4 GPUs: encoding a combination takes 500 – 800 thread-seconds, the offsets fit
and the last blocks of each combination wait for the encoder, and the final row takes
6 – 8 s.

## 8.4 Tests

`faiss/gpu/test/torch_test_optimal_kmeans_gpu.py`, `test_multigpu_*`: `"multigpu"` against
`"C,pruned"` on two GPUs, or two workers on the same GPU.
