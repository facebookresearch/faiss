# Optimal k-means

This package computes the **exact** solution of k-means for small point sets: among all
the ways of dividing n points into k non-empty clusters, the one with the smallest sum of
squared distances of the points to their cluster centroid (the SSE). The usual k-means
algorithms (Lloyd, `faiss.Kmeans`) only find a local minimum; this package finds the global
one, which is useful to measure how far from the optimum the heuristics are.
Exactness is for the specified float32 cost recurrence; poorly conditioned data can differ from real SSE.

The number of ways of dividing n points into k clusters grows like k<sup>n</sup> / k!, so
the search cannot enumerate them. Instead, the method is a dynamic program over the
2<sup>n</sup> subsets of the points: its cost grows like 3<sup>n</sup> (and much less
with pruning), which makes n = 30 – 40 points reachable with enough hardware.

The method is OptiKM, described in appendix O of the paper *e-means: outperforming
k-means (in one-tenth the epochs)*, S. Bessa, P.-E. Mazaré, G. Szilvasy, L. Cabannes,
H. Touvron, D. Picard, M. Douze, H. Jégou. The paper uses it to measure how often k-means
and e-means reach the global optimum. This documentation explains the implementation in
more detail; each chapter gives the corresponding part of the appendix.

```python
from faiss.contrib.optimal_kmeans import optimal_kmeans

cost, assign = optimal_kmeans(xt, k)                    # xt: (n, d) float32
cost, assign, stats = optimal_kmeans(xt, k, version="py", return_what="cost,assign,stats")
```

## The entry point

`optimal_kmeans(xt, k, verbose=False, return_what="cost,assign", version="py", options=None)`

| argument | meaning |
|---|---|
| `xt` | `(n, d)` float32 array of n points, n ≤ 40; duplicate represented rows are rejected |
| `k` | number of clusters, 1 ≤ k ≤ n |
| `verbose` | print the progress |
| `return_what` | comma-separated items among `cost` (optimal SSE, float32), `assign` (cluster of each point, int64), `stats` (timings and counters) |
| `version` | implementation and flags, e.g. `"py"`, see the table below |
| `options` | dict of parameters of the version (documented in its chapter); unknown keys raise an error |

**All versions return the same result**: the same cost and the same
assignment. They differ only in speed and in the size of problem they can handle. The
tests compare every version with the Python reference.

## Versions and documentation

Each chapter explains one version, which adds to the previous ones. The version string is
a base name followed by comma-separated flags.

| chapter | version | what it adds |
|---|---|---|
| [1. Reference](01_reference.md) | `"py"` | the problem, the dynamic program, the exact rules (ties, rounding), a NumPy implementation |
| [2. C++](02_cpp.md) | `"C"` | the same in C++ (single thread, no SIMD); blocks, pairs and accumulators; parameters as C++ structs |
| [3. Pruning](03_pruned.md) | `"C,pruned"` | skip the candidates that cannot win: guess pass, offsets, min trees, depth-first search, exact rounding and ties |
| [4. AVX-512](04_simd.md) | (SIMD level of Faiss) | the inner loops with 16 floats per instruction, used by `"C"` and `"C,pruned"` when the SIMD level allows it |
| [5. Threads](05_threads.md) | `"C,pruned,threads"` | blocks in dependency order, context guesses, Python threads around the C++ calls |
| [6. GPU](06_gpu.md) | `"GPU"` | the block combination in CUDA, all the tables in the memory of one GPU |
| [7. Compressed tables](07_compressed.md) | `"GPU,compressed"` | T1 generated on demand, intermediate tables compressed in RAM (exact entries + lower bounds), streaming combinations, exact recomputation of the last step |
| [8. Several GPUs](08_multigpu.md) | `"multigpu"` | the compressed version on all the GPUs of a machine, one worker thread per GPU |
| [9. Levels on disk](09_disk_cache.md) | `"multigpu,disk_cache"` | the compressed levels in files of a scratch directory, loaded within a memory budget |
| [10. Several machines](10_distributed.md) | `"multigpu,distributed"` | one process per machine (torch.distributed), each computes a share of the blocks, the blocks are exchanged during the combinations |

## Code layout

| directory | content |
|---|---|
| `contrib/optimal_kmeans/` | Python driver and reference implementation, this documentation |
| `faiss/impl/optimal_kmeans/` | C++ code (CPU), wrapped by SWIG |
| `faiss/gpu/impl/optimal_kmeans/` | CUDA code, wrapped by SWIG |
| `tests/test_optimal_kmeans.py` | tests of the CPU versions |
| `faiss/gpu/test/torch_test_optimal_kmeans_gpu.py` | tests of the GPU versions |
