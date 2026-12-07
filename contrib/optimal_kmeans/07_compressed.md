# 7. Compressed tables (version `"GPU,compressed"`)

With all the tables in GPU memory (chapter 6), n = 32 is the limit of one GPU: a table of
2<sup>32</sup> costs and splits takes 48 GB. This chapter stores the intermediate tables
compressed, in RAM, at about 2 bytes per entry instead of 12, and never stores T1. The
result is the same.

```python
cost, assign = optimal_kmeans(xt, k, version="GPU,compressed")
cost, assign = optimal_kmeans(xt, k, version="GPU,compressed", options={"f": 0.2, "q": 4})
```

This is the "Compression" paragraph of appendix O.3 of the paper: a few percent of the
entries are stored exactly, the others as lower bounds by groups of 64 entries with 4 bits
per entry, and the last step recomputes the entries that are not exact when they may
change the result.

## 7.1 Where the code is

| file | content |
|---|---|
| `faiss/impl/optimal_kmeans/OptimalKMeansCompressed.h` | codec, compressed blocks and levels, encoder, decoder, exact recomputation (C++, CPU) |
| `faiss/gpu/impl/optimal_kmeans/GpuOptimalKMeans.h` | streaming combination (`block_begin` / `block_pairs` / `block_end`) and `GpuOptimalKMeansBlockLoader` |
| `faiss/gpu/impl/optimal_kmeans/GpuOptimalKMeansLoader.cu` | T1 blocks and decoding of compressed blocks on the GPU |
| `contrib/optimal_kmeans/compressed.py` | the driver: block cache, pipeline, offsets fit |

## 7.2 A compressed block

The tables are cut into blocks of 2<sup>L</sup> entries (`block_bits`, default 24) and each
block is compressed on its own (`OptimalKMeansCompressedBlock`). For the entry z of a block
(z: the L low points of the group):

* a fraction `f` of the entries (default 10%) is stored **exactly**: their offsets z in an
  Elias-Fano code, their costs (float32) and their splits (uint64);
* every other entry is replaced by a **lower bound**

      lb(z) = round_down(off(z) + gmin[group(z)] + code[z] × step[group(z)])

  where:
  * `off(z) = C[popcount(z)] + Σ o[j]` over the points j of z is an offset model: one
    value per popcount in each block (the mean of the costs of that popcount), plus point
    offsets o fitted by least squares for the whole level, on its first `fit_blocks` blocks
    (default 8);
  * the groups hold `g` entries (default 64): within each sub-block of 2<sup>16</sup>
    entries, the entries of equal popcount in increasing order. `gmin` is the smallest
    residual cost − off(z) of the group, `step` the size of a quantization step of the
    residuals (float32 each, rounded down);
  * `code[z]` has `q` bits (default 4; 0, 1, 2, 4 or 8), floor((residual − gmin) / step).

The bound is computed in double and rounded down to float32; the encoder checks that
lb(z) ≤ cost(z) for every entry and lowers the codes (or gmin) of the entries where the
rounding of the model would be above. When all the costs of the block are ≥ +0, the bounds
are clamped to ≥ 0. The exact entries are chosen among the *certified* entries (section
7.4), with the smallest residuals in each popcount.

With the defaults, a block takes 0.5 bytes per entry for the codes, 0.13 for the group
bounds, 1.2 for the exact entries (10% × 12 bytes) and 0.04 for their offsets: 1.9 bytes
per entry. The memory of a level is `level.nbytes()`.

## 7.3 The combinations: streaming on the GPU

The combination kernels of chapter 6 are unchanged; they read their inputs from blocks
instead of whole tables. For each output block s, the driver gives the pairs (l, r) of s
(l | r = s, l & r = 0) by batches to `block_pairs`, with the device addresses of the A
block l and the B block r. The blocks come from a **block cache** on the GPU (all the free
memory but 4 GB, `cache_blocks` to set it): a missing block is generated (T1, from the Gram
matrix: `cost1_block`) or decoded (compressed level: `decode_block`) into a slot. A block l
is read by all the output blocks that contain l, so eviction takes the highest popcount
first. The output blocks of popcount p are processed together, by decreasing p, so
neighbor blocks share their inputs. The kernels compute the exact min-plus of the decoded
values: for an entry whose two inputs are exact, it is the exact result.

The GPU decoder uses the same double operations as the CPU decoder (`--fmad=false`,
explicit round-to-nearest operations, then round-down to float32), so the decoded blocks
are the same, and so are the results of the GPU and of the CPU recomputation.

Each output block is copied to a pinned host buffer and compressed by a pool of CPU threads
(`nthreads`, SWIG releases the GIL) while the GPU works on the next blocks; at most
`max_pending_bytes` of output blocks wait for the encoder. The offsets o of a level are
fitted on its first `fit_blocks` output blocks (spread over the table), which wait for the
fit before they are encoded.

## 7.4 Certification and exact recomputation

An output entry is **certified** when its winning split uses two exact input entries: its
cost is then exact, and so is its split — any candidate with a smaller split has a lower
bound, hence a true value, above the winner. The encoder checks this from the split
(`is_exact` on the input levels) and only certified entries can be stored exactly. The
other entries of the output are lower bounds of the true value (the minimum over lower
bounds).

The last combination is a single row (the full set U, chapter 1), computed on the CPU by
`OptimalKMeansExactEngine::row`:

1. a first pass over all the candidates L ⊂ U keeps the best one whose two entries are
   exact;
2. the candidates that are not exact and whose lower bound is below that best value are
   sorted by bound; their exact values are computed in this order until the bound of the
   next candidate is above the best value. A pass keeps at most `max_candidates` of them
   (default 2<sup>22</sup>); more candidates take several passes.

The exact value of an entry that is not stored exactly is a row over the level below,
computed in the same way, recursively down to T1 (which is computed on the fly). The values
computed are memoized. The backtracking reads the splits of the levels in the same way
(`value`): from the exact entries, or recomputed.

Rows with 2<sup>16</sup> candidates or more are cut into chunks run as OpenMP tasks, so
that the recursive rows of very different sizes are balanced over the threads (with
compilers without OpenMP 4.5 tasks, the rows run serially). When the row touches whole
blocks, they are decoded and kept in an LRU cache (`engine_cache_bytes`).

**Exact entries of the last stored level.** For the level read by the final row, the
exact entries are chosen by their value in that row, cost(S) + B[U ^ S], instead of their
residual: for the final combination 1 + c, B is T1 (its block is generated on the GPU); for
c + c, the blocks s and M ^ s are encoded together, each one giving the other term of the
other.

The number of recomputed rows depends on the data. On points of real datasets (deep1b), it
is usually 0: the best exact candidate is below all the bounds. On synthetic clustered
Gaussian points, the final row of k = 8 can recompute 10<sup>5</sup> rows of level 4 (and
the research implementation as well). Larger `f` reduces the recomputations at the cost of
memory.

## 7.5 Parameters

The `options` of `"GPU,compressed"` (plus those of `GpuOptimalKMeansParams`, chapter 6.6):

| option | default | meaning |
|---|---|---|
| `device` | current torch device | GPU to use |
| `block_bits` | 24 | blocks of 2<sup>block_bits</sup> entries |
| `f` | 0.1 | fraction of exact entries per block |
| `q` | 4 | bits per code (0, 1, 2, 4, 8) |
| `g` | 64 | entries per group |
| `sub_bits` | 16 | groups within sub-blocks of 2<sup>sub_bits</sup> entries |
| `fit_blocks` | 8 | blocks used to fit the point offsets of a level |
| `cache_blocks` | free memory − 4 GB | blocks in the GPU cache |
| `batch` | 16 | minimum pairs per `block_pairs` call |
| `nthreads` | CPU cores | encoder threads and threads of the final row |
| `max_candidates` | 2<sup>22</sup> | candidates per pass of a recomputed row |
| `engine_cache_bytes` | 16 GB | decoded blocks of the recomputation |
| `max_pending_bytes` | 32 GB | output blocks waiting for the encoder (pinned memory) |

## 7.6 Speed

One H100 (80 GB) and 128 CPU threads of the same node, n points of deep1b (d = 96), default
options:

| n | k | `"GPU,compressed"` | levels in RAM | recomputed rows | `"GPU"` |
|---|---|---|---|---|---|
| 28 | 8 | 8.9 s | 0.95 GiB | 0 | 0.7 s |
| 28 | 9 | 9.3 s | 1.1 GiB | 0 | 1.3 s |
| 32 | 8 | 37 s | 15 GiB | 0 | 32 s |
| 32 | 9 | 85 s | 20 GiB | 0 | 84 s |
| 36 | 8 | 1723 s | 243 GiB | 0 | |

For small n, the version is slower than `"GPU"`: each output block of 2<sup>24</sup>
entries is copied to the host and its encoding takes 1 – 1.5 s of one CPU thread (the last
blocks of a combination wait for it), and the final row runs on the CPU. From n = 32 it is
about as fast, and it goes further: the levels take about 2 bytes per entry in RAM, and the
GPU only holds the block cache and the workspace.

## 7.7 Tests

* `tests/test_optimal_kmeans.py`, `TestCompressed` (CPU): the groups, encoding and decoding
  (bounds ≤ costs, exact entries, Elias-Fano lookups, negative costs), and the exact engine
  (final row and recomputed entries) against the reference, also with f = 0 and with
  several passes per row;
* `faiss/gpu/test/torch_test_optimal_kmeans_gpu.py`, `TestGpuCompressed`: the streaming
  combination against the reference (dense, pruned, split groups), the GPU loader against
  the CPU (T1 and decoded blocks), and `"GPU,compressed"` against
  `"C,pruned"`.
