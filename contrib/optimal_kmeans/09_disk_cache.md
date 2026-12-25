# 9. Levels on disk (flag `disk_cache`)

At about 2 bytes per entry, a compressed level of n = 40 points takes 2 TB, more than the
RAM of a machine. With the flag `disk_cache`, the compressed levels are stored in files of
a scratch directory, and only a part of them is in memory at a time. The result is the
same.

```python
cost, assign = optimal_kmeans(xt, k, version="multigpu,disk_cache",
                              options={"cache_dir": "/scratch", "disk_cache_bytes": 500 << 30})
```

This is the first workaround of the "Compression" paragraph of appendix O.3 of the paper:
the blocks are written sequentially, read with random access, through a cache in RAM.

## 9.1 Block files

`OptimalKMeansCompressedLevel::set_disk_cache(dir, cache)` switches a level to disk storage.
When the encoder stores block s (`store_block`), it is written to two files:

* `dir/b<s>.blk`: the block without the splits of its exact entries, serialized with the
  Faiss I/O functions (`IOWriter`, `WRITEVECTOR`);
* `dir/b<s>.spl`: the splits of the exact entries (uint64). They are only read by the
  backtracking (a few entries per level, `exact_split`), so they are never loaded in memory.

The driver creates one directory per run under `cache_dir` (default: the temporary
directory of the system, `TMPDIR`), one subdirectory per level, and deletes them at the end
unless `keep_cache` is set. The files should be on a local disk: they are read many times.

## 9.2 The memory budget

`OptimalKMeansDiskCache` holds the budget (`disk_cache_bytes`, default half of the
available memory), shared by all the levels of the run. A block that was just encoded, or
read from its file because the GPU loader, the certification of the encoder or the exact
engine needs it, is kept in memory; when the blocks in memory exceed the budget, the
oldest ones are released (first in, first out).

All the users of a block get it through `get_block(s)`, which returns a `shared_ptr`: a
block released by the cache stays valid for the threads that are still reading it, and is
freed when the last one is done. In RAM mode, `get_block` returns a pointer without
reference counting, so the code is the same in both modes. The encoder takes the input
blocks it needs for the certification once per output block.

**Dead blocks are released.** The output blocks are processed by decreasing popcount
(chapter 7.3), and output block s only reads the input blocks contained in s, of popcount
≤ popcount(s). So the input blocks of popcount p are dead once all the output blocks of
popcount ≥ p are encoded. When an input level is not read by a later combination, its dead
blocks are dropped from memory at that point (`drop_block(s)`), whatever the budget; the
final step reads them back from their files if it needs them. The blocks in memory are
then those still needed: during a combination c + c, the input layers not consumed yet plus
the output blocks encoded so far, about one level (the paper's figures: 680 GiB at n = 39,
k = 9, for levels of 0.5 – 0.6 TB). The budget only matters if this exceeds it, or in the
final step.

## 9.3 Parameters

The options of `"multigpu"` (chapter 8.2), plus:

| option | default | meaning |
|---|---|---|
| `cache_dir` | system temporary directory | where the run directory is created |
| `disk_cache_bytes` | half of the available memory | blocks kept in memory |
| `keep_cache` | False | do not delete the files at the end (their path is `stats["cache_dir"]`) |

`stats` gives the bytes on disk of each level (`disk_bytes`) and the blocks in memory at
the end of each combination (`disk_cache_bytes`: the new level only, the input levels have
been released), the peak memory of the blocks (`disk_cache_peak_bytes`) and the number of
blocks read from disk (`disk_cache_loads`).

## 9.4 Speed

8 H100 GPUs, 128 CPU threads, the files on a local disk array (`/scratch`), n points of
deep1b, `disk_cache_bytes` = 64 GiB:

| n | k | in RAM (chapter 8) | on disk | files per level | blocks in memory (peak) |
|---|---|---|---|---|---|
| 32 | 8 | 26 s | 37 s | 7.6 GiB | 8.8 GiB |
| 36 | 8 | 457 s | 472 s | 122 GiB | 64 GiB |

At n = 36, a level takes 70 GiB in memory (without the splits of the exact entries), and the
blocks of the two input tables of a combination do not fit in the budget: the run read
23314 blocks back from their files, for 3% more time.

## 9.5 Tests

* `tests/test_optimal_kmeans.py`, `test_disk_cache`: levels on disk with a budget of a few
  blocks, against the reference (decoded blocks, lower bounds, exact splits, final row);
* `faiss/gpu/test/torch_test_optimal_kmeans_gpu.py`, `test_disk_cache_*`: `"multigpu,disk_cache"`
  against `"C,pruned"` with a budget smaller than the levels; the run directory is deleted.
* `test_drop_block` (CPU): released blocks leave the budget and are read back from their
  files; `test_disk_release_*` (GPU): with a budget larger than the levels, only the new
  level is in memory at the end of each combination.
