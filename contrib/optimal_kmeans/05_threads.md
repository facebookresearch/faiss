# 5. Blocks and threads (flag `threads`)

The previous chapters combine a whole table in one call, on one core. This chapter cuts
each combination into blocks (section 2.3) and runs them on all the cores of the machine.
The threads are managed in Python; the C++ code has no thread pool of its own. The result
is the same.

```python
cost, assign = optimal_kmeans(xt, k, version="C,pruned,threads")
cost, assign = optimal_kmeans(xt, k, version="C,pruned,threads",
                              options={"nthreads": 32, "block_bits": 20})
```

The flag can also be used without `pruned` (dense blocks).

## 5.1 Python threads around C++ calls

SWIG releases the Python GIL during each C++ call, so several Python threads can run C++
code at the same time. The Python side only decides what to run next, which takes little
time compared to the calls. `blocks.run_tasks(nthreads, tasks)` runs the tasks in a
`concurrent.futures.ThreadPoolExecutor`; a task can add more tasks (a finished block starts
the blocks that depend on it, section 5.2), and `run_tasks` returns when no task is left. The
first exception raised by a task is raised again by `run_tasks`.

The T1 table and the last combination (the row of the full set) are cut into chunks of
2<sup>20</sup> entries, one task per chunk. For the row, each chunk returns its
lexicographic minimum and the driver keeps the smallest of them.

## 5.2 Blocks and their order

The paper (appendix O.3, "Computation layout") uses the same block structure on GPUs,
with blocks of 2<sup>24</sup> groups (chapter 6).

A combination is cut into the blocks of `block_bits` = L points (default 20): 2<sup>n − L</sup>
blocks of 2<sup>L</sup> output groups. Block `s_hi` has `popcount(s_hi)` context points and
2<sup>popcount(s_hi)</sup> pairs, so the blocks have very different costs: block 0 has one
pair, the last block (all the context points) has 2<sup>n − L</sup>.

**Context guesses.** In chapter 3, the guess pass of a group S leaves out one of its
highest points p and reads the best division of S \ {p}. When p is a context point,
S \ {p} is in another block: `s_hi ^ (1 << (p − L))`, with one context point less. If that
block is finished, its result gives a very good guess. The driver passes the whole split
table to the engine (`set_context`), and starts a block only when all the blocks it reads
from are finished: block `s_hi` waits for the `popcount(s_hi)` blocks `s_hi ^ (1 << j)`
(`blocks.block_deps`). Block 0 starts alone, then the blocks with one context point, and
so on, without waiting for a whole group of blocks to finish.

For the blocks with at least 2 context points, the guesses of the context points are
enough: the guess pass leaves out only the `guess_bits_ctx` = 2 highest points. Each guess
is 2 random reads in tables of 2<sup>n</sup> entries, so fewer guesses make the guess pass
faster.

Without context guesses, a block would start with poor upper bounds and its search would
evaluate many more candidates (`test_context_guesses`).

## 5.3 Items of a block

When there are many blocks with the same number of context points, each block is one task
that runs all its work items (section 3.8) by itself. When there are few (at the beginning
and at the end: C(n − L, c) blocks have c context points), the items of a block are shared
by several tasks: `nthreads_hint` is set so that there are about 2 × `nthreads` tasks in
total, and the engine makes about 4 × `nthreads_hint` items per block.

The tasks of a block do not get fixed item ranges: each calls `run_pending_items`, which
takes the next unclaimed item from an atomic counter in C++, until none is left. The last
task to finish starts the next phase of the block, or the dependent blocks if the block is
done.

**Regions.** The outputs of a block are processed by regions of 2<sup>12</sup> entries
(`region_level`). An item works on one region, so its accumulator and its region trees
stay in the cache, and two items of different regions never write to the same entries.
When a region has several items, each works on a private copy of the region, merged into
the accumulator at the end.

## 5.4 Options

| option | default | meaning |
|---|---|---|
| `nthreads` | all the cores available to the process | number of threads |
| `block_bits` | 20 | blocks of 2<sup>block_bits</sup> output groups (at most n) |
| `region_level` | 12 | regions of 2<sup>region_level</sup> outputs (multiple of 4) |
| `guess_bits_ctx` | 2 | guesses per group in the blocks with ≥ 2 context points |

plus the options of chapter 3.

## 5.5 Speed

H100 node CPUs (2 × 32 cores, Intel Xeon Platinum 8462Y+, 128 hardware threads), random
points in d = 8:

| n | k | `"C,pruned"` (1 core) | `threads`, 32 threads | 64 threads | 128 threads |
|---|---|---|---|---|---|
| 28 | 4 | 25.6 s | 0.95 s | 0.96 s | 1.05 s |
| 30 | 4 | | 3.8 s | 3.7 s | 3.6 s |
| 30 | 8 | | 7.6 s | 7.6 s | 6.9 s |
| 32 | 4 | | 25.6 s | 23.5 s | 20.0 s |

The speed-up is about 27 at n = 28 with 32 threads. Beyond 32 threads the time hardly
decreases: the search reads the tables at random places and is limited by the memory
bandwidth. These times are the same as those of the research code this was ported from,
which has its own C++ thread pool.

Small blocks have more overhead (setup of each block, pair tests); larger blocks leave
fewer blocks for the threads. At n = 30 (one combination, 64 threads), blocks of
2<sup>18</sup> took 3.9 s and blocks of 2<sup>20</sup> 3.1 s; regions of 2<sup>8</sup>
instead of 2<sup>12</sup> made it 1.8 to 3 times slower (too many small items).

## 5.6 Tests

`tests/test_optimal_kmeans.py`, class `TestThreads`:

* the engine driven directly: items run in any order, by ranges or claimed with
  `run_pending_items`, from several threads, with context guesses, against
  `reference.combine`;
* `optimal_kmeans` with `threads` against `"py"`, for several block sizes, region sizes and
  numbers of threads, with and without `pruned`, also with duplicate points;
* the context guesses reduce the number of evaluated candidates;
* `run_tasks`: tasks that add tasks, and exceptions.
