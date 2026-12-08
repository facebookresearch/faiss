# 2. The C++ version (version `"C"`)

This version runs the same computation as chapter 1 in C++, single-threaded and without
SIMD instructions. It is the base on which the next chapters add pruning (chapter 3),
AVX-512 (chapter 4) and threads (chapter 5). It returns the same tables as the
reference.

```python
cost, assign = optimal_kmeans(xt, k, version="C")
```

## 2.1 Where the code is

| file | content |
|---|---|
| `faiss/impl/optimal_kmeans/OptimalKMeans.h` | the C++ API, wrapped by SWIG (`faiss.OptimalKMeansCost1`, `faiss.optimal_kmeans_combine_block`, …) |
| `faiss/impl/optimal_kmeans/OptimalKMeans.cpp` | its implementation |
| `contrib/optimal_kmeans/cpu.py` | the Python side of the CPU versions |

The Python driver (`optimal_kmeans.py`) is the same for all versions: it runs the schedule
of chapter 1 and the backtracking, and asks the version for three things: the T1 table,
full combinations, and the last combination (one row). The C++ functions take NumPy arrays
through `faiss.swig_ptr`. Splits are always `uint64` (n can be up to 40).

## 2.2 T1 in C++

`OptimalKMeansCost1(n, d, x)` computes the Gram matrix of the points. Then `entry(S)`
gives T1 of one group and `range(lo, hi, out)` fills a range of the table, with exactly
the double operations of chapter 1.2. For a range of 2<sup>m</sup> consecutive groups that
share their high bits (an aligned piece), `range` does the high points once and then a
recursion over the m low points, in which every group costs O(1): when point b is added,
`sg` grows by `G[b, b] + 2 · cross[b]`, and the running sums `cross[j]` of the lower points
are passed down. So the whole table costs O(2<sup>n</sup>), whatever the dimension d.

The compiler must not merge a multiplication and an addition into one fused
multiply-add (FMA), which rounds once instead of twice and would change the last bits.
`faiss/CMakeLists.txt` compiles `OptimalKMeans.cpp` with `-ffp-contract=off` for this reason
(GCC and Clang; MSVC does not fuse by default).

## 2.3 Blocks

The C++ combination works on one **block** of the output table at a time. Chapter 5 uses
blocks to split the work between threads; here a whole table is simply one block. The
notions are introduced now because the C++ API is built around them.

The L lowest points are the **block points**, the n − L others the **context points**. A
block is the set of the 2<sup>L</sup> groups that have the same context points: block
`s_hi` holds the groups `S = (s_hi << L) | z` for `z < 2^L`, i.e. a contiguous range of the
table. Example: n = 10, L = 8 gives 4 blocks of 256 groups; block `s_hi = 0b10` holds the
groups that contain point 9 but not point 8.

To divide a group of block `s_hi`, first decide where its context points go: those in A
form `l_hi`, the others `r_hi = s_hi ^ l_hi`. Such a **pair** `(l_hi, r_hi)` fixes which
slices of A and B the candidates read:

```
L = (l_hi << L) | x,    S ^ L = (r_hi << L) | (z ^ x),    x sub-group of z
```

so one pair is the whole problem of chapter 1 on two slices of 2<sup>L</sup> entries.
Block `0b10` has 2 pairs: (0b00, 0b10), where point 9 goes to B, and (0b10, 0b00), where
it goes to A. A block with p context points has 2<sup>p</sup> pairs.

**The accumulator.** The result of a block is kept in an **accumulator** of 2<sup>L</sup>
(cost, split) entries. A call folds all the candidates of all the pairs of the block into
it, with the lexicographic rule:

```python
def optimal_kmeans_combine_block(n, L, s_hi, A, B, sym, acc_cost, acc_split, params, stats):
    for l_hi in sub-groups of s_hi:
        r_hi = s_hi ^ l_hi
        for z in range(2**L):
            for x in sub-groups of z:
                acc[z] = lexicographic_min(acc[z], (A[(l_hi << L) | x] + B[(r_hi << L) | (z ^ x)],
                                                    (l_hi << L) | x))
```

The value in the accumulator on entry takes part in the minimum: it may be "nothing yet"
(+inf, 0) or a known division. This is what later chapters use as upper bounds for pruning.
`optimal_kmeans_combine(n, A, B, sym, C, split, params)` is the whole table: one block with
L = n, starting from (+inf, 0). In Python, `faiss.optimal_kmeans_combine(A, B, sym, params)`
takes and returns NumPy arrays (`C, split`); the C++ function is
`faiss.optimal_kmeans_combine_c`.

In this chapter's code the loop is exactly the one above: the sub-groups x of z are listed in
increasing order with `x = (x - z) & z`, and every candidate is evaluated. The flag `sym`
(A and B are the same table) is accepted but not used yet.

**The last combination** is `optimal_kmeans_full_set_row(n, A, B, lo, hi, cost, split)`:
the minimum over `lo ≤ L < hi` of `(A[L] + B[U ^ L], L)`, merged into `(cost, split)`, so
that the row can be cut into chunks (chapter 5 runs them in parallel). `A` holds only the
entries `lo` to `hi − 1`: for a last combination (1, k − 1), the driver generates T1 one
chunk at a time with `OptimalKMeansCost1::range` (`combine_full_set_cost1`), and T1 is never
stored whole.

## 2.4 Parameters and statistics

The parameters of a combination are a C++ struct, `OptimalKMeansCombineParams`, wrapped by
SWIG. The `options` dict of `optimal_kmeans` is copied to its fields by the driver
(`cpu.make_params`): an unknown key raises an error. In this chapter the struct has no
fields yet; the next chapters add them, each with a default value.

`OptimalKMeansStats` counts the pairs, the candidates (total and evaluated) and the
accumulator entries that changed. They are returned in `stats["combinations"]` (one dict
per combination) with `return_what="...,stats"`.

## 2.5 Speed

One H100 node CPU core (Sapphire Rapids), random points in d = 8, k = 4 (schedule
(1, 1), (2, 2): two full combinations and the last row):

| n | `"py"` | `"C"` | `"C"`, per candidate |
|---|---|---|---|
| 16 | 0.44 s | 0.06 s | 1.44 ns |
| 18 | 3.6 s | 0.55 s | 1.41 ns |
| 20 | – | 5.0 s | 1.44 ns |

The time is exactly proportional to 3<sup>n</sup>: every candidate is evaluated, so n = 24
takes about 7 minutes per combination. Chapter 3 avoids most of the candidates; it also
replaces this loop by a faster dense evaluation (section 3.7), used by `"C"` as well.

## 2.6 Tests

`tests/test_optimal_kmeans.py`, class `TestCpp`, with exact comparisons:

* T1 of C++ against NumPy (n = 1 … 14), also on unaligned ranges and single entries;
* the block combination assembled block by block, for several L (1, 3, n − 2, n − 1, n),
  against `reference.combine`, on tables with exact ties, signed zeros and negative values,
  with and without `sym`;
* an accumulator that starts with real divisions and with values below the optimum (they
  must win), with arbitrary splits;
* the last row computed by chunks;
* `optimal_kmeans(version="C")` against `"py"`, cost and assignment, also with duplicate
  points (exact ties, T1 values that round below 0).
