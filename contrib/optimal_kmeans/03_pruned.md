# 3. Pruning (version `"C,pruned"`)

The combination of chapter 2 evaluates all the 3<sup>n</sup> candidates. On k-means tables
almost all of them are far above the optimum. This chapter skips most of them without
evaluating them (with n = 24 points, fewer than 1 in 1000 is evaluated), and still returns
the same tables.

```python
cost, assign = optimal_kmeans(xt, k, version="C,pruned")
```

The code is `faiss/impl/optimal_kmeans/BlockCombiner-inl.h` (the engine), called by
`optimal_kmeans_combine_block` when `params.pruned` is set. The version `"C"` without the
flag goes through the same engine, with every pair evaluated densely (section 3.7).

## 3.1 The idea: lower bounds against upper bounds

This is the pruning of appendix O.3 of the paper: the skip test is its equation (31), the
guess pass of section 3.2 its equation (32), and the offsets of section 3.3 its equation
(33). The paper reports that the pruning removes 100 to 2700 times the work.

Take one output group z of a block and its accumulator entry `acc[z]`. A candidate
`(x, z ^ x)` can only change the entry if its cost `a[x] + b[z ^ x]` is ≤ `acc[z]`. So if we
know a **lower bound** of the cost of a whole set of candidates, and this lower bound is
above `acc[z]`, the whole set can be skipped.

The sets are organized as a tree. Deciding, for the highest point of z, whether it goes to
A, to B or is not in z at all, gives 3 branches; deciding the 4 highest points gives
3<sup>4</sup> = 81 branches, and so on. A **node** at level k is a choice for all the
points above k: the high bits `u` of x and `v` of y = z ^ x (u & v = 0). Below it are all
the candidates that agree with this choice. The lower bound of a node is

```
min of a over the 2^k entries below u  +  min of b over the 2^k entries below v
```

and it must be compared with the largest `acc[z]` among the outputs z below `u | v`. The
minima and maxima are precomputed as **trees**: level 4 holds the min of every 16
consecutive entries, level 8 the min of 16 level-4 values, etc.

Example with L = 8: the root node has 81 children at level 4 (4 points decided). A child
whose lower bound is above all its 16 outputs is dropped with its 81 candidates. The kept
children are evaluated: their 81 candidates against the 16 outputs (the **bottom test**).

The bounds are only useful if `acc` is already close to the optimum before the search.
Sections 3.2 and 3.3 make the bounds tight, 3.4 – 3.6 are the search, 3.7 handles the
pairs where pruning does not help.

## 3.2 The guess pass

Before the search, the accumulator is improved with a few candidates that are likely to be
good: for a group S and one of its points p, take the best division of `S \ {p}` (already
in the accumulator, at `z ^ bit`), and put p back on either side. That is 2 candidates per
point, for the `guess_bits` highest points of the block that are in S. These are normal
candidates of the combination, so the result does not change; they only make `acc` small
early. On k-means tables, most entries are at their optimum after this pass.

## 3.3 Offsets

On k-means tables a group with more points costs more, roughly by a fixed amount per
point. The plain minima of section 3.1 are then very weak: the min of a over 16 entries is
the entry with the fewest points, while the outputs with many points have a much larger
`acc`. To fix this, each block point i gets an **offset** w<sub>i</sub>, roughly the
average cost of adding point i (fitted on `acc`), and W(x) is the sum of the offsets of
the points of x. Since W(z) = W(x) + W(z ^ x), the test

```
a[x] + b[y] > acc[z]
```

is the same as

```
(a[x] - W(x)) + (b[y] - W(y)) > acc[z] - W(z)
```

and the trees store the minima of `a - W` and the maxima of `acc - W`, which are much
flatter, so the bounds are much tighter.

The offsets are rounded to multiples of 2<sup>e − 21</sup>, where 2<sup>e</sup> is above
the sum of their absolute values: then every W(x) is computed exactly in float32.

## 3.4 Rounding

The test must never skip a candidate that would win. Candidates are float32 sums rounded
to nearest (chapter 1), so the bounds are computed with **directed rounding**:

* the minima of `a - W` are rounded down (`rd`), and so is the sum of the two minima;
* the upper bound is `U = ru(nextup(acc) - W)`, rounded up, where `nextup(acc)` is the
  next float above `acc`.

If `lo = rd(minA' + minB') > U`, the exact sum of every candidate is ≥ `nextup(acc)`, so its
rounded value is also ≥ `nextup(acc)` > `acc`, and it can be skipped. Directed rounding is
done without changing the rounding mode of the processor: the sum rounded to nearest plus
the sign of its exact error, computed with the classical TwoSum formula (`add_rd`,
`add_ru`). An overflow to +inf rounds down to the largest float.

## 3.5 Ties

A candidate equal to `acc[z]` wins if its split is smaller (lexicographic rule of chapter
1). The skip test therefore has two parts. With `Us = ru(acc - W)`:

* `lo > max U`: every candidate is above `acc`, skip;
* `lo ≥ max Us` and every output split below the node is ≤ the smallest split of the node:
  every candidate is ≥ `acc`, and a tie would lose, skip.

The smallest split of a node is its `u` with zeros below, so the trees also hold the
maximum of the accumulator splits.

During the search, `acc` decreases. The trees of `acc` are not rebuilt after every update:
old bounds are larger, so they stay valid (they only skip less). They are rebuilt after
2<sup>Lp − rebuild_shift</sup> updates.

## 3.6 The search

For each pair (section 2.3) the search is depth-first, 4 points at a time: a kept node at
level k tests its 81 children at level k − 4, against the trees of level k − 4, and goes
down into the kept ones. At level 4, the bottom test evaluates the 81 candidates of the
node and merges those ≤ `acc` into the accumulator. If L is not a multiple of 4, the first
step decides the L mod 4 highest points one at a time.

The pairs themselves are tested first, with the min of their whole slices: on most blocks
many pairs are skipped without any search. The kept pairs are processed most promising
first: those that hold the current split of many accumulator entries.

**Symmetric combinations** (A = B, chapter 1: the doublings k → 2k) have every candidate
twice: (x, y) and (y, x) have the same cost, and the one with the smaller split wins. The
pairs with `l_hi > r_hi` are skipped; in the pair (0, 0), the search only keeps the
children where the highest decided point goes to B (the **mirror** rule).

## 3.7 Dense pairs

When many candidates are below `acc` (bad guesses, or tables that are not like k-means),
the search costs more than evaluating everything. For each pair, `samples` random level-4
nodes are evaluated; if more than a fraction `dense_rate` of their candidates are below
`acc`, the pair is **dense**: all its candidates are evaluated, by tiles of 16 outputs (81
candidates per tile), without trees.

If some pair is dense, the most promising pair is first processed alone (a first
**phase**), then the dense pairs are sampled again against the improved accumulator: they
are often no longer dense.

The version `"C"` without `pruned` uses the dense path for every pair (no guess pass, no
trees). This is 2.4 times faster than the plain loop of chapter 2 (n = 20, one
combination: 2.1 s instead of 5.0 s).

## 3.8 Regions and items

The engine processes the outputs by **regions** of 2<sup>Lp</sup> entries
(`region_level`; by default the whole block is one region, Lp = L), and the work by
**items**: a region and a range of nodes at level Lp. The trees of `acc` are built per
region. Several items of the same region work on private copies of the region, merged
with the lexicographic rule at the end, so the result does not depend on their order. In
this chapter the items run one after the other; chapter 5 runs them in threads. The
interface of the engine (`OptimalKMeansBlockCombiner`, created by
`optimal_kmeans_block_combiner`) is

```
setup()                  guess pass, offsets, trees, pairs
while n = next_phase():  items of the next phase (0: done)
    run_items(i0, i1)    any order, from any thread
finish()                 statistics
```

## 3.9 Parameters

The `options` of `"C,pruned"` are fields of `OptimalKMeansCombineParams`:

| option | default | meaning |
|---|---|---|
| `guess_bits` | 3 | guess pass: number of points left out per group (0: no guess pass) |
| `dense_rate` | 0.3 | a pair is dense if the sampled fraction of candidates below `acc` is above this (≥ 1: never dense, 0: dense as soon as one is) |
| `samples` | 32 | level-4 nodes sampled per pair |
| `rebuild_shift` | 3 | rebuild the trees of `acc` after 2<sup>Lp − rebuild_shift</sup> updates |
| `region_level` | 0 | regions of 2<sup>region_level</sup> outputs (multiple of 4), 0: the whole block |

None of them changes the result, only the speed. `OptimalKMeansStats` gets counters for
each step: `guess_candidates`, `guess_improved`, `pairs_skipped`, `pairs_dense`,
`pairs_pruned`, `nodes_tested`, `nodes_kept`, `bottom_nodes`, `bottom_passes`, `items`.

## 3.10 Speed

One core of an Intel Xeon Platinum 8562Y+, random points in d = 8 (4 Gaussian clusters):

| n | k | `"C"` | `"C,pruned"` | candidates evaluated |
|---|---|---|---|---|
| 16 | 4 | 0.03 s | 0.006 s | 2.8 % |
| 20 | 4 | 2.0 s | 0.12 s | 1.1 % |
| 24 | 4 | ≈ 165 s (extrapolated) | 0.96 s | 0.058 % |
| 24 | 8 | | 3.4 s | 0.22 % |
| 26 | 5 | | 14 s | 0.096 % |

The fraction of evaluated candidates decreases with n, so the speed-up grows with n.

The guess pass matters a lot: without it (`guess_bits=0`), n = 24, k = 8 takes 412 s
instead of 3.4 s, because the bounds start at +inf. With 1 or 2 bits it takes 82 s and
33 s. More than 3 bits makes the guess pass itself slower (each guess is 2 random reads in
tables of 2<sup>n</sup> entries) for almost no gain in pruning: 3.7 s with 4 bits, 4.3 s
with 8.

## 3.11 Tests

`tests/test_optimal_kmeans.py`, class `TestPruned`: all the tests of `TestCpp` with
`pruned`, and, against `reference.combine`:

* block sizes L = 1, 4, 5, n − 3, n − 1, n (below 4, between multiples of 4, whole table),
  symmetric or not;
* tables with exact ties and signed zeros, k-means-like tables, tables with a large common
  part (the rounding of the sums decides), and huge values whose sums overflow to +inf;
* parameter sets that force each path: never dense, always dense, small regions with
  several items per region, trees rebuilt after every pair, no guess pass;
* accumulators that start at the optimum with wrong splits (ties), or below it;
* `optimal_kmeans(version="C,pruned")` against `"py"`, also with duplicate points.
