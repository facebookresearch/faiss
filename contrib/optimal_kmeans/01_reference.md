# 1. The reference implementation (version `"py"`)

This chapter explains the problem and the dynamic program that solves it, with the exact
rules that make all versions return the same result. The NumPy code in
`reference.py` is the executable specification: every faster version is tested against
it. In the paper (appendix O.2), the dynamic program is equation (29), the single-cluster
costs are equations (28) and (30), and the schedule is Algorithm 3.

## 1.1 Groups as integers

The n points are numbered 0 … n−1. A **group** is any subset of the points. It is stored
as an n-bit integer, a bitfield: bit i is 1 if point i is in the group. For n = 4:

| group | bits | integer |
|---|---|---|
| {} | 0000 | 0 |
| {0, 2} | 0101 | 5 |
| {1, 2, 3} | 1110 | 14 |
| all points | 1111 | 15 = 2<sup>n</sup> − 1 |

There are 2<sup>n</sup> groups. A **cost table** is an array of 2<sup>n</sup> float32
values indexed by the group. Operations on groups are bit operations: `S & T` is the
intersection, `S | T` the union, `S ^ L` removes the points of `L` from `S` when `L` is a
sub-group of `S`.

## 1.2 Single-cluster costs (T1)

The best SSE of a group `S` as **one** cluster is the sum of squared distances to its
centroid. Writing |S| for the number of points, `s2` for the sum of the squared norms of
the points and `sg` for the squared norm of their sum:

```
T1[S] = s2 - sg / |S|,       T1[{}] = 0
```

(the classic identity Σ‖x − mean‖² = Σ‖x‖² − ‖Σx‖²/|S|, equation (28) of the paper).
The table T1 of all 2<sup>n</sup>
groups is the starting point of everything.

**The exact formula.** To get the same T1 in NumPy, C++ and CUDA, the order of the double
precision operations is fixed. The Gram matrix `G[a, b] = Σ_l x[a, l] · x[b, l]` is
accumulated over the dimensions l in increasing order. Then for a group S, the points are
added from the highest to the lowest:

```python
s2 = sg = 0.0                                # double
for b in points of S, highest first:
    cross = 0.0
    for k in points of S above b, highest first:
        cross = cross + G[b, k]
    sg = (sg + G[b, b]) + 2 * cross          # |sum|^2 grows by |x_b|^2 + 2 <x_b, sum so far>
    s2 = s2 + G[b, b]
T1[S] = float32(s2 - sg / |S|)
```

`cost1_table` runs this sequence for all groups at once: it walks the points from n − 1
down to 0 and keeps, for every group and every lower point j, the running sum of the
`G[j, k]` already added. This costs n × 2<sup>n</sup> doubles of memory, which is fine for
the small n of the reference; the C++ version computes the same values with less memory.

Because of rounding, a T1 value can be slightly negative (e.g. two identical points). The
algorithm never assumes T1 ≥ 0.

## 1.3 Combining two cost tables

Let `A` be the table of the best SSE of every group with `a` clusters, and `B` with `b`
clusters. The best SSE of a group S with a + b clusters is obtained by trying every way of
**dividing** S into a part L that gets a clusters and the rest `S ^ L` that gets b clusters:

```python
C[S] = min over L sub-group of S of  A[L] + B[S ^ L]
```

(equation (29) of the paper, with `C = C^(a+b)`, `A = C^a`, `B = C^b`).

This is the **combination** of A and B (a "min-plus subset convolution"). Each pair
`(L, S ^ L)` is a **candidate**. Example with S = {0, 2} = 5: the candidates are
`A[0] + B[5]`, `A[1] + B[4]`, `A[4] + B[1]` and `A[5] + B[0]`.

The combination also records, for every S, the winning L: `split[S]`. It is needed at the
end to recover which point goes to which cluster.

**How much work.** Over all groups at once, each point is either outside S, in L, or in
`S ^ L`: there are 3<sup>n</sup> candidates. For n = 20 that is 3.5 · 10<sup>9</sup>; for
n = 30, 2 · 10<sup>14</sup>. The faster versions of the later chapters exist because of
this number.

**Exact rules.** Two rules make the result unique, so that all versions agree:

1. the sum `A[L] + B[S ^ L]` is a float32 addition rounded to nearest (the usual one);
2. the minimum is **lexicographic**: smallest cost, and among candidates of equal cost the
   smallest L. A value −0 is equal to +0 (as in float comparisons), so ties between them
   are also decided by L.

The returned cost is `A[split[S]] + B[S ^ split[S]]`, recomputed from the winning split.
This is the winning candidate's sum including the sign of a zero.

**The NumPy implementation.** `reference.combine` lists the 3<sup>n</sup> disjoint pairs
`(L, R)`, turns each (cost, L) into one 64-bit integer whose order is the lexicographic
order (the cost bits mapped to an unsigned integer with the same order in the high 32 bits,
L in the low 32 bits), and takes the minimum per group `L | R` with `np.minimum.at`. The
pairs are listed by chunks: all the 3<sup>12</sup> pairs of the 12 low points at once, in a
Python loop over the pairs of the other points.

## 1.4 From 1 to k clusters: the schedule

The table of k clusters is built from T1 by a chain of combinations. The number k is
decomposed recursively: an even k as k/2 + k/2, an odd k as 1 + (k − 1) (Algorithm 3 of
the paper).
`chain_schedule(k)` gives the combinations `(a, b)` in order:

| k | combinations | tables built |
|---|---|---|
| 2 | (1, 1) | 2 |
| 5 | (1, 1), (2, 2), (1, 4) | 2, 4, 5 |
| 7 | (1, 1), (1, 2), (3, 3), (1, 6) | 2, 3, 6, 7 |
| 8 | (1, 1), (2, 2), (4, 4) | 2, 4, 8 |

So k clusters need about log<sub>2</sub>(k) to 2 log<sub>2</sub>(k) combinations. A table is
freed as soon as the next combination does not read it; T1, which is cheap to compute, is
computed again for each combination (1, c) instead of being kept from the first one, so at
most three tables are alive at any time (the two inputs and the output). When a = b, both
inputs are the same table (the *symmetric* case); faster versions use this to skip half of
the candidates.

**The last combination** only needs one value: the best SSE of the full set
`U = 2^n − 1` with k clusters. It is a single row, `min over L of A[L] + B[U ^ L]`, with
2<sup>n</sup> candidates instead of 3<sup>n</sup> (`combine_full_set`). When it is a
combination (1, k − 1), the versions that store whole tables generate T1 by chunks during the
row (`combine_full_set_cost1`), so T1 is never in memory at the same time as T<sup>k−1</sup>.

## 1.5 Recovering the assignment (backtracking)

The split tables say how each group was divided. Starting from the full set with k
clusters, the split of the last combination divides U into a part for a clusters and a part
for b clusters; each part is divided again with the split table of its level, down to
groups of one cluster, which get a label:

```python
def backtrack(c, mask, label):
    if c == 1:
        assign[points of mask] = label
    else:
        a, b = made[c]                     # table c was made from tables a and b
        L = split[c][mask]
        backtrack(a, L, label)             # the A part gets labels label ... label + a - 1
        backtrack(b, mask ^ L, label + a)
```

Example, k = 3 with the schedule (1, 1), (1, 2): the last split L divides U into L (one
cluster, label 0) and U ^ L (two clusters); `split[2][U ^ L]` divides that part into the
clusters 1 and 2.

## 1.6 Usage and options

```python
cost, assign = optimal_kmeans(xt, k, version="py")
```

The version `"py"` has no options. It keeps whole tables in memory (and n × 2<sup>n</sup>
doubles for T1) and enumerates all candidates, about 20 ns each: it is meant for n ≤ 18 or
so (n = 16, k = 5: 0.85 s; each extra point multiplies the time by 3).

## 1.7 Tests

`tests/test_optimal_kmeans.py`, class `TestReference`:

* T1 against a direct float64 computation of every group's SSE;
* `combine` against a plain double loop over the candidates, on tables with many exact
  ties, signed zeros and negative values (n = 0 … 7), cost and split;
* `optimal_kmeans` against the enumeration of all labelings (n ≤ 8);
* the schedule, `return_what` and the argument checks.

The reference was also checked against the research code it comes from: same T1, cost and and assignment for n = 5, 9, 12 and k = 2 … 5.
