# 4. AVX-512 (SIMD level of Faiss)

This chapter runs the inner loops of chapter 3 with AVX-512 instructions, which work on
16 floats at a time. It adds no new algorithm and no new version string: the result is
the same, and the versions `"C"` and `"C,pruned"` use the AVX-512 kernels
whenever the **SIMD level** of Faiss allows it, like the other Faiss code (see
`faiss/docs/simd_dynamic_dispatch_migration.md`):

* in the dynamic-dispatch build (`FAISS_OPT_LEVEL=dd`), the level is detected at run time
  and can be changed with `faiss.SIMDConfig.set_level(...)` or the environment variable
  `FAISS_SIMD_LEVEL`;
* in the static builds, `avx512` and `avx512_spr` use AVX-512, the others the generic
  kernels.

```python
faiss.SIMDConfig.set_level(faiss.SIMDLevel_NONE)        # generic kernels
cost, assign = optimal_kmeans(xt, k, version="C,pruned")
faiss.SIMDConfig.set_level(faiss.SIMDLevel_AVX512)      # AVX-512 kernels
cost, assign = optimal_kmeans(xt, k, version="C,pruned")
```

The levels AVX512_SPR and AVX512_VPOPCNT use the AVX-512 kernels; AVX2 uses the generic
ones.

## 4.1 How the code is organized

The engine of chapter 3 (`BlockCombiner-inl.h`) is a template on the SIMD level. Its inner
loops are the static functions of `BlockKernels<SL>`; everything else (guess pass, pairs,
the search, the items) is written once.

| function | what it does | called |
|---|---|---|
| `stage` | tests the 81 children of a node (3.6) | once per kept node |
| `bottom` | the 81 candidates of a level-4 node against 16 accumulator entries | once per kept level-4 node |
| `dense_tile` | all the candidates of a tile of 16 outputs (3.7) | dense pairs |
| `level4`, `reduce16`, `max16_u64` | the levels of the min and max trees (3.1) | setup, region trees |

The primary template, in `BlockCombiner-inl.h`, is plain C++. The file
`BlockCombiner-avx512.cpp` specializes `BlockKernels<SIMDLevel::AVX512>` and creates the
engine with it. It follows the Faiss conventions for SIMD code:

* it is listed in `FAISS_SIMD_AVX512_SRC` (`faiss/CMakeLists.txt`), so it is compiled
  with the AVX-512 flags in the dynamic-dispatch build (`FAISS_OPT_LEVEL=dd`) and in the
  `avx512` builds, and not at all in the generic build;
* `optimal_kmeans_block_combiner` creates the engine of the current level with
  `with_selected_simd_levels` (levels NONE and AVX512); the AVX512 specialization is
  declared under `COMPILE_SIMD_AVX512`;
* the parts of the header compiled in both files are in an anonymous namespace, so that
  the linker cannot replace a generic copy of a function by its AVX-512 copy, which would
  crash on CPUs without AVX-512.


## 4.2 The 81 children in 6 registers

The 81 pairs (p, q) of 4-bit groups, ordered as in chapter 3, are packed in 6 rows of 16
lanes (the last row has one lane). For each row, three tables give the p, the q and the
output p | q of each lane. A node test is then, for each row:

```
lo  = permute(left[row], minA) + permute(right[row], minB)    rounded down
U   = permute(out[row], maxU)
keep = not (lo > U)  and  not (tie rule of 3.5)
```

where `minA`, `minB` and `maxU` are the 16 tree values below the node, loaded once in a
register. The kept lanes are written as a list of entry numbers with `compress`. The bottom
test is the same with the table values themselves, rounded to nearest, against the 16
accumulator entries. It is a single pass over the 6 rows that only checks whether any
candidate is ≤ `acc`; the rare candidates that are go to a scalar update.

**Rounding.** AVX-512 can round an individual addition up or down without changing the
rounding mode (`_mm512_add_round_ps` with `_MM_FROUND_TO_NEG_INF`). This gives the same
bounds as the TwoSum code of the generic kernels, or slightly tighter ones (the bounds
only have to be safe, both are).

## 4.3 The dense tile

A dense tile combines 16 entries of a and 16 entries of b into 16 outputs: 81 candidates.
`combo16` does it entirely in registers, with a fixed network of permutations and
lexicographic minima that keeps the smallest split on ties. The tiles of the sub-groups X
of the output tile are visited in increasing X, so on ties the earlier one (smaller split)
is kept, and the result is merged into the accumulator once per tile. Splits are handled
as 32-bit local values `(X << 4) | p` inside the tile and widened to 64 bits at the merge.

## 4.4 Speed

One core of an Intel Xeon Platinum 8562Y+, random points in d = 8, the same problems as
chapter 3:

Generic = level NONE, AVX-512 = level AVX512_SPR (the default on this machine).

| n | k | `"C"` generic | `"C"` AVX-512 | `"C,pruned"` generic | `"C,pruned"` AVX-512 |
|---|---|---|---|---|---|
| 16 | 4 | 0.030 s | 0.007 s | 0.006 s | 0.003 s |
| 20 | 4 | 2.4 s | 0.53 s | 0.12 s | 0.048 s |
| 24 | 4 | | | 0.96 s | 0.59 s |
| 24 | 8 | | | 3.4 s | 1.4 s |
| 26 | 5 | | | 14 s | 6.0 s |

The dense path is 4.5 times faster with AVX-512. The pruned search gains 1.6 – 2.4 times:
part of its time is spent outside the kernels, in the guess pass and in the random memory
accesses of the search.

## 4.5 Tests

`tests/test_optimal_kmeans.py`: the classes `TestCpp` and `TestPruned` run at every SIMD
level available in the build (`TestCpp_NONE`, `TestCpp_AVX512`, `TestPruned_AVX512_SPR`,
…, with `for_all_simd_levels` of `common_faiss_tests.py`). The tables include ties, signed
zeros and sums that overflow to +inf.
