---
name: faiss-contributing
description: Contribute to Faiss with an agent, from the CMake build and tests to adding an index type, a metric type, a source file or a SWIG binding, and what a pull request needs to be accepted. Use when changing Faiss code or preparing a Faiss pull request.
---

# Contributing to Faiss

Use this skill together with `AGENTS.md` at the repository root (always-loaded guidance), `CONTRIBUTING.md` (pull request process) and `INSTALL.md` (build options). If this skill and `AGENTS.md` disagree, `AGENTS.md` wins.

## Workflow

1. Read the actual code before you change it. A limitation reported in an issue, or asserted in a code comment, may be a misunderstanding or stale: check error messages, APIs and index types against the source.
2. Explain the change in one sentence: the problem, then the solution. If the problem is not real, say so and stop.
3. Cite your sources. If the code is inspired by or comes from another public library, name it; if it implements a paper, cite the paper. Say where your version differs from the reference.
4. Build with CMake and write Python tests first (see "Build and test" below). Python tests exercise the full SWIG binding stack.
5. Register every new file and binding (see the checklists below). A file that builds in one configuration but is missing from a build list is the most common import failure.
6. Report benchmark results for any performance claim and for any new index type or quantizer (see "What a pull request needs" below). Be ready to explain every line of the change.
7. Run the focused tests, then the wider suite that the change touches. Keep tests and benchmarks lean: trim redundancy instead of adding volume.

## Build and test

Build from the repository root. See `INSTALL.md` for the full option list.

```bash
# Configure: GPU support is on by default and needs CUDA; drop
# -DFAISS_ENABLE_GPU=OFF on a machine with CUDA
cmake -B build -DFAISS_ENABLE_GPU=OFF .

# Core library and Python bindings
make -C build -j faiss
make -C build -j swigfaiss

# C++ test suite
make -C build test

# Python tests, after building the bindings
(cd build/faiss/python && python setup.py build)
PYTHONPATH="$(ls -d ./build/faiss/python/build/lib*/)" pytest tests/test_*.py
```

Run one Python test file while you iterate, for example `pytest tests/test_index.py`. Faiss must build on both x86_64 (AVX2/AVX-512) and aarch64 (ARM). Never apply x86 SIMD flags unconditionally.

## Add an index type

1. Create `IndexFoo.h` and `IndexFoo.cpp` in `faiss/`.
2. Inherit from `Index` (or `IndexFlatCodes` / `IndexIVF` if applicable). Prefer composition over extending the inheritance hierarchy when possible.
3. Register in `faiss/index_factory.cpp` if the index should be constructible via a factory string.
4. Add SWIG bindings in `faiss/python/swigfaiss.swig`: the `#include`, the `%include`, and a `DOWNCAST(IndexFoo)` entry.
5. Serialization: a write branch in `faiss/impl/index_write.cpp` and a read branch in `faiss/impl/index_read.cpp`, keyed by a new fourcc. To change an existing format, add a new fourcc and keep reading the old one (for example `IwPn` to `IwP2` for `IndexIVFFlatPanorama`).
6. Cloning: a `TRYCLONE(IndexFoo, ...)` entry in `faiss/clone_index.cpp`.
7. Write Python tests in `tests/test_foo.py`.
8. Register the source and header files in `faiss/CMakeLists.txt` (see "Register files" below).

`DOWNCAST`, the `index_write.cpp` branches and `TRYCLONE` are each a first-match `dynamic_cast` chain. Put a subclass before its base class (for example `IndexIVFFlatPanorama` before `IndexIVFFlat`); otherwise Python sees the base type, and serialization and cloning take the base-class branch.

## Register files

`faiss/CMakeLists.txt` lists files explicitly, with no globs.

- **Headers**: add to `FAISS_HEADERS`.
- **Common source files** (no SIMD): add to `FAISS_SRC`.
- **SIMD-specific source files**: add to the matching `FAISS_SIMD_<LEVEL>_SRC` list. Per-level files get per-file compiler flags for their level; common files get baseline-only flags. A SIMD file has no whole-file guard. Guard rules and the level list are in `faiss/docs/simd_dynamic_dispatch_migration.md`.
- **C++ tests**: add to `FAISS_TEST_SRC` in `tests/CMakeLists.txt`.

## Add a metric type

Follow the wiring of an existing metric such as `METRIC_BrayCurtis`:

1. `faiss/MetricType.h`: add the enum value. If it goes after `METRIC_GOWER`, update the bounds in `metric_type_from_int()` and `metric_type_count()`. If larger values mean more similar, add it to `is_similarity_metric()`.
2. `faiss/utils/extra_distances.h`: add a `case` to the `with_metric_type()` switch (unknown metrics throw "with_metric_type called with unknown metric").
3. `faiss/utils/simd_impl/distances_autovec-inl.h`: specialize `VectorDistance<METRIC_X, SL>::operator()`; add `DEFINE_VECTOR_DISTANCE_RVV_FALLBACK(METRIC_X)` in `faiss/utils/simd_impl/distances_rvv.cpp`.
4. `faiss/utils/simd_impl/IVFFlatScanner-inl.h`: add `DEFINE_IVFFLAT_SCANNER_METHODS(METRIC_X)`.
5. Mirror the enum in `c_api/Index_c.h` and `faiss/python/__init__.pyi`.
6. Test against a reference implementation in `tests/test_extra_distances.py` (existing metrics compare with `scipy.spatial.distance`).
7. GPU support is separate: `faiss/gpu/impl/Distance.cuh`, `faiss/gpu/utils/CuvsUtils.h`.

Per-ISA kernels (`faiss/utils/simd_impl/*_avx2.cpp`, `*_aarch64.cpp`, ...) are selected by the `FAISS_SIMD_*_SRC` lists in `faiss/CMakeLists.txt`, not by `#if` guards.

## Change Python bindings (SWIG)

1. Edit `faiss/python/swigfaiss.swig`.
2. Rebuild with `make -C build -j swigfaiss`.
3. Test with Python tests. SWIG errors often manifest as runtime crashes, not compile errors.

For ownership, follow the `faiss/index_io.h` pattern: a `*_up()` variant returning `std::unique_ptr` next to the raw-pointer version, with the `*_up()` variant excluded from SWIG via `%ignore`. Do not use private struct members; users must be able to adjust internals.

## What a pull request needs

Many proposals solve a real problem with a solution too specific for the core library. Show that the problem is real, then fit the solution to the existing architecture.

- **Prefer existing abstractions to new API surface.** Before adding a new parameter or index, check whether existing infrastructure already solves the problem: `InvertedLists` wrappers in `faiss/invlists/InvertedLists.h` (for example `StopWordsInvertedLists`) can modify list behavior at the data layer without touching core search code; `SearchParameters` (`nprobe`, `max_codes`, ...) may already cover the use case; index composition (`IndexPreTransform`, `IndexRefine`, `IndexIDMap`) composes existing pieces instead of adding new ones; or solve at a different layer entirely (inverted lists, scanner, or result handler).
- **Always report benchmark results.** A performance pull request needs them: results on a named dataset, compared against a Faiss baseline, at *multiple recall/QPS operating points*. A single number is not enough. A new index type or quantizer must show a competitive operating point against what already exists: some point on the speed / accuracy / memory tradeoff where it wins. A new index should also be usable as an IVF coarse quantizer.
- **Put the code where it belongs:**
  - A new index that fits the hierarchy, with strong benchmarks: core `faiss/`. Open an issue to discuss a major addition before you start.
  - Niche, experimental or reference implementations: `faiss/contrib/`.
  - Python utilities and helpers: `faiss/python/`.
  - C++ optimizations (SIMD, decode kernels): `faiss/impl/`.
  - A rework that changes core assumptions is unlikely to be accepted: discuss it in an issue first.
- **Scope does not lower the bar.** A pull request that touches only one integration still needs benchmark evidence, tests and interoperability with the rest of the library.

## Common mistakes

- A subclass after its base class in a `DOWNCAST`, `index_write.cpp` or `TRYCLONE` chain: the base-class branch wins.
- A negated condition inside a `FAISS_THROW_IF_NOT*` macro: pick the macro polarity that lets you write the condition positively (see `AGENTS.md`).
- Private struct members, or smart pointers in SWIG-bound ownership: use raw pointers with explicit `own_fields` ownership, plus a `*_up()` variant where a function returns ownership.
- A whole-file guard in a per-level SIMD file, or a compiler macro that decides whether a SIMD level exists: see `faiss/docs/simd_dynamic_dispatch_migration.md`.

## Pull request checklist

From `CONTRIBUTING.md`, plus the rules above:

- [ ] Fork the repo and create the branch from `main`.
- [ ] Add tests for added code, and update the documentation for changed APIs.
- [ ] Ensure the test suite passes, and make sure the code lints.
- [ ] Include benchmark evidence for performance changes and new index types.
- [ ] Complete the Contributor License Agreement (CLA) if you have not already.
