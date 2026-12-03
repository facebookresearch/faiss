# Faiss — AGENTS.md

Faiss is Meta's open-source library for efficient similarity search and clustering of dense vectors. It is written in C++ with Python bindings via SWIG.

**Load `public_tld/AGENTS.md` first and follow it.** It holds the guidance shared with GitHub contributors: design decisions, the review bar (it applies to internal diffs as much as to GitHub PRs), style and error-check macros. Of the two imports below, one resolves from this directory and the other from `.claude/`, where `CLAUDE.md` links to this file:

@public_tld/AGENTS.md
@../public_tld/AGENTS.md

This file adds only what applies inside Meta; where both cover a task, use the Buck commands and internal skills here instead of the public CMake steps. ShipIt syncs `public_tld/AGENTS.md` to GitHub, so shared guidance goes there without internal paths, tools or links, and is never copied here.

- **Oncall**: `faiss`

## Read by Task

| Task | Read first |
|---|---|
| Writing SIMD code or adding a SIMD level | `docs/simd_dynamic_dispatch_migration.md`; build rules in `.llms/rules/faiss-simd-build.md` |
| Adding an index, metric, source file or SWIG binding | `.llms/skills/faiss-extend-library/SKILL.md` |
| Triaging a GitHub PR or issue; reviewing Panorama or cuVS contributions | `.llms/skills/faiss-pr-triage/SKILL.md` |
| A/B benchmarking a diff on ServiceLab | `.llms/skills/faiss_diff_ab_bench.md` (`/faiss-diff-ab-bench`) |
| Benchmark code | `benchs/` (Python scripts), `perf_tests/` (ServiceLab gbench targets) |
| OSS build files, C API, Python packaging | `public_tld/` (`CMakeLists.txt`, `CONTRIBUTING.md`, `CHANGELOG.md`, `c_api/`, `pyproject*.toml`) |
| External contributor guidance (GitHub) | `public_tld/AGENTS.md`; skill in `public_tld/.agents/skills/faiss-contributing/SKILL.md` |
| Reviewing or updating the Faiss agent guides, skills and rules | `.llms/skills/faiss-agents-md-audit/SKILL.md` |

## Build

```bash
# Core library
buck build fbcode//faiss:faiss

# With the OpenMP mock (Faiss ignores its OpenMP pragmas and does not call the OpenMP runtime, so each Faiss call runs single-thread on the calling thread)
buck build --modifier 'fbcode//faiss/constraints:omp_mock[enabled]' fbcode//faiss:faiss

# Instrumented wrapper (with telemetry)
buck build fbcode//faiss:faiss_instrumented

# Python bindings
buck build fbcode//faiss/python:pyfaiss

# Run all tests
buck test fbcode//faiss/tests:

# Run a specific Python test
buck test fbcode//faiss/tests:test_index -- TestIndexFlat

# Run a specific C++ test
buck test fbcode//faiss/tests:test_hamming
```

### Threading and the OpenMP Mock

`:faiss` is the only Faiss library target. `:faiss_instrumented` adds a telemetry wrapper. By default it uses OpenMP. The modifier `fbcode//faiss/constraints:omp_mock[enabled]` builds it with the OpenMP mock (`omp_mock.h`, `-fno-openmp`, `-DFAISS_USE_OMP_MOCK`). The Faiss code then does not call the OpenMP runtime. Other libraries can still link the runtime: SVS on every platform, and the multi-thread ArmPL on arm64.

- Set the modifier on the binary or in its `PACKAGE`. A modifier applies only to the top-level target, so a library cannot request the mock. Every binary and test that needs the mock must set it. `omp_mock_select` fails on `-c faiss.use_omp_mock`.
- An fbpkg or an image is the top-level target when it is built. Thus the `PACKAGE` modifier of a binary does not reach the fbpkg build. Set the modifier in the `PACKAGE` of the fbpkg. If only some binaries in the fbpkg need the mock, package a `constraint_override_alias` (`@fbsource//tools/build_defs:constraint_override_alias.bzl`) of each one that has a different value.
- With the mock, `:faiss` adds `-DFAISS_USE_OMP_MOCK` to its dependents. A library that needs single-thread Faiss can require the mock with `#ifndef FAISS_USE_OMP_MOCK` + `#error`, as `mysql/server/storage/rocksdb/rdb_vector_coarse_assign.h` does.
- The mock runs each Faiss call on the calling thread: `omp_get_max_threads()` returns 1 and the OpenMP locks are no-ops. `check_openmp()` returns false.
- `cpp_tests_omp_mock` and `py_tests_omp_mock` in `tests/BUCK` run the tests with the mock in CI. `tests/fb:test_omp_mock` fails if the modifier does not reach `:faiss`. `test_omp_threads_py` fails with the mock by design, because it checks that OpenMP starts threads.
- Do not build Faiss with only `-fno-openmp`: `omp_get_max_threads()` then still returns the core count (S658953).

### SIMD and Architecture

Faiss must build on both x86_64 (AVX2/AVX-512) and aarch64 (ARM). The BUCK rules for architecture-specific flags and dependencies are in `.llms/rules/faiss-simd-build.md`, which loads automatically when a Faiss `BUCK`, `.bzl`, `CMakeLists.txt` or SIMD source file is in scope. SIMD source registration (`SIMD_FILES`) is covered in `.llms/skills/faiss-extend-library/SKILL.md`.

### Landing and Binary Size Constraints

Landing a diff in Faiss is getting progressively harder, for two reasons to plan around:

- **Large dependent test set**: a diff triggers an enormous number of dependent tests, so expect long signal times before a change can land. Keep changes focused so failures are easy to attribute.
- **2 GiB binary-size limit**: many targets that depend on Faiss sit very close to the 2 GiB binary-size limit. A tiny addition to core Faiss code can push a dependent binary over that limit and surface as cryptic linkage errors — not as an obvious size error. To resolve, increase link group size limit.

## Testing

The testing strategy is in `public_tld/AGENTS.md`. Inside Meta:

- Python test coverage of C++ code is tracked via `add_coverage()` and `tpx:supports_coverage` in BUCK files.
- Register new tests in the name lists in `tests/BUCK` (`cpp_tests`, `py_tests`, `py_tests_heavyweight`, ...). C++ tests also need an entry in `FAISS_TEST_SRC` in `tests/CMakeLists.txt` to run in the OSS build. A C++ test whose name collides with a Python test gets a `_cpp` suffix (`test_rabitq_fastscan_cpp`).
- Some targets only build in one mode. Run directly in another mode, they fail with "is incompatible" and run no tests:
  - Dynamic Dispatch only (`-c faiss.dynamic_dispatch=true`): `test_rabitq_simd_dd`, `test_simd_levels_x86_avx2`, `test_simd_levels_x86_avx512`, `test_simd_perf`
  - `@mode/opt` only: `test_omp_threads`
- `test_ivf_sharding` is a leak regression test meant to run under `@mode/dev-asan`.

## Internal Design Notes

These add to "Design Decisions" in `public_tld/AGENTS.md`.

### OpenMP has caused production incidents

MySQL vector search crashed at high concurrency even with Faiss built with `-fno-openmp`, which led to the OpenMP mock ([post](https://fb.workplace.com/groups/dbeng.oncall/permalink/30482500644705160/)). In S658953, `-fno-openmp` disabled `#pragma omp` but not the OpenMP runtime API: `omp_get_max_threads()` still returned the core count, so code that split work by it searched only one thread's share of the database.

### Why is the build target monolithic?

Faiss compiles as a single `cpp_library` target rather than fine-grained per-file targets because:
- Heavy use of templates and inline functions creates tight coupling between headers
- The linker eliminates unused code effectively in `@mode/opt`
- Splitting would create a complex dependency graph that's hard to maintain across OSS/internal

## Internal Conventions

- **`fb/` directories**: Meta-internal extensions that are NOT open-sourced. They exist at several levels (`fb/`, `tests/fb/`, `python/fb/`, `benchs/fb/`); there are no `facebook/` directories in Faiss.
- **Register every new `.cpp`/`.h` in both `xplat.bzl` and `CMakeLists.txt`.** Both list files explicitly. A file missing from `xplat.bzl` breaks the internal build even when CMake works; this is the most common failure when importing GitHub PRs. The checklists for adding an index type, a metric type, source files (including `SIMD_FILES`) and SWIG bindings are in `.llms/skills/faiss-extend-library/SKILL.md`.
