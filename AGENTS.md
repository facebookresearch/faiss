# Faiss AGENTS.md

Faiss is an open-source library for efficient similarity search and clustering of dense vectors, written in C++ with Python bindings via SWIG. Repository: [github.com/facebookresearch/faiss](https://github.com/facebookresearch/faiss).

## Capitalization

Write "Faiss", not "FAISS", in any comment or doc, and correct existing mis-capitalizations.

## Read by Task

| Task | Read first |
|---|---|
| Contributing with an agent | `.agents/skills/faiss-contributing/SKILL.md` |
| Contributing a pull request | `CONTRIBUTING.md` |
| SIMD code or a SIMD level | `faiss/docs/simd_dynamic_dispatch_migration.md` |
| Choosing an index for a use case | [Guidelines to choose an index](https://github.com/facebookresearch/faiss/wiki/Guidelines-to-choose-an-index) |
| Benchmark code | `benchs/` (Python scripts), `perf_tests/` (gbench targets) |
| C API, Python packaging | `c_api/`, `faiss/python/`, `pyproject.toml` |

## Build

Build from the repository root with CMake (options in `INSTALL.md`):

```bash
cmake -B build -DFAISS_ENABLE_GPU=OFF .  # GPU (on by default) needs CUDA; drop the flag if you have it
make -C build -j faiss                   # core library
make -C build -j swigfaiss               # Python bindings
make -C build test                       # C++ tests
```

Faiss must build on x86_64 (AVX2/AVX-512) and aarch64 (ARM): never apply x86 SIMD flags unconditionally.

## Testing

**Write tests primarily in Python**, and write them first for a new index type or feature. They exercise the full SWIG binding stack and catch binding, memory management, cross-compiler struct alignment and API mismatch errors that C++ tests miss. C++ tests are for low-level components where Python overhead is impractical (binary operations, SIMD correctness, callback mechanisms).

AI tools tend to write verbose or tautological tests and benchmarks: review them as critically as production code. Do not add tests for test volume or duplicate existing ones: extend or refactor existing tests first. A test suite longer than the change it covers is usually a bad sign. Size tests for speed (commonly thousands of vectors at 32 to 64 dimensions), but design for production scale (low millions to trillions of vectors, 128 to 2048 dimensions). Use precedent from mature code in `faiss/` to judge.

Give each case its own test method calling a shared helper (`def test_1(self): self.run_test(1)`), so that a failure names the case, instead of looping over cases in one `test_all` method. For many cases, add the methods in a loop with `setattr()` on the class, as `tests/test_fast_scan.py` does.

Register new C++ tests in `FAISS_TEST_SRC` in `tests/CMakeLists.txt`. `INSTALL.md` has the commands to build the bindings and run the Python tests (`pytest tests/test_*.py`).

## Index and index_factory

The core abstraction is `Index` (`faiss/Index.h`), a struct with pure virtual `add()`, `search()` and `reset()` that all index types inherit. `index_factory(d, description, metric)` builds an index from a string; it is intentionally not fully featured, so construct an index manually to fine-tune it. Syntax: [index factory wiki page](https://github.com/facebookresearch/faiss/wiki/The-index-factory); the parser in `faiss/index_factory.cpp` and `tests/test_factory.py` are the source of truth for accepted strings.

## Design Decisions

These were considered and rejected; do not propose them again without new evidence.

- **No private members.** Users must be able to adjust internals; use anonymous namespaces instead.
- **Raw pointers in the `Index` object graph.** Quantizers, sub-indexes and transforms are raw pointers with explicit ownership (the parent owns them when `own_fields = true`), because SWIG handles `std::unique_ptr`/`std::shared_ptr` poorly and smart pointers add cache-unfriendly indirection in hot paths. Smart pointers are not banned: internal code uses them, and a new function returning ownership adds, as in `faiss/index_io.h`, a `*_up()` variant returning `std::unique_ptr`, excluded from SWIG via `%ignore` in `faiss/python/swigfaiss.swig`.
- **`InvertedLists` is a separate abstraction.** It decouples storage from search, enabling memory-mapped on-disk lists (`OnDiskInvertedLists`), sharded lists and custom storage backends without search code changes; every IVF deployment at scale uses it.
- **`remove_ids()` and `range_search()` are optional.** `remove_ids()` is implemented by `IndexFlatCodes` and its subclasses (`IndexFlat`, `IndexPQ`, `IndexScalarQuantizer`, `IndexRaBitQ`, ...), by `IndexFastScan` and by `IndexIVF`, not by graph indexes (`IndexHNSW*`, `IndexNSG*`). `range_search` needs exhaustive distance computation that some index structures cannot provide efficiently. The base `Index` defaults throw on purpose.
- **`faiss::gpu` does not duplicate the CPU code.** GPU indexes manage GPU memory, use CUDA kernels and make different algorithmic tradeoffs; they share little beyond the API, so shared code would be a false abstraction. To serialize a GPU index, convert it to a CPU index first.
- **OpenMP is scoped on purpose.** Thread spawning costs more than it saves on small operations, some operations are memory-bandwidth-bound, and OpenMP and CUDA interact in ways that need careful thread-safety management.

## Contribution and Review Guidance

AI-assisted changes and eager external contributors grow the library quickly. That growth is healthy but must be controlled, so every change meets this bar:

- **Humans stay in charge.** As the author, be able to explain every line of your pull request; code its author cannot account for, AI-generated or otherwise, does not land.
- **Earn a place in the library.** A new index type or quantizer must show a *competitive operating point* against what already exists: some point on the speed / accuracy / memory tradeoff where it wins; otherwise it does not belong in Faiss. Include benchmark evidence; AI tools make it cheap to produce.
- **Reuse and interoperate.** Build on existing building blocks and interoperate with them; for example, a new index should be usable as an IVF coarse quantizer. Expect to be asked to refactor toward this; AI tools make refactoring cheap too.
- **Know your way around the library.** Be explicit about which quantizer or index suits which situation, and keep benchmarks up to date so those recommendations stay honest (see Read by Task).

## Style and Conventions

- **Open-source compatible**: C++20; core code must compile and work outside Meta (no `folly` or other internal-only dependencies, no internal-only APIs in public headers).
- **Copyright**: MIT license header on all files.
- **Naming**: `snake_case` for functions and variables, `PascalCase` for classes and structs, `ALL_CAPS` for macros.
- **No new `-inl.h` files** (legacy ones exist, such as `faiss/impl/ProductQuantizer-inl.h` and `faiss/impl/ThreadedIndex-inl.h`).
- **Vector layout**: row-major and contiguous; component j of vector i is at `x[i * d + j]`.

### Error-check macros

`FAISS_ASSERT*` prints a message and calls `abort()`, killing the whole process, a Python interpreter included: keep it for internal invariants. `FAISS_THROW*` throws `FaissException`, which SWIG surfaces as a Python `RuntimeError`: use it for anything a caller can trigger (bad arguments, corrupted input); `faiss/impl/FaissAssert.h` labels these "Exceptions for returning user errors".

`FAISS_THROW_IF_NOT(X)`, `FAISS_THROW_IF_NOT_MSG(X, MSG)` and `FAISS_THROW_IF_NOT_FMT(X, FMT, ...)` throw when `X` is false; `FAISS_THROW_IF_MSG(X, MSG)` throws when `X` is true. There is no bare `FAISS_THROW_IF(X)` or `FAISS_THROW_IF_FMT(...)`, so a positive-polarity throw uses `FAISS_THROW_IF_MSG` with a message. **Never negate the condition of a `THROW_IF_NOT*` macro**, a confusing double negative: pick the polarity that keeps the condition positive, and apply De Morgan's law so compound conditions avoid `!` and `!=` where practical.

```cpp
// Bad: double negatives
FAISS_THROW_IF_NOT_MSG(!params, "search params not supported");
FAISS_THROW_IF_NOT(ptr != nullptr);
// Good
FAISS_THROW_IF_MSG(params, "search params not supported");
FAISS_THROW_IF_NOT(ptr);  // pointer truthiness, no `!= nullptr`
```

## Common Tasks

The `faiss-contributing` skill has checklists for new index types, metric types, source files (SIMD included) and SWIG bindings. Two rules apply to every change:

- **Register every new `.cpp`/`.h` in `faiss/CMakeLists.txt`**, which lists files explicitly: a missing source is not compiled and a missing header is not installed.
- **Put a subclass before its base class** in `DOWNCAST` (SWIG), the `faiss/impl/index_write.cpp` branches and `TRYCLONE` (`faiss/clone_index.cpp`), which are first-match `dynamic_cast` chains.
