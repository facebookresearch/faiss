# SIMD Dynamic Dispatch

## Overview

Single Instruction, Multiple Data (SIMD) is used heavily in Faiss to speed up
many types of operations. This includes AVX2, AVX512 (various flavors) for
x86_64 CPUs, NEON and SVE for ARM CPUs, and RVV for RISC-V CPUs. SIMD code
that is run on a machine that does not support it will crash with SIGILL
(illegal instruction signal), therefore it is important to select the right
implementation for the current machine.

Faiss uses **dynamic dispatch** (DD): a single library contains the code for
all the SIMD levels of an architecture, and selects the best one at runtime.
All SIMD code in Faiss is written this way.

In the following we'll use AVX2 as a running example, but the same applies to
other SIMD flavors.

### Before: monolithic SIMD

Faiss used to compile the whole library with e.g. `-mavx2`, which enables the
`__AVX2__` macro, and guarded code optimized for AVX2 with `#ifdef __AVX2__`.
This was easy for developers, but Faiss had to be compiled separately for each
SIMD level (`faiss`, `faiss_avx2`, `faiss_avx512`, `faiss_avx512_spr`), and
clients had to build, ship and load the right variant. With dynamic dispatch,
one binary runs at the best level on every machine.

The monolithic build modes still exist (`FAISS_OPT_LEVEL=avx2`, `avx512`, ...);
in these modes, the same code is compiled for one level only and dispatch is
resolved at compile time (see [Key Principles](#key-principles)).

### Why not just runtime-check and branch?

A tempting approach is:

```cpp
if (avx2_detected()) {
    // AVX2 intrinsics
} else {
    // scalar fallback
}
```

This does **not** work. When the file is compiled with `-mavx2`, the compiler
will auto-vectorize the scalar branch too, issuing AVX2 instructions even in
the "fallback" path — the `-mavx2` flag is a blanket permission for the
*entire translation unit* (`.cpp` file after preprocessing), not just specific
code blocks. The scalar branch will crash with SIGILL on non-AVX2 machines.

NOTE: yes there [are ways](https://gcc.gnu.org/onlinedocs/gcc/Function-Specific-Option-Pragmas.html)
to set flags specifically for a code block, but they are not portable.

This forces two requirements:

1. SIMD-optimized code must live in **separate compilation units** compiled
   with specific flags (`-mavx2`, `-mavx512f`, etc.)
2. Common code must be compiled **without** SIMD flags to prevent
   auto-vectorization

### How dynamic dispatch works

SIMD code is isolated in specific files (e.g., `distances_avx2.cpp`). Only
these files are compiled with `-mavx2`; common files get baseline flags
(`-mpopcnt -msse4 -mno-avx -mno-avx2` on x86; no special flags on ARM) so
the compiler cannot accidentally issue AVX2 instructions.

Of course none of the functions shared between these files should use
SIMD-specific data types like `__m256` or `float32x4_t`.

Functions are tagged with a `SIMDLevel` template parameter (e.g.,
`fvec_L2sqr<SIMDLevel::AVX2>`). A non-templated wrapper dispatches at runtime
based on `SIMDConfig::level`. To avoid per-call dispatch overhead in tight
loops, `with_simd_level` (in `impl/simd_dispatch.h`) dispatches once for an
entire code block, at the highest level that has `fvec_L2sqr`:

```cpp
with_simd_level([&]<SIMDLevel SL, auto* = &fvec_L2sqr<SL>>() {
    for (size_t i = 0; i < n; i++) {
        distances[i] = fvec_L2sqr<SL>(query, vectors + i * d, d);
    }
});
```

In DD mode, the build system passes `COMPILE_SIMD_AVX2` (and other
`COMPILE_SIMD_*` defines) to **all** source files in the target — not just the
SIMD TUs. This is what allows the common TU's dispatch switch to include a
`case SIMDLevel::AVX2:` that references `fvec_L2sqr<SIMDLevel::AVX2>`, even
though that specialization is defined in a different file. The `COMPILE_SIMD_*`
define is a **link-time promise** that the specialization will be found by the
linker.

At runtime, the SIMD level defaults to the highest available but can be
overridden via `SIMDConfig::set_level` or the `FAISS_SIMD_LEVEL` environment
variable (DD mode only).

## Writing SIMD code

Adding a SIMD-optimized function takes 4 steps. We use a simple function as a
running example.

### Step 1: Template the function on SIMDLevel

Declare the per-level implementations as a `template <SIMDLevel SL>` function,
and keep a non-template public function that dispatches to them. Use
portable `simdlib` wrappers (`simd8float32`, `simd8uint32`) instead of raw
intrinsic types (`__m256`, `float32x4x2_t`) where possible — see the note on
simdlib coverage below.

```cpp
// functions.h
#include <faiss/utils/simd_levels.h>

template <
        SIMDLevel SL,
        class Enable = SIMDLevelIn<SL, SIMDLevel::AVX2, SIMDLevel::ARM_NEON>>
void fvec_madd(size_t n, const float* a, float bf, const float* b, float* c);

// Non-template public API (dispatches at runtime in DD mode)
void fvec_madd(size_t n, const float* a, float bf, const float* b, float* c);
```

`SIMDLevelIn` lists the levels that have an implementation. NONE is always one
of them. A header with several kernels at the same levels can give the list a
name, such as `FvecSIMDLevel` in `utils/distances.h`.

In the monolithic model, this was a single function with an
`#ifdef __AVX2__` block around the AVX2 implementation and the scalar loop in
the `#else` branch. Do not write new code this way: in DD mode, common files
are not compiled with `-mavx2`, so the AVX2 branch silently disappears.

### Step 2: Put each level in its own translation unit

Each SIMD specialization goes in a per-ISA `.cpp` file. The common file
contains only the `NONE` (scalar) specialization and the dispatch wrapper.

```cpp
// functions_avx2.cpp — compiled with -mavx2, only in builds with AVX2
#include "functions.h"
#include <immintrin.h>

template <>
void fvec_madd<SIMDLevel::AVX2>(
        size_t n, const float* a, float bf, const float* b, float* c) {
    // AVX2 intrinsics implementation
}
```

```cpp
// functions.cpp — compiled with baseline flags (no SIMD)
#include "functions.h"
#include <faiss/impl/simd_dispatch.h>

namespace faiss {

template <>
void fvec_madd<SIMDLevel::NONE>(
        size_t n, const float* a, float bf, const float* b, float* c) {
    for (size_t i = 0; i < n; i++)
        c[i] = a[i] + bf * b[i];
}

void fvec_madd(size_t n, const float* a, float bf, const float* b, float* c) {
    with_simd_level([&]<SIMDLevel SL, auto* = &fvec_madd<SL>>() {
        fvec_madd<SL>(n, a, bf, b, c);
    });
}

} // namespace faiss
```

**Key rules for per-SIMD TUs:**

- Do not guard the file. Register it in `FAISS_SIMD_AVX2_SRC` in
  `CMakeLists.txt` and in `SIMD_FILES` in `xplat.bzl` (Step 4). The build
  compiles it only with the AVX2 flags, and only in builds that define
  `COMPILE_SIMD_AVX2`.
- `COMPILE_SIMD_*` is a build-system define — a **link-time promise** that the
  specialization will be available when linking. `__AVX2__` is a compiler
  define that says intrinsics are available in this TU. Both are true for SIMD
  TUs, but only `COMPILE_SIMD_*` is true for common TUs in DD mode. This is
  what allows the common TU to reference `fvec_madd<SIMDLevel::AVX2>` without
  defining it — `COMPILE_SIMD_AVX2` promises the linker will find it.
- Never pass SIMD data types (`__m256`, `float32x4_t`) across TU boundaries.
  The public interface uses plain `float*`, `uint8_t*`, etc.

### Step 3: Wire up dispatch

Dispatch at the **dispatch boundary**, the point where common code first reaches
a kernel, with `with_simd_level`. It runs a lambda at the highest level that has
the kernel. The lambda names the one kernel that it uses:

```cpp
with_simd_level([&]<SIMDLevel SL, auto* = &my_kernel<SL>>() {
    my_kernel<SL>(x, n);
});
```

Put a loop into the lambda, not around `with_simd_level`. The lambda is compiled
once per level, so the calls in it are direct, and there is one dispatch for the
loop. With one dispatch per vector, the loops in `utils/distances.cpp` were up to
1.4 times slower.

Do not keep a pointer to a kernel that is selected at run time, also not in a
struct. The compiler cannot inline a call through such a pointer. With ThinLTO,
which inlines kernels across files, such pointers made `fvec_norms_L2sqr` up to
1.8 times slower.

The lambda names a class template with `class = MyKernel<SL>`, and a function
with overloads with the call: `class = decltype(fvec_add<SL>(d, a, b, c))`. In a
header that a `.cu` file can include, it names the kernel with
`class = decltype(&my_kernel<SL>)`, because nvcc does not accept `auto* = &...`.

An object that calls several kernels, such as a distance computer, is a template
on the level. `dispatch_with_fallback<L>` selects each kernel at compile time,
from level `L` down. The factory names `AnySIMDLevel`, because no single kernel
decides the level:

```cpp
template <SIMDLevel L>
struct MyDistanceComputer : FlatCodesDistanceComputer {
    static constexpr auto l2sqr = dispatch_with_fallback<L>(
            []<SIMDLevel SL, auto* kernel = &fvec_L2sqr<SL>>() {
                return kernel;
            });
    static constexpr auto l2sqr_batch_4 = dispatch_with_fallback<L>(
            []<SIMDLevel SL, auto* kernel = &fvec_L2sqr_batch_4<SL>>() {
                return kernel;
            });

    float distance_to_code(const uint8_t* code) final {
        return l2sqr(q, reinterpret_cast<const float*>(code), d);
    }
    // ...
};

FlatCodesDistanceComputer* get_distance_computer() {
    return with_simd_level([&]<SIMDLevel L, class = AnySIMDLevel<L>>()
                                   -> FlatCodesDistanceComputer* {
        return new MyDistanceComputer<L>();
    });
}
```

**Which level runs:** the selection starts at the current level and tries each
lower level of the same architecture until one has the kernel (x86: AVX512_SPR →
AVX512_VPOPCNT → AVX512 → AVX2 → NONE; ARM: ARM_SVE_BF16 → ARM_SVE → ARM_NEON →
NONE; RISC-V: RISCV_RVV → NONE). Each kernel gets its own level. The callers have
no list of levels: when a kernel gets a new level, add the level to the
`SIMDLevelIn` list of the kernel, and every caller uses it.

The compiler, the linker and a test keep this correct:

| Mistake | Result |
|---------|--------|
| `my_kernel<L>` is defined, but L is not in the list | The per-level file does not compile |
| L is in the list, but `my_kernel<L>` is not defined | Link error |
| `my_kernel` has no `SIMDLevelIn` list | The dispatch does not compile |
| A `with_simd_level` lambda uses a kernel that it does not name | `tests/test_simd_registry.py` fails |
| Code at `AnySIMDLevel` uses `my_kernel<L>` without `dispatch_with_fallback` | A build that has a level that is not in the list does not compile |

A function template that wraps one kernel has the levels of that kernel. Take
them from the kernel, not from a second list:

```cpp
template <SIMDLevel SL, class = decltype(&my_kernel<SL>)>
float my_wrapper(const float* x, size_t n) {
    return std::max(0.0f, my_kernel<SL>(x, n));
}
```

If there is no NONE kernel, test the level in the lambda:

```cpp
with_simd_level([&]<SIMDLevel SL, auto* = &my_kernel<SL>>() {
    if constexpr (SL == SIMDLevel::NONE) {
        call_blas(x, n);
    } else {
        my_kernel<SL>(x, n);
    }
});
```

A caller that must not use one level of a kernel excludes it, with the reason in
a comment (see `compute_inner_prod_table` in `impl/ProductQuantizer.cpp`):

```cpp
with_simd_level([&]<SIMDLevel SL,
                    auto* = &my_kernel<SL>,
                    class = std::enable_if_t<SL != SIMDLevel::ARM_SVE>>() {
    my_kernel<SL>(x, n);
});
```

### Step 4: Register in build system

Add new source files to the build system. Edit `faiss/CMakeLists.txt` (not the
top-level `CMakeLists.txt`).

#### CMake

```cmake
set(FAISS_SIMD_AVX2_SRC
  # ... existing entries ...
  path/to/functions_avx2.cpp        # <-- add
)
set(FAISS_SIMD_AVX512_SRC
  # ... existing entries ...
  path/to/functions_avx512.cpp      # <-- add
)
set(FAISS_SIMD_NEON_SRC
  # ... existing entries ...
  path/to/functions_neon.cpp        # <-- add
)
set(FAISS_SIMD_SVE_SRC
  # ... existing entries ...
  path/to/functions_sve.cpp         # <-- add (if SVE implementation exists)
)
set(FAISS_SIMD_RVV_SRC
  # ... existing entries ...
  path/to/functions_rvv.cpp         # <-- add (if RVV implementation exists)
)
# Also add any new headers to FAISS_HEADERS
```

The common file (`functions.cpp`) goes in `FAISS_SRC`.

To enable DD mode with CMake, configure with `FAISS_OPT_LEVEL=dd`:

```bash
cmake -B build_dd -DFAISS_OPT_LEVEL=dd -DBUILD_TESTING=ON .
```

This builds a single `faiss` library with all SIMD variants compiled in and
runtime dispatch enabled. Compare with the monolithic modes (`avx2`, `avx512`,
`generic`) which build separate per-level libraries.

#### Buck (Meta internal)

```python
# In xplat.bzl:
SIMD_FILES = {
    # ... existing entries ...
    "path/to/functions_avx2.cpp": (X86_64, AVX2),
    "path/to/functions_avx512.cpp": (X86_64, AVX512),
    "path/to/functions_neon.cpp": (AARCH64, ARM_NEON),
    "path/to/functions_rvv.cpp": (RISCV64, RISCV_RVV),
}
# Also add headers to header_files()
```

The two build systems must stay in sync — both have `# Keep in sync` comments
referencing each other.

## Common Patterns

### Shared kernel code across ISA levels

When the same kernel code works across multiple ISA levels, it can be shared
between per-ISA `.cpp` files. Sometimes this is done via a shared `-inl.h`
header. The key is that each per-ISA TU compiles the shared code with its own
SIMD flags.
When using a shared `-inl.h`, each per-ISA `.cpp` includes the `-inl.h`, setting
a macro `THE_SIMD_LEVEL` that indicates which template to instantiate.

### Two ways to trigger template instantiation

The per-ISA `.cpp` file needs to cause the compiler to emit the SIMD-specific
code. There are two patterns used in the codebase:

**Explicit template instantiation** — list the concrete types/functions to
instantiate. Used when you have a small, known set of template arguments. See
[`approx_topk/avx2.cpp`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/impl/approx_topk/avx2.cpp#L19-L23)
for an example:

```cpp
// avx2.cpp
template struct HeapWithBucketsCMaxFloat<8, 3, SIMDLevel::AVX2>;
template struct HeapWithBucketsCMaxFloat<16, 2, SIMDLevel::AVX2>;
// ...
```

**Macro-driven definition** — `#define` a level constant, then `#include` a
dispatch header that stamps out specializations for that level. Used when
many interdependent types need to be instantiated together. See
[`sq-avx2.cpp`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/impl/scalar_quantizer/sq-avx2.cpp#L456-L457)
and
[`distances_avx2.cpp`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/utils/simd_impl/distances_avx2.cpp#L12)
for examples:

```cpp
// sq-avx2.cpp
#define THE_LEVEL_TO_DISPATCH SIMDLevel::AVX2
#include <faiss/impl/scalar_quantizer/sq-dispatch.h>

// distances_avx2.cpp
#define THE_SIMD_LEVEL SIMDLevel::AVX2
#include <faiss/utils/simd_impl/distances_autovec-inl.h>
```

### Auto-vectorization via shared inline header

For functions where the compiler's auto-vectorization is sufficient, a scalar
loop in a shared `-inl.h` can be compiled at different ISA levels. The
`FAISS_PRAGMA_IMPRECISE_LOOP` macro enables fast-math-style optimizations for
the annotated loop, improving auto-vectorization quality:

```cpp
// autovec-inl.h
template <SIMDLevel SL>
float fvec_L2sqr_autovec(const float* x, const float* y, size_t d) {
    float result = 0;
    FAISS_PRAGMA_IMPRECISE_LOOP
    for (size_t i = 0; i < d; i++) {
        float diff = x[i] - y[i];
        result += diff * diff;
    }
    return result;
}

// distances_avx2.cpp — compiled with -mavx2, auto-vectorizer uses AVX2
template <>
float fvec_L2sqr<SIMDLevel::AVX2>(...) {
    return fvec_L2sqr_autovec<SIMDLevel::AVX2>(...);
}
```

### simdlib coverage

The `simdlib` wrappers (`simd8float32_tpl`,
`simd8uint32_tpl`) provide portable 256-bit and 512-bit operations
across AVX2, AVX512 and NEON (two 128 bit NEON registers are clumped
together in 256 bits)
There is **no simdlib for SVE or RVV** (`simdlib_sve.h` and `simdlib_rvv.h`
do not exist). Use raw intrinsics when you need SVE (variable-length vectors
via `svcntw()`) or RVV (variable-length vectors via `__riscv_vsetvl*`).
An example of usage is with `-inl.h` files

**The include order matters** —
the `-inl.h` needs the ISA-specific specializations of
`simd8float32_tpl<SL>` to be visible:

```cpp
// kernel-inl.h — shared kernel using simd8float32_tpl<SL>
template <size_t DIM, SIMDLevel SL>
void my_kernel(...) {
    using simd_float = simd8float32_tpl<SL>;
    // ... kernel using simd_float ...
}

// avx2.cpp
#include <faiss/impl/simdlib/simdlib_avx2.h>  // must come first
#include "kernel-inl.h"   // sees AVX2 specialization of simd8float32_tpl
// trigger instantiation here (see above)

// neon.cpp
#include <faiss/impl/simdlib/simdlib_neon.h>   // must come first
#include "kernel-inl.h"   // sees NEON specialization of simd8float32_tpl
// trigger instantiation here (see above)
```


## SIMD guard rules

Two kinds of macros select SIMD code, and `utils/simd_levels.h` combines them:

| Macro | Defined by | Meaning | Defined in |
|---|---|---|---|
| `COMPILE_SIMD_<L>` (`COMPILE_SIMD_AVX2`, `COMPILE_SIMD_ARM_NEON`, ...) | Faiss build files | The library contains code for level L. | Every file of the `faiss` target and its C++ tests. Not in user code. |
| `__AVX2__`, `__AVX512F__`, `__F16C__`, `__aarch64__`, `__ARM_FEATURE_SVE`, ... | The compiler | The current file can use these instructions. | Only files with the matching flags. |
| `FAISS_SIMD_TU(L)` | `utils/simd_levels.h` | Both of the above are true. | Any file that includes `simd_levels.h`. |

Example: an x86 DD build that includes AVX512.

| File | `COMPILE_SIMD_AVX512` | `__AVX512F__` | `FAISS_SIMD_TU(AVX512)` |
|---|---|---|---|
| `utils/distances.cpp` (common file, baseline flags) | defined | not defined | 0 |
| `utils/simd_impl/distances_avx512.cpp` (per-level file) | defined | defined | 1 |
| A program outside Faiss | not defined | not defined | 0 |

Rules:

1. **Per-level code** lives in a per-level `.cpp` file (`*_avx512.cpp`,
   `*-neon.cpp`), or in a header that only per-level files include and whose
   name contains the level (`hamming_computer-avx2.h`). Such a header has no
   guard. Register the `.cpp` file in `FAISS_SIMD_<L>_SRC` in `CMakeLists.txt`
   and in `SIMD_FILES` in `xplat.bzl` (RVV files: CMake only). The `.cpp` file
   has no whole-file guard: the build compiles it only with the flags of L, and
   only in builds that define `COMPILE_SIMD_<L>`, so such a guard is always
   true. The compiler flags of a level must not exceed what the runtime
   detection checks.
2. **Common code** uses `COMPILE_SIMD_<L>` only to declare, reference or dispatch
   to per-level code, never around intrinsics. A kernel template has no generic
   body: its header declares it with a `SIMDLevelIn` list, and the scalar code is
   the `NONE` specialization. A generic body would run without a warning at a
   level whose specialization is missing. Only the common files in
   `COMPILE_SIMD_FILES` in `tests/test_simd_registry.py` test
   `COMPILE_SIMD_<L>`. Add a file there only after review.
3. **Fallback** is the `SIMDLevelIn` list of the kernel only. To make AVX512
   machines use the AVX2 version, do not list AVX512 in `SIMDLevelIn` (for
   example `FvecAddSIMDLevel`). Do not write forwarding specializations. Common
   code reaches per-level code only through `with_simd_level` and
   `dispatch_with_fallback`, not through `foo<SINGLE_SIMD_LEVEL>`.
4. **Level code in a header that common files include** uses
   `#if FAISS_SIMD_TU(L)`, for example `#if FAISS_SIMD_TU(AVX512)` in
   `kernels_simd512.h`. Raw compiler macros for SIMD features are allowed only in
   the headers listed in `tests/test_simd_registry.py`. Example: `fp16.h` uses
   `__F16C__`, so an AVX2 file (`-mf16c`) gets F16C instructions and a common
   file gets plain C.
5. **Linkage.** The linker keeps one copy of an inline or template function. If
   files with different flags compile different code under one name, a baseline
   caller can run AVX2 or AVX-512 instructions. A function whose code differs
   between files therefore has internal linkage (`static inline` or an anonymous
   namespace), or a `SIMDLevel` template parameter that only files of that level
   instantiate. This also applies to every external-linkage function that inlines
   such code, and to these cases:
   - A default virtual function is defined in a common `.cpp` file, not in the
     header, for example `DistanceComputer::distances_batch_4`.
   - A standard container in per-level code has an element or hash type that
     differs per level, for example `ReservoirHandler::Reservoir`.
   - Per-level code must not call inline runtime dispatchers
     (`with_simd_level*` or the `*_dispatch` wrappers in
     `utils/distances_dispatch.h`): call the out-of-line public wrapper (e.g.
     `fvec_L2sqr`) or the `<SL>` specialization directly.
6. **Architecture code** that is not a SIMD level (prefetch, CPU detection) uses
   `__x86_64__`/`_M_X64` or `__aarch64__`. Keep a branch only if its code is
   different from the other branches. `__aarch64__` around code without
   intrinsics is architecture code under this rule.
7. **A higher level needs its whole fallback chain** in the same build:
   AVX512_SPR → AVX512_VPOPCNT → AVX512 → AVX2, and ARM_SVE_BF16 → ARM_SVE →
   ARM_NEON. The build files do this. Users only select `FAISS_OPT_LEVEL` or the
   Buck dynamic dispatch setting.

`tests/test_simd_registry.py` checks rules 1, 2 and 4, that `with_simd_level`
lambdas name the kernel that they use, that per-level files do not reach inline
runtime dispatch headers (rule 5), and that CMake and Buck list the same
per-level files.

## Key Principles

1. **Static dispatch is zero-overhead.** In the monolithic build modes,
   `with_simd_level` compiles to a direct call — no switch, no indirection.

2. **Per-file SIMD flags.** Only SIMD TUs get `-mavx2` etc. Common files get
   baseline flags to prevent auto-vectorization that could cause SIGILL.

3. **`COMPILE_SIMD_*` over compiler macros.** Use `COMPILE_SIMD_AVX2` (build
   system control) instead of `__AVX2__` (compiler feature detection) for
   dispatch guards, and `FAISS_SIMD_TU(L)` for level code in shared headers.
   See [SIMD guard rules](#simd-guard-rules).

4. **Dispatch once, outside the loop.** Call `with_simd_level` around the loop or
   in the factory. The loop or the object is compiled once per level, so its
   calls are direct.

5. **Variable-width SIMD is not fixed-width simdlib.** SVE and RVV are
   variable-width architectures. Do not route them through fixed-width helpers
   such as `simd8float32_tpl` unless an explicit selector maps them to a
   supported fixed-width fallback.

6. **Private dispatch machinery.** `simd_dispatch.h` is internal — do not
   include in public headers. The public API is `SIMDConfig` and `SIMDLevel`
   in `utils/simd_levels.h`.

7. **Build system parity.** Every change must be reflected in both
   CMakeLists.txt and Buck's xplat.bzl. `tests/test_simd_registry.py` checks
   the per-level file lists.

## `SINGLE_SIMD_LEVEL` in older code

`SINGLE_SIMD_LEVEL` is a compile-time constant from
[`simd_levels.h`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/utils/simd_levels.h#L33-L48)
that equals the compiled-in SIMD level in the monolithic modes, or `NONE` in
DD mode on x86 / `ARM_NEON` on ARM. It lets code written before dynamic
dispatch compile unchanged in DD mode, where it runs at the baseline level. Do
not use it in new code: use `with_simd_level` instead of relying on a
default template parameter, and convert such code to dispatch when you
optimize it.

## Reference implementations

| Module | Per-SIMD files | Key pattern |
|--------|---------------|-------------|
| Distance functions | [`distances_avx2.cpp#L12`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/utils/simd_impl/distances_avx2.cpp#L12-L14) | Auto-vectorization via `THE_SIMD_LEVEL` + shared `-inl.h` |
| PQ code distance | [`pq_code_distance-avx2.cpp#L164`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/impl/pq_code_distance/pq_code_distance-avx2.cpp#L164-L165) | Struct template as dispatch unit |
| ScalarQuantizer | [`sq-avx2.cpp#L456`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/impl/scalar_quantizer/sq-avx2.cpp#L456-L457) | X-macro dispatch header (`sq-dispatch.h`) |
| PQ4 fast scan | [`impl-avx2.cpp#L10`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/impl/fast_scan/impl-avx2.cpp#L10-L12) | `THE_LEVEL_TO_DISPATCH` + scanner dispatch |
| Approximate top-k | [`approx_topk/avx2.cpp#L19`](https://github.com/facebookresearch/faiss/blob/645a742b5/faiss/impl/approx_topk/avx2.cpp#L19-L23) | Explicit template instantiation of `simdlib`-based class |

## Testing

Build and test in both DD and monolithic modes: a SIMD change can work in one
and break the other.

### CMake

```bash
# Build with dynamic dispatch
cmake -B build_dd -DFAISS_OPT_LEVEL=dd -DBUILD_TESTING=ON .
cmake --build build_dd -j$(nproc)

# Run C++ tests
cd build_dd && ctest --output-on-failure

# Verify dispatch at different levels (DD mode only)
FAISS_SIMD_LEVEL=NONE ctest --output-on-failure
FAISS_SIMD_LEVEL=AVX2 ctest --output-on-failure
FAISS_SIMD_LEVEL=RISCV_RVV ctest --output-on-failure

# Also build/test static modes for comparison
cmake -B build_avx2 -DFAISS_OPT_LEVEL=avx2 -DBUILD_TESTING=ON .
cmake --build build_avx2 -j$(nproc) && cd build_avx2 && ctest --output-on-failure
```

For RVV, build on `riscv64` or cross-build with RISC-V flags and run the
resulting tests under hardware or QEMU with vector support enabled, for example
`QEMU_CPU=rv64,v=true`.

### Buck (internal)

```bash
# Static (default AVX2)
buck2 build fbcode//faiss:faiss
buck2 test fbcode//faiss/tests:test_your_module

# Dynamic Dispatch
buck2 build -c faiss.dynamic_dispatch=true fbcode//faiss:faiss
buck2 test -c faiss.dynamic_dispatch=true fbcode//faiss/tests:test_your_module
```

### Common pitfalls

- Adding a SIMD file to one source list but forgetting the others (e.g.,
  `FAISS_SIMD_AVX2_SRC` but not `FAISS_SIMD_NEON_SRC` for ARM) — causes
  linker errors on the missing architecture.
- Using `#ifdef __AVX2__` instead of `#ifdef COMPILE_SIMD_AVX2` in dispatch
  guards — the SIMD code silently disappears in DD mode because `__AVX2__` is
  only defined in TUs compiled with `-mavx2`, not in common TUs.
- Forgetting the `NONE` specialization — linker error in scalar / generic
  builds.
- Dispatching inside a hot loop instead of once at the boundary — measurable
  overhead from the switch on `SIMDConfig::level`.
- Building with CMake's default `FAISS_OPT_LEVEL=generic` and thinking DD is
  enabled — generic mode has no SIMD and no dispatch. Use
  `FAISS_OPT_LEVEL=dd` explicitly.
- Treating SVE or RVV as fixed-width `simdlib` backends — they are
  variable-width ISAs and need raw-intrinsic implementations or explicit scalar
  fallbacks for fixed-width helper paths.
