# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Tests for Dynamic Dispatch (DD) SIMD level selection.

These tests verify that FAISS_SIMD_LEVEL environment variable correctly
controls which SIMD implementation is used at runtime.

NOTE: These tests only work with DD builds (FAISS_ENABLE_DD).
In static builds, the SIMD level is fixed at compile time.
"""

import os
import subprocess
import sys
import unittest


def get_cpu_flags():
    """Return the set of CPU feature flags from /proc/cpuinfo, or None.

    On Linux x86_64 this includes tokens like 'avx512f', 'avx512_bf16' and
    'avx512_fp16' - the OS-reported ground truth for SIMD feature detection.
    """
    try:
        with open("/proc/cpuinfo") as f:
            cpuinfo = f.read()
    except OSError:
        return None

    for line in cpuinfo.splitlines():
        # 'flags' on x86, 'Features' on aarch64.
        if line.startswith("flags") or line.startswith("Features"):
            return set(line.split(":", 1)[1].split())
    return set()


def is_simd_level_compiled(name):
    """Whether this build holds code for the named level.

    is_simd_level_available() reports compiled and CPU-supported together,
    so it cannot tell a level the build left out from one the CPU lacks.
    """
    import faiss

    level = getattr(faiss, f"SIMDLevel_{name}", None)
    if level is None:
        return False
    return ((faiss.compiled_simd_levels() >> int(level)) & 1) == 1


def get_available_simd_levels():
    """Levels this build can be forced to (compiled and CPU-supported).

    Setting FAISS_SIMD_LEVEL collapses the supported set to the forced level,
    so the caller must not already have it set.
    """
    import faiss

    names = [
        "NONE",
        "AVX2",
        "AVX512",
        "AVX512_VPOPCNT",
        "AVX512_SPR",
        "ARM_NEON",
        "ARM_SVE",
        "ARM_SVE_BF16",
        "RISCV_RVV",
    ]
    levels = []
    for name in names:
        level = getattr(faiss, f"SIMDLevel_{name}", None)
        if level is not None and faiss.SIMDConfig.is_simd_level_available(
            level
        ):
            levels.append(name)
    return levels


class TestSIMDDispatch(unittest.TestCase):
    def test_dispatch_with_env_var(self):
        """
        Test that FAISS_SIMD_LEVEL controls dispatch.

        Runs faiss in subprocesses with different SIMD levels and verifies
        that get_dispatched_level() returns the expected value.
        """
        import faiss

        if "DD" not in faiss.get_compile_options():
            self.skipTest(
                "Not a DD build - SIMD level is fixed at compile time"
            )

        if os.environ.get("FAISS_SIMD_LEVEL"):
            self.skipTest(
                "FAISS_SIMD_LEVEL is already set, which collapses the "
                "supported set"
            )

        levels = get_available_simd_levels()

        python_path = os.pathsep.join(sys.path)

        for level_name in levels:
            with self.subTest(level=level_name):
                env = os.environ.copy()
                env["FAISS_SIMD_LEVEL"] = level_name
                env["PYTHONPATH"] = python_path

                script = f"""
import faiss
level = faiss.SIMDConfig.get_level()
dispatched = faiss.SIMDConfig.get_dispatched_level()
level_name = faiss.SIMDConfig.get_level_name()

if level != dispatched:
    print(f"FAIL: get_level() != get_dispatched_level()")
    exit(1)

if level_name != "{level_name}":
    print(f"FAIL: expected {level_name}, got {{level_name}}")
    exit(1)

print(f"OK: SIMD level {level_name} dispatched correctly")
"""
                result = subprocess.run(
                    [sys.executable, "-c", script],
                    env=env,
                    capture_output=True,
                    text=True,
                )

                self.assertEqual(
                    result.returncode,
                    0,
                    f"Failed for {level_name}: {result.stdout} {result.stderr}",
                )

    def test_env_var_keeps_uarch_flags(self):
        """FAISS_SIMD_LEVEL forces the level, but the microarchitecture
        flags (avx512_split, scalar_gather) still describe the CPU."""
        import faiss

        if "DD" not in faiss.get_compile_options():
            self.skipTest("Not a DD build")
        if os.environ.get("FAISS_SIMD_LEVEL"):
            self.skipTest("FAISS_SIMD_LEVEL is already set")

        env = os.environ.copy()
        env["FAISS_SIMD_LEVEL"] = faiss.SIMDConfig.get_level_name()
        env["PYTHONPATH"] = os.pathsep.join(sys.path)
        script = (
            "import faiss; "
            "print(faiss.cvar.SIMDConfig_avx512_split, "
            "faiss.cvar.SIMDConfig_scalar_gather)"
        )
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(
            result.stdout.split(),
            [
                str(faiss.cvar.SIMDConfig_avx512_split),
                str(faiss.cvar.SIMDConfig_scalar_gather),
            ],
        )

    def test_detected_level_does_not_crash_fp16(self):
        """Every detected level must run SQfp16 without SIGILL. Regression:
        AMD Zen 4 (BF16, no FP16) was detected as AVX512_SPR."""
        import faiss

        if "DD" not in faiss.get_compile_options():
            self.skipTest(
                "Not a DD build - SIMD level is fixed at compile time"
            )

        env = os.environ.copy()
        env["PYTHONPATH"] = os.pathsep.join(sys.path)

        script = """
import faiss
import numpy as np

d = 32
rs = np.random.RandomState(123)
xb = rs.rand(2000, d).astype("float32")
xq = rs.rand(20, d).astype("float32")


def exercise_sqfp16():
    index = faiss.index_factory(d, "SQfp16")
    index.train(xb)
    index.add(xb)
    # SQfp16 distance computations are the code path that SIGILL'd when
    # SPR was mis-detected on a CPU without AVX512_FP16.
    index.search(xq, 10)


# Auto-detected level: this is exactly what the detection fix controls.
exercise_sqfp16()
print("OK auto", faiss.SIMDConfig.get_level_name())

# Every level that detection reports as available must also be safe to run.
for lvl in range(int(faiss.SIMDLevel_COUNT)):
    if faiss.SIMDConfig.is_simd_level_available(lvl):
        faiss.SIMDConfig.set_level(lvl)
        exercise_sqfp16()
        print("OK", faiss.SIMDConfig.get_level_name())
"""
        result = subprocess.run(
            [sys.executable, "-c", script],
            env=env,
            capture_output=True,
            text=True,
        )

        # A negative return code means the child was killed by a signal;
        # -signal.SIGILL is the regression we are guarding against.
        self.assertEqual(
            result.returncode,
            0,
            "SQfp16 crashed at a detected SIMD level (likely SIGILL from "
            f"SPR mis-detection, D107684495). returncode={result.returncode}\n"
            f"stdout: {result.stdout}\nstderr: {result.stderr}",
        )

    def test_spr_detection_matches_cpu_features(self):
        """SPR detection must agree with the CPU's real feature flags. The SPR
        code path is compiled with -mavx512fp16, so AVX512_SPR must be
        reported available if and only if the CPU actually has the full
        AVX512 core feature set, VNNI, VPOPCNTDQ, BITALG, BF16 and FP16.
        """
        import platform

        import faiss

        if "DD" not in faiss.get_compile_options():
            self.skipTest(
                "Not a DD build - SIMD level is fixed at compile time"
            )

        if platform.machine().lower() not in ("x86_64", "amd64"):
            self.skipTest("x86_64-only test")

        if not is_simd_level_compiled("AVX512_SPR"):
            self.skipTest("AVX512_SPR is not compiled into this build")

        if os.environ.get("FAISS_SIMD_LEVEL"):
            self.skipTest(
                "FAISS_SIMD_LEVEL is already set, which collapses the "
                "supported set"
            )

        flags = get_cpu_flags()
        if flags is None:
            self.skipTest("/proc/cpuinfo not available")

        # The exact feature set faiss requires before selecting AVX512_SPR.
        avx512_core = {
            "avx512f",
            "avx512cd",
            "avx512vl",
            "avx512dq",
            "avx512bw",
        }
        spr_capable = (
            avx512_core <= flags
            and "avx512_vnni" in flags
            and "avx512_vpopcntdq" in flags
            and "avx512_bitalg" in flags
            and "avx512_bf16" in flags
            and "avx512_fp16" in flags
        )

        spr_detected = faiss.SIMDConfig.is_simd_level_available(
            faiss.SIMDLevel_AVX512_SPR
        )

        self.assertEqual(
            spr_detected,
            spr_capable,
            "AVX512_SPR detection disagrees with /proc/cpuinfo: "
            f"detected={spr_detected}, cpu_spr_capable={spr_capable} "
            f"(avx512_core={avx512_core <= flags}, "
            f"vnni={'avx512_vnni' in flags}, "
            f"vpopcntdq={'avx512_vpopcntdq' in flags}, "
            f"bitalg={'avx512_bitalg' in flags}, "
            f"bf16={'avx512_bf16' in flags}, "
            f"fp16={'avx512_fp16' in flags}). "
            "detected=True with fp16=False is the D107684495 regression "
            "(AMD Zen 4 mis-detected as SPR).",
        )

    def test_avx2_detection_matches_cpu_features(self):
        """The AVX2 and AVX-512 files compile with -mfma -mf16c -mpopcnt
        -mbmi2, so AVX2 must be available if and only if the CPU has AVX2,
        BMI2, FMA, F16C and POPCNT, and AVX512 only when AVX2 is available.
        Hypervisors can mask FMA or F16C while still reporting AVX2.
        """
        import platform

        import faiss

        if "DD" not in faiss.get_compile_options():
            self.skipTest(
                "Not a DD build - SIMD level is fixed at compile time"
            )

        if platform.machine().lower() not in ("x86_64", "amd64"):
            self.skipTest("x86_64-only test")

        if not is_simd_level_compiled("AVX2"):
            self.skipTest("AVX2 is not compiled into this build")

        if os.environ.get("FAISS_SIMD_LEVEL"):
            self.skipTest(
                "FAISS_SIMD_LEVEL is already set, which collapses the "
                "supported set"
            )

        flags = get_cpu_flags()
        if flags is None:
            self.skipTest("/proc/cpuinfo not available")

        avx2_required = {"avx2", "bmi2", "fma", "f16c", "popcnt"}
        avx2_capable = avx2_required <= flags
        avx2_detected = faiss.SIMDConfig.is_simd_level_available(
            faiss.SIMDLevel_AVX2
        )
        self.assertEqual(
            avx2_detected,
            avx2_capable,
            "AVX2 detection disagrees with /proc/cpuinfo: "
            f"detected={avx2_detected}, "
            f"missing={sorted(avx2_required - flags)}",
        )

        if is_simd_level_compiled("AVX512"):
            avx512_detected = faiss.SIMDConfig.is_simd_level_available(
                faiss.SIMDLevel_AVX512
            )
            self.assertFalse(
                avx512_detected and not avx2_detected,
                "AVX512 detected without a usable AVX2 level",
            )

    def test_vpopcnt_detection_matches_cpu_features(self):
        """The VPOPCNT level requires baseline AVX-512, VPOPCNTDQ and BITALG."""
        import platform

        import faiss

        if "DD" not in faiss.get_compile_options():
            self.skipTest(
                "Not a DD build - SIMD level is fixed at compile time"
            )

        if platform.machine().lower() not in ("x86_64", "amd64"):
            self.skipTest("x86_64-only test")

        if not is_simd_level_compiled("AVX512_VPOPCNT"):
            self.skipTest("AVX512_VPOPCNT is not compiled into this build")

        if os.environ.get("FAISS_SIMD_LEVEL"):
            self.skipTest(
                "FAISS_SIMD_LEVEL is already set, which collapses the "
                "supported set"
            )

        flags = get_cpu_flags()
        if flags is None:
            self.skipTest("/proc/cpuinfo not available")

        avx512_core = {
            "avx512f",
            "avx512cd",
            "avx512vl",
            "avx512dq",
            "avx512bw",
        }
        capable = (
            avx512_core <= flags
            and "avx512_vpopcntdq" in flags
            and "avx512_bitalg" in flags
        )
        detected = faiss.SIMDConfig.is_simd_level_available(
            faiss.SIMDLevel_AVX512_VPOPCNT
        )

        self.assertEqual(
            detected,
            capable,
            "AVX512_VPOPCNT detection disagrees with /proc/cpuinfo: "
            f"detected={detected}, cpu_capable={capable}",
        )

    def test_sve_bf16_detection_matches_cpu_features(self):
        """The ARM_SVE_BF16 code is compiled with +sve+bf16, so the level
        requires SVE, SVE BF16 and Advanced SIMD BF16."""
        import platform

        import faiss

        if "DD" not in faiss.get_compile_options():
            self.skipTest(
                "Not a DD build - SIMD level is fixed at compile time"
            )

        if platform.machine().lower() not in ("aarch64", "arm64"):
            self.skipTest("aarch64-only test")

        if not is_simd_level_compiled("ARM_SVE_BF16"):
            self.skipTest("ARM_SVE_BF16 is not compiled into this build")

        if os.environ.get("FAISS_SIMD_LEVEL"):
            self.skipTest(
                "FAISS_SIMD_LEVEL is already set, which collapses the "
                "supported set"
            )

        flags = get_cpu_flags()
        if flags is None:
            self.skipTest("/proc/cpuinfo not available")
        if "asimd" not in flags:
            # qemu-user shows the /proc/cpuinfo of the host.
            self.skipTest("/proc/cpuinfo does not describe an aarch64 CPU")

        capable = {"sve", "svebf16", "bf16"} <= flags
        detected = faiss.SIMDConfig.is_simd_level_available(
            faiss.SIMDLevel_ARM_SVE_BF16
        )

        self.assertEqual(
            detected,
            capable,
            "ARM_SVE_BF16 detection disagrees with /proc/cpuinfo: "
            f"detected={detected}, cpu_capable={capable}",
        )


if __name__ == "__main__":
    unittest.main()
