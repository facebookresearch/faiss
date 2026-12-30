# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNNER = ROOT / ".github/actions/build_cmake/run_pytest.py"
LEAK = b"swig/python detected a memory leak of type 'T', no destructor found."


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("os.write(1, b'normal output')", 0),
        (f"os.write(1, {LEAK!r})", 1),
        (f"atexit.register(os.write, 1, {LEAK!r})", 1),
    ],
    ids=["clean", "during-test", "at-exit"],
)
def test_swig_leak_check(tmp_path, statement, expected):
    # Simulate native writes both inside a passing test and at shutdown.
    test = tmp_path / "test_binding.py"
    test.write_text(
        f"import atexit, os\ndef test_binding():\n    {statement}\n"
    )
    result = subprocess.run(
        [sys.executable, str(RUNNER), "-q", str(test)],
        check=False,
        capture_output=True,
        text=True,
    )
    assert "1 passed" in result.stdout
    assert result.returncode == expected
