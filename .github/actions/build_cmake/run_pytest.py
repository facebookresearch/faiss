# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Fail CI if SWIG reports a missing destructor during the Python tests."""

import subprocess
import sys


def main():
    # SWIG uses printf, which can flush as late as interpreter shutdown.
    # Keep Python output captured, but read native output until EOF.
    command = [sys.executable, "-m", "pytest", "--capture=sys", *sys.argv[1:]]
    with subprocess.Popen(
        command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT
    ) as process:
        leaked = False
        for line in process.stdout:
            sys.stdout.buffer.write(line)
            sys.stdout.buffer.flush()
            if b"swig/python detected a memory leak of type" in line:
                leaked = True
        status = process.wait()

    if leaked:
        print("::error::SWIG reported a memory leak during pytest")
    return status or int(leaked)


if __name__ == "__main__":
    sys.exit(main())
