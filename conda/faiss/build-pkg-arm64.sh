#!/bin/sh
# Portions Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

# Portions Copyright 2026 Arm Limited and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.
set -e


# Metal bindings are enabled on macOS where faiss_metal was built.
METAL_FLAG=""
if [ "$(uname -s)" = "Darwin" ]; then
  METAL_FLAG="-DFAISS_ENABLE_METAL=ON"
fi

cmake -B _build_python_${PY_VER} \
      -Dfaiss_ROOT=_libfaiss_stage/ \
      -DFAISS_ENABLE_GPU=OFF \
      $METAL_FLAG \
      -DCMAKE_BUILD_TYPE=Release \
      -DPython_EXECUTABLE=$PYTHON \
      faiss/python

make -C _build_python_${PY_VER} -j$(nproc) swigfaiss
if [ "$(uname -s)" = "Linux" ]; then
  make -C _build_python_${PY_VER} -j$(nproc) swigfaiss_sve
fi

# Build actual python module.
cd _build_python_${PY_VER}/
$PYTHON setup.py install --single-version-externally-managed --record=record.txt --prefix=$PREFIX
