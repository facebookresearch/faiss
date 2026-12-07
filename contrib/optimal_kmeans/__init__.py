# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Exact (globally optimal) k-means for small point sets.

See README.md in this directory for the documentation.
"""

from .optimal_kmeans import chain_schedule, optimal_kmeans

__all__ = ["optimal_kmeans", "chain_schedule"]
