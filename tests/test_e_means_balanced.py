# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest
import numpy as np
from faiss.contrib.e_means import NumpyEmeansBalanced


def skewed_data(n=20000, d=16, groups=32, seed=0):
    """Gaussian groups with Zipf-like masses, so plain k-means is uneven."""
    rs = np.random.RandomState(seed)
    centers = rs.randn(groups, d).astype("float32") * 3
    mass = 1.0 / np.arange(1, groups + 1)
    labels = rs.choice(groups, n, p=mass / mass.sum())
    return (centers[labels] + rs.randn(n, d)).astype("float32")


def rounds_reference(scores, row_norms, cap, rounds):
    """Slow sequential definition of the rounds cap (lower score is better).

    Every row takes its best cluster (ties to the lower index). A cluster
    over the cap keeps its rows of largest margin (runner-up minus best, ties
    by lower position), the others move to their runner-up. Then, up to
    ``rounds`` times while some cluster is over the cap: in every cluster,
    own first-choice rows first, then arrivals by lowest score with the row
    norm dropped (ties by position); rows past the cap are evicted and each
    takes its best cluster among those holding fewer than ``cap`` rows.
    """
    n, k = scores.shape
    order = np.argsort(scores, axis=1, kind="stable")
    best, second = order[:, 0], order[:, 1]
    rows = np.arange(n)
    margin = (scores[rows, second] - scores[rows, best]).astype("float32")
    codes = best.copy()
    score = (scores[rows, second] - row_norms).astype("float32")
    arrived = np.zeros(n, dtype=bool)
    for j in range(k):
        mine = [i for i in range(n) if best[i] == j]
        mine.sort(key=lambda i: (-float(margin[i]), i))
        for i in mine[cap:]:
            codes[i] = second[i]
            arrived[i] = True
    for _ in range(rounds):
        count = np.bincount(codes, minlength=k)
        if count.max() <= cap:
            break
        evicted = []
        for j in range(k):
            mine = [i for i in range(n) if codes[i] == j]
            mine.sort(key=lambda i: (bool(arrived[i]), float(score[i]), i))
            evicted += mine[cap:]
        full = count >= cap
        for i in evicted:
            j = int(np.argmin(np.where(full, np.inf, scores[i])))
            codes[i] = j
            arrived[i] = True
            score[i] = scores[i, j] - row_norms[i]
    return codes


class TestBalanced(unittest.TestCase):
    def test_capped_batch_matches_reference(self):
        values = ([0] * 3 + [2] * 3 + [9] * 3 + [7] * 3) * 2
        rows = np.array([[x, x] for x in values], dtype="float32")
        initial = np.array([[0, 0], [4, 4], [9, 9], [-4, -4]], dtype="float32")
        scores = (
            (rows[:, None].astype("float64") - initial.astype("float64")) ** 2
        ).sum(2)
        expected = rounds_reference(scores, np.square(rows).sum(1), 6, 2)
        model = NumpyEmeansBalanced(
            2,
            4,
            nepochs=1,
            polish_epochs=0,
            batch_size=24,
            alpha0=1,
            cap_factor=1,
            cap_anneal=False,
            unused_threshold=0,
        )
        model.begin(24, initial)
        actual = model.step_batch(rows)
        model.end_epoch()
        model.finalize()
        np.testing.assert_array_equal(actual, expected)
        self.assertGreater(model.cap_stats["moved"], 0)
        self.assertGreater(model.cap_stats["evicted"], 0)

    def test_public_fit_balances_the_data(self):
        rows = skewed_data()
        plain = NumpyEmeansBalanced(
            16, 64, nepochs=8, polish_epochs=4, seed=0, u=0, cap_mode=None
        )
        plain.train(rows)
        model = NumpyEmeansBalanced(16, 64, nepochs=8, polish_epochs=4, seed=0)
        model.train(rows)
        counts = [
            np.bincount(m.assign(rows)[1], minlength=64).astype("float64")
            for m in (plain, model)
        ]
        imbalance = [64 * np.square(c).sum() / c.sum() ** 2 for c in counts]
        self.assertLess(imbalance[1] - 1, 0.5 * (imbalance[0] - 1))
        self.assertGreater(model.n_splits + model.n_inplace, 0)

    def test_learned_bias_reaches_small_queries(self):
        rows = np.array([[1], [1], [1], [1], [3]], dtype="float32")
        model = NumpyEmeansBalanced(
            1,
            2,
            nepochs=1,
            polish_epochs=0,
            batch_size=5,
            alpha0=1,
            u=1,
            cap_mode=None,
            unused_threshold=0,
        )
        model.begin(5, np.array([[0], [4]], dtype="float32"))
        model.step_batch(rows)
        model.end_epoch()
        model.finalize()
        queries = np.full((5, 1), 2, dtype="float32")
        distance, labels = model.assign(queries)
        full = np.square(queries[:, None].astype("float64") - model.centroids).sum(2)
        np.testing.assert_array_equal(labels, (full - model.bias).argmin(1))
        np.testing.assert_array_equal(labels, np.ones(5, dtype="int64"))
        np.testing.assert_array_equal(distance, full[np.arange(5), labels])

    def test_wide_public_bias_and_centroids(self):
        half = 2**24
        rows = np.empty((2 * half, 1), dtype="float32")
        rows[: half + 1] = 1
        rows[half + 1 :] = 99
        model = NumpyEmeansBalanced(
            1,
            2,
            nepochs=1,
            polish_epochs=0,
            batch_size=len(rows),
            alpha0=1,
            u=1,
            cap_mode=None,
            unused_threshold=0,
        )
        model.begin(len(rows), np.array([[0], [100]], dtype="float32"))
        model.step_batch(rows)
        model.end_epoch()
        model.finalize()
        np.testing.assert_array_equal(model.centroids, [[1], [99]])
        np.testing.assert_array_equal(model.bias, [-(2**-24), 2**-24])

    def test_partial_public_batches_are_refused(self):
        model = NumpyEmeansBalanced(1, 2, nepochs=1, polish_epochs=0, batch_size=4)
        model.begin(4, np.array([[0], [4]], dtype="float32"))
        with self.assertRaises(ValueError):
            model.step_batch(np.zeros((3, 1), dtype="float32"))
