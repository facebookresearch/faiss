# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import unittest

import faiss
import numpy as np
from faiss.contrib.e_means import NumpyEmeans

# NumpyEmeans draws other random numbers: its training MSE may be 2% lower
MSE_MARGIN = 1.02


def randn(n, d):
    return faiss.randn((n, d), 123)


def blobs(n, d, nblobs):
    """n rows in nblobs tight clusters"""
    centers = 10 * faiss.randn((nblobs, d), 1)
    return centers[np.arange(n) % nblobs] + 0.3 * randn(n, d)


def rand_perm(n, seed):
    perm = np.empty(n, dtype="int32")
    faiss.rand_perm(faiss.swig_ptr(perm), n, seed)
    return perm


class SplitUniforms:
    """random_sample() with the uniforms of the Emeans donor sampling"""

    def __init__(self, seed):
        self.rng = faiss.RandomGenerator(seed + 15486557)

    def random_sample(self, n):
        return np.array([(self.rng.rand_int() + 0.5) / 2**31 for _ in range(n)])


class OrderedNumpyEmeans(NumpyEmeans):
    """NumpyEmeans with the random draws of Emeans.train(): pass shuffles,
    starting axes and donor sampling"""

    def begin(self, n, init_centroids):
        super().begin(n, init_centroids)
        self._split_rng = SplitUniforms(self.seed)
        if self._axes is not None:
            self._axes = faiss.randn((self.k, self.d), self.seed)
            faiss.normalize_L2(self._axes)

    def _begin_resident_epoch(self, x, epoch, rows, state):
        super()._begin_resident_epoch(x, epoch, rows, state)
        return rand_perm(len(x), self.seed + 1 + epoch)


class TestEmeansRecipe(unittest.TestCase):
    def test_recipe_matches_python(self):
        cases = [
            (1_000_000, 16_384, 32, {}),
            (100_000, 1000, 64,
             {"batch_law": "quality", "nepochs": 2.3, "alpha0": 0.3}),
            (2000, 1000, 64, {"batch_size": 4000, "nepochs": 0.4}),
            # the batch caps bind
            (3000, 100, 32, {"nepochs": 100}),
            (1000, 100, 16, {"nepochs": 1000}),
        ]
        for n, k, d, kwargs in cases:
            with self.subTest(n=n, k=k, d=d, **kwargs):
                em = faiss.Emeans(d, k, **kwargs)
                em.begin(n, np.zeros((k, d), dtype="float32"))
                py = NumpyEmeans(d, k, **kwargs)
                py.begin(n, np.zeros((k, d), dtype="float32"))
                self.assertEqual(em.recipe.batch_size, py.recipe["batch_size"])
                self.assertEqual(em.recipe.alpha0, py.recipe["alpha0"])
                self.assertEqual(
                    faiss.vector_to_array(em.recipe.epoch_rows).tolist(),
                    py.recipe["epoch_rows"],
                )
                self.assertEqual(
                    em.recipe.total_steps, py.recipe["total_steps"])


class TestEmeansQuality(unittest.TestCase):
    def assert_close_to_python(self, x, k, **kwargs):
        em = faiss.Emeans(x.shape[1], k, **kwargs)
        centroids, labels = em.train(x)
        py = NumpyEmeans(x.shape[1], k, **kwargs)
        py_centroids, _ = py.train(x)
        mse, py_mse = (faiss.knn(x, c, 1)[0].mean()
                       for c in (centroids, py_centroids))
        self.assertLess(mse, MSE_MARGIN * py_mse)
        if labels is None:
            return em
        # each centroid is the mean of the rows the last pass assigned to it
        used = labels >= 0
        counts = np.bincount(labels[used], minlength=k)
        sums = np.zeros((k, x.shape[1]))
        np.add.at(sums, labels[used], x[used])
        means = sums[counts > 0] / counts[counts > 0, None]
        if kwargs.get("spherical"):
            means /= np.linalg.norm(means, axis=1, keepdims=True)
        np.testing.assert_allclose(
            centroids[counts > 0], means, rtol=1e-4, atol=1e-4)
        return em

    def test_default(self):
        self.assert_close_to_python(randn(20000, 32), 64)

    def test_fractional_epochs(self):
        self.assert_close_to_python(randn(20000, 32), 64, nepochs=0.4)

    def test_no_revival(self):
        em = self.assert_close_to_python(
            randn(20000, 32), 64, unused_threshold=0)
        self.assertEqual(em.n_splits, 0)

    def test_mass_revival(self):
        em = self.assert_close_to_python(
            randn(20000, 32), 64, unused_threshold=0.1)
        self.assertGreater(em.n_splits, 0)

    def test_cost_revival_without_labels(self):
        # without the handover, a split in the last pass drops both ends' rows
        self.assert_close_to_python(
            randn(20000, 32), 64, nepochs=0.4, capture_assignments=False)

    def test_closing_handover(self):
        # small batches in one pass: centroids move while it assigns rows
        em = self.assert_close_to_python(
            randn(10000, 8), 64, nepochs=1, batch_size=50)
        self.assertGreater(em.iteration_stats.at(0).nsplit, 0)

    def test_spherical(self):
        x = randn(20000, 32)
        em = self.assert_close_to_python(x, 64, spherical=True)
        centroids = faiss.vector_to_array(em.centroids).reshape(64, 32)
        expected = faiss.knn(x, centroids, 1, metric=faiss.METRIC_INNER_PRODUCT)
        distances, labels = em.assign(x)
        np.testing.assert_array_equal(distances, expected[0].ravel())
        np.testing.assert_array_equal(labels, expected[1].ravel())


class TestEmeans(unittest.TestCase):
    def test_closing_mean_and_assign(self):
        x = np.array([[0.0], [2.0], [10.0], [14.0]], dtype="float32")
        # the centroid at 100 gets no row and keeps its position
        init = np.array([[0.0], [10.0], [100.0]], dtype="float32")
        em = faiss.Emeans(
            1, 3, nepochs=1, batch_size=4, capture_assignments=False)
        centroids, labels = em.train(x, init)
        np.testing.assert_array_equal(centroids, [[1.0], [12.0], [100.0]])
        self.assertIsNone(labels)
        distances, labels = em.assign(x)
        np.testing.assert_array_equal(distances, [1.0, 1.0, 4.0, 4.0])
        np.testing.assert_array_equal(labels, [0, 0, 1, 1])

    def test_same_run_as_python(self):
        # same starting centroids and random draws: train() matches
        # NumpyEmeans
        cases = [
            (1000, 4, 8, {"nepochs": 2.5, "batch_size": 300, "alpha0": 1}),
            (1000, 4, 8, {"nepochs": 2.5, "batch_size": 300, "alpha0": 0.5}),
            (20000, 32, 64, {}),
            (20000, 32, 64, {"nepochs": 0.4}),
            (20000, 32, 64, {"nepochs": 0.4, "capture_assignments": False}),
            # one pass of small batches: splits during the closing pass
            (10000, 8, 64, {"nepochs": 1, "batch_size": 50}),
            # batches larger than the 65536-row assignment chunk
            (200_000, 32, 1024, {"nepochs": 1.25, "batch_size": 65537}),
            (20000, 32, 64, {"unused_threshold": 0}),
            (20000, 32, 64, {"unused_threshold": 0.1}),
            (10000, 8, 64,
             {"nepochs": 1, "batch_size": 50, "unused_threshold": 0.1}),
        ]
        for n, d, k, kwargs in cases:
            with self.subTest(n=n, **kwargs):
                self.assert_same_run(randn(n, d), k, **kwargs)
        # 48 tight clusters, 64 centroids: the gain check rejects most pairs
        self.assert_same_run(blobs(20000, 8, 48), 64)
        # axis sums whose squares overflow float32
        self.assert_same_run(
            1e10 * randn(10000, 8), 64, nepochs=1, batch_size=50)
        # the middle row ties between the two centroids of the closing split
        x = np.array([[-1], [0], [1]], dtype="float32")
        for init in [4, 0], [0, 4]:
            self.assert_same_run(
                x, 2, np.array(init, dtype="float32")[:, None],
                nepochs=5, batch_size=3, alpha0=1)
        # spherical: plain run, and duplicate starts that tie on every row
        x = randn(20000, 32)
        faiss.normalize_L2(x)
        self.assert_same_run(x, 64, spherical=True, nepochs=1, batch_size=50)
        self.assert_same_run(
            x, 8, x[[0, 0, 1, 2, 3, 4, 5, 6]], spherical=True,
            nepochs=1, batch_size=100)
        # squares of these values overflow float32
        self.assert_same_run(x, 64, 2.0**70 * x[:64], spherical=True,
                             nepochs=1, batch_size=50)
        self.assert_same_run(2.0**70 * x, 64, spherical=True, nepochs=1,
                             batch_size=50, unused_threshold=0)

    def assert_same_run(self, x, k, init=None, **kwargs):
        init = x[:k] if init is None else init
        em = faiss.Emeans(x.shape[1], k, **kwargs)
        centroids, labels = em.train(x, init)
        py = OrderedNumpyEmeans(x.shape[1], k, **kwargs)
        py_centroids, py_labels = py.train(x, init)
        np.testing.assert_array_equal(labels, py_labels)
        np.testing.assert_allclose(
            centroids, py_centroids, rtol=1e-5,
            atol=1e-6 * np.abs(py_centroids).max())
        self.assertEqual(em.n_splits, py.n_splits)
        for i, stat in enumerate(py.iteration_stats):
            self.assertAlmostEqual(
                em.iteration_stats.at(i).obj / stat["obj"], 1, 6)
            self.assertAlmostEqual(
                em.iteration_stats.at(i).imbalance_factor,
                stat["imbalance_factor"], 6)

    def test_caller_driven_matches_train(self):
        # one batch larger than the 65536-row assignment chunk
        x = randn(70000, 8)
        init = x[:16]
        kwargs = {"nepochs": 1, "batch_size": len(x), "seed": 7}
        expected, expected_labels = faiss.Emeans(8, 16, **kwargs).train(x, init)
        em = faiss.Emeans(8, 16, **kwargs)
        em.begin(len(x), init)
        order = rand_perm(len(x), 8)  # pass 0 shuffles with seed + 1
        labels = em.accumulate(x[order])
        em.update()
        em.end_epoch()
        em.finalize()
        np.testing.assert_array_equal(
            faiss.vector_to_array(em.centroids), expected.ravel()
        )
        np.testing.assert_array_equal(labels, expected_labels[order])

    def test_reuse(self):
        # one pass of small batches: splits during the closing pass
        x = randn(10000, 8)
        y = 2 * x[::-1]
        kwargs = {"nepochs": 1, "batch_size": 50}
        em = faiss.Emeans(8, 64, **kwargs)
        em.train(x, x[:64])
        em.capture_assignments = False
        centroids, _ = em.train(y, y[:64])
        expected, _ = faiss.Emeans(
            8, 64, capture_assignments=False, **kwargs).train(y, y[:64])
        np.testing.assert_array_equal(centroids, expected)

    def test_out_of_order_calls_raise(self):
        x = randn(100, 4)
        em = faiss.Emeans(4, 2, nepochs=1, batch_size=100)
        em.begin(len(x), x[:2])
        em.accumulate(x[:30])
        with self.assertRaises(RuntimeError):  # incomplete batch
            em.update()
        em.accumulate(x[30:])
        em.update()
        with self.assertRaises(RuntimeError):  # would reapply the batch
            em.update()
        em.end_epoch()
        em.finalize()
        with self.assertRaises(RuntimeError):  # the pass totals are freed
            em.finalize()

    def test_train_can_be_interrupted(self):
        # batches below 20 rows take a search path that never checks
        em = faiss.Emeans(4, 8, nepochs=1, batch_size=10)
        with faiss.TimeoutGuard(1e-6), self.assertRaises(RuntimeError):
            em.train(randn(1000, 4))

    def test_split_of_large_values(self):
        # the squares of these axis sums overflow float32
        x = np.array([[-1e10], [1e10]], dtype="float32")
        init = np.array([[0.0], [1e12]], dtype="float32")
        em = faiss.Emeans(1, 2, nepochs=5, batch_size=2, unused_threshold=0.1)
        centroids, _ = em.train(x, init)
        self.assertEqual(em.n_splits, 1)
        # rows at -/+ s: the empty centroid moves to s sqrt(2 / pi)
        np.testing.assert_allclose(
            abs(centroids[1, 0]), 1e10 * np.sqrt(2 / np.pi), rtol=1e-5)

    def test_max_points_per_centroid(self):
        x = randn(5000, 4)
        em = faiss.Emeans(4, 10, max_points_per_centroid=100)
        _, labels = em.train(x)
        keep = np.sort(rand_perm(5000, 1234)[:1000])
        expected = np.full(5000, -1)
        _, expected[keep] = faiss.Emeans(4, 10).train(x[keep])
        np.testing.assert_array_equal(labels, expected)

    def test_large_batch_sums(self):
        # past 2^24 rows, FP32 sums of 3.0 drift (to a mean of 3.67 here)
        n = 2**24 + 3
        x = np.full((n, 1), 3.0, dtype="float32")
        x[-1] = 100  # a second cluster
        em = faiss.Emeans(
            1, 2, nepochs=1, batch_size=n, capture_assignments=False)
        centroids, _ = em.train(x, np.array([[0.0], [100.0]], dtype="float32"))
        np.testing.assert_array_equal(centroids, [[3.0], [100.0]])

    def test_ivf_coarse_quantizer(self):
        x = randn(20000, 32)  # more than 256 rows per list: subsampled

        def train(key, metric=faiss.METRIC_L2, clustering_index=None, **cp):
            index = faiss.index_factory(32, key, metric)
            index.clustering_index = clustering_index
            index.cp.use_emeans = True
            index.cp.emeans_nepochs = 2
            index.cp.seed = 7
            for name, value in cp.items():
                setattr(index.cp, name, value)
            index.train(x)
            return index.quantizer.reconstruct_n(0, 64)

        kwargs = {"nepochs": 2, "max_points_per_centroid": 256, "seed": 7}
        expected, _ = faiss.Emeans(32, 64, **kwargs).train(x)
        # flat quantizer, and HNSW quantizer trained on the centroids
        for key in "IVF64,Flat", "IVF64_HNSW8,Flat":
            np.testing.assert_array_equal(train(key), expected)
        expected, _ = faiss.Emeans(32, 64, spherical=True, **kwargs).train(x)
        np.testing.assert_array_equal(
            train("IVF64,Flat", faiss.METRIC_INNER_PRODUCT, spherical=True),
            expected)
        # combinations it cannot honor
        for key, metric, settings in [
            ("IVF64,Flat", faiss.METRIC_L2, {"use_super_kmeans": True}),
            ("IVF64,Flat", faiss.METRIC_L2, {"nredo": 2}),
            ("IVF64,Flat", faiss.METRIC_L2,
             {"clustering_index": faiss.IndexFlatL2(32)}),
            ("IVF64,Flat", faiss.METRIC_INNER_PRODUCT, {"spherical": False}),
            ("IMI2x3,Flat", faiss.METRIC_L2, {}),
        ]:
            with self.assertRaises(RuntimeError):
                train(key, metric, **settings)
