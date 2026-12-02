# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Shared NumPy/unquantized-Torch reference contracts; no optional imports at load."""
import numpy as np
from contextlib import contextmanager
from unittest import mock
import weakref

from faiss.contrib.e_means import NumpyEmeans
from faiss.contrib.e_means import e_means


def backend_class(backend):
    if backend == "numpy":
        return NumpyEmeans
    if backend == "cpu":
        from faiss.contrib.e_means.e_means_torch import Emeans

        return Emeans
    from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans

    return QuantizedEmeans


def native_options(backend):
    """Unquantized CUDA inputs for array laws; execution backend still selects automatically."""
    return {"quantizer": None} if backend == "cuda" else {}


def backend_helpers(backend):
    if backend == "numpy":
        return e_means
    from faiss.contrib.e_means import e_means_torch

    return e_means_torch


def as_numpy(value):
    return (
        value.detach().cpu().numpy()
        if hasattr(value, "detach")
        else np.asarray(value)
    )


def check_balanced_begin_batch_laws(test, cls, array):
    """Both balanced public begin paths use quality for auto, at either side of D16."""
    from faiss.contrib.e_means.base import _resolve_recipe

    for d in (16, 17):
        initial = array(np.zeros((16, d), dtype="float32"))
        recipes = {}
        for law in ("quality", "throughput", "auto"):
            model = cls(d, 16, nepochs=2, polish_epochs=1, batch_law=law)
            model.begin(4096, initial)
            recipes[law] = model.recipe
            resolved = "quality" if law == "auto" else law
            batch, alpha = _resolve_recipe(4096, 16, 1, resolved, None, None)
            test.assertEqual((model.recipe["batch_size"], model.recipe["alpha0"]), (batch, alpha))
            test.assertEqual(model.recipe["batch_law"], resolved)
            test.assertEqual(model.recipe["batch_law_requested"], law)
            test.assertEqual(model.recipe["batch_law_reason"],
                             "balanced auto uses the quality law" if law == "auto" else "requested")
            model = cls(d, 16, nepochs=2, polish_epochs=1, batch_law=law,
                        batch_size=123, alpha0=.37)
            model.begin(4096, initial)
            test.assertEqual((model.recipe["batch_size"], model.recipe["alpha0"]), (123, .37))
            test.assertIsNone(model.recipe["batch_law"])
            test.assertEqual(model.recipe["batch_law_reason"], "requested")
        auto = dict(recipes["auto"], batch_law_requested="quality", batch_law_reason="requested")
        test.assertEqual(auto, recipes["quality"])
    for batch in (None, 123):
        with test.assertRaisesRegex(ValueError, "batch_law.*auto.*quality.*throughput"):
            cls(16, 16, batch_law="unknown", batch_size=batch)


def known_torch_centroids(centroids, *, model_class=None, **kwargs):
    """Install fixed means through the documented external-statistics API."""
    import torch

    k, d = centroids.shape
    from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans

    if model_class is None:
        model_class = QuantizedEmeans
    if issubclass(model_class, QuantizedEmeans):
        kwargs.setdefault("quantizer", None)
    # Fixed means use caller-made statistics and do not need revival.
    kwargs.setdefault("unused_threshold", 0)

    model = model_class(d, k, nepochs=1, batch_size=k, alpha0=1, **kwargs)
    model.begin(k, centroids)
    model.update(
        {
            "sums": centroids.clone(),
            "counts": torch.ones(k, device=centroids.device),
            "objective": torch.zeros(
                (), dtype=torch.float64, device=centroids.device
            ),
            "n": k,
        }
    )
    model.end_epoch()
    torch.testing.assert_close(model.finalize(), centroids, rtol=0, atol=0)
    return model


@contextmanager
def highest_fp32(backend):
    if backend == "numpy":
        yield
        return
    import torch

    previous = torch.get_float32_matmul_precision()
    try:
        torch.set_float32_matmul_precision("highest")
        yield
    finally:
        torch.set_float32_matmul_precision(previous)


class EmeansReferenceContracts:
    """The two public test modules supply their own array/device constructors."""

    def test_single_run_guard_preserves_final_result_and_failed_state(self):
        for backend, array in self.reference_arrays():
            with self.subTest(backend=backend):
                cls = backend_class(backend)
                rows, initial = array([[0.], [2.], [10.], [12.]]), array([[0.], [10.]])
                model = cls(1, 2, nepochs=1, batch_size=4, alpha0=.5, **native_options(backend))
                model.train(rows, initial)
                result = model.centroids
                with self.assertRaisesRegex(RuntimeError, "new object"):
                    model.train(rows + 100, initial + 100)
                with self.assertRaisesRegex(RuntimeError, "new object"):
                    model.begin(4, initial)
                self.assertIs(model.finalize(), result)
                np.testing.assert_array_equal(as_numpy(result), [[1.], [11.]])

    def test_spherical_ip_zero_objective_and_represented_statistics(self):
        initial = np.array([[0, 0], [1, 0], [-1, 0]], dtype="float32")
        rows = np.array(
            [[0, 0], [0.25, np.sqrt(15) / 4], [1, 0], [-1, 0], [0, 1], [0, -1]],
            dtype="float32",
        )
        expected_labels = np.array([0, 1, 1, 2, 0, 0])
        for backend, array in self.reference_arrays():
            Emeans = backend_class(backend)
            with self.subTest(backend=backend), highest_fp32(backend):
                model = Emeans(
                    2,
                    3,
                    nepochs=1,
                    batch_size=6,
                    alpha0=1,
                    spherical=True,
                    capture_assignments=True,
                    assignment_chunk_size=2,
                    **native_options(backend),
                )
                source = array(initial)
                model.begin(6, source)
                stats = model.accumulate(array(rows))
                np.testing.assert_array_equal(
                    as_numpy(stats["labels"]), expected_labels
                )
                counts = np.bincount(expected_labels, minlength=3)
                sums = np.zeros_like(initial)
                np.add.at(sums, expected_labels, rows)
                np.testing.assert_array_equal(as_numpy(stats["counts"]), counts)
                np.testing.assert_array_equal(as_numpy(stats["sums"]), sums)
                self.assertAlmostEqual(float(stats["objective"]), 7.5, places=6)
                model.update(stats)
                model.end_epoch()
                final = as_numpy(model.finalize())
                np.testing.assert_array_equal(final[0], [0, 0])
                similarity, labels = model.assign(array(rows))
                scores = rows @ final.T
                np.testing.assert_array_equal(
                    as_numpy(labels), scores.argmax(axis=1)
                )
                np.testing.assert_allclose(
                    as_numpy(similarity), scores.max(axis=1), atol=2e-7
                )
                np.testing.assert_array_equal(as_numpy(source), initial)
                self.assertAlmostEqual(
                    float(as_numpy(model.obj)[0]), 7.5, places=6
                )

        for backend, array in self.reference_arrays():
            Emeans = backend_class(backend)
            with self.subTest(backend=backend):
                model = Emeans(
                    2,
                    2,
                    nepochs=1,
                    batch_size=2,
                    alpha0=1,
                    spherical=True,
                    capture_assignments=True,
                    **native_options(backend),
                )
                model.begin(2, array([[0, 0], [1, 0]]))
                stats = model.accumulate(array([[-1, 0], [0, 0]]))
                np.testing.assert_array_equal(as_numpy(stats["labels"]), [0, 0])
                self.assertEqual(float(stats["objective"]), 4)


    def test_fractional_epochs_preserve_batches_and_closing_labels(self):
        cases = (
            (2, [31, 31]),
            (2.5, [31, 16, 31]),
            (1.25, [8, 31]),
            (0.5, [16]),
            (0.1, [3]),
        )
        for backend, array in self.reference_arrays():
            Emeans = backend_class(backend)
            for budget, epoch_rows in cases:
                with self.subTest(backend=backend, budget=budget), highest_fp32(
                    backend
                ):
                    x = array(np.arange(31, dtype="float32")[:, None] / 4)
                    initial = x[[0, 10, 20, 30]]
                    args = {
                        "nepochs": budget,
                        "batch_size": 7,
                        "alpha0": 0.2,
                        "seed": 7,
                        "assignment_chunk_size": 3,
                        "capture_assignments": True,
                    }
                    matrix, caller = Emeans(1, 4, **args, **native_options(backend)), Emeans(1, 4, **args, **native_options(backend))
                    matrix.train(x, initial)
                    caller.begin(len(x), initial)
                    steps = [(n + 6) // 7 for n in epoch_rows]
                    self.assertEqual(matrix.recipe["epoch_rows"], epoch_rows)
                    self.assertEqual(matrix.recipe["epoch_steps"], steps)
                    self.assertEqual(matrix.recipe["total_steps"], sum(steps))
                    for epoch, rows in enumerate(epoch_rows):
                        seed = e_means._epoch_seed(7, epoch)
                        if backend == "numpy":
                            order = np.random.RandomState(seed).permutation(
                                len(x)
                            )
                        else:
                            import torch

                            generator = torch.Generator(
                                device=x.device
                            ).manual_seed(seed)
                            order = torch.randperm(
                                len(x), generator=generator, device=x.device
                            )
                        for start in range(0, rows, 7):
                            batch = x[order[start : min(start + 7, rows)]]
                            frozen = as_numpy(caller.current_centroids()).copy()
                            stats = caller.accumulate(batch[:2])
                            if len(batch) > 2:
                                stats = caller.accumulate(batch[2:])
                            np.testing.assert_array_equal(
                                as_numpy(caller.current_centroids()), frozen
                            )
                            caller.update(stats)
                        caller.end_epoch()
                    np.testing.assert_allclose(
                        as_numpy(caller.finalize()),
                        as_numpy(matrix.centroids),
                        atol=1e-6,
                        rtol=1e-6,
                    )
                    np.testing.assert_allclose(
                        as_numpy(caller.obj),
                        as_numpy(matrix.obj),
                        atol=1e-5,
                        rtol=1e-6,
                    )
                    captured = as_numpy(matrix.assignments)
                    visited = as_numpy(order)[: epoch_rows[-1]]
                    absent = np.ones(len(x), dtype=bool)
                    absent[visited] = False
                    np.testing.assert_array_equal(captured[absent], -1)
                    self.assertTrue(np.all(captured[visited] >= 0))
                    for centroid in range(4):
                        assigned = visited[captured[visited] == centroid]
                        if len(assigned):
                            expected = (
                                as_numpy(x)[assigned].astype("float64").mean(0)
                            )
                            np.testing.assert_allclose(
                                as_numpy(matrix.centroids)[centroid],
                                expected,
                                atol=1e-6,
                                rtol=1e-6,
                            )
                    counts = np.bincount(captured[visited], minlength=4).astype(
                        "float64"
                    )
                    self.assertEqual(
                        matrix.iteration_stats[-1]["imbalance_factor"],
                        4 * counts.dot(counts) / len(visited) ** 2,
                    )

    def test_supplied_chunks_share_one_frozen_batch(self):
        for backend, array in self.reference_arrays():
            Emeans = backend_class(backend)
            with self.subTest(backend=backend), highest_fp32(backend):
                rows = array(
                    [
                        [0.25, 0.0],
                        [10.0, 10.25],
                        [0.5, 0.25],
                        [10.25, 10.0],
                        [0.0, 0.25],
                        [10.5, 10.25],
                        [0.5, 0.0],
                        [10.0, 10.5],
                        [0.25, 0.5],
                        [10.25, 10.5],
                        [0.5, 0.5],
                        [10.5, 10.5],
                        [0.0, 0.0],
                    ]
                )
                initial = array([[0.0, 0.0], [10.0, 10.0]])
                args = {
                    "nepochs": 2,
                    "batch_size": 4,
                    "alpha0": 0.3,
                    "seed": 7,
                    "assignment_chunk_size": 2,
                    "capture_assignments": True,
                }
                whole, chunked = Emeans(2, 2, **args, **native_options(backend)), Emeans(2, 2, **args, **native_options(backend))
                whole.begin(len(rows), initial)
                chunked.begin(len(rows), initial)
                empty = chunked.accumulate(rows[:0])
                self.assertEqual(empty["n"], 0)
                np.testing.assert_array_equal(as_numpy(empty["counts"]), [0, 0])
                saved_labels = []
                for epoch in range(2):
                    for start in range(0, len(rows), 4):
                        batch = rows[start : start + 4]
                        reference = whole.accumulate(batch)
                        frozen = as_numpy(chunked.current_centroids()).copy()
                        count = 0
                        for offset in range(0, len(batch), 2):
                            part = batch[offset : offset + 2]
                            stats = chunked.accumulate(part)
                            count += len(part)
                            self.assertEqual(stats["n"], count)
                            np.testing.assert_array_equal(
                                as_numpy(chunked.current_centroids()), frozen
                            )
                            if count < len(batch):
                                self.assertIsNone(stats["sums"])
                                self.assertIsNone(stats["counts"])
                            if epoch == 1:
                                labels = stats["labels"]
                                expected = (
                                    (
                                        (
                                            as_numpy(part).astype("float64")[
                                                :, None, :
                                            ]
                                            - frozen.astype("float64")[
                                                None, :, :
                                            ]
                                        )
                                        ** 2
                                    )
                                    .sum(axis=2)
                                    .argmin(axis=1)
                                )
                                np.testing.assert_array_equal(
                                    as_numpy(labels), expected
                                )
                                self.assertEqual(
                                    as_numpy(labels).dtype, np.dtype("int64")
                                )
                                if backend != "numpy":
                                    self.assertEqual(labels.device, rows.device)
                                    self.assertFalse(labels.requires_grad)
                                saved_labels.append(
                                    (labels, as_numpy(labels).copy())
                                )
                            else:
                                self.assertNotIn("labels", stats)
                            empty = chunked.accumulate(rows[:0])
                            self.assertEqual(empty["n"], count)
                            if count < len(batch):
                                self.assertIsNone(empty["sums"])
                                self.assertIsNone(empty["counts"])
                            else:
                                for field in ("sums", "counts", "objective"):
                                    np.testing.assert_array_equal(
                                        as_numpy(empty[field]),
                                        as_numpy(stats[field]),
                                    )
                            if epoch == 1:
                                self.assertEqual(len(empty["labels"]), 0)
                        for field in ("sums", "counts", "objective"):
                            np.testing.assert_allclose(
                                as_numpy(stats[field]),
                                as_numpy(reference[field]),
                                rtol=1e-6,
                                atol=1e-6,
                            )
                        whole.update(reference)
                        chunked.update(stats)
                        for labels, snapshot in saved_labels:
                            np.testing.assert_array_equal(
                                as_numpy(labels), snapshot
                            )
                    whole.end_epoch()
                    chunked.end_epoch()
                np.testing.assert_allclose(
                    as_numpy(chunked.finalize()),
                    as_numpy(whole.finalize()),
                    rtol=1e-6,
                    atol=1e-6,
                )
                np.testing.assert_allclose(
                    as_numpy(chunked.obj),
                    as_numpy(whole.obj),
                    rtol=1e-6,
                    atol=1e-6,
                )
                self.assertEqual(chunked.n_splits, whole.n_splits)
                self.assertIsNone(chunked.assignments)

    def test_max_points_per_centroid_trains_on_a_seeded_subset(self):
        data = np.random.RandomState(0).rand(400, 4).astype("float32")
        args = dict(nepochs=2, batch_size=32, alpha0=0.3, seed=5)
        for backend, array in self.reference_arrays():
            cls = backend_class(backend)
            options = dict(args, **native_options(backend))
            exact = backend in ("numpy", "cpu")
            check = np.testing.assert_array_equal if exact else (
                lambda a, b: np.testing.assert_allclose(a, b, rtol=1e-4, atol=1e-5))
            with self.subTest(backend=backend), highest_fp32(backend):
                rows = array(data)
                capped = cls(4, 8, max_points_per_centroid=10, **options)
                centroids, labels = capped.train(rows)
                labels = as_numpy(labels)
                self.assertEqual(labels.shape, (400,))
                kept = np.flatnonzero(labels >= 0)
                self.assertEqual(len(kept), 80)
                self.assertEqual(max(capped.recipe["epoch_rows"]), 80)
                ref_centroids, ref_labels = cls(4, 8, **options).train(array(data[kept]))
                check(as_numpy(centroids), as_numpy(ref_centroids))
                if exact:
                    np.testing.assert_array_equal(labels[kept], as_numpy(ref_labels))
                loose = cls(4, 8, max_points_per_centroid=50, **options).train(rows)
                plain = cls(4, 8, **options).train(rows)
                check(as_numpy(loose[0]), as_numpy(plain[0]))
                with self.assertRaisesRegex(ValueError, "max_points_per_centroid"):
                    cls(4, 8, max_points_per_centroid=0)
                if backend != "numpy":
                    # Seeds the tensor model accepts also work when the cap binds.
                    for seed in (-1, 2**40):
                        model = cls(4, 8, max_points_per_centroid=10, nepochs=1,
                                    batch_size=32, alpha0=0.3, seed=seed,
                                    **native_options(backend))
                        _, labels = model.train(rows)
                        self.assertEqual(int((as_numpy(labels) >= 0).sum()), 80)
                        self.assertEqual(model.seed, seed)

    def test_last_pass_labels_are_owned_and_not_final_nearest(self):
        for backend, array in self.reference_arrays():
            Emeans = backend_class(backend)
            with self.subTest(backend=backend), highest_fp32(backend):
                rows = array([[0.0], [1.0], [49.0], [51.0], [52.0], [53.0]])
                initial = array([[0.0], [100.0]])
                args = {"nepochs": 1, "batch_size": 6, "alpha0": 0.5, "seed": 7}
                model = Emeans(1, 2, capture_assignments=True, **args, **native_options(backend))
                self.assertIsNone(model.assignments)
                model.train(rows, initial)
                labels = model.assignments
                np.testing.assert_array_equal(
                    as_numpy(labels), [0, 0, 0, 1, 1, 1]
                )
                self.assertEqual(as_numpy(labels).dtype, np.dtype("int64"))
                np.testing.assert_allclose(
                    as_numpy(model.centroids), [[50 / 3], [52]], rtol=1e-6
                )
                _, nearest = model.assign(rows)
                self.assertEqual(int(nearest[2]), 1)
                self.assertEqual(int(labels[2]), 0)
                disabled = Emeans(1, 2, capture_assignments=False, **args, **native_options(backend))
                disabled.train(rows, initial)
                self.assertIsNone(disabled.assignments)
                np.testing.assert_array_equal(
                    as_numpy(model.centroids), as_numpy(disabled.centroids)
                )
                np.testing.assert_array_equal(
                    as_numpy(model.obj), as_numpy(disabled.obj)
                )
                model = Emeans(1, 2, capture_assignments=True, **args, **native_options(backend))
                self.assertIsNone(model.assignments)
                np.testing.assert_array_equal(
                    as_numpy(labels), [0, 0, 0, 1, 1, 1]
                )
                model.begin(6, initial)
                model.accumulate(rows[:2])
                model = Emeans(1, 2, capture_assignments=True, **args, **native_options(backend))
                self.assertIsNone(model.assignments)
                model.train(rows, initial)
                np.testing.assert_array_equal(
                    as_numpy(model.assignments), as_numpy(labels)
                )


    def test_external_statistics_and_result_ownership(self):
        for backend, array in self.reference_arrays():
            Emeans = backend_class(backend)
            with self.subTest(backend=backend):
                initial = array([[0.0], [10.0]])
                model = Emeans(1, 2, nepochs=1, batch_size=4, alpha0=0.5, unused_threshold=0,
                               **native_options(backend))
                model.begin(4, initial)
                initial[...] = 7
                self.assertIsNone(model.centroids)
                current = model.current_centroids()
                np.testing.assert_array_equal(
                    as_numpy(current), [[0.0], [10.0]]
                )
                self.assertEqual(tuple(current.shape), (2, 1))
                if backend == "numpy":
                    import faiss

                    self.assertEqual(current.dtype, np.dtype("float32"))
                    self.assertTrue(
                        np.shares_memory(current, model.current_centroids())
                    )
                    self.assertFalse(current.flags.writeable)
                    with self.assertRaises(ValueError):
                        current[0, 0] = 1
                    distance, labels = faiss.knn(
                        array([[0.0], [10.0]]), current, 1
                    )
                    np.testing.assert_array_equal(distance, [[0.0], [0.0]])
                    np.testing.assert_array_equal(labels, [[0], [1]])
                    snapshot = current.copy()
                else:
                    self.assertEqual(current.dtype, initial.dtype)
                    self.assertEqual(current.device, initial.device)
                    self.assertFalse(current.requires_grad)
                    self.assertIsNone(current.grad_fn)
                    self.assertEqual(
                        current.data_ptr(), model.current_centroids().data_ptr()
                    )
                    snapshot = current.clone()
                empty = model.accumulate(array(np.empty((0, 1))))
                self.assertEqual(empty["n"], 0)
                np.testing.assert_array_equal(as_numpy(empty["counts"]), [0, 0])
                # Closing leaves one cluster untouched: a begin alias cannot
                # be masked by overwriting every centroid with new means.
                combined = {
                    "sums": array([[8.0], [0.0]]),
                    "counts": array([4.0, 0.0]),
                    "objective": array(8.0, "float64"),
                    "n": 4,
                }
                model.update(combined)
                expected = np.float32(8.0 / (4.0 + 2**-16))
                np.testing.assert_allclose(
                    as_numpy(model.current_centroids()),
                    [[expected], [10.0]],
                    rtol=2e-7,
                )
                np.testing.assert_array_equal(
                    as_numpy(snapshot), [[0.0], [10.0]]
                )
                self.assertIsNone(model.centroids)
                before_end = as_numpy(model.current_centroids()).copy()
                model.end_epoch()
                np.testing.assert_array_equal(
                    as_numpy(model.current_centroids()), before_end
                )
                result = model.finalize()
                np.testing.assert_array_equal(as_numpy(result), [[2.0], [10.0]])
                self.assertIs(model.finalize(), result)
                model = Emeans(1, 2, nepochs=1, batch_size=4, alpha0=0.5, unused_threshold=0,
                               **native_options(backend))
                np.testing.assert_array_equal(as_numpy(result), [[2.0], [10.0]])
                model.begin(4, array([[3.0], [13.0]]))
                np.testing.assert_array_equal(
                    as_numpy(model.current_centroids()), [[3.0], [13.0]]
                )
                rows = array([[3.0], [5.0], [3.0], [5.0]])
                model.accumulate(rows[:0])
                partial = model.accumulate(rows[:2])
                self.assertEqual(partial["n"], 2)
                self.assertIsNone(partial["sums"])
                self.assertIsNone(partial["counts"])
                complete = model.accumulate(rows[2:])
                empty = model.accumulate(rows[:0])
                for field in ("sums", "counts", "objective"):
                    np.testing.assert_array_equal(
                        as_numpy(empty[field]), as_numpy(complete[field])
                    )
                copied = {
                    field: (
                        empty[field].copy()
                        if backend == "numpy"
                        else empty[field].clone()
                    )
                    for field in ("sums", "counts", "objective")
                }
                copied["n"] = empty["n"]
                model.update(copied)
                model.end_epoch()
                np.testing.assert_array_equal(
                    as_numpy(model.finalize()), [[4.0], [13.0]]
                )

    def test_fractional_near_tie_selected_distance(self):
        for backend, array in self.reference_arrays():
            Emeans = backend_class(backend)
            with self.subTest(backend=backend), highest_fp32(backend):
                model = Emeans(
                    1,
                    2,
                    nepochs=1,
                    batch_size=4,
                    alpha0=0.5,
                    assignment_chunk_size=1,
                    **({"centroid_chunk_size": 1} if backend != "numpy" else {}),
                    **native_options(backend),
                )
                model.train(
                    array([[0.0], [0.0], [1.0], [1.0]]), array([[0.0], [1.0]])
                )
                query = array([[0.5 + 2**-12], [0.5 - 2**-12], [0.5]])
                distance, labels = model.assign(query)
                direct = (
                    as_numpy(query).astype("float64")
                    - as_numpy(model.centroids).astype("float64").T
                ) ** 2
                np.testing.assert_array_equal(as_numpy(labels), [1, 0, 0])
                # Dyadic inputs and a resolved margin, not a requirement that
                # arbitrary near-ties survive expanded-L2 cancellation.
                np.testing.assert_allclose(
                    as_numpy(distance), direct.min(axis=1), rtol=0, atol=1e-7
                )


    def test_closing_statistics_survive_revival_and_object_deletion(self):
        for backend, array in self.reference_arrays():
            Emeans = backend_class(backend)
            with self.subTest(backend=backend):
                model = Emeans(1, 2, nepochs=1, batch_size=1, alpha0=0.5, unused_threshold=0.1,
                               **native_options(backend))
                model.begin(5, array([[0.0], [100.0]]))
                for value in range(5):
                    model.update(
                        {
                            "sums": array([[float(value)], [0.0]]),
                            "counts": array([1.0, 0.0]),
                            "objective": array(1.0, "float64"),
                            "n": 1,
                        }
                    )
                self.assertEqual(model.n_splits, 1)
                revived = float(as_numpy(model.current_centroids())[1, 0])
                model.end_epoch()
                result = model.finalize()
                np.testing.assert_array_equal(
                    as_numpy(result), [[2.0], [revived]]
                )
                self.assertEqual(float(model.obj[0]), 5.0)
                self.assertEqual(
                    model.iteration_stats[0]["imbalance_factor"], 2.0
                )
                self.assertIs(model.finalize(), result)
                before = as_numpy(result).copy()
                del model
                np.testing.assert_array_equal(as_numpy(result), before)


def check_balanced_row_parity(test, model_class, rows, order, **options):
    """Resident/caller identity with complete batches, weakref custody and tails."""
    for cap in (None, "rounds"):
        args = dict(nepochs=3, polish_epochs=1, batch_size=8, alpha0=0.5,
                    seed=7, cap_mode=cap, **options)
        resident = model_class(4, 4, **args)
        snapshots = []
        operation = resident._train_step

        def observe(*args):
            labels = operation(*args)
            snapshots.append(tuple(as_numpy(v).copy() for v in (
                resident._centroids, resident.bias, resident._lam,
                resident._mu, resident._usage)))
            return labels

        resident._train_step = observe
        expected, labels = resident.train(rows, rows[:4])
        streamed = model_class(4, 4, **args)
        streamed.begin(len(rows), rows[:4])
        last = np.full(len(rows), -1, dtype="int64")
        for epoch, used in enumerate(streamed.recipe["epoch_rows"]):
            indices = order(len(rows), e_means._epoch_seed(7, epoch))
            for start in range(0, used, 8):
                ids = indices[start:start + 8]
                batch = rows[ids]
                reference = weakref.ref(batch)
                last[as_numpy(ids)] = as_numpy(streamed.step_batch(batch))
                del batch
                test.assertIsNone(reference())
                for actual, wanted in zip((streamed._centroids, streamed.bias,
                                           streamed._lam, streamed._mu, streamed._usage),
                                          snapshots[streamed._step - 1]):
                    np.testing.assert_array_equal(as_numpy(actual), wanted)
                test.assertIsNone(streamed.assignments)
            streamed.end_epoch()
        streamed.finalize()
        for actual, wanted in ((streamed.centroids, expected),
                               (streamed.bias, resident.bias), (streamed.obj, resident.obj)):
            np.testing.assert_array_equal(as_numpy(actual), as_numpy(wanted))
        ids = as_numpy(indices[:used])
        np.testing.assert_array_equal(last[ids], as_numpy(labels)[ids])
        test.assertEqual(streamed.cap_stats, resident.cap_stats)
        test.assertIsNone(getattr(streamed, "_batch_state", None))
        test.assertIsNone(getattr(streamed, "_batch_update", None))
        with test.assertRaises(RuntimeError):
            streamed.step_batch(rows[:8])


def check_balanced_batch_errors(test, model_class, rows, assignment_target, *, invalid_rows=(), **options):
    """Admission, legacy/early readout and first/later execution failure contracts."""
    def model(nepochs=1, polish_epochs=0):
        return model_class(2, 4, nepochs=nepochs, polish_epochs=polish_epochs,
                           batch_size=8, **options)

    for bad in invalid_rows:
        with test.subTest(dtype=str(bad.dtype)):
            rejected = model()
            with test.assertRaisesRegex(ValueError, "GPU input requires"):
                rejected.train(bad)
            test.assertIsNone(rejected.recipe)
            test.assertIsNone(rejected._input_dtype)
            test.assertFalse(rejected._failed)
            rejected = model()
            rejected.max_points_per_centroid = 1
            with test.assertRaisesRegex(ValueError, "GPU input requires"):
                rejected.train(bad)  # Subset indexing must not obscure admission.
            test.assertIsNone(rejected._input_dtype)
            rejected = model()
            rejected.begin(len(rows), rows[:4])
            before = as_numpy(rejected._centroids).copy()
            with test.assertRaisesRegex(ValueError, "GPU input requires"):
                rejected.step_batch(bad[:8])
            test.assertEqual(rejected._step, 0)
            test.assertIsNone(rejected._input_dtype)
            test.assertIsNone(rejected._batch_state)
            test.assertFalse(rejected._failed)
            np.testing.assert_array_equal(as_numpy(rejected._centroids), before)
            rejected.step_batch(rows[:8])  # Admission failure leaves the live model usable.
            rejected.finalize()

    fresh = model()
    with test.assertRaises(RuntimeError):
        fresh.step_batch(rows[:8])
    fresh.begin(len(rows), rows[:4])
    for bad in (rows[:0], rows[:7], rows[:8, :1]):
        with test.assertRaises(ValueError):
            fresh.step_batch(bad)
    test.assertEqual(fresh._step, 0)
    fresh.step_batch(rows[:8])
    with test.assertRaises(ValueError):
        fresh.end_epoch()
    if hasattr(rows, "double"):
        with test.assertRaises(ValueError):
            fresh.step_batch(rows[:8].double())
        test.assertEqual(fresh._step, 1)
    result = fresh.finalize()
    test.assertIs(fresh.finalize(), result)
    test.assertIsNone(getattr(fresh, "_batch_state", None))

    legacy = model(2, 1)
    legacy.begin(len(rows), rows[:4])
    legacy.end_epoch()
    with test.assertRaises(RuntimeError):
        legacy.step_batch(rows[:8])
    np.testing.assert_array_equal(as_numpy(legacy.finalize()), as_numpy(rows[:4]))

    for completed in (0, 1):
        failed = model()
        failed.begin(len(rows), rows[:4])
        if completed:
            failed.step_batch(rows[:8])
        target, name = assignment_target(failed)
        with mock.patch.object(target, name, side_effect=RuntimeError("batch sentinel")):
            with test.assertRaisesRegex(RuntimeError, "batch sentinel"):
                failed.step_batch(rows[:8])
        test.assertEqual(failed._step, completed)
        test.assertTrue(failed._failed)
        test.assertIsNone(getattr(failed, "_batch_state", None))
        test.assertIsNone(getattr(failed, "_batch_update", None))
        with mock.patch.object(type(failed), "n_inplace", create=True,
                               new_callable=mock.PropertyMock,
                               side_effect=AssertionError("counter read before refusal")) as counter:
            with test.assertRaisesRegex(RuntimeError, "new object"):
                failed.end_epoch()
            counter.assert_not_called()
        with test.assertRaises(RuntimeError):
            failed.finalize()
