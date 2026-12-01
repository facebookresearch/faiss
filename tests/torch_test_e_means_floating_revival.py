# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Local floating revival, decoded statistics and caller batch contracts."""

import unittest
from unittest import mock

import torch

from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
from faiss.contrib.e_means.e_means_torch import Emeans
from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer, _check_int8_support
from faiss.contrib.e_means.quantizer_fp8 import Fp8Quantizer
from faiss.contrib.e_means.torch_backend import CuteBackend, TritonBackend


def _reference(codes, values, centroids, axes, dtype, quantizer, spherical=False):
    """Direct FP64 represented-distance and decoded Oja reference."""
    represented = quantizer.compute_codes(centroids) if quantizer is not None else (
        centroids.round().clamp(-128 if dtype == torch.int8 else 0, 127 if dtype == torch.int8 else 255)
        if dtype in (torch.int8, torch.uint8) else centroids)
    represented = represented.to(dtype).cpu().double()
    rows = codes.cpu().double()
    distance = (-2 * rows @ represented.T if spherical else
                (rows[:, None] - represented[None]).square().sum(2))
    order = torch.argsort(distance, dim=1, stable=True)
    labels = order[:, 0]
    margin = distance.gather(1, order[:, 1:2]) - distance.gather(1, order[:, :1])
    if isinstance(quantizer, (Int8Quantizer, Fp8Quantizer)):
        margin *= 2.**(-2 * quantizer.exponent)
    y = values.cpu().double() - centroids.cpu().double()[labels]
    p = (y * axes.cpu().double()[labels]).sum(1, keepdim=True)
    sums = torch.zeros_like(centroids, device="cpu", dtype=torch.float64)
    sums.index_add_(0, labels, values.cpu().double())
    counts = torch.bincount(labels, minlength=len(centroids)).double()
    removal = torch.zeros((len(centroids), centroids.shape[1] + 1), dtype=torch.float64)
    removal.index_add_(0, labels, torch.cat((p * y, margin), dim=1))
    return sums, counts, removal, labels


class _CodeOffset(CastQuantizer):
    def compute_codes(self, rows):
        return super().compute_codes(rows) + .25


class _DecodedOffset(CastQuantizer):
    def decode(self, codes):
        return super().decode(codes) + codes.new_tensor([.5, -.25, .125], dtype=torch.float32)


def _check_host_split_closing(case, device, dtype):
    rows = torch.tensor(
        [0., 100., 1., 101., 2., 102., 3., 103., 4., 104., 2., 102.],
        device=device, dtype=dtype,
    )[:, None]
    initial = torch.tensor([[0.], [100.], [110.]], device=device)
    results = []
    for cls in (Emeans, QuantizedEmeans):
        options = {"quantizer": None} if cls is QuantizedEmeans else {}
        model = cls(1, 3, nepochs=1, batch_size=2, alpha0=.5, seed=7,
                    assignment_backend="native", **options)
        # QuantizedEmeans uses the baseline search route; compare that same
        # route in Emeans, with one controlled closing-pass split at step five.
        model._second_labels_supported = lambda: False
        model._choose_splits = lambda rng: (
            torch.tensor([0], device=device), torch.tensor([1], device=device))
        recorded = {}
        finish = model._handover_finish

        def observe(order, n, *, model=model, finish=finish, recorded=recorded):
            h = model._handover
            recorded.update(moved_at=h["moved_at"].clone(), events=len(h["events"]))
            result = finish(order, n)
            recorded.update(sums=model._pass_sums.clone(), counts=model._pass_counts.clone())
            return result

        model._handover_finish = observe
        centroids, labels = model.train(rows, initial)
        case.assertEqual(model.recipe["closing_handover"], "search")
        case.assertEqual(recorded["events"], 1)
        torch.testing.assert_close(recorded["moved_at"],
                                   torch.tensor([-1, 10, -1], device=device), rtol=0, atol=0)
        case.assertEqual(model.closing_handover_stats, {"searched": 5})
        # Baseline final-pass counts are explicitly FP64, while this fixture's
        # FP32 initial state keeps FP32 sum storage on both devices.
        expected_counts = torch.bincount(labels, minlength=3).double()
        expected_sums = torch.zeros_like(centroids).index_add_(0, labels, rows.float())
        case.assertEqual(recorded["sums"].dtype, torch.float32)
        torch.testing.assert_close(recorded["counts"], expected_counts, rtol=0, atol=0)
        torch.testing.assert_close(recorded["sums"], expected_sums, rtol=0, atol=0)
        populated = expected_counts > 0
        torch.testing.assert_close(centroids[populated],
                                   (expected_sums[populated] / expected_counts[populated, None]).float(),
                                   rtol=0, atol=0)
        results.append((centroids, labels))
    torch.testing.assert_close(results[0][0], results[1][0], rtol=0, atol=0)
    torch.testing.assert_close(results[0][1], results[1][1], rtol=0, atol=0)


class TestFloatingRevivalCPU(unittest.TestCase):
    def test_native_host_split_closing_matches_floating_search(self):
        _check_host_split_closing(self, "cpu", torch.float32)

    def test_stock_cast_reuse_preserves_decoder_and_matrix_overrides(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                codes = torch.tensor([[.25, .5], [1., 2.]], dtype=dtype)
                q = CastQuantizer(2, dtype)
                model = QuantizedEmeans(2, 2, quantizer=q)
                reused = model._statistics_rows(codes)
                torch.testing.assert_close(reused.float(), codes.float(), rtol=0, atol=0)
                self.assertEqual(reused.data_ptr(), codes.data_ptr())
                seen = []

                def custom_decode(values, *, seen=seen):
                    seen.append("decode")
                    return values.float() + 1

                with mock.patch.object(q, "decode", custom_decode):
                    torch.testing.assert_close(model._statistics_rows(codes), codes.float() + 1, rtol=0, atol=0)
                matrix = q._matrix

                def custom_matrix(values, *, matrix=matrix, seen=seen, **kwargs):
                    seen.append("matrix")
                    return matrix(values, **kwargs) + 1

                with mock.patch.object(q, "_matrix", custom_matrix):
                    torch.testing.assert_close(model._statistics_rows(codes), codes.float() + 1, rtol=0, atol=0)
                    self.assertFalse(model._replay_representation_eligible())
                self.assertEqual(seen, ["decode", "matrix"])

    def test_native_cpu_partial_batches_reference_and_natural_split(self):
        # Torch CPU only: no native Faiss arithmetic or CUDA codec claim.
        initial = torch.tensor([[0., 0., 0.], [4., 0., 0.], [8., 0., 0.], [12., 0., 0.]])
        ids = torch.arange(25)
        rows = initial[2].expand(25, -1) + torch.stack((.125 + .125 * (ids % 3),
                                                        .125 * (ids % 2), -.125 * (ids % 3)), 1)
        kwargs = dict(nepochs=1, batch_size=5, alpha0=.5, seed=7, assignment_backend="native",
                      assignment_chunk_size=3)
        actual = QuantizedEmeans(3, 4, quantizer=None, **kwargs)
        reference = Emeans(3, 4, **kwargs)
        for model in (actual, reference):
            model.begin(25, initial)
            model.accumulate(rows[:0])
            self.assertEqual(model._input_dtype, torch.float32)
            self.assertIsNotNone(model._removal_stats)
            self.assertIsNone(model.recipe["unused_threshold"])
        observed = {}
        apply = actual._apply_splits

        def observed_split(source, target):
            observed.update(source=source.clone(), target=target.clone(),
                            centroids=actual._centroids.clone(), usage=actual._usage.clone(),
                            removal=actual._removal_stats.clone(), axes=actual._axes.clone())
            return apply(source, target)

        with mock.patch.object(actual, "_apply_splits", observed_split):
            for step, begin in enumerate(range(0, 25, 5)):
                batch = rows[begin:begin + 5]
                previous = actual._removal_stats.clone()
                c, a = actual._centroids.clone(), actual._axes.clone()
                sums, counts, removal, _ = _reference(batch, batch, c, a, torch.float32, None)
                partial = actual.accumulate(batch[:1])
                self.assertIsNone(partial["sums"])
                self.assertEqual(actual.accumulate(batch[:0])["n"], 1)
                torch.testing.assert_close(actual._centroids, c, rtol=0, atol=0)
                torch.testing.assert_close(actual._axes, a, rtol=0, atol=0)
                stats = actual.accumulate(batch[1:])
                torch.testing.assert_close(stats["sums"].double(), sums, rtol=0, atol=0)
                torch.testing.assert_close(stats["counts"].double(), counts, rtol=0, atol=0)
                torch.testing.assert_close(stats["removal"].double(), removal, rtol=1e-5, atol=1e-5)
                from faiss.contrib.e_means.base import _scheduled_alpha
                alpha = _scheduled_alpha(actual.recipe["alpha0"], step, actual.recipe["total_steps"])
                expected = previous.double() * (1 - alpha) + removal * alpha
                actual.update(stats)
                reference.update(reference.accumulate(batch))
                # The fifth update performs the real standard revival check;
                # compare the pre-split EMA before verifying its transfer.
                checked = observed["removal"] if step == 4 else actual._removal_stats
                torch.testing.assert_close(checked.double(), expected, rtol=1e-5, atol=1e-5)
                self.assertEqual(actual._step, step + 1)
                self.assertFalse(bool(actual._batch_removal.any()))
                for name in ("_centroids", "_usage", "_removal_stats", "_axes", "_pass_sums", "_pass_counts"):
                    torch.testing.assert_close(getattr(actual, name), getattr(reference, name), rtol=1e-5, atol=1e-5)
        self.assertTrue(observed)
        self.assertGreater(actual.n_splits, 0)
        source, target = observed["source"], observed["target"]
        expected = observed["removal"].clone()
        expected[source] /= 2
        expected[target] = expected[source]
        torch.testing.assert_close(actual._removal_stats, expected, rtol=0, atol=0)
        torch.testing.assert_close(actual._axes[target], observed["axes"][source], rtol=0, atol=0)
        torch.testing.assert_close(actual._usage[target], observed["usage"][source] / 2, rtol=0, atol=0)
        for model in (actual, reference):
            model.end_epoch()
            model.finalize()
        torch.testing.assert_close(actual.centroids, reference.centroids, rtol=1e-5, atol=1e-5)
        centered = CastQuantizer(3, torch.bfloat16, center=True)
        centered.train(initial)
        with self.assertRaisesRegex(ValueError, "CPU E-means requires quantizer=None"):
            QuantizedEmeans(3, 4, quantizer=centered).begin(25, initial)


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA required")
class TestFloatingRevivalCUDA(unittest.TestCase):
    def test_fp16_host_split_closing_matches_floating_search(self):
        _check_host_split_closing(self, "cuda", torch.float16)

    def test_decoded_logical_batches_match_independent_statistics(self):
        initial = torch.tensor([[-4., 0., 0.], [0., 1., 0.], [4., -1., 0.], [12., 0., 1.]], device="cuda")
        ids = torch.arange(13, device="cuda")
        rows = initial[ids % 4] + torch.stack((.125 + .125 * (ids % 3),
                                              .125 * (ids % 2), -.125 * (ids % 3)), 1)
        cases = [("native", dtype, kind) for dtype, kind in
                 ((torch.float32, "native"), (torch.float16, "native"), (torch.bfloat16, "native"),
                  (torch.float16, "cast"), (torch.bfloat16, "cast"),
                  (torch.float16, "centered"), (torch.bfloat16, "centered"),
                  (torch.bfloat16, "custom"), (torch.bfloat16, "spherical"))]
        cases += [("triton", dtype, kind) for _, dtype, kind in cases]
        if torch.cuda.get_device_capability() == (9, 0):
            cases += [("cute", torch.bfloat16, kind) for kind in ("cast", "centered", "custom", "spherical")]
        cap = torch.cuda.get_device_capability()
        encoded = [(torch.int8, "int8"), (torch.int8, "int8_cal")] if cap in ((8, 0), (9, 0), (10, 0)) else []
        if cap in ((9, 0), (10, 0), (10, 3)):
            encoded += [(torch.float8_e4m3fn, "fp8"), (torch.float8_e4m3fn, "fp8_cal")]
        cases += [(backend, dtype, kind) for dtype, kind in encoded
                  for backend in (("triton", "cute") if cap == (9, 0) else ("triton",))]
        cases = [case for case in cases if case[1] is not torch.bfloat16 or cap >= (8, 0)]
        for backend, dtype, kind in cases:
            with self.subTest(backend=backend, dtype=dtype, kind=kind):
                q = None if kind in ("native", "int8", "fp8", "int8_cal", "fp8_cal") else (
                    _DecodedOffset(3, dtype) if kind == "custom" else CastQuantizer(3, dtype, center=kind == "centered"))
                source, seeds = (rows * 8, initial * 8) if kind == "int8" else (rows, initial)
                if kind.endswith("_cal"):
                    q = (Int8Quantizer if kind == "int8_cal" else Fp8Quantizer)(3)
                    q.train(torch.cat((rows, initial)))
                if kind == "centered":
                    shift = initial.new_tensor([100., -50., 30.])
                    q.train(torch.stack((shift - 1, shift + 1)))
                    source, seeds = rows + shift, initial + shift
                if kind == "spherical":
                    source = torch.nn.functional.normalize(source, dim=1)
                    seeds = torch.nn.functional.normalize(seeds, dim=1)
                codes = source.to(dtype) if q is None else q.compute_codes(source)
                values = codes.float() if q is None else q.decode(codes)
                source = codes if kind == "int8_cal" else source
                models = [QuantizedEmeans(3, 4, nepochs=1, batch_size=5, alpha0=.6, seed=7,
                                          quantizer=q, assignment_backend=backend, assignment_chunk_size=3,
                                          spherical=kind == "spherical") for _ in range(2)]
                for model in models:
                    model.begin(13, seeds)
                    model.accumulate(codes[:0])  # Typed empty input resolves native policy too.
                    self.assertIsNotNone(model._removal_stats)
                    self.assertIsNone(model.recipe["unused_threshold"])
                    self.assertEqual(model._input_dtype, dtype)
                    model._axes.zero_()
                    model._axes[:, 0] = 1
                    model._removal_stats.fill_(.25)
                for step, begin in enumerate((0, 5, 10)):
                    end = min(begin + 5, 13)
                    c, a = models[0]._readout().clone(), models[0]._axes.clone()
                    reference = _reference(codes[begin:end], values[begin:end], c, a, dtype, q, kind == "spherical")
                    previous = models[0]._removal_stats.clone()
                    stats = []
                    for model, partial in zip(models, (False, True)):
                        unchanged = (model._centroids.clone(), model._axes.clone())
                        if partial:
                            first = model.accumulate(source[begin:begin + 1] if q is not None else codes[begin:begin + 1])
                            self.assertIsNone(first["sums"])
                            self.assertEqual(model.accumulate(codes[begin:begin])["n"], 1)
                            for name, expected in zip(("_centroids", "_axes"), unchanged):
                                torch.testing.assert_close(getattr(model, name), expected, rtol=0, atol=0)
                            batch = model.accumulate(codes[begin + 1:end])
                        else:
                            batch = model.accumulate(source[begin:end] if q is not None else codes[begin:end])
                        sums, counts, removal, _ = reference
                        torch.testing.assert_close(batch["sums"].cpu().double(), sums, rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(batch["counts"].cpu().double(), counts, rtol=0, atol=0)
                        torch.testing.assert_close(batch["removal"].cpu().double(), removal, rtol=1e-5, atol=1e-5)
                        stats.append(batch)
                    from faiss.contrib.e_means.base import _scheduled_alpha
                    alpha = _scheduled_alpha(models[0].recipe["alpha0"], step, models[0].recipe["total_steps"])
                    expected = previous.cpu().double() * (1 - alpha) + alpha * reference[2]
                    for model, batch in zip(models, stats):
                        model.update(batch)
                        self.assertEqual(model._step, step + 1)
                        torch.testing.assert_close(model._removal_stats.cpu().double(), expected, rtol=1e-5, atol=1e-5)
                        direction = expected[:, :-1]
                        direction = direction / direction.norm(dim=1, keepdim=True)
                        torch.testing.assert_close(model._axes.cpu().double(), direction, rtol=1e-5, atol=1e-5)
                        self.assertFalse(bool(model._batch_removal.any()))
                    for name in ("_centroids", "_usage", "_removal_stats", "_axes", "_pass_sums", "_pass_counts"):
                        torch.testing.assert_close(getattr(models[0], name), getattr(models[1], name), rtol=1e-5, atol=1e-5)
                for model in models:
                    model.end_epoch()
                    model.finalize()

    def test_live_split_hooks_are_honored_after_device_admission(self):
        initial = torch.tensor([[-4., 0.], [0., 0.], [4., 0.], [12., 0.]], device="cuda")
        dtypes = (torch.float32,) + ((torch.bfloat16,) if torch.cuda.get_device_capability() >= (8, 0) else ())
        for dtype in dtypes:
            with self.subTest(dtype=dtype):
                model = QuantizedEmeans(2, 4, nepochs=1, batch_size=4, quantizer=None,
                                        assignment_backend="triton")
                model.begin(20, initial)
                model.accumulate(initial[:0].to(dtype))
                self.assertTrue(model._device_check())
                model._removal_stats.copy_(initial.new_tensor([[0., 0., 0.], [3., 0., 10.],
                                                               [0., 0., 0.], [2., 0., 10.]]))
                model._usage.fill_(1)
                calls = []
                apply, separate = model._apply_splits, model._separate_split_values
                state = model._execution_backend.removal_split

                def observed_apply(source, target, *, apply=apply, calls=calls):
                    calls.append("apply")
                    return apply(source, target)

                def observed_separate(donor, child, *, calls=calls, separate=separate):
                    calls.append("separate")
                    return separate(donor, child)

                def observed_state(*args, calls=calls, state=state):
                    calls.append("state")
                    return state(*args)

                with mock.patch.object(model, "_apply_splits", observed_apply), \
                     mock.patch.object(model, "_separate_split_values", observed_separate), \
                     mock.patch.object(model._execution_backend, "removal_split", observed_state):
                    self.assertFalse(model._device_check())
                    self.assertEqual(model._revive_unused(model._split_rng), 2)
                self.assertEqual(calls, ["apply", "separate", "state"])
                self.assertEqual(model.n_splits, 2)
                torch.testing.assert_close(model._usage, initial.new_full((4,), .5), rtol=0, atol=0)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0),
                         "BF16 requires NVIDIA SM80 or later")
    def test_old_owner_and_update_hooks_receive_decoded_statistics(self):
        initial = torch.tensor([[100., -50.], [104., -50.], [112., -50.]], device="cuda")
        rows = initial[[0, 1, 2, 0, 1]] + .25
        q = CastQuantizer(2, torch.bfloat16, center=True)
        q.train(torch.tensor([[99., -51.], [101., -49.]], device="cuda"))
        codes = q.compute_codes(rows)
        seen = []

        class OldOwner(TritonBackend):
            def accumulate_removal(self, values, labels, stats, distance, second, axes, centroids, removal):
                seen.append(values.clone())
                return super().accumulate_removal(values, labels, stats, distance, second, axes, centroids, removal)

        class UpdateObserved(QuantizedEmeans):
            def _update_removal_statistics(self, alpha, decay):
                self.updates += 1
                return super()._update_removal_statistics(alpha, decay)

        model = UpdateObserved(2, 3, nepochs=1, batch_size=5, alpha0=.5, quantizer=q,
                               assignment_backend="triton", assignment_chunk_size=5)
        model.updates = 0
        model.begin(10, initial)
        model.accumulate(codes[:0])
        model._execution_backend = OldOwner(model.centroid_chunk_size)
        expected = _reference(codes, q.decode(codes), model._centroids, model._axes, q.dtype, q)
        # This is the same fold-capable private call used by graph capture;
        # the actual update hook must still run exactly once at update().
        batch = model._accumulate_core(codes, ema=(model._removal_stats, .5, .5))
        self.assertFalse(model._removal_folded)
        self.assertFalse(model._capture_operations_match())
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0], q.decode(codes), rtol=0, atol=0)
        torch.testing.assert_close(batch["removal"].cpu().double(), expected[2], rtol=1e-5, atol=1e-5)
        model.update(batch)
        self.assertEqual(model.updates, 1)
        torch.testing.assert_close(model._removal_stats.cpu().double(), expected[2] * .5, rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0),
                         "BF16 requires NVIDIA SM80 or later")
    def test_ordinary_accumulation_owner_receives_decoded_rows(self):
        initial = torch.tensor([[100., -50.], [104., -50.], [112., -50.]], device="cuda")
        rows = initial[[0, 1, 2, 0, 1]] + .25
        q = CastQuantizer(2, torch.bfloat16, center=True)
        q.train(torch.tensor([[99., -51.], [101., -49.]], device="cuda"))
        codes = q.compute_codes(rows)
        base = CuteBackend if torch.cuda.get_device_capability() == (9, 0) else TritonBackend
        seen = []

        class SumOwner(base):
            def accumulate(self, values, labels, stats, batch_size, indexed=False):
                seen.append(values.clone())
                return super().accumulate(values, labels, stats, batch_size, indexed)

        model = QuantizedEmeans(2, 3, nepochs=1, batch_size=5, quantizer=q,
                                assignment_backend=base.name, assignment_chunk_size=5)
        model.begin(10, initial)
        model.accumulate(codes[:0])
        model._execution_backend = SumOwner(model.centroid_chunk_size)
        expected = _reference(codes, q.decode(codes), model._centroids, model._axes, q.dtype, q)
        batch = model.accumulate(codes)
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0], q.decode(codes), rtol=0, atol=0)
        torch.testing.assert_close(batch["sums"].cpu().double(), expected[0], rtol=0, atol=0)
        torch.testing.assert_close(batch["removal"].cpu().double(), expected[2], rtol=1e-5, atol=1e-5)

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() == (9, 0),
                         "CuTe BF16 requires NVIDIA SM90")
    def test_old_cute_owner_keeps_completed_second_on_decoded_rows(self):
        # One represented coordinate isolates row-basis/completion ownership;
        # the broader floating references cover norm-plus-dot rounding.
        initial = torch.tensor([[100.], [104.], [112.]], device="cuda")
        rows = initial[[0, 1, 2, 0, 1]] + .25
        q = CastQuantizer(1, torch.bfloat16, center=True)
        q.train(torch.tensor([[99.], [101.]], device="cuda"))
        codes = q.compute_codes(rows)
        seen = []

        class OldOwner(CuteBackend):
            def accumulate_removal(self, values, labels, stats, distance, second, axes, centroids, removal):
                seen.append((values.clone(), second.clone()))
                return super().accumulate_removal(values, labels, stats, distance, second, axes, centroids, removal)

        model = QuantizedEmeans(1, 3, nepochs=1, batch_size=5, quantizer=q,
                                assignment_backend="cute", assignment_chunk_size=5)
        model.begin(10, initial)
        model.accumulate(codes[:0])
        model._execution_backend = OldOwner(model.centroid_chunk_size)
        expected = _reference(codes, q.decode(codes), model._centroids, model._axes, q.dtype, q)
        batch = model.accumulate(codes)
        self.assertEqual(len(seen), 1)
        torch.testing.assert_close(seen[0][0], q.decode(codes), rtol=0, atol=0)
        direct = (codes.double()[:, None] - q.compute_codes(initial).double()[None]).square().sum(2)
        second = direct.sort(dim=1, stable=True).values[:, 1]
        torch.testing.assert_close(seen[0][1].double(), second, rtol=0, atol=0)
        torch.testing.assert_close(batch["sums"].cpu().double(), expected[0], rtol=0, atol=0)
        torch.testing.assert_close(batch["counts"].cpu().double(), expected[1], rtol=0, atol=0)
        torch.testing.assert_close(batch["removal"].cpu().double(), expected[2], rtol=1e-5, atol=1e-5)

    def test_fp16_range_and_sums_only_external_update_remain_explicit(self):
        initial = torch.full((2, 1), 65504., device="cuda")
        for backend in ("native", "triton"):
            for quantizer in (None, CastQuantizer(1, torch.float16)):
                with self.subTest(backend=backend, quantizer=quantizer):
                    model = QuantizedEmeans(1, 2, nepochs=1, batch_size=2, quantizer=quantizer,
                                            assignment_backend=backend)
                    model.begin(4, initial)
                    model.accumulate(initial[:0].half())
                    self.assertIsNotNone(model._removal_stats)
                    self.assertFalse(model._device_check())
                    # Landed Gaussian splits use Oja variance, not a fixed
                    # perturbation: supply nonzero variance to exercise overflow.
                    model._usage.fill_(1)
                    model._removal_stats[:, :-1].copy_(model._axes * 100)
                    before = model._centroids.clone(), model._usage.clone()
                    with self.assertRaisesRegex(ValueError, "65504"):
                        model._apply_splits(torch.tensor([0], device="cuda"), torch.tensor([1], device="cuda"))
                    torch.testing.assert_close(model._centroids, before[0], rtol=0, atol=0)
                    torch.testing.assert_close(model._usage, before[1], rtol=0, atol=0)
                    self.assertEqual(model.n_splits, 0)
                    with self.assertRaisesRegex(ValueError, "from this model's accumulate"):
                        model.update(dict(sums=torch.zeros_like(initial), counts=initial.new_zeros(2),
                                          objective=initial.new_zeros((), dtype=torch.float64), n=2))

    @unittest.skipUnless(torch.cuda.is_available() and torch.cuda.get_device_capability() >= (8, 0),
                         "BF16 requires NVIDIA SM80 or later")
    def test_centered_closing_repairs_labels_and_rebuilds_decoded_means(self):
        # The actual closing loop forces one physical split at the normal
        # fifth update. This is a retention/row-basis witness, not a claim
        # about which donors the revival algorithm should select.
        initial = torch.tensor([[100.25, -49.5], [104.25, -49.5], [112.25, -49.5]], device="cuda")
        original_labels = torch.arange(10, device="cuda") % 3
        rows = initial[original_labels]
        class ForcedClosingMove(QuantizedEmeans):
            def _revive_unused(self, rng):
                return self._apply_splits(
                    torch.tensor([2], device="cuda"), torch.tensor([1], device="cuda"))

            def finalize(self):
                self.before_sums = self._pass_sums.clone()
                self.before_counts = self._pass_counts.clone()
                self.split_positions = self._centroids.clone()
                return super().finalize()

        int8_supported = True
        try:
            _check_int8_support(rows.device)
        except RuntimeError as error:
            if str(error) != "INT8 assignment requires an NVIDIA SM80, SM90, or SM100 GPU":
                raise
            int8_supported = False
        backends = ("native", "triton", "cute") if torch.cuda.get_device_capability() == (9, 0) else ("native", "triton")
        for backend in backends:
            kinds = ("centered", "cast", "int8_cal", "int8", "custom") if backend != "native" else ("centered", "cast")
            if not int8_supported:
                kinds = tuple(kind for kind in kinds if kind not in ("int8", "int8_cal"))
            for kind in kinds:
                with self.subTest(backend=backend, kind=kind):
                    q = (Int8Quantizer(2) if kind == "int8_cal" else None if kind == "int8" else
                         _CodeOffset(2, torch.bfloat16) if kind == "custom" else
                         CastQuantizer(2, torch.bfloat16, center=kind == "centered"))
                    source, seeds = (rows - initial.new_tensor([100., -50.]), initial - initial.new_tensor([100., -50.])) if kind == "int8" else (rows, initial)
                    if kind == "int8":
                        source = source.round().to(torch.int8)
                    elif kind == "cast":
                        source = rows + .03125  # Not exactly BF16-representable at this origin.
                        storage = source.new_empty((20, 2))
                        storage[::2] = source
                        source = storage[::2]  # Row-strided, unit inner stride.
                    if kind == "centered":
                        q.train(torch.tensor([[99., -51.], [101., -49.]], device="cuda"))
                    elif kind == "int8_cal":
                        q.train(torch.tensor([[36., -114.], [164., 14.]], device="cuda"))
                    elif q is not None:
                        q.train(torch.cat((source.float(), seeds)))
                    codes = source if q is None else q.compute_codes(source)
                    decoded = codes.float() if q is None else q.decode(codes)
                    model = ForcedClosingMove(2, 3, nepochs=1, batch_size=2, alpha0=.5,
                                              assignment_chunk_size=2, assignment_backend=backend,
                                              seed=7, quantizer=q)
                    with mock.patch("faiss.contrib.e_means.e_means_torch._HANDOVER_CHUNK", 4):
                        centroids, labels = model.train(codes if kind == "int8_cal" else source, seeds)
                    self.assertEqual(model.recipe["total_steps"], 5)
                    self.assertEqual(model.n_splits, 1)
                    repaired = model.closing_handover_stats
                    self.assertGreater(repaired.get("searched", 0) + repaired.get("second", 0), 0)
                    sums = torch.zeros_like(model.before_sums)
                    sums.index_add_(0, labels, decoded.to(sums.dtype))
                    counts = torch.bincount(labels, minlength=3).to(model.before_counts)
                    torch.testing.assert_close(model.before_sums, sums, rtol=0, atol=0)
                    torch.testing.assert_close(model.before_counts, counts, rtol=0, atol=0)
                    self.assertEqual(model.before_counts.sum().item(), len(rows))
                    expected = model.split_positions.clone()
                    populated = counts > 0
                    expected[populated] = (sums[populated] / counts[populated, None]).float()
                    torch.testing.assert_close(centroids, expected, rtol=0, atol=0)

    def test_actual_cast_closing_rounds_twin_decisions(self):
        for dtype, bits in ((torch.bfloat16, 7), (torch.float16, 10)):
            centered = CastQuantizer(1, dtype, center=True)
            centered.train(torch.zeros(2, 1, device="cuda"))
            for q in (CastQuantizer(1, dtype), centered):
                with self.subTest(dtype=dtype, centered=q.center):
                    ulp = 2.**(-bits-1)  # Spacing immediately below one.
                    rows = torch.tensor([[0.], [1 - .375 * ulp]], device="cuda")
                    centers = torch.tensor([[1 - .5 * ulp], [1.]], device="cuda")
                    self.assertEqual((rows[1] - centers[:, 0]).abs().argmin().item(), 0)
                    self.assertEqual((rows.to(dtype)[1].float() - centers[:, 0]).abs().argmin().item(), 1)
                    model = QuantizedEmeans(1, 2, quantizer=q, assignment_backend="triton",
                                            nepochs=1, batch_size=2)
                    model.begin(2, centers)
                    model._prepare_input(rows)
                    labels = torch.tensor([0, 1], device="cuda")
                    model._handover_start(labels, rows, second=False)
                    model._handover["moved_at"].copy_(torch.tensor([1, -1], device="cuda"))
                    model._handover["events"] = [(torch.tensor([0], device="cuda"),
                                                  torch.tensor([1], device="cuda"), None, 1)]
                    model._pass_sums.copy_(rows.new_tensor([[0.], [1.]]))
                    model._pass_counts.fill_(1)
                    # Staged order [1,0] maps local rows [0,1]; wrong indexing
                    # reads the zero decoy for the twin and changes its label.
                    model._handover_finish(torch.tensor([1, 0], device="cuda"), 2)
                    self.assertEqual(labels.tolist(), [0, 1])
                    torch.testing.assert_close(model._pass_sums, rows.new_tensor([[0.], [1.]]), rtol=0, atol=0)
                    torch.testing.assert_close(model._pass_counts, model._pass_counts.new_ones(2), rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
