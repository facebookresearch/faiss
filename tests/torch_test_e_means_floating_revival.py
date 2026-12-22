# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Local floating revival, decoded statistics and caller batch contracts."""

import unittest

import torch

from faiss.contrib.e_means.e_means_quantized import QuantizedEmeans
from faiss.contrib.e_means.e_means_torch import Emeans
from faiss.contrib.e_means.quantizer import CastQuantizer
from faiss.contrib.e_means.quantizer_int8 import Int8Quantizer
from faiss.contrib.e_means.quantizer_fp8 import Fp8Quantizer


def _reference(codes, values, centroids, dtype, quantizer, spherical=False):
    represented = quantizer.compute_codes(centroids) if quantizer is not None else (
        centroids.round().clamp(-128 if dtype == torch.int8 else 0,
                                127 if dtype == torch.int8 else 255)
        if dtype in (torch.int8, torch.uint8) else centroids)
    represented = represented.to(dtype).cpu().double()
    rows = codes.cpu().double()
    distance = (-2 * rows @ represented.T if spherical else
                (rows[:, None] - represented[None]).square().sum(2))
    labels = distance.argmin(1)
    sums = torch.zeros_like(centroids, device="cpu", dtype=torch.float64)
    sums.index_add_(0, labels, values.cpu().double())
    counts = torch.bincount(labels, minlength=len(centroids)).double()
    return sums, counts


class _DecodedOffset(CastQuantizer):
    def decode(self, codes):
        return super().decode(codes) + codes.new_tensor([.5, -.25, .125], dtype=torch.float32)


class TestFloatingRevivalCPU(unittest.TestCase):


    def test_native_cpu_partial_batches_reference_and_natural_split(self):
        initial = torch.tensor([[0., 0., 0.], [4., 0., 0.], [8., 0., 0.], [12., 0., 0.]])
        ids = torch.arange(25)
        rows = initial[2].expand(25, -1) + torch.stack((.125 + .125 * (ids % 3),
                                                        .125 * (ids % 2), -.125 * (ids % 3)), 1)
        options = dict(nepochs=1, batch_size=5, alpha0=.5, seed=7,
                       assignment_backend="native", assignment_chunk_size=3)
        actual = QuantizedEmeans(3, 4, quantizer=None, **options)
        reference = Emeans(3, 4, **options)
        for model in (actual, reference):
            model.begin(25, initial)
        for batch in rows.split(5):
            frozen = actual.current_centroids().clone()
            sums, counts = _reference(batch, batch, frozen, torch.float32, None)
            self.assertIsNone(actual.accumulate(batch[:1])["sums"])
            self.assertEqual(actual.accumulate(batch[:0])["n"], 1)
            torch.testing.assert_close(actual.current_centroids(), frozen, rtol=0, atol=0)
            stats = actual.accumulate(batch[1:])
            torch.testing.assert_close(stats["sums"].double(), sums, rtol=0, atol=0)
            torch.testing.assert_close(stats["counts"].double(), counts, rtol=0, atol=0)
            actual.update(stats)
            reference.update(reference.accumulate(batch))
        self.assertGreater(actual.n_splits, 0)
        for model in (actual, reference):
            model.end_epoch()
        torch.testing.assert_close(actual.finalize(), reference.finalize(), rtol=1e-5, atol=1e-5)
        centered = CastQuantizer(3, torch.bfloat16, center=True)
        centered.train(initial)
        with self.assertRaisesRegex(ValueError, "CPU E-means requires quantizer=None"):
            QuantizedEmeans(3, 4, quantizer=centered).begin(25, initial)


@unittest.skipUnless(torch.cuda.is_available() and not torch.version.hip, "NVIDIA CUDA required")
class TestFloatingRevivalCUDA(unittest.TestCase):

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
                saved_source = source.clone()
                models = [QuantizedEmeans(3, 4, nepochs=1, batch_size=5, alpha0=.6, seed=7,
                                          quantizer=q, assignment_backend=backend, assignment_chunk_size=3,
                                          spherical=kind == "spherical") for _ in range(2)]
                for model in models:
                    model.begin(13, seeds)
                    model.accumulate(codes[:0])  # Typed empty input resolves native policy too.
                for begin in (0, 5, 10):
                    end = min(begin + 5, 13)
                    frozen = models[0].current_centroids().clone()
                    sums, counts = _reference(codes[begin:end], values[begin:end], frozen,
                                              dtype, q, kind == "spherical")
                    batches = []
                    for model, partial in zip(models, (False, True)):
                        if partial:
                            first = model.accumulate(source[begin:begin + 1] if q is not None else codes[begin:begin + 1])
                            self.assertIsNone(first["sums"])
                            self.assertEqual(model.accumulate(codes[begin:begin])["n"], 1)
                            torch.testing.assert_close(model.current_centroids(), frozen, rtol=0, atol=0)
                            batch = model.accumulate(codes[begin + 1:end])
                        else:
                            batch = model.accumulate(source[begin:end] if q is not None else codes[begin:end])
                        torch.testing.assert_close(batch["sums"].cpu().double(), sums, rtol=1e-5, atol=1e-5)
                        torch.testing.assert_close(batch["counts"].cpu().double(), counts, rtol=0, atol=0)
                        batches.append(batch)
                    for model, batch in zip(models, batches):
                        model.update(batch)
                    torch.testing.assert_close(models[0].current_centroids(), models[1].current_centroids(), rtol=1e-5, atol=1e-5)
                for model in models:
                    model.end_epoch()
                torch.testing.assert_close(models[0].finalize(), models[1].finalize(), rtol=1e-5, atol=1e-5)
                torch.testing.assert_close(source, saved_source, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
