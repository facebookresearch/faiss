# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

import importlib.util
import unittest
import torch
from faiss.contrib.e_means import EmeansBalanced

NVIDIA_SM80 = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and torch.cuda.get_device_capability() >= (8, 0)
)


def _blobs(n, d, k, seed, device="cpu"):
    g = torch.Generator().manual_seed(seed)
    means = torch.randn(k, d, generator=g) * 4
    weights = torch.arange(1, k + 1, dtype=torch.float64) ** -1.0
    comp = torch.multinomial(weights, n, replacement=True, generator=g)
    return (means[comp] + torch.randn(n, d, generator=g)).to(device)


class TestBalancedCPU(unittest.TestCase):
    def test_public_fit_and_reference_queries(self):
        rows = _blobs(12000, 8, 40, 0)
        model = EmeansBalanced(8, 64, nepochs=5, polish_epochs=2, seed=3)
        centroids, labels = model.train(rows)
        distance, biased = model.assign(rows)
        _, plain = model.assign(rows, biased=False)
        full = (rows[:, None] - centroids).square().sum(2)
        self.assertGreater(
            (biased == (full - model.bias).argmin(1)).float().mean().item(), 0.999
        )
        self.assertGreater((plain == full.argmin(1)).float().mean().item(), 0.999)
        torch.testing.assert_close(
            distance, full[torch.arange(len(rows)), biased], rtol=1e-4, atol=1e-3
        )
        balance = [
            torch.bincount(x, minlength=64).double().square().mean()
            / (len(rows) / 64) ** 2
            for x in (biased, plain)
        ]
        self.assertLess(balance[0], balance[1])
        self.assertLess(balance[0], 1.1)
        self.assertGreater(model.n_splits + model.n_inplace, 0)


@unittest.skipUnless(
    torch.cuda.is_available() and importlib.util.find_spec("triton"),
    "CUDA and Triton required",
)
class TestBalancedGPU(unittest.TestCase):
    @unittest.skipUnless(NVIDIA_SM80, "auto FP16/BF16 assignment requires NVIDIA SM80+")
    def test_public_eager_and_replay_fits(self):
        rows = _blobs(60000, 32, 64, 7, "cuda")
        initial = rows[:512].float().clone()
        initial[384:] += 100
        for dtype, options in (
            (torch.float32, {}),
            (torch.float16, {}),
            (torch.bfloat16, dict(lower_factor=0.8, upper_factor=1.2)),
        ):
            results = []
            for graphs in (False, True):
                model = EmeansBalanced(
                    32,
                    512,
                    nepochs=5,
                    polish_epochs=2,
                    seed=4,
                    batch_size=8192,
                    donor_rule="largest",
                    cuda_graphs=graphs,
                    **options,
                )
                c, labels = model.train(rows.to(dtype), init_centroids=initial)
                self.assertGreater(model.n_splits + model.n_inplace, 0)
                results.append(
                    (c, labels, model.bias, model.obj, model.n_splits, model.n_inplace)
                )
            a, b = results
            self.assertEqual(a[4:], b[4:])
            self.assertGreater((a[1] == b[1]).float().mean().item(), 0.99)
            self.assertLess(((a[0] - b[0]).abs().max() / b[0].abs().max()).item(), 1e-2)
            torch.testing.assert_close(a[2], b[2], rtol=1e-2, atol=1e-2)
            torch.testing.assert_close(
                torch.as_tensor(a[3]), torch.as_tensor(b[3]), rtol=1e-2, atol=1e-2
            )

    @unittest.skipUnless(NVIDIA_SM80, "auto FP16/BF16 assignment requires NVIDIA SM80+")
    def test_wide_public_bias_with_polish(self):
        half = 2**24
        rows = torch.empty((2 * half, 1), device="cuda", dtype=torch.bfloat16)
        rows[: half + 1] = 1
        rows[half + 1 :] = 99
        results = []
        for graphs in (False, True):
            model = EmeansBalanced(
                1,
                2,
                nepochs=5,
                polish_epochs=4,
                batch_size=len(rows),
                alpha0=1,
                u=1,
                cap_mode=None,
                unused_threshold=0,
                cuda_graphs=graphs,
            )
            model.begin(
                len(rows),
                torch.tensor([[0], [100]], device="cuda", dtype=torch.float32),
            )
            for epoch in range(5):
                model.step_batch(rows)
                if epoch == 0:
                    torch.testing.assert_close(
                        model.bias,
                        torch.tensor([-(2**-24), 2**-24], device="cuda"),
                        rtol=0,
                        atol=0,
                    )
                model.end_epoch()
            model.finalize()
            results.append((model.centroids, model.bias, model.obj))
        for a, b in zip(*results):
            torch.testing.assert_close(
                torch.as_tensor(a), torch.as_tensor(b), rtol=0, atol=0
            )
        torch.testing.assert_close(
            results[0][0],
            torch.tensor([[1], [99]], device="cuda", dtype=torch.float32),
            rtol=0,
            atol=0,
        )

    def test_unsupported_public_representation_is_refused(self):
        with self.assertRaises(ValueError):
            EmeansBalanced(2, 2, nepochs=1, polish_epochs=0, batch_size=4).train(
                torch.zeros(4, 2, device="cuda", dtype=torch.int8)
            )
