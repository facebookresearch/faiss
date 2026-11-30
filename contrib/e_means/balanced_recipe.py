# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scalar recipe calculations shared by the balanced implementations."""

import math

from .base import _CHECK_UNUSED_EVERY, _INIT_USAGE, _resolve_recipe


# D <- (1 - rate) * D + rate * the batch's mean assigned squared distance.
_DISTANCE_SCALE_RATE = 0.1
_POLISH_U_CAP = 0.02
_POLISH_FRACTION = 0.4
_SPLIT_EPS = 1e-4
_CAP_SCALE_FLOOR = 1e-6


def cosine_scale(step, total):
    """0.5 * (1 + cos(pi * step / total)): 1 at step 0, down to 0, no floor."""
    fraction = min(step, total) / max(1, total)
    return 0.5 * (1.0 + math.cos(math.pi * fraction))


def cap_rows(batch, k, factor, scale=1.0, anneal=True):
    """Rows one cluster may keep from a batch: ceil(factor / scale * batch / k).

    With annealing, scale is floored at 1e-6 so the largest bias step the cap
    allows stays about factor * u * D while the step anneals.
    """
    if anneal:
        factor = factor / max(scale, _CAP_SCALE_FLOOR)
    return max(1, int(math.ceil(min(factor, 1e9) * batch / k)))


def split_epochs(nepochs, polish_epochs=None):
    """Split the pass budget into training and polish, defaulting to 40% polish."""
    if float(nepochs) != int(nepochs) or int(nepochs) < 1:
        raise ValueError("nepochs must be a positive integer")
    nepochs = int(nepochs)
    if polish_epochs is None:
        polish_epochs = int(math.floor(_POLISH_FRACTION * nepochs + 0.5))
    if float(polish_epochs) != int(polish_epochs) or not 0 <= int(polish_epochs) < nepochs:
        raise ValueError("polish_epochs must be an integer in [0, nepochs)")
    return nepochs - int(polish_epochs), int(polish_epochs)


def _validate_balanced_options(nepochs, polish_epochs, cap_mode, cap_phase, donor_rule,
                               u, alpha_min_factor, unused_threshold, inplace_quantile):
    train_epochs, polish_epochs = split_epochs(nepochs, polish_epochs)
    if cap_mode not in ("rounds", None):
        raise ValueError('cap_mode must be "rounds" or None')
    if cap_phase not in ("both", "train", "polish"):
        raise ValueError('cap_phase must be "both", "train" or "polish"')
    if donor_rule not in ("largest", "proportional"):
        raise ValueError('donor_rule must be "largest" or "proportional"')
    if not u >= 0:
        raise ValueError("u must be >= 0")
    if not 0 <= alpha_min_factor < 1:
        raise ValueError("alpha_min_factor must be in [0, 1)")
    if unused_threshold is None or not float(unused_threshold) >= 0:
        raise ValueError("unused_threshold must be >= 0 (0 disables revival)")
    if inplace_quantile is not None and not 0 <= inplace_quantile <= 1:
        raise ValueError("inplace_quantile must be in [0, 1] or None")
    return train_epochs, polish_epochs


def resolve_balanced_recipe(n, k, train_epochs, polish_epochs, batch_law, batch_size, alpha0):
    """Apply the existing batch/step laws at the training budget, dropping each pass's tail."""
    batch, alpha0 = _resolve_recipe(n, k, train_epochs, batch_law, batch_size, alpha0)
    steps_per_pass = n // batch
    return dict(
        batch_size=batch, alpha0=alpha0, steps_per_pass=steps_per_pass,
        pass_rows=steps_per_pass * batch,
        train_steps=train_epochs * steps_per_pass,
        polish_steps=polish_epochs * steps_per_pass)


def _balanced_run_recipe(model, n):
    plan = resolve_balanced_recipe(
        n, model.k, model.train_epochs, model.polish_epochs, model.batch_law,
        model.batch_size, model.alpha0)
    if plan["steps_per_pass"] < 1:
        raise ValueError("the batch (%d rows) exceeds the %d training rows"
                         % (plan["batch_size"], n))
    return dict(
        name="balanced_v1",
        batch_law=None if model.batch_size is not None else model.batch_law,
        batch_law_requested=model.batch_law,
        batch_law_reason="requested",
        batch_size=plan["batch_size"],
        alpha0=plan["alpha0"],
        alpha0_source="given" if model.alpha0 is not None else "step_law",
        nepochs=model.nepochs,
        train_epochs=model.train_epochs,
        polish_epochs=model.polish_epochs,
        steps_per_pass=plan["steps_per_pass"],
        train_steps=plan["train_steps"],
        polish_steps=plan["polish_steps"],
        total_steps=plan["train_steps"] + plan["polish_steps"],
        epoch_rows=[plan["pass_rows"]] * model.nepochs,
        epoch_steps=[plan["steps_per_pass"]] * model.nepochs,
        tail_policy="drop",
        alpha_min_factor=model.alpha_min_factor,
        check_unused_every=_CHECK_UNUSED_EVERY,
        unused_threshold=model._unused_threshold,
        init_usage=_INIT_USAGE,
        seed=model.seed,
        backend=model._backend,
        assignment_chunk_size=model._get_assignment_chunk_size(),
        balance="exact_band",
        u=model.u,
        polish_u=(model.u if model.polish_u_cap is None
                  else min(model.u, model.polish_u_cap)),
        distance_scale_rate=_DISTANCE_SCALE_RATE,
        cap_mode=model.cap_mode,
        cap_factor=model.cap_factor,
        cap_rounds=model.cap_rounds if model.cap_mode == "rounds" else None,
        cap_anneal=model.cap_anneal,
        cap_phase=model.cap_phase if model.cap_mode is not None else None,
        revival="inplace" if model.inplace_quantile is not None else "split",
        inplace_quantile=model.inplace_quantile,
        donor_rule=model.donor_rule,
        split="faiss_mult",
        split_eps=model.split_eps,
        closing=None,
    )


def _balanced_schedule(recipe, step, alpha_min_factor):
    """Return the training flag, bias scale and EMA step at a global step."""
    if step < recipe["train_steps"]:
        scale = cosine_scale(step, recipe["train_steps"])
        alpha = recipe["alpha0"] * (alpha_min_factor + (1 - alpha_min_factor) * scale)
        return True, scale, alpha
    return False, cosine_scale(step - recipe["train_steps"], recipe["polish_steps"]), 0.0
