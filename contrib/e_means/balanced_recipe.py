# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Scalar recipe calculations shared by the balanced implementations."""

import math

from .base import _BATCH_LAWS, _CHECK_UNUSED_EVERY, _INIT_USAGE, _resolve_recipe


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


def validate_size_band(lower_factor, upper_factor):
    """Finite factors of the equal share: 0 < lower <= 1 <= upper."""
    try:
        lower_factor, upper_factor = float(lower_factor), float(upper_factor)
    except (TypeError, ValueError, OverflowError) as error:
        raise ValueError("size-band factors must be finite numbers") from error
    if not (math.isfinite(lower_factor) and math.isfinite(upper_factor)
            and 0 < lower_factor <= 1 <= upper_factor):
        raise ValueError("size-band factors must satisfy finite 0 < lower_factor <= 1 <= upper_factor")
    return lower_factor, upper_factor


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
                               u, alpha_min_factor, unused_threshold, inplace_quantile,
                               batch_law, lower_factor=1.0, upper_factor=1.0):
    _balanced_batch_law(batch_law)
    lower_factor, upper_factor = validate_size_band(lower_factor, upper_factor)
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
    return train_epochs, polish_epochs, lower_factor, upper_factor


def _balanced_batch_law(batch_law):
    """Balanced auto uses the quality default, independently of dimension."""
    if batch_law not in ("auto", *_BATCH_LAWS):
        raise ValueError('batch_law must be "auto", "quality" or "throughput"')
    return ("quality", "balanced auto uses the quality law") if batch_law == "auto" else (batch_law, "requested")


def resolve_balanced_recipe(n, k, train_epochs, polish_epochs, batch_law, batch_size, alpha0):
    """Apply the existing batch/step laws at the training budget, dropping each pass's tail."""
    batch_law, _ = _balanced_batch_law(batch_law)
    batch, alpha0 = _resolve_recipe(n, k, train_epochs, batch_law, batch_size, alpha0)
    steps_per_pass = n // batch
    return dict(
        batch_size=batch, alpha0=alpha0, steps_per_pass=steps_per_pass,
        pass_rows=steps_per_pass * batch,
        train_steps=train_epochs * steps_per_pass,
        polish_steps=polish_epochs * steps_per_pass)


def _balanced_run_recipe(model, n):
    batch_law, reason = _balanced_batch_law(model.batch_law)
    plan = resolve_balanced_recipe(
        n, model.k, model.train_epochs, model.polish_epochs, batch_law,
        model.batch_size, model.alpha0)
    if max(plan["batch_size"], plan["pass_rows"]) > 2**53:
        raise ValueError("balanced FP64 raw/epoch counts require batch and pass rows <= 2**53; got B=%d, pass=%d" %
                         (plan["batch_size"], plan["pass_rows"]))
    if plan["steps_per_pass"] < 1:
        raise ValueError("the batch (%d rows) exceeds the %d training rows"
                         % (plan["batch_size"], n))
    return dict(
        name="balanced_v1",
        batch_law=None if model.batch_size is not None else batch_law,
        batch_law_requested=model.batch_law,
        batch_law_reason=reason if model.batch_size is None else "requested",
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
        balance="exact_band" if model.lower_factor == model.upper_factor == 1 else "size_band",
        lower_factor=model.lower_factor,
        upper_factor=model.upper_factor,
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


def _check_balanced_batch(model, rows):
    if model._failed:
        raise RuntimeError("create a new object after execution failure")
    if model.recipe is None or model._centroids is None:
        raise RuntimeError("step_batch requires a running model initialized by begin")
    if model._epoch >= len(model.recipe["epoch_rows"]):
        raise RuntimeError("all prescribed epochs are complete; finalize the model")
    if model._epoch_rows >= model.recipe["epoch_rows"][model._epoch]:
        raise RuntimeError("call end_epoch before supplying another batch")
    completed_rows = sum(model.recipe["epoch_rows"][:model._epoch]) + model._epoch_rows
    if model._step * model.recipe["batch_size"] != completed_rows:
        raise RuntimeError("step_batch requires complete row accounting for preceding epochs")
    expected = model._local_batch_size()
    if rows != expected:
        raise ValueError("step_batch requires exactly %d rows; partial batches are dropped" %
                         expected)


def _check_balanced_epoch(model):
    if model._failed or model.recipe is None or model._centroids is None:
        raise RuntimeError("end_epoch requires a running model")
    if model._epoch >= len(model.recipe["epoch_rows"]):
        raise RuntimeError("all prescribed epochs are already complete")
    if model._epoch_rows != model.recipe["epoch_rows"][model._epoch]:
        raise ValueError("end_epoch requires the complete recipe pass")
