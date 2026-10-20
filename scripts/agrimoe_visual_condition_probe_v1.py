"""Paired visual-condition measurement helper, not a GPU launcher or training runner.

The caller owns asset authorization, operation counters, no-grad/autocast, provenance,
and immutable output sealing. This module never loads assets, writes outputs or
claims that removing a prefix disables all image-dependent decoder paths.
"""
from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from contextlib import AbstractContextManager
from numbers import Real
from typing import Protocol

CONDITIONS = ("correct", "correct_replay", "zero_visual", "wrong_visual", "no_prefix")
Rows = list[dict[str, list[list[float]]]]


class PrefixBridge(Protocol):
    _suppress_visual_prefix: bool

    def without_visual_prefix(self) -> AbstractContextManager[None]: ...


def _scalar(value: object, label: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{label} must be a finite nonnegative number")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{label} must be a finite nonnegative number") from None
    if not math.isfinite(number) or number < 0:
        raise ValueError(f"{label} must be a finite nonnegative number")
    return number


def normalize_rows(value: object) -> Rows:
    """Validate and copy exactly two 2x2 source-pair crop-NLL matrices."""
    if not isinstance(value, list) or len(value) != 2:
        raise ValueError("Exactly two pair rows required")
    normalized = []
    for row in value:
        if not isinstance(row, dict) or set(row) != {"matrix"}:
            raise ValueError("Pair row must contain only a matrix")
        matrix = row["matrix"]
        if not isinstance(matrix, list) or len(matrix) != 2:
            raise ValueError("Each pair matrix must be 2x2")
        copied = []
        for cells in matrix:
            if not isinstance(cells, list) or len(cells) != 2:
                raise ValueError("Each pair matrix must be 2x2")
            copied.append([_scalar(cell, "Crop NLL") for cell in cells])
        normalized.append({"matrix": copied})
    return normalized


def _verify_replay(correct: Rows, replay: Rows, atol: float, rtol: float) -> None:
    for before_row, replay_row in zip(correct, replay):
        for before_cells, replay_cells in zip(before_row["matrix"], replay_row["matrix"]):
            for expected, observed in zip(before_cells, replay_cells):
                tolerance = atol + rtol * abs(expected)
                if not math.isfinite(tolerance):
                    raise ValueError("Replay tolerance overflow")
                if abs(observed - expected) > tolerance:
                    raise ValueError("Correct-image replay differs at a matrix cell")


def summarize_conditions(
    measurements: Mapping[str, object], *, atol: float = 1e-5, rtol: float = 1e-5,
) -> dict:
    """Independently recompute descriptive differences; never a promotion gate."""
    atol, rtol = _scalar(atol, "Replay atol"), _scalar(rtol, "Replay rtol")
    if not isinstance(measurements, Mapping) or set(measurements) != set(CONDITIONS):
        raise ValueError("The five fixed condition measurements are required")
    values = {name: normalize_rows(measurements[name]) for name in CONDITIONS}
    _verify_replay(values["correct"], values["correct_replay"], atol, rtol)
    pair_means = {
        name: [math.fsum((row["matrix"][0][0] / 2, row["matrix"][1][1] / 2)) for row in rows]
        for name, rows in values.items()
    }
    means = {name: math.fsum(value / 2 for value in pairs) for name, pairs in pair_means.items()}
    alternatives = ("zero_visual", "wrong_visual", "no_prefix")
    return {
        "mean_crop_ce": means,
        "per_pair_crop_ce": pair_means,
        "alternative_minus_correct": {
            name: means[name] - means["correct"] for name in alternatives
        },
        "per_pair_alternative_minus_correct": {
            name: [a - b for a, b in zip(pair_means[name], pair_means["correct"])]
            for name in alternatives
        },
        "difference_sign": "positive means correct-image crop NLL is lower",
        "no_prefix_interpretation": "prefix_ablation_only; not model-wide text-only",
        "independent_confirmation": False,
        "promote": False,
        "claim_sota": False,
    }


def collect_conditions(
    model: PrefixBridge,
    evaluate: Callable[[str], object],
    *,
    atol: float = 1e-5,
    rtol: float = 1e-5,
) -> dict:
    """Measure one parent state; no training, checkpoint choice or implicit retries.

    ``evaluate`` must measure the same registered paired samples and return CPU
    JSON-compatible matrices. It receives only the existing view names; replay
    and no-prefix both use ``correct`` views. The no-prefix context is scoped
    to exactly one callback. All results are copied before the next callback.
    """
    atol, rtol = _scalar(atol, "Replay atol"), _scalar(rtol, "Replay rtol")
    if getattr(model, "_suppress_visual_prefix", None) is not False:
        raise ValueError("Start with visual prefix suppression explicitly disabled")
    if not callable(getattr(model, "without_visual_prefix", None)):
        raise ValueError("Bridge lacks the registered no-prefix context")
    channel_names = ("decoder_visual_summary_adapter", "decoder_expert_feature_adapter",
                     "moe_controller")
    initial_channels = tuple(getattr(model, name, None) for name in channel_names)
    measurements = {}
    try:
        for name in CONDITIONS:
            if model._suppress_visual_prefix is not False:
                raise ValueError("Unexpected prefix suppression state between conditions")
            view = "correct" if name in ("correct_replay", "no_prefix") else name
            if name == "no_prefix":
                with model.without_visual_prefix():
                    if model._suppress_visual_prefix is not True:
                        raise ValueError("No-prefix context did not suppress the prefix")
                    measurements[name] = normalize_rows(evaluate(view))
                    if model._suppress_visual_prefix is not True:
                        raise ValueError("Evaluator changed prefix suppression state")
            else:
                measurements[name] = normalize_rows(evaluate(view))
            if model._suppress_visual_prefix is not False:
                raise ValueError("Evaluator changed prefix suppression state")
            if any(getattr(model, channel, None) is not initial
                   for channel, initial in zip(channel_names, initial_channels)):
                raise ValueError("Evaluator changed a visual side-channel object")
            if name == "correct_replay":
                _verify_replay(measurements["correct"], measurements[name], atol, rtol)
    finally:
        model._suppress_visual_prefix = False
    return {
        "measurement_order": list(CONDITIONS),
        "callback_calls": len(CONDITIONS),
        "measurements": measurements,
        "summary": summarize_conditions(measurements, atol=atol, rtol=rtol),
        "visual_side_channels": {
            "decoder_visual_summary_adapter_present":
                getattr(model, "decoder_visual_summary_adapter", None) is not None,
            "decoder_expert_feature_adapter_present":
                getattr(model, "decoder_expert_feature_adapter", None) is not None,
            "moe_controller_present": getattr(model, "moe_controller", None) is not None,
            "model_wide_text_only_verified": False,
        },
    }
