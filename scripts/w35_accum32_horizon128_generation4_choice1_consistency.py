"""Generation-4/choice-1 parent consistency at the fixed 128-exposure horizon."""

from __future__ import annotations

import torch

from scripts import w35_accum32_horizon128_generation_consistency as source
from scripts import w35_accum32_horizon128_generation_weight as objective

ARMS = ("accumulation_32_horizon128_generation4_choice1_consistency",)
ACCUMULATION = {ARMS[0]: 32}
EXPOSURE_CAP = source.EXPOSURE_CAP
CHECK_EXPOSURES = source.CHECK_EXPOSURES
CLIPPING = source.CLIPPING
SOURCE_MODE_WEIGHTS = dict(source.SOURCE_MODE_WEIGHTS)
MODE_WEIGHTS = dict(source.MODE_WEIGHTS)
DISTILLATION_TOP_K = source.DISTILLATION_TOP_K
CONSISTENCY_WEIGHTS = {"generation": 4.0, "choice": 1.0}
CONSISTENCY_MODES = frozenset(CONSISTENCY_WEIGHTS)


def _registered(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError("Unregistered generation-4/choice-1 consistency arm")


def phase_for_arm(source_phase: dict[str, object], arm: str) -> dict[str, object]:
    _registered(arm)
    return source.phase_for_arm(source_phase, source.ARMS[0])


def single_train_pack(pack: dict[str, object], source_sha: str, config_sha: str) -> dict:
    result = source.single_train_pack(pack, source_sha, config_sha)
    records = result["arms"][source.ARMS[0]]
    return {
        "config_sha256": config_sha,
        "context": result["context"],
        "arms": {ARMS[0]: records},
    }


def exposure_schedule(ordered_sample_ids, arm: str) -> dict:
    _registered(arm)
    return source.exposure_schedule(ordered_sample_ids, source.ARMS[0])


def is_monitor_step(step: int, arm: str) -> bool:
    _registered(arm)
    return source.is_monitor_step(step, source.ARMS[0])


def completed_exposure_snapshots(summaries: dict[str, dict[str, object]]) -> list[int]:
    if set(summaries) != set(ARMS):
        raise ValueError("Exactly one generation-4/choice-1 consistency arm is required")
    return source.completed_exposure_snapshots({source.ARMS[0]: summaries[ARMS[0]]})


def clip_global(model, role_for_name, arm: str, torch_module):
    _registered(arm)
    total, audit = source.clip_global(model, role_for_name, source.ARMS[0], torch_module)
    return total, {**audit, "arm": arm}


def weighted_objective(*args, mode: str, parent_token_kl: torch.Tensor | None, **kwargs):
    """Apply the registered mode-specific frozen-parent token KL."""

    total, audit = objective.weighted_objective(*args, mode=mode, **kwargs)
    if mode in CONSISTENCY_MODES:
        if parent_token_kl is None or parent_token_kl.ndim != 0:
            raise ValueError(f"{mode} requires one scalar parent-token KL")
        if not torch.isfinite(parent_token_kl) or float(parent_token_kl.detach()) < -1e-7:
            raise FloatingPointError(f"Invalid {mode} parent-token KL")
        weight = CONSISTENCY_WEIGHTS[mode]
        contribution = weight * parent_token_kl
    else:
        if parent_token_kl is not None:
            raise ValueError("Parent-token KL is restricted to generation and choice")
        weight = 0.0
        contribution = total * 0.0
    treated = total + contribution
    if not torch.isfinite(treated):
        raise FloatingPointError("Nonfinite generation-4/choice-1 consistency objective")
    return treated, {
        **audit,
        "parent_token_kl": (
            float(parent_token_kl.detach()) if parent_token_kl is not None else 0.0
        ),
        "parent_consistency_weight": weight,
        "parent_consistency_contribution": float(contribution.detach()),
        "parent_consistency_enabled_modes": sorted(CONSISTENCY_MODES),
        "parent_consistency_weights": dict(CONSISTENCY_WEIGHTS),
        "optimized_total_before_consistency": float(total.detach()),
        "optimized_total": float(treated.detach()),
    }


__all__ = [
    "ACCUMULATION",
    "ARMS",
    "CHECK_EXPOSURES",
    "CLIPPING",
    "CONSISTENCY_MODES",
    "CONSISTENCY_WEIGHTS",
    "DISTILLATION_TOP_K",
    "EXPOSURE_CAP",
    "MODE_WEIGHTS",
    "SOURCE_MODE_WEIGHTS",
    "clip_global",
    "completed_exposure_snapshots",
    "exposure_schedule",
    "is_monitor_step",
    "phase_for_arm",
    "single_train_pack",
    "weighted_objective",
]
