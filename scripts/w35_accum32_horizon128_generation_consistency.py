"""Generation parent-consistency treatment at the fixed 128-exposure horizon."""

from __future__ import annotations

import torch

from scripts import w35_accum32_horizon128_generation_weight as source

ARMS = ("accumulation_32_horizon128_generation_consistency",)
ACCUMULATION = {ARMS[0]: 32}
EXPOSURE_CAP = source.EXPOSURE_CAP
CHECK_EXPOSURES = source.CHECK_EXPOSURES
CLIPPING = source.CLIPPING
SOURCE_MODE_WEIGHTS = dict(source.SOURCE_MODE_WEIGHTS)
MODE_WEIGHTS = dict(source.MODE_WEIGHTS)
DISTILLATION_TOP_K = 32
CONSISTENCY_WEIGHT = 1.0


def _registered(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError("Unregistered generation-consistency arm")


def phase_for_arm(source_phase: dict[str, object], arm: str) -> dict[str, object]:
    _registered(arm)
    return source.phase_for_arm(source_phase, source.ARMS[0])


def single_train_pack(pack: dict[str, object], source_sha: str, config_sha: str) -> dict:
    result = source.single_train_pack(pack, source_sha, config_sha)
    records = result["arms"][source.ARMS[0]]
    return {"config_sha256": config_sha, "context": result["context"], "arms": {ARMS[0]: records}}


def exposure_schedule(ordered_sample_ids, arm: str) -> dict:
    _registered(arm)
    return source.exposure_schedule(ordered_sample_ids, source.ARMS[0])


def is_monitor_step(step: int, arm: str) -> bool:
    _registered(arm)
    return source.is_monitor_step(step, source.ARMS[0])


def completed_exposure_snapshots(summaries: dict[str, dict[str, object]]) -> list[int]:
    if set(summaries) != set(ARMS):
        raise ValueError("Exactly one generation-consistency arm is required")
    return source.completed_exposure_snapshots({source.ARMS[0]: summaries[ARMS[0]]})


def clip_global(model, role_for_name, arm: str, torch_module):
    _registered(arm)
    total, audit = source.clip_global(model, role_for_name, source.ARMS[0], torch_module)
    return total, {**audit, "arm": arm}


def weighted_objective(*args, mode: str, parent_token_kl: torch.Tensor | None, **kwargs):
    """Add one registered parent-token KL term only for generation samples."""

    total, audit = source.weighted_objective(*args, mode=mode, **kwargs)
    if mode == "generation":
        if parent_token_kl is None or parent_token_kl.ndim != 0:
            raise ValueError("Generation requires one scalar parent-token KL")
        if not torch.isfinite(parent_token_kl) or float(parent_token_kl.detach()) < -1e-7:
            raise FloatingPointError("Invalid generation parent-token KL")
        contribution = CONSISTENCY_WEIGHT * parent_token_kl
    else:
        if parent_token_kl is not None:
            raise ValueError("Parent-token KL is generation-only")
        contribution = total * 0.0
    treated = total + contribution
    if not torch.isfinite(treated):
        raise FloatingPointError("Nonfinite consistency objective")
    return treated, {
        **audit,
        "parent_token_kl": float(contribution.detach()) / CONSISTENCY_WEIGHT,
        "parent_consistency_weight": CONSISTENCY_WEIGHT,
        "parent_consistency_contribution": float(contribution.detach()),
        "optimized_total_before_consistency": float(total.detach()),
        "optimized_total": float(treated.detach()),
    }


__all__ = [
    "ACCUMULATION",
    "ARMS",
    "CHECK_EXPOSURES",
    "CLIPPING",
    "CONSISTENCY_WEIGHT",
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
