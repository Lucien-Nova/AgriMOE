"""Single-variable generation-weight treatment for the horizon-128 arm."""

from __future__ import annotations

from scripts import w35_accum32_horizon128 as source
from scripts import w35_training_alignment as objective

ARMS = ("accumulation_32_horizon128_generation_weight",)
ACCUMULATION = {ARMS[0]: 32}
EXPOSURE_CAP = source.EXPOSURE_CAP
CHECK_EXPOSURES = source.CHECK_EXPOSURES
CLIPPING = source.CLIPPING
SOURCE_MODE_WEIGHTS = dict(objective.MODE_WEIGHTS)
MODE_WEIGHTS = {**SOURCE_MODE_WEIGHTS, "generation": 1.5}


def _registered(arm: str) -> None:
    if arm not in ARMS:
        raise ValueError("Unregistered generation-weight arm")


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
        raise ValueError("Exactly one generation-weight arm is required")
    return source.completed_exposure_snapshots({source.ARMS[0]: summaries[ARMS[0]]})


def clip_global(model, role_for_name, arm: str, torch):
    _registered(arm)
    total, audit = source.clip_global(model, role_for_name, source.ARMS[0], torch)
    return total, {**audit, "arm": arm}


def weighted_objective(*args, mode: str, **kwargs):
    """Preserve the source objective and change only its public mode multiplier."""
    if mode not in MODE_WEIGHTS:
        raise ValueError("Missing registered answer mode")
    total, audit = objective.weighted_objective(*args, mode=mode, **kwargs)
    multiplier = MODE_WEIGHTS[mode] / SOURCE_MODE_WEIGHTS[mode]
    treated = total * multiplier
    audit = {
        **audit,
        "source_mode_weight": SOURCE_MODE_WEIGHTS[mode],
        "mode_weight": MODE_WEIGHTS[mode],
        "optimized_total": float(treated.detach()),
    }
    return treated, audit


__all__ = [
    "ACCUMULATION",
    "ARMS",
    "CHECK_EXPOSURES",
    "CLIPPING",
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
