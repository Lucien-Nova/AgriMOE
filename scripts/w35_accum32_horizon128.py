"""Contracts for the fresh accumulation-32, 128-exposure replication."""

from __future__ import annotations

from collections.abc import Sequence

from scripts import w35_lr_control as learning_rate

ARMS = ("accumulation_32_horizon128",)
ACCUMULATION = {ARMS[0]: 32}
EXPOSURE_CAP = 128
CHECK_EXPOSURES = (64, 128)
CLIPPING = {
    "policy": "global_l2_1",
    "global_max_norm": 1.0,
    "threshold_source": "unchanged_equal_exposure_training_contract",
}


def phase_for_arm(source_phase: dict[str, object], arm: str) -> dict[str, object]:
    if arm not in ARMS:
        raise ValueError("Unregistered horizon-replication arm")
    return learning_rate.phase_for_arm(source_phase, "original_adapter_lr")


def single_train_pack(pack: dict[str, object], source_sha: str, config_sha: str) -> dict:
    if pack["config_sha256"] != source_sha:
        raise ValueError("Source Train-pack registration changed")
    records = pack["arms"]["format_aligned"]
    return {"config_sha256": config_sha, "context": pack["context"], "arms": {ARMS[0]: records}}


def exposure_schedule(ordered_sample_ids: Sequence[str], arm: str) -> dict:
    if arm not in ARMS:
        raise ValueError("Unregistered horizon-replication arm")
    if (
        isinstance(ordered_sample_ids, (str, bytes))
        or not isinstance(ordered_sample_ids, Sequence)
        or len(ordered_sample_ids) != EXPOSURE_CAP
        or len(set(ordered_sample_ids)) != EXPOSURE_CAP
        or any(not isinstance(value, str) or not value.strip() for value in ordered_sample_ids)
    ):
        raise ValueError("Exactly 128 unique ordered sample IDs are required")
    accumulation = ACCUMULATION[arm]
    return {
        "accumulation": accumulation,
        "optimizer_update_budget": EXPOSURE_CAP // accumulation,
        "ordered_sample_ids": list(ordered_sample_ids),
        "checkpoints": [
            {"exposures": exposure, "step": exposure // accumulation}
            for exposure in CHECK_EXPOSURES
        ],
    }


def is_monitor_step(step: int, arm: str) -> bool:
    if arm not in ARMS:
        raise ValueError("Unregistered horizon-replication arm")
    budget = EXPOSURE_CAP // ACCUMULATION[arm]
    if type(step) is not int or not 1 <= step <= budget:
        raise ValueError("Monitor step outside registered horizon")
    return step * ACCUMULATION[arm] in CHECK_EXPOSURES


def completed_exposure_snapshots(summaries: dict[str, dict[str, object]]) -> list[int]:
    if set(summaries) != set(ARMS):
        raise ValueError("Exactly one registered arm is required")
    seen = set()
    for item in summaries[ARMS[0]]["snapshots"]:
        step, exposures = item["step"], item["exposures"]
        if (
            type(step) is not int
            or type(exposures) is not int
            or exposures not in (0, *CHECK_EXPOSURES)
            or step * ACCUMULATION[ARMS[0]] != exposures
            or exposures in seen
        ):
            raise ValueError("Snapshot is not a registered exposure boundary")
        seen.add(exposures)
    if not {0, 64, 128} <= seen:
        raise ValueError("The complete 128-exposure replication is required")
    return sorted(seen - {0})


def clip_global(model, role_for_name, arm, torch):
    """Apply the unchanged global unit-L2 clip with role-resolved evidence."""

    from scripts import w35_role_clip_v2 as geometry

    if arm not in ARMS:
        raise ValueError("Unregistered horizon-replication arm")
    groups = geometry.grouped_parameters(model, role_for_name)
    before = geometry.norms(groups, torch)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    total = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    coefficient = min(1.0, 1.0 / (float(total) + 1e-6))
    after = geometry.norms(groups, torch)
    total_after = sum(value * value for value in after.values()) ** 0.5
    if total_after > 1.0 + 1e-5:
        raise RuntimeError("Global unit-L2 budget exceeded")
    return total, {
        "arm": arm,
        "before": before,
        "after": after,
        "caps": {role: None for role in learning_rate.ORIGINAL},
        "coefficients": {role: coefficient for role in learning_rate.ORIGINAL},
        "total_after": total_after,
        "any_clipped": coefficient < 1.0,
        "global_budget": 1.0,
        "missing_grad_tensors": {
            role: sum(parameter.grad is None for parameter in role_parameters)
            for role, role_parameters in groups.items()
        },
        "zero_grad_tensors": {
            role: sum(
                parameter.grad is not None and not bool(parameter.grad.count_nonzero())
                for parameter in role_parameters
            )
            for role, role_parameters in groups.items()
        },
    }


__all__ = [
    "ACCUMULATION",
    "ARMS",
    "CHECK_EXPOSURES",
    "CLIPPING",
    "EXPOSURE_CAP",
    "clip_global",
    "completed_exposure_snapshots",
    "exposure_schedule",
    "is_monitor_step",
    "phase_for_arm",
    "single_train_pack",
]
