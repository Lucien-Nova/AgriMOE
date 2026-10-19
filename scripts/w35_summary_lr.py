"""Single-variable learning-rate control for the shared W25 summary adapter."""

from __future__ import annotations

import copy
import hashlib

from scripts import w35_equal_exposure as exposure
from scripts import w35_lr_control as learning_rate

ARMS = ("summary_lr_2e5_control", "summary_lr_2e6")
ACCUMULATION = {arm: 4 for arm in ARMS}
CHECK_EXPOSURES = exposure.CHECK_EXPOSURES
EXPOSURE_CAP = exposure.EXPOSURE_CAP
ROLES = tuple(learning_rate.ORIGINAL)
CONTROL_RATES = dict(learning_rate.ORIGINAL)
LOW_SUMMARY_RATES = {**CONTROL_RATES, "w25_summary_adapter": 2e-6}
CLIPPING = {
    "policy": "global_l2_1_both_arms",
    "global_max_norm": 1.0,
    "threshold_source": "unchanged_parent_training_contract",
}


def argv_sha256(argv) -> str:
    if not isinstance(argv, (list, tuple)) or any(not isinstance(value, str) for value in argv):
        raise ValueError("argv must be a sequence of strings")
    return hashlib.sha256("\0".join(argv).encode()).hexdigest()


def resource_readiness(
    config: dict,
    free_mib: int,
    processes: list[dict],
    own_pid: int | None = None,
    starting: bool = True,
) -> dict:
    """Admit only this process and one exactly bound pre-existing GPU2 cotenant."""

    if own_pid is not None and (type(own_pid) is not int or own_pid <= 0):
        raise ValueError("Own PID must be a positive integer")
    allowed = config["allowed_cotenant"]
    unknown = []
    active = []
    for row in processes:
        pid = row["pid"]
        active.append(pid)
        if type(pid) is int and pid == own_pid:
            continue
        argv = row["argv"]
        known = (
            type(pid) is int
            and type(allowed["pid"]) is int
            and pid == allowed["pid"]
            and row["start_ticks"] is not None
            and str(row["start_ticks"]) == str(allowed["start_ticks"])
            and isinstance(argv, (list, tuple))
            and allowed["script"] in argv
            and argv_sha256(argv) == allowed["argv_sha256"]
        )
        if not known:
            unknown.append(pid)
    minimum = config["minimum_free_mib_at_launch" if starting else "minimum_free_mib_runtime"]
    return {
        "ready": not unknown and free_mib >= minimum,
        "free_mib": free_mib,
        "unknown_pids": unknown,
        "active_pids": active,
    }


def phase_for_arm(phase: dict[str, object], arm: str) -> dict[str, object]:
    """Return an independent phase while changing only the summary-adapter LR."""

    # Reuse the established validator for the complete role inventory and source rates.
    validated = learning_rate.phase_for_arm(phase, "original_adapter_lr")
    if arm not in ARMS:
        raise ValueError("Unregistered summary-LR arm")
    result = copy.deepcopy(validated)
    result["learning_rates"] = dict(CONTROL_RATES if arm == ARMS[0] else LOW_SUMMARY_RATES)
    return result


def paired_train_pack(pack: dict[str, object], source_sha: str, config_sha: str):
    """Bind both arms to the exact same format-aligned Train objects."""

    if pack["config_sha256"] != source_sha:
        raise ValueError("Source Train-pack registration changed")
    records = pack["arms"]["format_aligned"]
    return {
        "config_sha256": config_sha,
        "context": pack["context"],
        "arms": {arm: records for arm in ARMS},
    }


def exposure_schedule(ids: list[str], arm: str):
    if arm not in ARMS:
        raise ValueError("Unregistered summary-LR arm")
    return exposure.exposure_schedule(ids, "accumulation_4")


def is_monitor_step(step: int, arm: str) -> bool:
    if arm not in ARMS:
        raise ValueError("Unregistered summary-LR arm")
    return exposure.is_monitor_step(step, "accumulation_4")


def common_exposure_snapshots(summaries: dict[str, dict[str, object]]) -> list[int]:
    if set(summaries) != set(ARMS):
        raise ValueError("Both fresh summary-LR arms are required")
    common = set(CHECK_EXPOSURES)
    for arm in ARMS:
        seen: set[int] = set()
        for entry in summaries[arm]["snapshots"]:
            step = entry["step"]
            sample_exposures = entry["exposures"]
            if (
                type(step) is not int
                or type(sample_exposures) is not int
                or step * ACCUMULATION[arm] != sample_exposures
                or sample_exposures not in (0, *CHECK_EXPOSURES)
                or sample_exposures in seen
            ):
                raise ValueError("Registered equal-exposure snapshots required")
            seen.add(sample_exposures)
        if not {0, 64} <= seen:
            raise ValueError("Both arms require parent and first boundary")
        common.intersection_update(seen)
    return sorted(common)


def clip_global(model, role_for_name, arm, torch):
    """Apply the unchanged global unit-L2 clip and return role-resolved evidence."""

    from scripts import w35_role_clip_v2 as geometry

    if arm not in ARMS:
        raise ValueError("Unregistered summary-LR arm")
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
        "caps": {role: None for role in ROLES},
        "coefficients": {role: coefficient for role in ROLES},
        "total_after": total_after,
        "any_clipped": coefficient < 1.0,
        "global_budget": 1.0,
        "missing_grad_tensors": {
            role: sum(parameter.grad is None for parameter in parameters)
            for role, parameters in groups.items()
        },
        "zero_grad_tensors": {
            role: sum(
                parameter.grad is not None and not bool(parameter.grad.count_nonzero())
                for parameter in parameters
            )
            for role, parameters in groups.items()
        },
    }
