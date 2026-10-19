"""Pure contracts for the registered equal-exposure accumulation comparison."""

from __future__ import annotations

from collections.abc import Sequence as _Sequence

from scripts import w35_lr_control as _lr_control

ARMS = ("accumulation_4", "accumulation_32")
ACCUMULATION = {ARMS[0]: 4, ARMS[1]: 32}
EXPOSURE_CAP = 320
CHECK_EXPOSURES = (64, 128, 192, 256, 320)


def phase_for_profile(source_phase: dict, arm: str) -> dict:
    """Give both profiles independent copies of the registered low-LR phase."""
    if arm not in ARMS:
        raise ValueError("Unregistered equal-exposure arm")
    return _lr_control.phase_for_arm(source_phase, "original_adapter_lr")


def paired_pack(pack: dict, source_sha: str, config_sha: str) -> dict:
    """Bind the registered format-aligned payload and context without copying them."""
    if pack["config_sha256"] != source_sha:
        raise ValueError("Source Train-pack registration changed")
    source = pack["arms"]["format_aligned"]
    return {
        "config_sha256": config_sha,
        "context": pack["context"],
        "arms": {arm: source for arm in ARMS},
    }


def exposure_schedule(ordered_sample_ids: _Sequence[str], arm: str) -> dict:
    """Preserve the complete sample plan while converting exposures to updates."""
    if arm not in ARMS:
        raise ValueError("Unregistered equal-exposure arm")
    if (
        not isinstance(ordered_sample_ids, _Sequence)
        or isinstance(ordered_sample_ids, (str, bytes))
        or len(ordered_sample_ids) != EXPOSURE_CAP
        or any(
            not isinstance(sample_id, str) or not sample_id.strip()
            for sample_id in ordered_sample_ids
        )
    ):
        raise ValueError("Sample plan must contain exactly 320 nonempty string IDs in order")
    if len(set(ordered_sample_ids)) != EXPOSURE_CAP:
        raise ValueError("Sample plan IDs must be unique")
    accumulation = ACCUMULATION[arm]
    return {
        "accumulation": accumulation,
        "optimizer_update_budget": EXPOSURE_CAP // accumulation,
        "ordered_sample_ids": list(ordered_sample_ids),
        "checkpoints": [
            {"exposures": exposures, "step": exposures // accumulation}
            for exposures in CHECK_EXPOSURES
        ],
    }


def is_monitor_step(step: int, arm: str) -> bool:
    """Recognize exposure checkpoints only within the positive update budget."""
    if arm not in ARMS:
        raise ValueError("Unregistered equal-exposure arm")
    accumulation = ACCUMULATION[arm]
    if type(step) is not int or not 1 <= step <= EXPOSURE_CAP // accumulation:
        raise ValueError("Monitor step must be a positive integer within the update budget")
    return step * accumulation in CHECK_EXPOSURES


def common_exposure_snapshots(summaries: dict) -> list[int]:
    """Return actual shared nonzero exposure boundaries, independent of metrics."""
    if not isinstance(summaries, dict) or set(summaries) != set(ARMS):
        raise ValueError("Summaries must contain exactly both registered equal-exposure arms")
    common = set(CHECK_EXPOSURES)
    for arm in ARMS:
        summary = summaries[arm]
        if not isinstance(summary, dict) or not isinstance(summary.get("snapshots"), list):
            raise ValueError("Each arm must provide a snapshot list")
        seen = set()
        for snapshot in summary["snapshots"]:
            if not isinstance(snapshot, dict):
                raise ValueError("Each snapshot must contain exposures and step")
            exposures, step = snapshot.get("exposures"), snapshot.get("step")
            if (
                type(exposures) is not int
                or type(step) is not int
                or exposures not in (0, *CHECK_EXPOSURES)
                or step * ACCUMULATION[arm] != exposures
            ):
                raise ValueError("Snapshot step and exposures must match a registered boundary")
            if exposures in seen:
                raise ValueError("Duplicate snapshot exposure")
            seen.add(exposures)
        if not {0, CHECK_EXPOSURES[0]}.issubset(seen):
            raise ValueError("Each arm requires snapshots at exposures 0 and 64")
        common.intersection_update(seen)
    return sorted(common)


def resource_readiness(
    config: dict,
    free_mib: int,
    processes: list[dict],
    own_pid: int | None = None,
    starting: bool = True,
) -> dict:
    """Check memory and the exact registered cotenant identity without querying hardware."""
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
        is_known = (
            type(pid) is int
            and type(allowed["pid"]) is int
            and pid > 0
            and pid == allowed["pid"]
            and row["start_ticks"] is not None
            and str(row["start_ticks"]) == str(allowed["start_ticks"])
            and isinstance(argv, (list, tuple))
            and allowed["script"] in argv
            and any(
                argv[index] == "--job" and argv[index + 1] == allowed["job"]
                for index in range(len(argv) - 1)
            )
        )
        if not is_known:
            unknown.append(pid)
    minimum = config[
        "minimum_free_mib_at_launch" if starting else "minimum_free_mib_runtime"
    ]
    return {
        "ready": not unknown and free_mib >= minimum,
        "free_mib": free_mib,
        "unknown_pids": unknown,
        "active_pids": active,
    }
