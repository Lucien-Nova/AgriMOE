"""Pure validation and case registration for fixed equal-exposure snapshots."""

from __future__ import annotations

import re
from pathlib import Path

from scripts import w35_equal_exposure as _control


def build_output_cases(training: dict, train_sha: str, output_path: Path) -> list[dict]:
    """Register the parent and every shared exposure without consulting metrics."""
    if (
        not isinstance(training, dict)
        or training.get("status") != "TRAIN_EQUAL_EXPOSURE_CONTROLLED_COMPLETED"
    ):
        raise ValueError("Training must have completed the registered equal-exposure control")
    if not isinstance(train_sha, str) or training.get("config_sha256") != train_sha:
        raise ValueError("Training config registration changed")
    for name in ("development_forwards", "test_forwards"):
        if type(training.get(name)) is not int or training[name] != 0:
            raise ValueError(f"{name} must be integer zero")
    if training.get("automatic_model_replacement") is not False:
        raise ValueError("Automatic model replacement must be false")

    summaries = training.get("arms")
    common = _control.common_exposure_snapshots(summaries)
    declared = training.get("common_exposures")
    if (
        not isinstance(declared, list)
        or any(type(exposure) is not int for exposure in declared)
        or declared != common
    ):
        raise ValueError("Declared common exposures differ from actual shared snapshots")
    snapshots = {}
    for arm in _control.ARMS:
        checks = summaries[arm].get("checks")
        if not isinstance(checks, dict) or any(
            checks.get(name) is not True
            for name in ("frozen_parameters_unchanged", "persistent_buffers_unchanged")
        ):
            raise ValueError(f"{arm} must preserve frozen parameters and persistent buffers")
        snapshots[arm] = {row["exposures"]: row for row in summaries[arm]["snapshots"]}

    cases = [
        {
            "name": "parent",
            "arm": None,
            "sample_exposures": 0,
            "optimizer_updates": 0,
            "delta": None,
        }
    ]
    for exposure in common:
        for arm in _control.ARMS:
            step = exposure // _control.ACCUMULATION[arm]
            path = str((output_path / f"{arm}_step_{step:04d}_delta.pt").resolve())
            snapshot = snapshots[arm][exposure]
            if snapshot.get("path") != path:
                raise ValueError("Snapshot path differs from the fixed arm/update registration")
            snapshot_sha = snapshot.get("sha256")
            if (
                not isinstance(snapshot_sha, str)
                or re.fullmatch(r"[0-9a-f]{64}", snapshot_sha) is None
            ):
                raise ValueError("Snapshot SHA256 must contain exactly 64 lowercase hex characters")
            cases.append(
                {
                    "name": f"{arm}_exposure_{exposure:04d}",
                    "arm": arm,
                    "sample_exposures": exposure,
                    "optimizer_updates": step,
                    "delta": {"path": path, "sha256": snapshot_sha},
                }
            )
    return cases


def validate_snapshot_header(
    payload: dict,
    *,
    arm: str,
    step: int,
    exposures: int,
    train_sha: str,
    parent: dict,
) -> None:
    """Validate snapshot identity and scope; tensor validation belongs to the caller."""
    if arm not in _control.ARMS:
        raise ValueError("Unregistered equal-exposure arm")
    if (
        type(step) is not int
        or type(exposures) is not int
        or exposures not in (0, *_control.CHECK_EXPOSURES)
        or step * _control.ACCUMULATION[arm] != exposures
    ):
        raise ValueError("Expected step and exposures must match a registered boundary")
    if not isinstance(payload, dict):
        raise ValueError("Snapshot payload must be a dict")
    for name, expected in (
        ("format_version", 1),
        ("optimizer_updates", step),
        ("sample_exposures", exposures),
    ):
        if type(payload.get(name)) is not int or payload[name] != expected:
            raise ValueError(f"Snapshot {name} differs from the registered integer value")
    if not isinstance(train_sha, str) or payload.get("config_sha256") != train_sha:
        raise ValueError("Snapshot config registration changed")
    if (
        type(parent) is not dict
        or type(payload.get("parent")) is not dict
        or payload["parent"] != parent
    ):
        raise ValueError("Snapshot parent registration changed")
    if payload.get("arm") != arm:
        raise ValueError("Snapshot arm differs from the registered arm")
    if payload.get("scope") != "Train-only equal-exposure diagnostic; not deployable":
        raise ValueError("Snapshot scope differs from the fixed equal-exposure diagnostic")
    state = payload.get("model_state")
    if not isinstance(state, dict) or not state:
        raise ValueError("Snapshot model_state must be a nonempty dict")
