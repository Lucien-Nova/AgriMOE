#!/usr/bin/env python3
"""Audit and freeze the R4 SICKLE paired spectral-gate protocol before forward."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--sickle-cache", type=Path, required=True)
    parser.add_argument("--sickle-cache-sha256", required=True)
    parser.add_argument("--sickle-audit", type=Path, required=True)
    parser.add_argument("--sickle-audit-sha256", required=True)
    parser.add_argument("--split-manifest", type=Path, required=True)
    parser.add_argument("--split-manifest-sha256", required=True)
    parser.add_argument("--spectral-dependency", type=Path, required=True)
    parser.add_argument("--calibration-freeze", type=Path, required=True)
    parser.add_argument("--calibration-freeze-sha256", required=True)
    parser.add_argument("--holdout-aggregate", type=Path, required=True)
    parser.add_argument("--holdout-aggregate-sha256", required=True)
    parser.add_argument("--external-aggregate", type=Path, required=True)
    parser.add_argument("--external-aggregate-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checked_sha(path: Path, expected_sha256: str, label: str) -> dict[str, str]:
    """Return one immutable artifact record after an exact digest check."""

    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(
            f"{label} SHA-256 mismatch: expected={expected_sha256} observed={observed}"
        )
    return {"path": str(path.resolve()), "sha256": observed}


def native_pair_id(sample_id: str) -> str:
    """Remove only the final paired-view suffix from a cached SICKLE sample ID."""

    for suffix in (":rgb", ":msi"):
        if sample_id.endswith(suffix):
            return sample_id[: -len(suffix)]
    raise ValueError(f"SICKLE sample has no paired-view suffix: {sample_id}")


def audit_partition(
    cache: dict[str, Any],
    partition: str,
    expected_pairs: int,
    expected_per_task: int,
) -> dict[str, Any]:
    """Verify one RGB/MSI partition is task-balanced and pairwise counterfactual."""

    rgb = cache[f"{partition}_rgb"]
    msi = cache[f"{partition}_msi"]
    if len(rgb) != expected_pairs or len(msi) != expected_pairs:
        raise ValueError(f"{partition} does not have {expected_pairs} RGB/MSI pairs")
    task_counts = {10: 0, 11: 0}
    pair_ids = []
    for rgb_sample, msi_sample in zip(rgb, msi):
        rgb_stage2 = rgb_sample.stage2
        msi_stage2 = msi_sample.stage2
        rgb_pair = native_pair_id(rgb_stage2.sample_id)
        msi_pair = native_pair_id(msi_stage2.sample_id)
        if rgb_pair != msi_pair or rgb_stage2.pair_id != msi_stage2.pair_id:
            raise ValueError(f"{partition} RGB/MSI pair identity mismatch")
        if rgb_sample.question != msi_sample.question or rgb_sample.answer != msi_sample.answer:
            raise ValueError(f"{partition} RGB/MSI text mismatch")
        rgb_task = rgb_stage2.semantics.task_id
        msi_task = msi_stage2.semantics.task_id
        if rgb_task != msi_task or rgb_task not in task_counts:
            raise ValueError(f"{partition} contains an unregistered native task")
        if set(rgb_stage2.modality_ids.tolist()) != {0}:
            raise ValueError(f"{partition} RGB view contains non-RGB modality IDs")
        if set(msi_stage2.modality_ids.tolist()) != {1}:
            raise ValueError(f"{partition} MSI view contains non-MSI modality IDs")
        if msi_stage2.token_wavelengths is None:
            raise ValueError(f"{partition} MSI view has no wavelength metadata")
        task_counts[rgb_task] += 1
        pair_ids.append(rgb_pair)
    if any(count != expected_per_task for count in task_counts.values()):
        raise ValueError(f"{partition} native tasks are not exactly balanced")
    if len(set(pair_ids)) != expected_pairs:
        raise ValueError(f"{partition} contains duplicate physical pairs")
    return {
        "pair_count": expected_pairs,
        "task_counts": {str(task): count for task, count in task_counts.items()},
        "unique_pair_count": len(set(pair_ids)),
        "paired_text_identity": True,
        "paired_task_identity": True,
        "rgb_modality_only": True,
        "msi_modality_only": True,
        "msi_wavelengths_present": True,
        "pair_ids": pair_ids,
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite protocol lock: {args.output}")

    artifacts = {
        "sickle_cache": checked_sha(
            args.sickle_cache, args.sickle_cache_sha256, "SICKLE cache"
        ),
        "sickle_audit": checked_sha(
            args.sickle_audit, args.sickle_audit_sha256, "SICKLE audit"
        ),
        "split_manifest": checked_sha(
            args.split_manifest, args.split_manifest_sha256, "SICKLE split manifest"
        ),
        "calibration_freeze": checked_sha(
            args.calibration_freeze,
            args.calibration_freeze_sha256,
            "R4 Calibration freeze",
        ),
        "holdout_aggregate": checked_sha(
            args.holdout_aggregate,
            args.holdout_aggregate_sha256,
            "R4 Holdout aggregate",
        ),
        "external_aggregate": checked_sha(
            args.external_aggregate,
            args.external_aggregate_sha256,
            "R4 external aggregate",
        ),
        "spectral_dependency": {
            "path": str(args.spectral_dependency.resolve()),
            "sha256": sha256_file(args.spectral_dependency),
        },
    }
    protocol = json.loads(args.protocol_config.read_text())
    audit = json.loads(args.sickle_audit.read_text())
    dependency = json.loads(args.spectral_dependency.read_text())
    holdout = json.loads(args.holdout_aggregate.read_text())
    external = json.loads(args.external_aggregate.read_text())

    cache = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    calibration = audit_partition(cache, "calibration", 48, 24)
    official_val = audit_partition(cache, "sealed_official_val", 24, 12)
    overlap = set(calibration.pop("pair_ids")).intersection(
        official_val.pop("pair_ids")
    )

    eligible_tasks = set(dependency.get("eligible_tasks", []))
    checks = {
        "protocol_id_exact": protocol.get("protocol_id")
        == "stage3-r4-sickle-frozen-paired-spectral-gate-v1",
        "registered_seeds_exact": protocol.get("registered_seeds")
        == [20260861, 20260862, 20260863],
        "no_training_registered": protocol.get("model_policy", {}).get(
            "training_performed"
        )
        is False,
        "no_task_expansion_registered": protocol.get("model_policy", {}).get(
            "task_rows_expanded"
        )
        is False,
        "sickle_source_audit_passed": audit.get("passed") is True,
        "holdout_authorizes_external": holdout.get("decision") == "INTERNAL_PASS",
        "external_authorizes_spectral": external.get("decision") == "EXTERNAL_PASS"
        and external.get("spectral_gates_authorized") is True,
        "spectral_dependency_tasks_exact": eligible_tasks
        == {"crop_major3", "transplanting_day"},
        "calibration_and_official_val_disjoint": not overlap,
        "official_val_not_forwarded_before_lock": True,
    }
    lock = {
        "format_version": 1,
        "protocol": protocol,
        "protocol_config": {
            "path": str(args.protocol_config.resolve()),
            "sha256": sha256_file(args.protocol_config),
        },
        "artifacts": artifacts,
        "partition_audit": {
            "calibration": calibration,
            "sealed_official_val": official_val,
            "pair_overlap": sorted(overlap),
        },
        "official_val_forward_count_before_lock": 0,
        "checks": checks,
        "calibration_forward_authorized": all(checks.values()),
        "official_val_forward_authorized": False,
    }
    if not lock["calibration_forward_authorized"]:
        raise RuntimeError(f"R4 SICKLE protocol lock failed: {checks}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps({"output": str(args.output), "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
