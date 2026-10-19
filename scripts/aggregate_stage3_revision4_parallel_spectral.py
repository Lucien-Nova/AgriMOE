#!/usr/bin/env python3
"""Aggregate three independent R4 spectral diagnostics without hiding failures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agrimoe.data.stage4_cache import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sickle-gate", type=Path, required=True)
    parser.add_argument("--sickle-gate-sha256", required=True)
    parser.add_argument("--bigearthnet-calibration", type=Path, required=True)
    parser.add_argument("--bigearthnet-calibration-sha256", required=True)
    parser.add_argument("--whu-hi-gate", type=Path, required=True)
    parser.add_argument("--whu-hi-gate-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checked_json(path: Path, expected_sha256: str, label: str) -> dict:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected_sha256}")
    return json.loads(path.read_text())


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite spectral aggregate: {args.output}")
    sickle = checked_json(
        args.sickle_gate, args.sickle_gate_sha256, "SICKLE formal gate"
    )
    bigearthnet = checked_json(
        args.bigearthnet_calibration,
        args.bigearthnet_calibration_sha256,
        "BigEarthNet Calibration gate",
    )
    whu_hi = checked_json(
        args.whu_hi_gate, args.whu_hi_gate_sha256, "WHU-Hi formal gate"
    )
    dataset_decisions = {
        "SICKLE": sickle.get("decision"),
        "BigEarthNet-S2": bigearthnet.get("decision"),
        "WHU-Hi-HongHu": whu_hi.get("decision"),
    }
    checks = {
        "sickle_failure_retained": dataset_decisions["SICKLE"] == "SICKLE_FAIL",
        "bigearthnet_calibration_failed_before_formal": dataset_decisions[
            "BigEarthNet-S2"
        ]
        == "BIGEARTHNET_S2_CALIBRATION_FAIL"
        and bigearthnet.get("formal_forward_authorized") is False,
        "whu_hi_formal_failure_retained": dataset_decisions["WHU-Hi-HongHu"]
        == "WHU_HI_HONGHU_FAIL",
        "all_three_reported_independently": len(dataset_decisions) == 3,
        "no_dataset_failure_overridden": all(
            str(decision).endswith("FAIL") for decision in dataset_decisions.values()
        ),
    }
    if not all(checks.values()):
        raise RuntimeError(f"parallel spectral aggregate audit failed: {checks}")
    output = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 parallel frozen spectral diagnostics",
        "artifacts": {
            "SICKLE": {
                "path": str(args.sickle_gate.resolve()),
                "sha256": args.sickle_gate_sha256,
            },
            "BigEarthNet-S2": {
                "path": str(args.bigearthnet_calibration.resolve()),
                "sha256": args.bigearthnet_calibration_sha256,
                "formal_forward_count": 0,
            },
            "WHU-Hi-HongHu": {
                "path": str(args.whu_hi_gate.resolve()),
                "sha256": args.whu_hi_gate_sha256,
                "formal_forward_count": 1,
            },
        },
        "dataset_decisions": dataset_decisions,
        "dataset_pass_count": 0,
        "dataset_fail_count": 3,
        "checks": checks,
        "decision": "R4_SPECTRAL_EXPERT_NOT_SUPPORTED",
        "revision5_spectral_training_authorized": True,
        "bigearthnet_formal_reserved_for_revision5": True,
        "sickle_and_whu_formal_forbidden_for_revision5_selection": True,
        "unified_final_model_training_started": False,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
