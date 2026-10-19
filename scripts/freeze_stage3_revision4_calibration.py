#!/usr/bin/env python3
"""Freeze the passed R4 Calibration evidence before any Holdout access."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import sha256_file

REGISTERED_SEEDS = (20260861, 20260862, 20260863)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-aggregate", type=Path, required=True)
    parser.add_argument("--seed-roots", type=Path, nargs=3, required=True)
    parser.add_argument("--baseline-root", type=Path, required=True)
    parser.add_argument("--manifest-lock", type=Path, required=True)
    parser.add_argument("--manifest-lock-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _verify_evidence(evidence: dict[str, Any]) -> None:
    """Fail closed if any file used by the Calibration decision has changed."""

    for raw_path, expected_sha256 in evidence.items():
        path = Path(raw_path)
        if not path.is_file() or sha256_file(path) != expected_sha256:
            raise ValueError(f"Calibration evidence drift: {path}")


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite Calibration freeze: {args.output}")
    if sha256_file(args.manifest_lock) != args.manifest_lock_sha256:
        raise ValueError("R4 manifest lock SHA-256 mismatch")

    aggregate = json.loads(args.calibration_aggregate.read_text())
    if (
        aggregate.get("decision") != "CALIBRATION_PASS"
        or aggregate.get("passed") is not True
        or aggregate.get("holdout_access_authorized") is not True
    ):
        raise ValueError("Holdout cannot be authorized by a failed Calibration report")
    _verify_evidence(aggregate["evidence"])

    frozen = aggregate.get("frozen_candidate_checkpoints", {})
    expected_seed_keys = {str(seed) for seed in REGISTERED_SEEDS}
    if set(frozen) != expected_seed_keys:
        raise ValueError("Calibration report does not freeze all registered Seeds")
    checkpoints = {}
    run_configs = {}
    for root in args.seed_roots:
        seed = int(root.name.removeprefix("seed_"))
        checkpoint = root / "checkpoint_trainable.pt"
        run_config = root / "run_config.json"
        if seed not in REGISTERED_SEEDS or sha256_file(checkpoint) != frozen[str(seed)]:
            raise ValueError(f"candidate checkpoint does not match Calibration: {root}")
        checkpoints[str(seed)] = {
            "path": str(checkpoint.resolve()),
            "sha256": frozen[str(seed)],
        }
        run_configs[str(seed)] = {
            "path": str(run_config.resolve()),
            "sha256": sha256_file(run_config),
        }
    if set(checkpoints) != expected_seed_keys:
        raise ValueError("Seed roots do not contain exactly the registered candidates")

    baseline_summary = args.baseline_root / "baseline_summary.json"
    baseline_generation = args.baseline_root / "generation_samples.json"
    document = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 post-Calibration candidate freeze",
        "decision": "CALIBRATION_PASS_CANDIDATES_FROZEN",
        "holdout_access_authorized": True,
        "calibration_aggregate": {
            "path": str(args.calibration_aggregate.resolve()),
            "sha256": sha256_file(args.calibration_aggregate),
        },
        "manifest_lock": {
            "path": str(args.manifest_lock.resolve()),
            "sha256": args.manifest_lock_sha256,
        },
        "candidate_checkpoints": checkpoints,
        "candidate_run_configs": run_configs,
        "baseline_evidence": {
            "summary": {
                "path": str(baseline_summary.resolve()),
                "sha256": sha256_file(baseline_summary),
            },
            "generations": {
                "path": str(baseline_generation.resolve()),
                "sha256": sha256_file(baseline_generation),
            },
        },
        "rules": {
            "candidate_selection_locked": True,
            "hyperparameter_tuning_forbidden": True,
            "holdout_evaluation_runs_per_model": 1,
            "holdout_may_not_select_seed": True,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(document, indent=2) + "\n")


if __name__ == "__main__":
    main()
