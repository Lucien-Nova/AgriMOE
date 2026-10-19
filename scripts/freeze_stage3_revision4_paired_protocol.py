#!/usr/bin/env python3
"""Freeze one independent paired RGB/spectral R4 diagnostic protocol."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file

REGISTERED_SEEDS = (20260861, 20260862, 20260863)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol-config", type=Path, required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--cache-audit-sha256", required=True)
    parser.add_argument("--r4-calibration-freeze", type=Path, required=True)
    parser.add_argument("--r4-calibration-freeze-sha256", required=True)
    parser.add_argument("--holdout-aggregate", type=Path, required=True)
    parser.add_argument("--holdout-aggregate-sha256", required=True)
    parser.add_argument("--external-aggregate", type=Path, required=True)
    parser.add_argument("--external-aggregate-sha256", required=True)
    parser.add_argument("--sickle-gate", type=Path, required=True)
    parser.add_argument("--sickle-gate-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def checked_sha(path: Path, expected: str, label: str) -> str:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return observed


def partition_audit(
    cache: dict[str, Any],
    protocol: dict[str, Any],
    partition: str,
) -> dict[str, Any]:
    """Verify exact task counts and counterfactual identity before R4 forward."""

    spectral_view = protocol["spectral_view"]
    rgb = list(cache[f"{partition}_rgb"])
    spectral = list(cache[f"{partition}_{spectral_view}"])
    rgb.sort(key=lambda sample: sample.stage2.pair_id or "")
    spectral.sort(key=lambda sample: sample.stage2.pair_id or "")
    task_definitions = protocol["tasks"][partition]
    expected_counts = {
        int(record["r4_task_id"]): int(record["pair_count"])
        for record in task_definitions.values()
    }
    observed_counts = Counter(sample.stage2.semantics.task_id for sample in rgb)
    spectral_modality_id = int(protocol["spectral_modality_id"])
    checks = {
        "paired_lengths_match": len(rgb) == len(spectral),
        "task_counts_exact": observed_counts == Counter(expected_counts),
        "unique_pair_ids": len({sample.stage2.pair_id for sample in rgb}) == len(rgb),
        "paired_text_task_identity": all(
            rgb_sample.stage2.pair_id == spectral_sample.stage2.pair_id
            and rgb_sample.question == spectral_sample.question
            and rgb_sample.answer == spectral_sample.answer
            and rgb_sample.stage2.semantics.task_id
            == spectral_sample.stage2.semantics.task_id
            and torch.equal(
                rgb_sample.stage2.text_embedding,
                spectral_sample.stage2.text_embedding,
            )
            for rgb_sample, spectral_sample in zip(rgb, spectral)
        ),
        "rgb_modality_only": all(
            bool((sample.stage2.modality_ids == 0).all()) for sample in rgb
        ),
        "spectral_modality_only": all(
            bool((sample.stage2.modality_ids == spectral_modality_id).all())
            for sample in spectral
        ),
        "spectral_wavelengths_present": all(
            int(torch.isfinite(sample.stage2.token_wavelengths).sum()) > 0
            for sample in spectral
        ),
    }
    return {
        "pair_count": len(rgb),
        "task_counts": {
            str(task_id): count for task_id, count in sorted(observed_counts.items())
        },
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite protocol lock: {args.output}")
    protocol = json.loads(args.protocol_config.read_text())
    if tuple(protocol.get("registered_seeds", ())) != REGISTERED_SEEDS:
        raise ValueError("paired spectral protocol has unexpected R4 Seeds")
    if protocol.get("model_policy", {}).get("training_performed") is not False:
        raise ValueError("paired spectral protocol must explicitly disable training")
    if protocol.get("independent_parallel_evidence") is not True:
        raise ValueError("protocol must preserve independent parallel evidence")

    checked = {
        "cache": checked_sha(args.cache, args.cache_sha256, "paired cache"),
        "cache_audit": checked_sha(
            args.cache_audit, args.cache_audit_sha256, "paired cache audit"
        ),
        "r4_calibration_freeze": checked_sha(
            args.r4_calibration_freeze,
            args.r4_calibration_freeze_sha256,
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
        "sickle_gate": checked_sha(
            args.sickle_gate, args.sickle_gate_sha256, "SICKLE gate"
        ),
    }
    cache_audit = json.loads(args.cache_audit.read_text())
    if cache_audit.get("cache_sha256") != args.cache_sha256:
        raise ValueError("cache audit references a different paired cache")
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    if cache.get("audit", {}).get("passed") is not True:
        raise ValueError("paired cache embedded audit did not pass")
    if cache.get("provenance", {}).get("r4_model_forward_count") != 0:
        raise ValueError("paired cache was built after an R4 model forward")

    partition_audits = {
        partition: partition_audit(cache, protocol, partition)
        for partition in ("calibration", "formal")
    }
    calibration_pairs = {
        sample.stage2.pair_id for sample in cache["calibration_rgb"]
    }
    formal_pairs = {sample.stage2.pair_id for sample in cache["formal_rgb"]}
    holdout = json.loads(args.holdout_aggregate.read_text())
    external = json.loads(args.external_aggregate.read_text())
    sickle = json.loads(args.sickle_gate.read_text())
    checks = {
        "protocol_id_nonempty": bool(protocol.get("protocol_id")),
        "registered_seeds_exact": tuple(protocol["registered_seeds"])
        == REGISTERED_SEEDS,
        "no_training_registered": protocol["model_policy"]["training_performed"]
        is False,
        "no_task_expansion_registered": protocol["model_policy"][
            "task_rows_expanded"
        ]
        is False,
        "cache_audit_passed": cache_audit.get("audit", {}).get("passed") is True,
        "embedded_cache_audit_passed": cache.get("audit", {}).get("passed") is True,
        "calibration_partition_passed": partition_audits["calibration"]["passed"],
        "formal_partition_passed": partition_audits["formal"]["passed"],
        "calibration_formal_pairs_disjoint": not calibration_pairs & formal_pairs,
        "holdout_passed": holdout.get("decision") == "INTERNAL_PASS",
        "external_passed": external.get("decision") == "EXTERNAL_PASS",
        "sickle_failure_preserved": sickle.get("decision") == "SICKLE_FAIL",
        "formal_forward_not_consumed": cache_audit.get(
            "formal_r4_model_forward_count"
        )
        == 0,
    }
    output = {
        "format_version": 1,
        "protocol": protocol,
        "protocol_config": {
            "path": str(args.protocol_config.resolve()),
            "sha256": sha256_file(args.protocol_config),
        },
        "artifacts": {
            "cache": {"path": str(args.cache.resolve()), "sha256": checked["cache"]},
            "cache_audit": {
                "path": str(args.cache_audit.resolve()),
                "sha256": checked["cache_audit"],
            },
            "r4_calibration_freeze": {
                "path": str(args.r4_calibration_freeze.resolve()),
                "sha256": checked["r4_calibration_freeze"],
            },
            "holdout_aggregate": {
                "path": str(args.holdout_aggregate.resolve()),
                "sha256": checked["holdout_aggregate"],
            },
            "external_aggregate": {
                "path": str(args.external_aggregate.resolve()),
                "sha256": checked["external_aggregate"],
            },
            "sickle_gate": {
                "path": str(args.sickle_gate.resolve()),
                "sha256": checked["sickle_gate"],
                "decision": sickle.get("decision"),
            },
        },
        "partition_audit": partition_audits,
        "pair_overlap": sorted(calibration_pairs & formal_pairs),
        "formal_forward_count_before_lock": 0,
        "checks": checks,
        "calibration_forward_authorized": all(checks.values()),
        "formal_forward_authorized": False,
    }
    if not output["calibration_forward_authorized"]:
        raise RuntimeError(f"paired spectral protocol lock failed: {checks}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    main()
