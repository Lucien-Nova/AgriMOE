#!/usr/bin/env python3
"""Wait for and combine frozen W24 v7 paper evidence with the Plant comparison."""

from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json

WORKSPACE_ROOT = Path("/home/remote/lichen/code/AgriMoE")
CURRENT_CHECKPOINT_SHA256 = (
    "ccffd4ecfa294fa138a3892e1027eafa25abb77940b2ae75d23536daf0ef0f65"
)
PAPER_STATUS = "ready"
COMPARISON_STATUS = "W24_V7_PLANTEXPERTVQA_PROJECT_BASELINE_COMPARISON_COMPLETED"
SUPPLEMENT_STATUS = "W24_V7_PAPER_SUPPLEMENT_COMPLETED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--once", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while chunk := stream.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def workspace_path(relative: str) -> Path:
    return WORKSPACE_ROOT / relative


def verified_json(
    path: Path, expected_sha256: str | None, label: str
) -> dict[str, Any]:
    if expected_sha256 is not None:
        observed = sha256_file(path)
        if observed != expected_sha256:
            raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return json.loads(path.read_text())


def load_protocol(path: Path, expected_sha256: str) -> dict[str, Any]:
    protocol = verified_json(path, expected_sha256, "supplement protocol")
    if protocol.get("status") != "W24_V7_PAPER_SUPPLEMENT_PREREGISTERED":
        raise ValueError("supplement protocol status changed")
    for label, specification in protocol["implementation"].items():
        implementation = workspace_path(specification["path"])
        observed = sha256_file(implementation)
        if observed != specification["sha256"]:
            raise ValueError(f"registered implementation changed: {label}: {observed}")
    return protocol


def required_inputs(protocol: dict[str, Any]) -> list[Path]:
    return [
        workspace_path(protocol["inputs"][key]["path"])
        for key in ("paper_evidence_v1", "plantexpertvqa_project_comparison")
    ]


def validate_paper(result: dict[str, Any], protocol: dict[str, Any]) -> None:
    policy = result.get("aggregation_policy", {})
    readiness = result.get("readiness", {})
    specification = protocol["inputs"]["paper_evidence_v1"]
    plant = result.get("formal", {}).get("plantexpertvqa", {})
    earth = result.get("formal", {}).get("earthvqa_val", {})
    if (
        result.get("status") != PAPER_STATUS
        or result.get("current_checkpoint_sha256") != CURRENT_CHECKPOINT_SHA256
        or result.get("implementation", {}).get("sha256")
        != specification["aggregator_sha256"]
        or readiness.get("paper_evidence_ready") is not True
        or not readiness
        or not all(readiness.values())
        or policy.get("missing_metrics_filled_with_zero") is not False
        or policy.get("failed_results_dropped") is not False
        or policy.get("old_checkpoint_metrics_relabelled_as_v7") is not False
        or policy.get("test_results_used_for_selection") is not False
        or plant.get("state") != "completed"
        or earth.get("state") != "completed"
        or int(plant.get("sample_count", -1)) != 108865
        or int(earth.get("sample_count", -1)) != 55893
    ):
        raise ValueError("paper evidence v1 contract changed")


def validate_comparison(result: dict[str, Any], protocol: dict[str, Any]) -> None:
    specification = protocol["inputs"]["plantexpertvqa_project_comparison"]
    policy = result.get("policy_audit", {})
    decision = result.get("decision", {})
    baselines = result.get("baselines", [])
    expected_sources = specification["baseline_sources"]
    if (
        result.get("status") != COMPARISON_STATUS
        or result.get("comparison_valid") is not True
        or result.get("dataset") != "PlantExpertVQA"
        or result.get("split") != "test"
        or int(result.get("sample_count", -1)) != 108865
        or result.get("manifest", {}).get("sha256") != specification["manifest_sha256"]
        or len(baselines) != len(expected_sources)
        or policy.get("model_forwards") != 0
        or policy.get("parameter_updates") != 0
        or policy.get("prediction_changes") != 0
        or policy.get(
            "result_used_for_model_prompt_scorer_decoder_or_checkpoint_selection"
        )
        is not False
        or policy.get("external_results_read") != 0
        or policy.get("missing_metrics_filled_with_zero") is not False
    ):
        raise ValueError("PlantExpertVQA comparison contract changed")
    observed_sources = {
        str(row["seed"]): {
            "result_sha256": row["source"]["result_sha256"],
            "predictions_sha256": row["source"]["predictions_sha256"],
        }
        for row in baselines
    }
    if observed_sources != expected_sources:
        raise ValueError("PlantExpertVQA frozen baseline sources changed")
    current_score = float(result["current"]["metrics"]["micro"]["task_correct"])
    best = max(
        baselines, key=lambda row: float(row["metrics"]["micro"]["task_correct"])
    )
    best_score = float(best["metrics"]["micro"]["task_correct"])
    paired = best["paired_current_minus_baseline"]["metrics"]["task_correct"]
    if (
        decision.get("primary_metric") != "micro.task_correct"
        or float(decision.get("current", -1)) != current_score
        or decision.get("best_frozen_project_baseline_label") != best["label"]
        or float(decision.get("best_frozen_project_baseline", -1)) != best_score
        or float(decision.get("absolute_improvement", -999))
        != current_score - best_score
        or float(decision.get("paired_ci95_lower_vs_best", -999))
        != float(paired["ci95_lower"])
        or float(decision.get("paired_ci95_upper_vs_best", -999))
        != float(paired["ci95_upper"])
        or decision.get("current_is_project_tested_sota_on_exact_retained_subset")
        is not (current_score > best_score)
        or decision.get("current_significantly_above_best_at_paired_95ci")
        is not (float(paired["ci95_lower"]) > 0.0)
    ):
        raise ValueError("PlantExpertVQA comparison decision changed")


def build_report(protocol: dict[str, Any], protocol_path: Path) -> dict[str, Any]:
    paper_path, comparison_path = required_inputs(protocol)
    paper = verified_json(paper_path, None, "paper evidence v1")
    comparison = verified_json(comparison_path, None, "PlantExpertVQA comparison")
    validate_paper(paper, protocol)
    validate_comparison(comparison, protocol)
    paper_plant = paper["formal"]["plantexpertvqa"]
    if comparison["current"]["sha256"] != paper_plant["result"]["sha256"]:
        raise ValueError("Plant comparison and paper evidence use different results")
    return {
        "format_version": 1,
        "scope": (
            "W24 v7 paper-evidence supplement adding the preregistered exact-retained "
            "PlantExpertVQA project comparison to immutable paper evidence v1"
        ),
        "status": SUPPLEMENT_STATUS,
        "current_checkpoint_sha256": CURRENT_CHECKPOINT_SHA256,
        "protocol": {
            "path": str(protocol_path.resolve()),
            "sha256": sha256_file(protocol_path),
        },
        "paper_evidence_v1": {
            "path": str(paper_path.resolve()),
            "sha256": sha256_file(paper_path),
            "status": paper["status"],
            "readiness": paper["readiness"],
        },
        "plantexpertvqa_project_comparison": {
            "path": str(comparison_path.resolve()),
            "sha256": sha256_file(comparison_path),
            "sample_count": comparison["sample_count"],
            "current": comparison["current"],
            "baselines": comparison["baselines"],
            "decision": comparison["decision"],
        },
        "earthvqa_comparison_boundary": protocol["earthvqa_comparison_boundary"],
        "checks": {
            "paper_evidence_v1_ready": True,
            "plant_comparison_valid": True,
            "plant_current_result_matches_paper_evidence": True,
            "exact_retained_sample_count": True,
            "frozen_project_baseline_sources": True,
        },
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "formal_result_use": "report-only paper supplement",
            "result_used_for_model_prompt_scorer_decoder_or_checkpoint_selection": False,
            "external_results_read": 0,
            "missing_metrics_filled_with_zero": False,
        },
    }


def main() -> None:
    args = parse_args()
    if args.poll_seconds <= 0:
        raise ValueError("poll interval must be positive")
    while True:
        protocol = load_protocol(args.protocol.resolve(), args.protocol_sha256)
        output = workspace_path(protocol["execution"]["output"])
        if output.exists():
            print(f"paper supplement already finalized: {output}", flush=True)
            return
        missing = [path for path in required_inputs(protocol) if not path.exists()]
        if not missing:
            report = build_report(protocol, args.protocol.resolve())
            report["implementation"] = {
                "path": str(Path(__file__).resolve()),
                "sha256": sha256_file(Path(__file__).resolve()),
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(output, report)
            print(f"paper supplement finalized: {output}", flush=True)
            return
        if args.once:
            print(
                "waiting for supplement inputs: "
                + ", ".join(str(path) for path in missing),
                flush=True,
            )
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
