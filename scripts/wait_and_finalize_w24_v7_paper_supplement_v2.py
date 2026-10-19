#!/usr/bin/env python3
"""Finalize the Plant supplement against audited paper evidence v2."""

from __future__ import annotations

import argparse
import json
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from agrimoe.data.stage4_cache import atomic_write_json
from scripts import wait_and_finalize_w24_v7_paper_supplement as v1


EXPECTED_STATUS = "W24_V7_PAPER_SUPPLEMENT_EFFICIENCY_V2_PREREGISTERED"


def required_inputs(protocol: dict[str, Any]) -> list[Path]:
    return [
        v1.workspace_path(protocol["inputs"][key]["path"])
        for key in ("paper_evidence_v2", "plantexpertvqa_project_comparison")
    ]


def validate_paper_v2(result: dict[str, Any], protocol: dict[str, Any]) -> None:
    policy = result.get("aggregation_policy", {})
    readiness = result.get("readiness", {})
    specification = protocol["inputs"]["paper_evidence_v2"]
    plant = result.get("formal", {}).get("plantexpertvqa", {})
    earth = result.get("formal", {}).get("earthvqa_val", {})
    implementation = result.get("implementation", {})
    if (
        result.get("status") != v1.PAPER_STATUS
        or result.get("current_checkpoint_sha256") != v1.CURRENT_CHECKPOINT_SHA256
        or result.get("aggregation_protocol", {}).get("sha256")
        != specification["aggregation_protocol_sha256"]
        or implementation.get(specification["aggregator_key"], {}).get("sha256")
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
        or result.get("efficiency_engineering_retry", {}).get("schema_adapter_only")
        is not True
    ):
        raise ValueError("paper evidence v2 contract changed")


def load_protocol(path: Path, expected_sha256: str) -> tuple[dict[str, Any], dict[str, Any]]:
    retry = v1.verified_json(path, expected_sha256, "supplement v2 protocol")
    if retry.get("status") != EXPECTED_STATUS:
        raise ValueError("supplement v2 protocol status changed")
    base_spec = retry["base_protocol"]
    base_path = v1.workspace_path(base_spec["path"])
    base = v1.load_protocol(base_path, base_spec["sha256"])
    for label, specification in retry["implementation"].items():
        implementation = v1.workspace_path(specification["path"])
        if v1.sha256_file(implementation) != specification["sha256"]:
            raise ValueError(f"supplement v2 implementation changed: {label}")
    protocol = deepcopy(base)
    protocol["inputs"].pop("paper_evidence_v1")
    protocol["inputs"]["paper_evidence_v2"] = retry["paper_evidence_v2"]
    protocol["execution"]["output"] = retry["execution"]["output"]
    return protocol, retry


def build_report(
    protocol: dict[str, Any], retry: dict[str, Any], protocol_path: Path
) -> dict[str, Any]:
    previous_required = v1.required_inputs
    previous_validate = v1.validate_paper
    try:
        v1.required_inputs = required_inputs
        v1.validate_paper = validate_paper_v2
        report = v1.build_report(protocol, protocol_path)
    finally:
        v1.required_inputs = previous_required
        v1.validate_paper = previous_validate
    report["scope"] = (
        "W24 v7 paper-evidence supplement adding the preregistered exact-retained "
        "PlantExpertVQA project comparison to paper evidence v2"
    )
    report["paper_evidence_v2"] = report.pop("paper_evidence_v1")
    report["checks"]["paper_evidence_v2_ready"] = report["checks"].pop(
        "paper_evidence_v1_ready"
    )
    report["efficiency_v2_substitution"] = retry["substitution_contract"]
    return report


def parse_args() -> argparse.Namespace:
    return v1.parse_args()


def main() -> None:
    args = parse_args()
    if args.poll_seconds <= 0:
        raise ValueError("poll interval must be positive")
    while True:
        protocol, retry = load_protocol(args.protocol.resolve(), args.protocol_sha256)
        output = v1.workspace_path(protocol["execution"]["output"])
        if output.exists():
            print(f"paper supplement v2 already finalized: {output}", flush=True)
            return
        missing = [path for path in required_inputs(protocol) if not path.exists()]
        if not missing:
            report = build_report(protocol, retry, args.protocol.resolve())
            report["implementation"] = {
                "path": str(Path(__file__).resolve()),
                "sha256": v1.sha256_file(Path(__file__).resolve()),
            }
            output.parent.mkdir(parents=True, exist_ok=True)
            atomic_write_json(output, report)
            print(f"paper supplement v2 finalized: {output}", flush=True)
            return
        if args.once:
            print(
                "waiting for supplement v2 inputs: "
                + ", ".join(str(path) for path in missing),
                flush=True,
            )
            return
        time.sleep(args.poll_seconds)


if __name__ == "__main__":
    main()
