#!/usr/bin/env python3
"""Aggregate W24 v7 paper evidence with the audited efficiency-v2 retry."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Callable

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import aggregate_uft_r2s_w24_v7_paper_evidence as v1
from scripts import train_uft_r2s_w24_progressive_unfreeze as workspace


EXPECTED_STATUS = "W24_V7_PAPER_EVIDENCE_EFFICIENCY_V2_AGGREGATION_PREREGISTERED"
V1_EFFICIENCY_PATH = "AgriMoE/outputs/uft_r2s_w24_v7_efficiency_v1/result.json"
V2_EFFICIENCY_PATH = "AgriMoE/outputs/uft_r2s_w24_v7_efficiency_v2/result.json"
V2_EFFICIENCY_PROTOCOL_SHA256 = (
    "cf73af09768d132750e881594dc719c556cf57d2b894dfc6e005e2e4b70028cc"
)
_controlled_efficiency_state_v1 = v1.controlled_efficiency_state


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def redirect_efficiency_state(
    relative: str, loader: Callable[[str], dict[str, Any]]
) -> dict[str, Any]:
    if relative != V1_EFFICIENCY_PATH:
        raise ValueError("base aggregator requested an unexpected efficiency path")
    return loader(V2_EFFICIENCY_PATH)


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    path = args.protocol.resolve()
    observed = sha256_file(path)
    if observed != args.protocol_sha256:
        raise ValueError("paper-evidence v2 protocol SHA-256 mismatch")
    protocol = json.loads(path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize paper-evidence v2 aggregation")
    output = workspace.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != output.resolve():
        raise ValueError("paper-evidence v2 output differs from protocol")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite paper evidence v2: {output}")
    if protocol.get("policy") != {
        "model_forwards": 0,
        "parameter_updates": 0,
        "formal_results_used_for_selection": False,
        "missing_metrics_filled_with_zero": False,
        "old_checkpoint_metrics_relabelled_as_v7": False,
    }:
        raise ValueError("paper-evidence v2 aggregation policy changed")
    audit: dict[str, Any] = {"protocol": {"path": str(path), "sha256": observed}, "implementation": {}}
    for relative, expected in protocol["implementation_sha256"].items():
        implementation = workspace.CODE_ROOT / relative
        actual = sha256_file(implementation)
        if actual != expected:
            raise ValueError(f"paper-evidence v2 implementation changed: {relative}")
        audit["implementation"][relative] = {"path": str(implementation.resolve()), "sha256": actual}
    efficiency_protocol = workspace.resolve_workspace_path(
        protocol["efficiency_v2_protocol"]["path"]
    )
    if sha256_file(efficiency_protocol) != protocol["efficiency_v2_protocol"]["sha256"]:
        raise ValueError("efficiency v2 protocol changed")
    return protocol, audit


def build_report(protocol: dict[str, Any], audit: dict[str, Any]) -> dict[str, Any]:
    previous_sha = v1.EFFICIENCY_PROTOCOL_SHA256
    previous_loader = v1.controlled_efficiency_state
    try:
        v1.EFFICIENCY_PROTOCOL_SHA256 = V2_EFFICIENCY_PROTOCOL_SHA256
        v1.controlled_efficiency_state = lambda relative: redirect_efficiency_state(
            relative, _controlled_efficiency_state_v1
        )
        report = v1.build_report()
    finally:
        v1.EFFICIENCY_PROTOCOL_SHA256 = previous_sha
        v1.controlled_efficiency_state = previous_loader
    report["scope"] = (
        "W24 v7 current-project paper evidence using the preregistered raw-image "
        "efficiency-v2 engineering retry"
    )
    report["aggregation_protocol"] = audit["protocol"]
    report["efficiency_engineering_retry"] = {
        "protocol": protocol["efficiency_v2_protocol"],
        "sample_selection_changed": False,
        "measurement_contract_changed": False,
        "schema_adapter_only": True,
        "v1_result_relabelled": False,
    }
    return report


def main() -> None:
    args = parse_args()
    protocol, audit = load_protocol(args)
    report = build_report(protocol, audit)
    if args.require_complete and report["status"] != "ready":
        raise RuntimeError(f"W24 v7 paper evidence v2 is incomplete: {report['readiness']}")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    report["implementation"] = audit["implementation"]
    atomic_write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
