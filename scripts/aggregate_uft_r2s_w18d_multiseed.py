#!/usr/bin/env python3
"""Aggregate the preregistered W18-D frozen D3 three-seed replication."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--recipe-protocol", type=Path, required=True)
    parser.add_argument("--existing-result", type=Path, required=True)
    parser.add_argument("--seed-20260892-result", type=Path, required=True)
    parser.add_argument("--seed-20260893-result", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W18-D aggregate: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-D aggregate protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18D_D3_MULTISEED_AGGREGATION":
        raise ValueError("protocol does not authorize W18-D aggregation")
    locked = {
        "recipe_protocol": args.recipe_protocol,
        "existing_result": args.existing_result,
        "seed_20260892_result": args.seed_20260892_result,
        "seed_20260893_result": args.seed_20260893_result,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the W18-D aggregate protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"W18-D aggregate implementation changed: {relative}")
    return protocol


def normalized_result(
    path: Path,
    expected_seed: int,
    recipe_sha256: str,
    parent_sha256: str,
) -> dict[str, Any]:
    """Normalize the original D3 result and the two replication result schemas."""

    result = json.loads(path.read_text())
    if expected_seed == 20260891:
        if result["status"] != "W18BD3_TRAIN_SCREEN_PASSED":
            raise ValueError("existing D3 seed did not pass its frozen screen")
        if result["protocol_sha256"] != parent_sha256:
            raise ValueError("existing D3 seed protocol differs")
        seed = expected_seed
    else:
        if result["status"] not in {
            "W18D_D3_MULTISEED_REPLICATION_PASSED",
            "W18D_D3_MULTISEED_REPLICATION_FAILED",
        }:
            raise ValueError(f"seed {expected_seed} has an invalid replication status")
        if result["protocol_sha256"] != recipe_sha256:
            raise ValueError(f"seed {expected_seed} replication protocol differs")
        if result["parent_protocol_sha256"] != parent_sha256:
            raise ValueError(f"seed {expected_seed} parent D3 protocol differs")
        seed = int(result["seed"])
    if seed != expected_seed:
        raise ValueError(f"expected seed {expected_seed}, observed {seed}")
    if result["candidate"] != "w18bd3_role_gated_conditional_disease_residual":
        raise ValueError(f"seed {expected_seed} candidate differs")
    return result


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    recipe = json.loads(args.recipe_protocol.read_text())
    recipe_sha256 = sha256_file(args.recipe_protocol)
    parent_sha256 = recipe["runtime_inputs"]["parent_protocol"]["sha256"]
    result_paths = {
        20260891: args.existing_result,
        20260892: args.seed_20260892_result,
        20260893: args.seed_20260893_result,
    }
    results = {
        seed: normalized_result(path, seed, recipe_sha256, parent_sha256)
        for seed, path in result_paths.items()
    }
    delta_names = tuple(protocol["delta_names"])
    per_seed = {}
    for seed, result in results.items():
        deltas = result["comparison"]["deltas"]
        if set(deltas) != set(delta_names):
            raise ValueError(f"seed {seed} comparison delta set differs")
        checks = result["comparison"]["checks"]
        per_seed[str(seed)] = {
            "status": result["status"],
            "best_epoch": int(result["candidate_result"]["best"]["epoch"]),
            "individual_gate_passed": bool(result["comparison"]["passed"]),
            "deltas": {name: float(deltas[name]) for name in delta_names},
            "finite": bool(result["candidate_result"]["finite"]),
            "frozen_crop_exact_identity": bool(checks["frozen_crop_exact_identity"]),
            "unsafe_role_exact_identity": bool(checks["unsafe_role_exact_identity"]),
            "result_sha256": sha256_file(result_paths[seed]),
            "checkpoint_sha256": result["checkpoint"]["sha256"],
        }

    # Sample standard deviation (ddof=1) is reported because the three seeds are repeated runs.
    aggregate = {}
    for name in delta_names:
        values = np.array([per_seed[str(seed)]["deltas"][name] for seed in results])
        aggregate[name] = {
            "mean": float(values.mean()),
            "sample_std": float(values.std(ddof=1)),
            "values": [float(value) for value in values],
        }
    gate = protocol["aggregate_acceptance"]
    checks = {
        "minimum_individual_gate_passes": sum(
            item["individual_gate_passed"] for item in per_seed.values()
        )
        >= int(gate["minimum_individual_gate_passes"]),
        "minimum_positive_worst_implicit_gain_seeds": sum(
            item["deltas"]["worst_implicit_disease_top1"] > 0
            for item in per_seed.values()
        )
        >= int(gate["minimum_positive_worst_implicit_gain_seeds"]),
        "minimum_mean_worst_implicit_top1_gain": aggregate[
            "worst_implicit_disease_top1"
        ]["mean"]
        >= float(gate["minimum_mean_worst_implicit_top1_gain"]),
        "minimum_mean_implicit_macro_recall_gain": aggregate[
            "mean_implicit_disease_macro_recall"
        ]["mean"]
        >= float(gate["minimum_mean_implicit_macro_recall_gain"]),
        "maximum_mean_crop_top1_drop": aggregate["mean_crop_top1"]["mean"]
        >= -float(gate["maximum_mean_crop_top1_drop"]),
        "maximum_mean_explicit_consistency_drop": aggregate[
            "mean_explicit_question_consistency"
        ]["mean"]
        >= -float(gate["maximum_mean_explicit_consistency_drop"]),
        "maximum_mean_comparison_disease_top1_drop": aggregate[
            "mean_comparison_disease_top1"
        ]["mean"]
        >= -float(gate["maximum_mean_comparison_disease_top1_drop"]),
        "all_losses_finite": all(item["finite"] for item in per_seed.values()),
        "all_frozen_identity_checks": all(
            item["frozen_crop_exact_identity"] and item["unsafe_role_exact_identity"]
            for item in per_seed.values()
        ),
    }
    passed = all(checks.values())
    report = {
        "format_version": 1,
        "scope": "W18-D frozen D3 three-seed Train-only replication aggregate",
        "status": (
            "W18D_D3_MULTISEED_AGGREGATE_PASSED"
            if passed
            else "W18D_D3_MULTISEED_AGGREGATE_FAILED"
        ),
        "protocol_sha256": args.protocol_sha256,
        "recipe_protocol_sha256": recipe_sha256,
        "seeds": list(results),
        "per_seed": per_seed,
        "aggregate_deltas": aggregate,
        "acceptance": {"checks": checks, "passed": passed},
        "policy": {
            "w18d_confirmation_identity_forwards": 0,
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "post_hoc_acceptance_change": False,
            "unified_moe_migration_authorized": passed,
        },
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "aggregate_deltas": aggregate,
                "acceptance": report["acceptance"],
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
