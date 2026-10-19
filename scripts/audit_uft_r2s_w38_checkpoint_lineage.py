#!/usr/bin/env python3
"""Freeze a tensor and parent-lineage manifest for the authorized W38 checkpoint."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w29_development_raw as raw
from scripts import train_uft_r2s_w29_unified_batch1 as w29
from scripts.evaluate_uft_r2s_w38_structured_rescue_development import (
    validate_w35_parent_lineage,
    validate_w38_checkpoint_metadata,
    validate_w38_training_protocol,
    validate_w38_training_result,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--result", type=Path, required=True)
    parser.add_argument("--result-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def verified(path: Path, expected: str, label: str) -> dict[str, str]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(f"W38 lineage {label} is missing: {resolved}")
    observed = sha256_file(resolved)
    if observed != expected:
        raise ValueError(f"W38 lineage {label} SHA-256 mismatch: {observed}")
    return {"path": str(resolved), "sha256": observed}


def tensor_contract(state: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Return a deterministic, finite tensor manifest without tensor values."""

    rows = []
    dtype_counts: Counter[str] = Counter()
    all_finite = True
    for name in sorted(state):
        value = state[name]
        finite = not (value.is_floating_point() or value.is_complex()) or bool(
            torch.isfinite(value).all()
        )
        all_finite = all_finite and finite
        dtype = str(value.dtype)
        dtype_counts[dtype] += 1
        rows.append(
            {
                "name": name,
                "shape": list(value.shape),
                "dtype": dtype,
                "numel": int(value.numel()),
                "finite": finite,
            }
        )
    canonical = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
    return {
        "tensor_count": len(rows),
        "parameter_count": sum(int(row["numel"]) for row in rows),
        "tensor_names_sha256": hashlib.sha256(
            "\n".join(row["name"] for row in rows).encode()
        ).hexdigest(),
        "tensor_contract_sha256": hashlib.sha256(canonical).hexdigest(),
        "dtype_counts": dict(sorted(dtype_counts.items())),
        "all_tensors_finite": all_finite,
        "tensors": rows,
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W38 lineage audit: {args.output}")
    protocol_audit = verified(
        args.protocol, args.protocol_sha256, "training protocol"
    )
    result_audit = verified(args.result, args.result_sha256, "training result")
    checkpoint_audit = verified(
        args.checkpoint, args.checkpoint_sha256, "checkpoint"
    )
    protocol = w29.read_protocol(args.protocol)
    validate_w38_training_protocol(protocol)
    training_audit = raw.verify_training_lineage(protocol)
    validate_w35_parent_lineage(protocol, training_audit)
    result = json.loads(args.result.read_text())
    validate_w38_training_result(
        result,
        checkpoint_audit,
        protocol_audit["sha256"],
        protocol,
    )
    checkpoint = torch.load(
        args.checkpoint, map_location="cpu", weights_only=False
    )
    state = validate_w38_checkpoint_metadata(
        checkpoint, protocol, protocol_audit["sha256"]
    )
    contract = tensor_contract(state)
    parent_names = (
        "w35_training_protocol",
        "w35_training_result",
        "w35_checkpoint",
        "w29_checkpoint",
        "w38_smoke_result",
        "w38_smoke_checkpoint",
        "w38_smoke_progress",
        "w38_v1_engineering_primary_result_excluded_from_paper_evidence",
        "w38_v1_engineering_primary_checkpoint_excluded_from_paper_evidence",
    )
    artifacts = {
        "training_protocol": protocol_audit,
        "training_result": result_audit,
        "checkpoint": checkpoint_audit,
        **{name: training_audit["parents"][name] for name in parent_names},
    }
    checks = {
        "explicit_primary_authorization": protocol["authorization"][
            "primary_training"
        ]
        is True,
        "development_not_observed_before_registration": protocol[
            "replication_contract"
        ]["development_observed_before_registration"]
        is False,
        "training_result_complete": result["status"].endswith(
            "TRAINING_COMPLETED_DEVELOPMENT_PENDING"
        ),
        "training_policy_zero_development": int(
            result["policy_audit"]["development_forwards"]
        )
        == 0,
        "training_policy_zero_retained_or_test": int(
            result["policy_audit"]["retained_or_test_forwards"]
        )
        == 0,
        "training_policy_zero_formal": int(
            result["policy_audit"]["formal_test_forwards"]
        )
        == 0,
        "w35_direct_parent_bound": result["model_audit"][
            "w35_parent_checkpoint_sha256"
        ]
        == artifacts["w35_checkpoint"]["sha256"],
        "w29_indirect_parent_bound": result["model_audit"][
            "w29_parent_checkpoint_sha256"
        ]
        == artifacts["w29_checkpoint"]["sha256"],
        "smoke_evidence_frozen": all(
            artifacts[name]["sha256"]
            for name in (
                "w38_smoke_result",
                "w38_smoke_checkpoint",
                "w38_smoke_progress",
            )
        ),
        "v1_engineering_primary_explicitly_excluded": all(
            "excluded_from_paper_evidence" in name
            for name in artifacts
            if name.startswith("w38_v1_")
        ),
        "all_tensors_finite": contract["all_tensors_finite"],
    }
    report = {
        "format_version": 1,
        "status": "W38_CHECKPOINT_LINEAGE_AUDIT_COMPLETED",
        "scope": "W38 explicitly authorized primary checkpoint lineage and tensor audit",
        "development_forwards_before_audit": 0,
        "artifacts": artifacts,
        "direct_parent": {
            "w35_checkpoint_sha256": artifacts["w35_checkpoint"]["sha256"],
            "w35_training_result_sha256": artifacts["w35_training_result"]["sha256"],
            "w35_training_protocol_sha256": artifacts["w35_training_protocol"][
                "sha256"
            ],
        },
        "indirect_parent": {
            "w29_checkpoint_sha256": artifacts["w29_checkpoint"]["sha256"]
        },
        "checkpoint_metadata": {
            key: value for key, value in checkpoint.items() if key != "model_state"
        },
        "checkpoint_contract": contract,
        "checks": checks,
    }
    if not all(checks.values()):
        raise ValueError(f"W38 checkpoint lineage audit failed: {checks}")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "checkpoint_sha256": checkpoint_audit["sha256"],
                "checkpoint_contract": {
                    key: value
                    for key, value in contract.items()
                    if key != "tensors"
                },
                "checks": checks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
