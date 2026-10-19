#!/usr/bin/env python3
"""Evaluate the W35 Train-only checkpoint on Development without formal data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from scripts import evaluate_uft_r2s_w29_development_raw as raw
from scripts import train_uft_r2s_w29_unified_batch1 as w29

W35_TRAINING_STATUS = "W35_ANSWER_MODE_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
W35_EVALUATION_STATUS = "W35_ANSWER_MODE_DEVELOPMENT_COMPLETED"


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    return raw.verify(specification, f"W35 {label}")


def _validate_w35_training_result(
    result: dict[str, Any], checkpoint: dict[str, str], protocol_sha256: str
) -> None:
    policy = result.get("policy_audit", {})
    checkpoint_record = result.get("checkpoint", {})
    if (
        result.get("status") != W35_TRAINING_STATUS
        or result.get("mode") != "primary"
        or not result.get("checks")
        or not all(result["checks"].values())
        or int(result.get("training", {}).get("optimizer_steps", -1)) != 300
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
        or int(policy.get("formal_consumption_markers", -1)) != 0
        or checkpoint_record.get("sha256") != checkpoint["sha256"]
        or Path(checkpoint_record.get("path", "")).resolve()
        != Path(checkpoint["path"]).resolve()
        or result.get("artifact_audit", {}).get("protocol", {}).get("sha256")
        != protocol_sha256
    ):
        raise ValueError("W35 primary result is not a complete Train-only run")


def load_w35_protocol(
    args: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed = raw.sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("W35 Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "W35_ANSWER_MODE_DEVELOPMENT_EVALUATION_PREREGISTERED":
        raise ValueError("protocol does not authorize W35 Development evaluation")
    raw.validate_boundary(protocol)
    expected_output = raw.w24.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("W35 Development output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W35 Development result: {args.output}")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed},
        "artifacts": {},
        "implementation": {},
        "generation_progress_path": str(
            raw.w24.resolve_workspace_path(protocol["execution"]["generation_progress"])
        ),
        "candidate_progress_path": str(
            raw.w24.resolve_workspace_path(protocol["execution"]["candidate_progress"])
        ),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = _verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = raw.w24.CODE_ROOT / relative
        observed_file = raw.sha256_file(path)
        if observed_file != expected:
            raise ValueError(f"W35 Development implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed_file,
        }

    training_protocol = w29.read_protocol(
        Path(audit["artifacts"]["parent_training_protocol"]["path"])
    )
    w29.validate_protocol_shape(training_protocol)
    training_audit = raw.verify_training_lineage(training_protocol)
    training_result = json.loads(
        Path(audit["artifacts"]["w35_training_result"]["path"]).read_text()
    )
    _validate_w35_training_result(
        training_result,
        audit["artifacts"]["w35_checkpoint"],
        audit["artifacts"]["w35_training_protocol"]["sha256"],
    )
    w28_result = json.loads(Path(training_audit["parents"]["w28_result"]["path"]).read_text())
    raw.validate_w28_result(w28_result, int(protocol["evaluation"]["sample_count"]))
    return protocol, audit, training_protocol, training_audit, w28_result


def build_frozen_w35(
    training_protocol: dict[str, Any],
    training_audit: dict[str, Any],
    checkpoint_audit: dict[str, str],
    training_protocol_sha256: str,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    del training_protocol_sha256
    w24_protocol = json.loads(Path(training_audit["parents"]["w24_protocol"]["path"]).read_text())
    w25_protocol = json.loads(Path(training_audit["parents"]["w25_protocol"]["path"]).read_text())
    model, model_audit = w29.build_model(
        training_protocol, training_audit, w24_protocol, w25_protocol, device
    )
    checkpoint = torch.load(
        checkpoint_audit["path"], map_location="cpu", weights_only=False
    )
    state = checkpoint.get("model_state", {})
    if checkpoint.get("format_version") != 1 or not isinstance(state, dict) or not state:
        raise ValueError("W35 checkpoint tensor contract is invalid")
    w29.load_trainable_state(model, state)
    model.requires_grad_(False).eval()
    return model, {
        **model_audit,
        "w35_checkpoint": {
            "path": str(Path(checkpoint_audit["path"]).resolve()),
            "sha256": checkpoint_audit["sha256"],
            "tensor_count": len(state),
            "parameter_count": sum(int(value.numel()) for value in state.values()),
        },
    }


def main() -> None:
    raw.load_protocol = load_w35_protocol
    raw.build_frozen_w29 = build_frozen_w35
    raw.RESULT_STATUS = W35_EVALUATION_STATUS
    raw.main()


if __name__ == "__main__":
    main()
