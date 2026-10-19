#!/usr/bin/env python3
"""Evaluate the explicitly authorized W38 checkpoint on Development only."""

from __future__ import annotations

import gc
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import torch

from scripts import evaluate_uft_r2s_w29_development_raw as raw
from scripts import train_uft_r2s_w29_unified_batch1 as w29
from scripts import train_uft_r2s_w37_structured_rescue as w37

W38_PROTOCOL_STATUS = "W38_STRUCTURED_RESCUE_ANSWER_MODE_FIX_PREREGISTERED"
W38_TRAINING_STATUS = (
    "W38_STRUCTURED_RESCUE_ANSWER_MODE_FIX_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
)
W38_EVALUATION_PROTOCOL_STATUS = (
    "W38_STRUCTURED_RESCUE_ANSWER_MODE_FIX_DEVELOPMENT_PREREGISTERED"
)
W38_EVALUATION_STATUS = (
    "W38_STRUCTURED_RESCUE_ANSWER_MODE_FIX_DEVELOPMENT_COMPLETED"
)
W38_RAW_LABEL = "w38_structured_rescue_raw"
W35_TRAINING_STATUS = "W35_ANSWER_MODE_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
W35_TRAINING_SCOPE = "AgriMoE UFT-R2-S W35 answer-mode-aware Train-only continuation"


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    return raw.verify(specification, f"W38 {label}")


def validate_w38_training_protocol(protocol: dict[str, Any]) -> None:
    """Require an explicitly authorized, fixed-budget Train-only primary."""

    w37.validate_w37_boundary(protocol)
    authorization = protocol.get("authorization", {})
    phases = protocol.get("training", {}).get("phases", ())
    sampling = protocol.get("sampling", {})
    weights = sampling.get("answer_mode_weights", {})
    if (
        protocol.get("status") != W38_PROTOCOL_STATUS
        or authorization.get("primary_training") is not True
        or authorization.get("development_evaluation") is not False
        or authorization.get("formal_evaluation") is not False
        or set(weights) != set(w29.ANSWER_MODES)
        or not math.isclose(
            math.fsum(float(value) for value in weights.values()),
            1.0,
            abs_tol=1e-9,
        )
        or sum(int(phase["sample_exposures"]) for phase in phases) != 4800
        or sum(int(phase["optimizer_steps"]) for phase in phases) != 300
        or int(protocol.get("training", {}).get("total_sample_exposures", -1))
        != 4800
        or int(protocol.get("training", {}).get("total_optimizer_steps", -1))
        != 300
        or protocol.get("replication_contract", {}).get(
            "development_observed_before_registration"
        )
        is not False
        or protocol.get("replication_contract", {}).get(
            "formal_or_retained_observed_or_reused"
        )
        is not False
    ):
        raise ValueError("W38 training protocol is not an authorized frozen primary")


def validate_w38_training_result(
    result: dict[str, Any],
    checkpoint: dict[str, str],
    protocol_sha256: str,
    training_protocol: dict[str, Any],
) -> None:
    """Reject incomplete, unauthorized, or boundary-crossing W38 training."""

    policy = result.get("policy_audit", {})
    checkpoint_record = result.get("checkpoint", {})
    mean_losses = result.get("training", {}).get("mean_losses", {})
    parent_sha256 = training_protocol["parents"]["w35_checkpoint"]["sha256"]
    if (
        result.get("format_version") != 1
        or result.get("scope") != training_protocol.get("scope")
        or result.get("status") != W38_TRAINING_STATUS
        or result.get("mode") != "primary"
        or not result.get("checks")
        or not all(result["checks"].values())
        or int(result.get("training", {}).get("sample_exposures", -1)) != 4800
        or int(result.get("training", {}).get("optimizer_steps", -1)) != 300
        or not math.isclose(
            float(mean_losses.get("answer_mode_weight", -1.0)), 1.25, abs_tol=1e-12
        )
        or not math.isclose(
            float(
                mean_losses.get("candidate_ranking_disabled_for_structured", -1.0)
            ),
            0.65,
            abs_tol=1e-12,
        )
        or not math.isclose(
            float(mean_losses.get("used_candidate_ranking", -1.0)),
            0.05,
            abs_tol=1e-12,
        )
        or int(policy.get("development_forwards", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
        or int(policy.get("formal_consumption_markers", -1)) != 0
        or checkpoint_record.get("sha256") != checkpoint["sha256"]
        or Path(checkpoint_record.get("path", "")).resolve()
        != Path(checkpoint["path"]).resolve()
        or result.get("artifact_audit", {}).get("protocol", {}).get("sha256")
        != protocol_sha256
        or result.get("artifact_audit", {})
        .get("parents", {})
        .get("w35_checkpoint", {})
        .get("sha256")
        != parent_sha256
        or result.get("model_audit", {}).get("w35_parent_checkpoint_sha256")
        != parent_sha256
    ):
        raise ValueError("W38 primary result is not a complete authorized Train-only run")


def validate_w35_parent_lineage(
    training_protocol: dict[str, Any], training_audit: dict[str, Any]
) -> None:
    """Cross-check the W35 result that W38 restores before applying its overlay."""

    parents = training_audit.get("parents", {})
    w35_protocol_audit = parents.get("w35_training_protocol", {})
    w35_result_audit = parents.get("w35_training_result", {})
    w35_checkpoint_audit = parents.get("w35_checkpoint", {})
    w29_checkpoint_audit = parents.get("w29_checkpoint", {})
    if w35_protocol_audit.get("sha256") != w37.W35_PROTOCOL_SHA256:
        raise ValueError("W38 W35 parent protocol SHA-256 differs")
    w35_protocol = w29.read_protocol(Path(w35_protocol_audit.get("path", "")))
    w35_result = json.loads(Path(w35_result_audit.get("path", "")).read_text())
    policy = w35_result.get("policy_audit", {})
    checkpoint_record = w35_result.get("checkpoint", {})
    registered_w29 = w35_protocol.get("parents", {}).get("w29_checkpoint", {})
    if (
        training_protocol.get("parents", {}).get("w35_checkpoint", {}).get("sha256")
        != w35_checkpoint_audit.get("sha256")
        or w35_protocol.get("status")
        != "W35_ANSWER_MODE_DEVELOPMENT_PREREGISTERED_RETRY_2"
        or w35_protocol.get("scope") != W35_TRAINING_SCOPE
        or registered_w29.get("sha256") != w29_checkpoint_audit.get("sha256")
        or registered_w29.get("protocol_sha256")
        != "285b7153c585bc6eb453c4af146355b2382f2393d4622d25586568494fbab1b3"
        or w35_result.get("format_version") != 1
        or w35_result.get("scope") != W35_TRAINING_SCOPE
        or w35_result.get("status") != W35_TRAINING_STATUS
        or w35_result.get("mode") != "primary"
        or not w35_result.get("checks")
        or not all(w35_result["checks"].values())
        or int(w35_result.get("training", {}).get("sample_exposures", -1)) != 4800
        or int(w35_result.get("training", {}).get("optimizer_steps", -1)) != 300
        or int(w35_result.get("training", {}).get("resume_count", -1)) != 0
        or checkpoint_record.get("sha256") != w35_checkpoint_audit.get("sha256")
        or Path(checkpoint_record.get("path", "")).resolve()
        != Path(w35_checkpoint_audit.get("path", "")).resolve()
        or w35_result.get("artifact_audit", {}).get("protocol", {}).get("sha256")
        != w35_protocol_audit.get("sha256")
        or w35_result.get("model_audit", {}).get("w29_parent_checkpoint_sha256")
        != w29_checkpoint_audit.get("sha256")
        or policy.get("train_fit_parameter_updates_only") is not True
        or int(policy.get("train_monitor_parameter_updates", -1)) != 0
        or int(policy.get("development_forwards", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
        or int(policy.get("formal_consumption_markers", -1)) != 0
    ):
        raise ValueError("W38 W35 direct-parent lineage is incomplete or inconsistent")


def validate_w38_lineage_manifest(
    manifest: dict[str, Any], artifacts: dict[str, dict[str, str]]
) -> None:
    """Bind the W38 checkpoint to direct and indirect parent evidence."""

    expected = {
        "training_protocol": artifacts["w38_training_protocol"]["sha256"],
        "training_result": artifacts["w38_training_result"]["sha256"],
        "checkpoint": artifacts["w38_checkpoint"]["sha256"],
    }
    observed = {
        name: manifest.get("artifacts", {}).get(name, {}).get("sha256")
        for name in expected
    }
    if (
        manifest.get("format_version") != 1
        or manifest.get("status") != "W38_CHECKPOINT_LINEAGE_AUDIT_COMPLETED"
        or manifest.get("development_forwards_before_audit") != 0
        or not manifest.get("checks")
        or not all(manifest["checks"].values())
        or observed != expected
        or manifest.get("direct_parent", {}).get("w35_checkpoint_sha256")
        != manifest.get("artifacts", {}).get("w35_checkpoint", {}).get("sha256")
        or manifest.get("indirect_parent", {}).get("w29_checkpoint_sha256")
        != manifest.get("artifacts", {}).get("w29_checkpoint", {}).get("sha256")
        or manifest.get("checkpoint_contract", {}).get("all_tensors_finite") is not True
    ):
        raise ValueError("W38 checkpoint lineage manifest is incomplete or inconsistent")


def validate_w38_checkpoint_metadata(
    checkpoint: dict[str, Any],
    training_protocol: dict[str, Any],
    protocol_sha256: str,
) -> dict[str, torch.Tensor]:
    """Validate immutable W38 checkpoint metadata before loading any tensor."""

    state = checkpoint.get("model_state")
    expected_parent = {
        "w24": training_protocol["parents"]["w24_checkpoint"]["sha256"],
        "w25": training_protocol["parents"]["w25_checkpoint"]["sha256"],
    }
    primary = training_protocol["execution"]["modes"]["primary"]
    if (
        set(checkpoint)
        != {
            "format_version",
            "scope",
            "protocol_sha256",
            "parent_checkpoint_sha256",
            "model_state",
            "optimizer_steps",
            "seed",
        }
        or checkpoint.get("format_version") != 1
        or checkpoint.get("scope") != training_protocol.get("scope")
        or checkpoint.get("protocol_sha256") != protocol_sha256
        or checkpoint.get("parent_checkpoint_sha256") != expected_parent
        or int(checkpoint.get("optimizer_steps", -1)) != 300
        or int(checkpoint.get("seed", -1)) != int(primary["seed"])
        or not isinstance(state, dict)
        or not state
        or not all(isinstance(value, torch.Tensor) for value in state.values())
    ):
        raise ValueError("W38 checkpoint tensor contract or lineage differs")
    return state


def load_w38_protocol(
    args: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed = raw.sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("W38 Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    authorization = protocol.get("authorization", {})
    if (
        protocol.get("status") != W38_EVALUATION_PROTOCOL_STATUS
        or authorization.get("development_evaluation") is not True
        or authorization.get("parameter_updates") is not False
        or authorization.get("retained_or_test_evaluation") is not False
        or authorization.get("formal_evaluation") is not False
    ):
        raise ValueError("protocol does not authorize W38 Development evaluation")
    raw.validate_boundary(protocol)
    expected_output = raw.w24.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("W38 Development output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W38 Development result: {args.output}")
    generation_progress = raw.w24.resolve_workspace_path(
        protocol["execution"]["generation_progress"]
    )
    candidate_progress = raw.w24.resolve_workspace_path(
        protocol["execution"]["candidate_progress"]
    )
    if generation_progress.resolve() != (
        args.output.parent / f"{args.output.stem}.generation.progress.pt"
    ).resolve() or candidate_progress.resolve() != (
        args.output.parent / f"{args.output.stem}.candidates.progress.pt"
    ).resolve():
        raise ValueError("W38 Development progress names differ")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed},
        "artifacts": {},
        "implementation": {},
        "generation_progress_path": str(generation_progress),
        "candidate_progress_path": str(candidate_progress),
    }
    required_artifacts = {
        "w38_training_protocol",
        "w38_training_result",
        "w38_checkpoint",
        "w38_checkpoint_lineage_manifest",
    }
    optional_artifacts = {"prior_interrupted_attempt"}
    if not set(protocol.get("artifacts", {})).issubset(
        required_artifacts | optional_artifacts
    ) or not required_artifacts.issubset(protocol.get("artifacts", {})):
        raise ValueError("W38 Development artifact set differs")
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = _verify(specification, name)
    prior = audit["artifacts"].get("prior_interrupted_attempt")
    if prior is not None:
        prior_record = json.loads(Path(prior["path"]).read_text())
        if (
            prior_record.get("status")
            != "W38_DEVELOPMENT_BATCH1_INTERRUPTED_FOR_THROUGHPUT"
            or prior_record.get("prediction_use") is not False
            or int(prior_record.get("sample_count", -1)) != 300
            or int(prior_record.get("policy_audit", {}).get("parameter_updates", -1))
            != 0
            or int(
                prior_record.get("policy_audit", {}).get("retained_or_test_forwards", -1)
            )
            != 0
        ):
            raise ValueError("W38 prior interrupted attempt is not excluded evidence")
    audit["artifacts"]["primary_training_protocol"] = audit["artifacts"][
        "w38_training_protocol"
    ]
    audit["artifacts"]["primary_training_result"] = audit["artifacts"][
        "w38_training_result"
    ]
    audit["artifacts"]["primary_checkpoint"] = audit["artifacts"][
        "w38_checkpoint"
    ]
    for relative, expected in protocol["implementation_sha256"].items():
        path = raw.w24.CODE_ROOT / relative
        observed_file = raw.sha256_file(path)
        if observed_file != expected:
            raise ValueError(f"W38 Development implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed_file,
        }

    training_protocol = w29.read_protocol(
        Path(audit["artifacts"]["w38_training_protocol"]["path"])
    )
    validate_w38_training_protocol(training_protocol)
    training_audit = raw.verify_training_lineage(training_protocol)
    validate_w35_parent_lineage(training_protocol, training_audit)
    training_result = json.loads(
        Path(audit["artifacts"]["w38_training_result"]["path"]).read_text()
    )
    validate_w38_training_result(
        training_result,
        audit["artifacts"]["w38_checkpoint"],
        audit["artifacts"]["w38_training_protocol"]["sha256"],
        training_protocol,
    )
    lineage_manifest = json.loads(
        Path(audit["artifacts"]["w38_checkpoint_lineage_manifest"]["path"]).read_text()
    )
    validate_w38_lineage_manifest(lineage_manifest, audit["artifacts"])
    w28_result = json.loads(
        Path(training_audit["parents"]["w28_result"]["path"]).read_text()
    )
    raw.validate_w28_result(w28_result, int(protocol["evaluation"]["sample_count"]))
    return protocol, audit, training_protocol, training_audit, w28_result


def build_frozen_w38(
    training_protocol: dict[str, Any],
    training_audit: dict[str, Any],
    checkpoint_audit: dict[str, str],
    training_protocol_sha256: str,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Restore W35, overlay W38, then freeze the complete evaluation model."""

    w24_protocol = json.loads(
        Path(training_audit["parents"]["w24_protocol"]["path"]).read_text()
    )
    w25_protocol = json.loads(
        Path(training_audit["parents"]["w25_protocol"]["path"]).read_text()
    )
    model, model_audit = w37.build_w35_checkpoint_model(
        training_protocol, training_audit, w24_protocol, w25_protocol, device
    )
    checkpoint = torch.load(
        checkpoint_audit["path"], map_location="cpu", weights_only=False
    )
    state = validate_w38_checkpoint_metadata(
        checkpoint, training_protocol, training_protocol_sha256
    )
    expected = raw.expected_checkpoint_keys(model, training_protocol)
    if set(state) != expected:
        missing = sorted(expected.difference(state))[:3]
        extra = sorted(set(state).difference(expected))[:3]
        raise ValueError(
            f"W38 checkpoint tensor names differ: missing={missing}, extra={extra}"
        )
    model_state = model.state_dict()
    mismatches = [
        name
        for name, value in state.items()
        if value.shape != model_state[name].shape
        or value.dtype != model_state[name].dtype
        or (
            (value.is_floating_point() or value.is_complex())
            and not bool(torch.isfinite(value).all())
        )
    ]
    if mismatches:
        raise ValueError(f"W38 checkpoint tensor mismatch: {mismatches[:3]}")
    w29.load_trainable_state(model, state)
    checkpoint_model_audit = {
        "path": str(Path(checkpoint_audit["path"]).resolve()),
        "sha256": checkpoint_audit["sha256"],
        "tensor_count": len(state),
        "parameter_count": sum(int(value.numel()) for value in state.values()),
        "tensor_names_sha256": hashlib.sha256(
            "\n".join(sorted(state)).encode()
        ).hexdigest(),
        "w35_parent_checkpoint_sha256": training_audit["parents"][
            "w35_checkpoint"
        ]["sha256"],
    }
    model.requires_grad_(False).eval()
    del checkpoint, state, model_state
    gc.collect()
    return model, {**model_audit, "w38_checkpoint": checkpoint_model_audit}


def main() -> None:
    raw.load_protocol = load_w38_protocol
    raw.build_frozen_w29 = build_frozen_w38
    raw.RESULT_STATUS = W38_EVALUATION_STATUS
    raw.RAW_LABEL = W38_RAW_LABEL
    raw.main()


if __name__ == "__main__":
    main()
