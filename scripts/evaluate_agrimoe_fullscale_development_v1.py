#!/usr/bin/env python3
"""Evaluate the frozen AgriMoE full-scale checkpoint on Development only."""

from __future__ import annotations

import gc
import hashlib
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file
from scripts import evaluate_uft_r2s_w29_development_raw as raw
from scripts import train_agrimoe_fullscale_v1 as fullscale
from scripts import train_uft_r2s_w29_unified_batch1 as w29


PROTOCOL_STATUS = "AGRIMOE_FULLSCALE_DEVELOPMENT_V1_PREREGISTERED"
TRAINING_STATUS = "AGRIMOE_FULLSCALE_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
RESULT_STATUS = "AGRIMOE_FULLSCALE_DEVELOPMENT_V1_COMPLETED"
RAW_LABEL = "agrimoe_fullscale_raw"
EXPECTED_SAMPLE_EXPOSURES = 95_996
EXPECTED_OPTIMIZER_STEPS = 752

_FULLSCALE_CONFIG: dict[str, Any] | None = None
_FULLSCALE_CONFIG_SHA256: str | None = None


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    return raw.verify(specification, f"AgriMoE full-scale {label}")


def _validate_training_result(
    result: dict[str, Any],
    *,
    config: dict[str, Any],
    config_sha256: str,
    checkpoint: dict[str, str],
) -> None:
    policy = result.get("policy_audit", {})
    training = result.get("training", {})
    checkpoint_record = result.get("checkpoint", {})
    if (
        result.get("format_version") != 1
        or result.get("scope") != config.get("scope")
        or result.get("status") != TRAINING_STATUS
        or result.get("config_sha256") != config_sha256
        or not result.get("checks")
        or not all(result["checks"].values())
        or int(training.get("sample_exposures", -1))
        != EXPECTED_SAMPLE_EXPOSURES
        or int(training.get("optimizer_steps", -1)) != EXPECTED_OPTIMIZER_STEPS
        or int(policy.get("development_forwards", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
        or checkpoint_record.get("sha256") != checkpoint["sha256"]
        or Path(checkpoint_record.get("path", "")).resolve()
        != Path(checkpoint["path"]).resolve()
    ):
        raise ValueError("full-scale result is not a complete frozen Train-only run")


def _validate_checkpoint_metadata(
    checkpoint: dict[str, Any],
    *,
    config: dict[str, Any],
    config_sha256: str,
) -> dict[str, torch.Tensor]:
    state = checkpoint.get("model_state")
    if (
        set(checkpoint)
        != {
            "format_version",
            "scope",
            "config_sha256",
            "parent_w35_checkpoint_sha256",
            "model_state",
            "optimizer_steps",
            "sample_exposures",
            "seed",
        }
        or checkpoint.get("format_version") != 1
        or checkpoint.get("scope") != config.get("scope")
        or checkpoint.get("config_sha256") != config_sha256
        or checkpoint.get("parent_w35_checkpoint_sha256")
        != config["parents"]["w35_checkpoint"]["sha256"]
        or int(checkpoint.get("optimizer_steps", -1)) != EXPECTED_OPTIMIZER_STEPS
        or int(checkpoint.get("sample_exposures", -1))
        != EXPECTED_SAMPLE_EXPOSURES
        or int(checkpoint.get("seed", -1)) != int(config["training"]["seed"])
        or not isinstance(state, dict)
        or not state
        or not all(isinstance(value, torch.Tensor) for value in state.values())
    ):
        raise ValueError("full-scale checkpoint metadata or lineage differs")
    return state


def load_fullscale_protocol(
    args: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    global _FULLSCALE_CONFIG, _FULLSCALE_CONFIG_SHA256

    protocol_path = args.protocol.resolve()
    observed = sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("full-scale Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != PROTOCOL_STATUS:
        raise ValueError("protocol does not authorize full-scale Development evaluation")
    raw.validate_boundary(protocol)

    expected_output = raw.w24.resolve_workspace_path(protocol["execution"]["raw_output"])
    if args.output.resolve() != expected_output:
        raise ValueError("full-scale Development output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(
            f"refusing to overwrite full-scale Development result: {args.output}"
        )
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
        raise ValueError("full-scale Development progress names differ")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed},
        "artifacts": {},
        "implementation": {},
        "generation_progress_path": str(generation_progress),
        "candidate_progress_path": str(candidate_progress),
    }
    required_artifacts = {
        "fullscale_training_config",
        "fullscale_training_result",
        "fullscale_checkpoint",
        "w28_result",
        "w35_development_result",
        "w36_development_result",
    }
    if set(protocol.get("artifacts", {})) != required_artifacts:
        raise ValueError("full-scale Development artifact set differs")
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = _verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = raw.w24.CODE_ROOT / relative
        observed_file = sha256_file(path)
        if observed_file != expected:
            raise ValueError(f"full-scale Development implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed_file,
        }

    config_path = Path(audit["artifacts"]["fullscale_training_config"]["path"])
    config = json.loads(config_path.read_text())
    config_sha256 = audit["artifacts"]["fullscale_training_config"]["sha256"]
    fullscale.validate_training_shape(config)
    for label in (
        "w35_training_protocol",
        "w35_training_result",
        "w35_checkpoint",
        "stage1_checkpoint",
        "dofa_checkpoint",
        "concept_vocabulary",
        "bridge_runtime",
    ):
        fullscale.checked(config["parents"][label], label)

    training_result = json.loads(
        Path(audit["artifacts"]["fullscale_training_result"]["path"]).read_text()
    )
    _validate_training_result(
        training_result,
        config=config,
        config_sha256=config_sha256,
        checkpoint=audit["artifacts"]["fullscale_checkpoint"],
    )

    w35_protocol_path = fullscale.resolve_path(
        config["parents"]["w35_training_protocol"]["path"]
    )
    w35_protocol_source = json.loads(w35_protocol_path.read_text())
    parent_protocol_specification = w35_protocol_source.get("extends_protocol", {})
    parent_protocol_path = fullscale.checked(
        parent_protocol_specification, "W35 parent W29 protocol"
    )
    training_protocol = w29.read_protocol(parent_protocol_path)
    w29.validate_protocol_shape(training_protocol)
    training_audit = raw.verify_training_lineage(training_protocol)
    registered_w28 = training_audit["parents"]["w28_result"]
    if registered_w28["sha256"] != audit["artifacts"]["w28_result"]["sha256"]:
        raise ValueError("full-scale Development W28 control differs from W35 lineage")
    w28_result = json.loads(Path(registered_w28["path"]).read_text())
    raw.validate_w28_result(w28_result, int(protocol["evaluation"]["sample_count"]))

    audit["artifacts"]["primary_checkpoint"] = audit["artifacts"][
        "fullscale_checkpoint"
    ]
    audit["artifacts"]["primary_training_protocol"] = audit["artifacts"][
        "fullscale_training_config"
    ]
    _FULLSCALE_CONFIG = config
    _FULLSCALE_CONFIG_SHA256 = config_sha256
    return protocol, audit, training_protocol, training_audit, w28_result


def build_frozen_fullscale(
    training_protocol: dict[str, Any],
    training_audit: dict[str, Any],
    checkpoint_audit: dict[str, str],
    training_protocol_sha256: str,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    del training_protocol, training_audit
    if _FULLSCALE_CONFIG is None or _FULLSCALE_CONFIG_SHA256 is None:
        raise RuntimeError("full-scale Development config was not loaded")
    if training_protocol_sha256 != _FULLSCALE_CONFIG_SHA256:
        raise ValueError("full-scale checkpoint config identity differs")

    model, model_audit, _ = fullscale.build_w35_model(_FULLSCALE_CONFIG, device)
    checkpoint = torch.load(
        checkpoint_audit["path"], map_location="cpu", weights_only=False
    )
    state = _validate_checkpoint_metadata(
        checkpoint,
        config=_FULLSCALE_CONFIG,
        config_sha256=_FULLSCALE_CONFIG_SHA256,
    )
    phases = _FULLSCALE_CONFIG["training"]["phases"]
    roles = {str(role) for phase in phases for role in phase["train_roles"]}
    top_count = max(int(phase["top_decoder_layer_count"]) for phase in phases)
    base = model.language_model.get_base_model()
    decoder_count = len(base.model.layers)
    top_layers = set(range(decoder_count - top_count, decoder_count))
    model_state = model.state_dict()
    expected = {
        name
        for name in model_state
        if w29.parameter_role(name, top_decoder_layers=top_layers) in roles
    }
    if set(state) != expected:
        missing = sorted(expected.difference(state))[:3]
        extra = sorted(set(state).difference(expected))[:3]
        raise ValueError(
            f"full-scale checkpoint tensor names differ: missing={missing}, extra={extra}"
        )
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
        raise ValueError(f"full-scale checkpoint tensor mismatch: {mismatches[:3]}")

    w29.load_trainable_state(model, state)
    model.moe_controller.router_locked = True
    for layer in model.moe_controller.layers:
        layer.router.active_noise = 0.0
    model.requires_grad_(False).eval()
    checkpoint_model_audit = {
        "path": str(Path(checkpoint_audit["path"]).resolve()),
        "sha256": checkpoint_audit["sha256"],
        "tensor_count": len(state),
        "parameter_count": sum(int(value.numel()) for value in state.values()),
        "tensor_names_sha256": hashlib.sha256(
            "\n".join(sorted(state)).encode()
        ).hexdigest(),
        "optimizer_steps": int(checkpoint["optimizer_steps"]),
        "sample_exposures": int(checkpoint["sample_exposures"]),
    }
    del checkpoint, state, model_state
    gc.collect()
    return model, {
        **model_audit,
        "fullscale_checkpoint": checkpoint_model_audit,
        "router_locked_for_evaluation": True,
    }


def main() -> None:
    raw.load_protocol = load_fullscale_protocol
    raw.build_frozen_w29 = build_frozen_fullscale
    raw.RESULT_STATUS = RESULT_STATUS
    raw.RAW_LABEL = RAW_LABEL
    raw.main()


if __name__ == "__main__":
    main()
