#!/usr/bin/env python3
"""Run the W35 Train-only answer-mode-aware continuation from the W29 checkpoint."""

from __future__ import annotations

from typing import Any

import torch

from agrimoe.data import VisionLanguageBatch, VisionLanguageSample
from agrimoe.models.language.answer_mode_router import answer_mode_spec
from scripts import train_uft_r2s_w29_unified_batch1 as w29

_BASE_LOAD_DATA = w29.w24_v5.load_structured_training_data
_BASE_BUILD_MODEL = w29.build_model
_BASE_RESPONSE_LOSS = w29.response_loss
W29_PRIMARY_PROTOCOL_SHA256 = (
    "285b7153c585bc6eb453c4af146355b2382f2393d4622d25586568494fbab1b3"
)


def validate_w35_boundary(protocol: dict[str, Any]) -> None:
    """Keep W35 strictly Train-only while reusing W29's shape checks."""

    boundary = protocol.get("data_boundary", {})
    if (
        set(boundary.get("allowed_source_partitions", ())) != {"train"}
        or boundary.get("parameter_updates_from") != ["train_fit"]
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or int(boundary.get("formal_consumption_markers", -1)) != 0
        or boundary.get("formal_evaluation_authorized") is not False
        or boundary.get("existing_consumed_formal_manifests_may_be_reused") is not False
    ):
        raise PermissionError("W35 protocol crossed its Train-only boundary")


def load_answer_mode_training_data(
    protocol: dict[str, Any], mode: str
) -> tuple[dict[str, list[VisionLanguageSample]], dict[str, list[dict[str, Any]]]]:
    """Attach the frozen source answer mode to each W29-compatible sample."""

    samples, metadata = _BASE_LOAD_DATA(protocol, mode)
    enriched_samples: dict[str, list[VisionLanguageSample]] = {}
    for partition, partition_samples in samples.items():
        partition_metadata = metadata[partition]
        if len(partition_samples) != len(partition_metadata):
            raise ValueError("W35 sample and metadata counts differ")
        enriched = []
        for sample, item in zip(partition_samples, partition_metadata):
            mode_name = str(item.get("answer_mode", ""))
            answer_mode_spec(mode_name, validate_candidates=False)
            enriched.append(
                VisionLanguageSample(
                    sample.stage2,
                    sample.question,
                    sample.answer,
                    answer_mode=mode_name,
                )
            )
        enriched_samples[partition] = enriched
    return enriched_samples, metadata


def build_w29_checkpoint_model(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    w24_protocol: dict[str, Any],
    w25_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build the frozen W29 architecture and restore its Train-only state."""

    model, model_audit = _BASE_BUILD_MODEL(
        protocol, audit, w24_protocol, w25_protocol, device
    )
    specification = audit["parents"]["w29_checkpoint"]
    checkpoint = torch.load(specification["path"], map_location="cpu", weights_only=False)
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("protocol_sha256") != W29_PRIMARY_PROTOCOL_SHA256
        or checkpoint.get("scope")
        != "AgriMoE UFT-R2-S W29 primary batch-one unified Train-only training"
    ):
        raise ValueError("W35 W29 parent checkpoint lineage differs")
    state = checkpoint.get("model_state")
    if not isinstance(state, dict) or not state:
        raise ValueError("W35 W29 parent checkpoint has no model state")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError("W35 W29 parent checkpoint has unexpected tensors")
    return model, {
        **model_audit,
        "w29_parent_checkpoint_sha256": specification["sha256"],
        "w29_parent_optimizer_steps": int(checkpoint.get("optimizer_steps", -1)),
        "w29_parent_missing_frozen_tensor_count": len(incompatible.missing_keys),
    }


def answer_mode_weighted_response_loss(
    model: torch.nn.Module,
    batch: VisionLanguageBatch,
    candidates: tuple[str, ...],
    objective: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Apply a preregistered per-mode weight to the W29 response objective."""

    if len(batch.answer_modes) != 1:
        raise ValueError("W35 requires one answer mode per micro-batch")
    mode = batch.answer_modes[0]
    answer_mode_spec(mode, validate_candidates=False)
    total, audit, visual_summary = _BASE_RESPONSE_LOSS(
        model, batch, candidates, objective
    )
    weights = objective.get("answer_mode_loss_weights", {})
    if set(weights) != set(w29.ANSWER_MODES):
        raise ValueError("W35 answer-mode loss weights do not cover W29 modes")
    weight = float(weights[mode])
    if weight <= 0:
        raise ValueError("W35 answer-mode loss weights must be positive")
    return (
        total * weight,
        {**audit, "answer_mode_weight": weight},
        visual_summary,
    )


def main() -> None:
    """Patch only the W29 execution seams, retaining its checkpoint/resume machinery."""

    w29.EXPECTED_STATUS = "W35_ANSWER_MODE_DEVELOPMENT_PREREGISTERED_RETRY_2"
    w29.RESULT_STATUS = {
        "smoke": "W35_ANSWER_MODE_SMOKE_PASSED",
        "primary": "W35_ANSWER_MODE_TRAINING_COMPLETED_DEVELOPMENT_PENDING",
    }
    w29.validate_boundary = validate_w35_boundary
    w29.w24_v5.load_structured_training_data = load_answer_mode_training_data
    w29.build_model = build_w29_checkpoint_model
    w29.response_loss = answer_mode_weighted_response_loss
    w29.main()


if __name__ == "__main__":
    main()
