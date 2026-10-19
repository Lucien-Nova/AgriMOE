#!/usr/bin/env python3
"""Continue W35 from Train only with a structured-answer rescue objective."""

from __future__ import annotations

from typing import Any

import torch

from agrimoe.data import VisionLanguageBatch, VisionLanguageSample
from agrimoe.models.language.answer_mode_router import answer_mode_spec
from scripts import train_uft_r2s_w29_unified_batch1 as w29
from scripts import train_uft_r2s_w35_answer_mode as w35

W35_PROTOCOL_SHA256 = "9b6cb03082762bf47d9dcdf55ba0d2f8f9e858f0c46aa5a68155851e93f87fdb"
W35_TRAINING_SCOPE = "AgriMoE UFT-R2-S W35 answer-mode-aware Train-only continuation"
STRUCTURED_MODES = {"numeric", "numeric_range", "short"}


def validate_w37_boundary(protocol: dict[str, Any]) -> None:
    """Keep the continuation strictly inside the Train-only update boundary."""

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
        raise PermissionError("W37 protocol crossed its Train-only boundary")


def load_answer_mode_training_data(
    protocol: dict[str, Any], mode: str
) -> tuple[dict[str, list[VisionLanguageSample]], dict[str, list[dict[str, Any]]]]:
    """Reuse W35's frozen answer-mode enrichment without changing source data."""

    samples, metadata = w35.load_answer_mode_training_data(protocol, mode)
    for partition, partition_samples in samples.items():
        for sample in partition_samples:
            answer_mode_spec(sample.answer_mode, validate_candidates=False)
        if len(partition_samples) != len(metadata[partition]):
            raise ValueError("W37 sample and metadata counts differ")
    return samples, metadata


def build_w35_checkpoint_model(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    w24_protocol: dict[str, Any],
    w25_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Build W29's architecture, then restore the complete W35 Train-only state."""

    model, model_audit = w35.build_w29_checkpoint_model(
        protocol, audit, w24_protocol, w25_protocol, device
    )
    specification = audit["parents"]["w35_checkpoint"]
    checkpoint = torch.load(specification["path"], map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state")
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("scope") != W35_TRAINING_SCOPE
        or checkpoint.get("protocol_sha256") != W35_PROTOCOL_SHA256
        or int(checkpoint.get("optimizer_steps", -1)) != 300
        or not isinstance(state, dict)
        or not state
    ):
        raise ValueError("W37 W35 parent checkpoint lineage differs")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError("W37 W35 parent checkpoint has unexpected tensors")
    return model, {
        **model_audit,
        "w35_parent_checkpoint_sha256": specification["sha256"],
        "w35_parent_optimizer_steps": int(checkpoint["optimizer_steps"]),
        "w35_parent_missing_frozen_tensor_count": len(incompatible.missing_keys),
    }


def structured_rescue_response_loss(
    model: torch.nn.Module,
    batch: VisionLanguageBatch,
    candidates: tuple[str, ...],
    objective: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    """Keep candidate ranking for choice and use causal CE for structured/short modes."""

    if len(batch.answer_modes) != 1:
        raise ValueError("W37 requires one answer mode per micro-batch")
    mode = batch.answer_modes[0]
    answer_mode_spec(mode, validate_candidates=False)
    ranking_candidates = () if mode in STRUCTURED_MODES else candidates
    total, audit, visual_summary = w35.answer_mode_weighted_response_loss(
        model, batch, ranking_candidates, objective
    )
    return total, {
        **audit,
        "candidate_ranking_disabled_for_structured": float(mode in STRUCTURED_MODES),
    }, visual_summary


def main() -> None:
    """Patch W29's execution seams while preserving its exact audit machinery."""

    w29.EXPECTED_STATUS = "W37_STRUCTURED_RESCUE_PREREGISTERED"
    w29.RESULT_STATUS = {
        "smoke": "W37_STRUCTURED_RESCUE_SMOKE_PASSED",
        "primary": "W37_STRUCTURED_RESCUE_TRAINING_COMPLETED_DEVELOPMENT_PENDING",
    }
    w29.validate_boundary = validate_w37_boundary
    w29.w24_v5.load_structured_training_data = load_answer_mode_training_data
    w29.build_model = build_w35_checkpoint_model
    w29.response_loss = structured_rescue_response_loss
    w29.main()


if __name__ == "__main__":
    main()
