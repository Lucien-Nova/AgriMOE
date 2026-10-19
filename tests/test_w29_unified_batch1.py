from __future__ import annotations

from dataclasses import replace

import pytest
import torch
from torch import nn

from agrimoe.data import (
    AgriculturalSemantics,
    Stage2Batch,
    Stage2Sample,
    VisionLanguageSample,
)
from agrimoe.models.moe.qwen_revision5 import QwenRevision5MoEController
from agrimoe.models.moe.semantic_revision5 import (
    Revision5SemanticMoEConfig,
    Revision5SemanticSparseMoE,
)
from scripts import train_uft_r2s_w29_unified_batch1 as w29


def sample(sample_id: str, pair_id: str | None = None) -> VisionLanguageSample:
    stage2 = Stage2Sample(
        sample_id=sample_id,
        visual_tokens=torch.zeros(2, 256),
        modality_ids=torch.zeros(2, dtype=torch.long),
        semantics=AgriculturalSemantics(task_id=0),
        pair_id=pair_id,
    )
    return VisionLanguageSample(stage2, "Question", "yes")


def test_group_identity_keeps_pair_and_spectral_views_together() -> None:
    assert w29.group_identity(sample("a", "pair-a")) == "pair-a"
    rgb = w29.group_identity(sample("whu-1:rgb"))
    hsi = w29.group_identity(sample("whu-1:hsi"))
    assert rgb == hsi


def test_grouped_split_has_no_pair_overlap_and_is_deterministic() -> None:
    samples = [
        sample(f"sample-{index}:{view}", f"pair-{index}")
        for index in range(100)
        for view in ("rgb", "hsi")
    ]
    first = w29.split_train_indices(samples, 0.1, "salt")
    second = w29.split_train_indices(samples, 0.1, "salt")
    assert first == second
    fit, monitor, audit = first
    fit_pairs = {w29.group_identity(samples[index]) for index in fit}
    monitor_pairs = {w29.group_identity(samples[index]) for index in monitor}
    assert fit_pairs.isdisjoint(monitor_pairs)
    assert audit["group_overlap_count"] == 0


def test_choice_candidates_come_from_frozen_prompt_letters() -> None:
    prompt = (
        "Question\n\nOptions:\nA. apple\nB. pear\nC. corn\n\n"
        "Answer with only one uppercase option letter."
    )
    assert w29.extract_choice_candidates(prompt) == ("A", "B", "C")
    assert w29.extract_choice_candidates("No choices") == ()


def test_training_candidates_fail_closed_when_gold_is_missing() -> None:
    row = {"dataset": "EarthVQA", "task_id": 7, "answer_mode": "short"}
    groups = {
        "EarthVQA::7::short": {
            "candidates": (("yes", 3), ("no", 2)),
        }
    }
    current = sample("x")
    assert w29.training_candidates(current, row, groups) == ("yes", "no")
    assert (
        w29.training_candidates(replace(current, answer="unknown"), row, groups) == ()
    )


def test_candidate_audit_requires_exact_eight_small_groups() -> None:
    rows = [
        {
            "key": f"D::{index}::short",
            "eligible_for_candidate_decoding": True,
            "train_candidates": [
                {"answer": "yes", "count": 2},
                {"answer": "no", "count": 1},
            ],
        }
        for index in range(8)
    ]
    payload = {
        "status": "W24_V7_TRAIN_ONLY_CANDIDATE_AUDIT_COMPLETED",
        "audit_passed": True,
        "candidate_audit": {"groups": rows},
    }
    assert len(w29.load_candidate_groups(payload)) == 8
    with pytest.raises(ValueError, match="exactly eight"):
        w29.load_candidate_groups(
            {**payload, "candidate_audit": {"groups": rows[:-1]}}
        )


def test_w25_parent_audit_maps_protocol_and_checkpoint() -> None:
    audit = {
        "parents": {
            "w24_protocol": {"path": "protocol", "sha256": "a"},
            "w24_checkpoint": {"path": "checkpoint", "sha256": "b"},
        }
    }
    mapped = w29.w25_parent_audit(audit)["parents"]
    assert mapped["v7_training_protocol"] == audit["parents"]["w24_protocol"]
    assert mapped["v7_checkpoint"] == audit["parents"]["w24_checkpoint"]


def test_protocol_retry_merge_is_recursive_and_non_mutating() -> None:
    base = {"execution": {"modes": {"smoke": {"output": "old"}}}, "keep": 1}
    override = {"execution": {"modes": {"smoke": {"output": "new"}}}}
    merged = w29.merge_protocol(base, override)
    assert merged["execution"]["modes"]["smoke"]["output"] == "new"
    assert merged["keep"] == 1
    assert base["execution"]["modes"]["smoke"]["output"] == "old"


def test_protocol_shape_requires_batch_one_and_exact_budgets() -> None:
    phase = {
        "sample_exposures": 32,
        "optimizer_steps": 2,
        "micro_batch_size": 1,
        "accumulation_steps": 16,
    }
    protocol = {
        "status": w29.EXPECTED_STATUS,
        "data_boundary": {
            "allowed_source_partitions": ["train", "development"],
            "parameter_updates_from": ["train_fit"],
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "formal_evaluation_authorized": False,
            "existing_consumed_formal_manifests_may_be_reused": False,
        },
        "sampling": {
            "answer_mode_weights": {
                "choice": 0.05,
                "generation": 0.4,
                "numeric": 0.1,
                "numeric_range": 0.15,
                "short": 0.3,
            }
        },
        "training": {
            "gradient_checkpointing": False,
            "smoke_phase": dict(phase),
            "phases": [dict(phase)],
            "total_sample_exposures": 32,
            "total_optimizer_steps": 2,
        },
    }
    w29.validate_protocol_shape(protocol)
    protocol["training"]["phases"][0]["micro_batch_size"] = 2
    with pytest.raises(ValueError, match="batch-one"):
        w29.validate_protocol_shape(protocol)


def test_protocol_rejects_context_unsafe_gradient_checkpointing() -> None:
    phase = {
        "sample_exposures": 16,
        "optimizer_steps": 1,
        "micro_batch_size": 1,
        "accumulation_steps": 16,
    }
    protocol = {
        "status": w29.EXPECTED_STATUS,
        "data_boundary": {
            "allowed_source_partitions": ["train", "development"],
            "parameter_updates_from": ["train_fit"],
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "formal_evaluation_authorized": False,
            "existing_consumed_formal_manifests_may_be_reused": False,
        },
        "sampling": {
            "answer_mode_weights": {
                "choice": 0.05,
                "generation": 0.4,
                "numeric": 0.1,
                "numeric_range": 0.15,
                "short": 0.3,
            }
        },
        "training": {
            "gradient_checkpointing": True,
            "smoke_phase": phase,
            "phases": [phase],
            "total_sample_exposures": 16,
            "total_optimizer_steps": 1,
        },
    }
    with pytest.raises(ValueError, match="route context"):
        w29.validate_protocol_shape(protocol)


def test_router_sidecar_uses_revision5_branches_and_cached_visual_summary() -> None:
    config = Revision5SemanticMoEConfig(
        hidden_size=8,
        num_tasks=2,
        num_concepts=3,
        condition_dim=4,
        visual_feature_dim=6,
        initialization_noise=0.0,
        router_noise=0.0,
    )
    layer = Revision5SemanticSparseMoE(nn.Linear(8, 8, bias=False), config)
    layer.set_semantic_enabled(True)
    controller = QwenRevision5MoEController([layer], (0,))
    batch = Stage2Batch(
        visual_tokens=torch.randn(2, 1, 6),
        visual_mask=torch.ones(2, 1, dtype=torch.bool),
        modality_ids=torch.tensor([[0], [1]]),
        task_ids=torch.tensor([0, 1]),
        task_mask=torch.ones(2, dtype=torch.bool),
        task_descriptions=(None, None),
        concept_targets=torch.zeros(2, 3),
        concept_mask=torch.ones(2, 3, dtype=torch.bool),
        text_embeddings=None,
        text_mask=torch.zeros(2, dtype=torch.bool),
        sample_ids=("a", "b"),
        pair_ids=(None, None),
        vocabulary_version="test",
    )
    visual_summary = torch.randn(2, 6, requires_grad=True)
    loss, audit = w29.differentiable_router_sidecar(
        controller,
        batch,
        visual_summary,
        {
            "task_mi_weight_within_sidecar": 0.5,
            "balance_weight_within_sidecar": 0.3,
            "modality_mi_weight_within_sidecar": 0.15,
            "z_loss_weight_within_sidecar": 0.05,
        },
    )
    loss.backward()

    assert audit["visual_summary_shape"] == [2, 6]
    assert layer.router.modality_projection.weight.grad is not None
    assert visual_summary.grad is None
