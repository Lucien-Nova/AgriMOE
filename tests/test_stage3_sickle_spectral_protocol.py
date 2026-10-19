from pathlib import Path

import pytest
import torch

from agrimoe.data import AgriculturalSemantics, Stage2Sample, VisionLanguageSample
from scripts.evaluate_stage3_sickle_spectral_interventions import (
    CROP_TASK_ID,
    TRANSPLANT_TASK_ID,
    build_checks,
    identify_experts,
    set_specialist_adapters_only_trainable,
    split_task_samples,
    validate_checkpoint_vocabulary,
)


def _metric(loss: float, load: list[float], entropy: float = 0.8) -> dict:
    return {
        "loss": loss,
        "routing": {"expert_load": load, "normalized_entropy": entropy},
    }


def _sample(task_id: int) -> VisionLanguageSample:
    stage2 = Stage2Sample(
        sample_id=str(task_id),
        visual_tokens=torch.zeros(2, 4),
        modality_ids=torch.zeros(2, dtype=torch.long),
        semantics=AgriculturalSemantics(task_id=task_id),
    )
    return VisionLanguageSample(stage2, "question", "answer")


def test_split_task_samples_uses_independent_task_ids() -> None:
    split = split_task_samples([_sample(CROP_TASK_ID), _sample(TRANSPLANT_TASK_ID)])

    assert len(split["crop"]) == 1
    assert len(split["transplant"]) == 1


def test_router_candidate_must_match_causal_expert_and_both_tasks() -> None:
    baseline = {
        "control_rgb": _metric(1.0, [0.25] * 4),
        "crop_rgb": _metric(1.0, [0.30, 0.30, 0.20, 0.20]),
        "crop_msi": _metric(1.0, [0.20, 0.50, 0.15, 0.15]),
        "transplant_rgb": _metric(1.0, [0.30, 0.30, 0.20, 0.20]),
        "transplant_msi": _metric(1.0, [0.20, 0.50, 0.15, 0.15]),
    }
    dropped = {}
    for expert in range(4):
        damage = 0.4 if expert == 1 else 0.05
        dropped[expert] = {
            domain: _metric(
                metric["loss"] + (damage if domain.endswith("msi") else 0.01),
                metric["routing"]["expert_load"],
            )
            for domain, metric in baseline.items()
        }
    identity = identify_experts(baseline, dropped)
    random_routing = {
        domain: _metric(metric["loss"] + (0.2 if domain.endswith("msi") else 0.0), [0.25] * 4)
        for domain, metric in baseline.items()
    }
    swapped = random_routing

    checks = build_checks(
        baseline,
        dropped,
        random_routing,
        swapped,
        identity,
        pre_training_control={"loss": 1.0},
    )

    assert identity["router_preferred_msi_expert"] == 1
    assert identity["causal_spectral_expert"] == 1
    assert identity["comparison_expert"] != identity["router_preferred_msi_expert"]
    assert all(checks.values())


def test_checkpoint_vocabulary_mismatch_fails_before_training(tmp_path: Path) -> None:
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(
        {
            "trainable_model": {
                "stage2_model.query_model.concept_bank.concept_embeddings": torch.zeros(12, 8)
            }
        },
        checkpoint,
    )

    with pytest.raises(ValueError, match="expects 12"):
        validate_checkpoint_vocabulary(checkpoint, expected_size=6)


def test_specialist_only_mode_freezes_every_bypass_parameter() -> None:
    model = torch.nn.Module()
    model.mlp = torch.nn.Module()
    model.mlp.specialists = torch.nn.ModuleList(
        [
            torch.nn.ModuleDict(
                {
                    "adapter": torch.nn.Linear(2, 2),
                    "dense_ffn": torch.nn.Linear(2, 2),
                }
            )
        ]
    )
    model.query_former = torch.nn.Linear(2, 2)

    names = set_specialist_adapters_only_trainable(model)

    assert names == {"mlp.specialists.0.adapter.weight", "mlp.specialists.0.adapter.bias"}
    assert all(
        parameter.requires_grad == (name in names)
        for name, parameter in model.named_parameters()
    )
