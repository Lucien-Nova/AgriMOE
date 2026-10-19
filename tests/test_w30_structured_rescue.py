from __future__ import annotations

import pytest
import torch
from torch import nn

from agrimoe.data import Stage2Batch, VisionLanguageBatch
from scripts import train_uft_r2s_w30_structured_rescue as w30


def batch(answer: str = "yes") -> VisionLanguageBatch:
    stage2 = Stage2Batch(
        visual_tokens=torch.zeros(1, 1, 4),
        visual_mask=torch.ones(1, 1, dtype=torch.bool),
        modality_ids=torch.zeros(1, 1, dtype=torch.long),
        task_ids=torch.zeros(1, dtype=torch.long),
        task_mask=torch.ones(1, dtype=torch.bool),
        task_descriptions=(None,),
        concept_targets=torch.zeros(1, 1),
        concept_mask=torch.ones(1, 1, dtype=torch.bool),
        text_embeddings=None,
        text_mask=torch.zeros(1, dtype=torch.bool),
        sample_ids=("w30-test",),
        pair_ids=(None,),
        vocabulary_version="test",
    )
    return VisionLanguageBatch(stage2, ("Question",), (answer,))


class CandidateToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.logits = nn.Parameter(torch.tensor([0.0, 1.0, 2.0]))
        self.index = {"yes": 0, "no": 1, "rural": 2}

    def forward(self, candidate_batch: VisionLanguageBatch) -> dict[str, torch.Tensor]:
        values = [self.logits[self.index[answer.lower()]] for answer in candidate_batch.answers]
        return {"per_sample_language_loss": -torch.stack(values)}


def test_all_candidate_loss_is_differentiable_and_normalized() -> None:
    model = CandidateToyModel()
    loss = w30.differentiable_candidate_loss(model, batch(), ("yes", "no", "rural"))
    assert loss.ndim == 0
    loss.backward()
    assert model.logits.grad is not None
    assert torch.isfinite(loss)
    assert model.logits.grad[0] < 0


def test_all_candidate_loss_rejects_duplicate_normalized_gold() -> None:
    model = CandidateToyModel()
    with pytest.raises(ValueError, match="exactly one"):
        w30.differentiable_candidate_loss(model, batch(), ("yes", "Yes", "no"))


def _protocol() -> dict[str, object]:
    phase = {
        "sample_exposures": 16,
        "optimizer_steps": 1,
        "micro_batch_size": 1,
        "accumulation_steps": 16,
    }
    return {
        "status": w30.EXPECTED_STATUS,
        "data_boundary": {
            "allowed_source_partitions": ["train", "development"],
            "parameter_updates_from": ["train_fit"],
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "formal_evaluation_authorized": False,
            "existing_consumed_formal_manifests_may_be_reused": False,
        },
        "sampling": {"answer_mode_weights": dict.fromkeys(w30.ANSWER_MODES, 0.2)},
        "response_objective": {
            "differentiable_candidate_max": 13,
            "gold_ce_weight": 0.25,
            "ranking_weight": 0.75,
        },
        "training": {
            "gradient_checkpointing": False,
            "smoke_phase": dict(phase),
            "phases": [dict(phase)],
            "total_sample_exposures": 16,
            "total_optimizer_steps": 1,
        },
    }


def test_protocol_shape_requires_batch_one_and_balanced_response_weights() -> None:
    protocol = _protocol()
    w30.validate_protocol_shape(protocol)
    protocol["training"]["phases"][0]["micro_batch_size"] = 2
    with pytest.raises(ValueError, match="batch-one"):
        w30.validate_protocol_shape(protocol)
