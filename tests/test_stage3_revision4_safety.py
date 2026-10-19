from __future__ import annotations

import torch

from agrimoe.trainers.stage3_revision4_safety_trainer import (
    GroupDROCVaRState,
    answer_token_logit_distillation,
    compress_answer_token_distribution,
)


def test_answer_token_distillation_is_zero_for_identical_logits() -> None:
    torch.manual_seed(7)
    logits = torch.randn(2, 5, 41)
    labels = torch.tensor(
        [
            [-100, -100, 3, 4, 5],
            [-100, 7, 8, 9, 10],
        ]
    )
    teacher = compress_answer_token_distribution(logits, labels, top_k=8)
    loss, per_sample, token_risk = answer_token_logit_distillation(
        logits.clone(), labels, teacher
    )
    assert loss.item() < 1e-6
    assert torch.all(per_sample < 1e-6)
    assert torch.all(token_risk < 1e-6)


def test_answer_token_distillation_detects_changed_distribution() -> None:
    logits = torch.zeros(1, 4, 17)
    labels = torch.tensor([[-100, 2, 3, 4]])
    teacher = compress_answer_token_distribution(logits, labels, top_k=4)
    student = logits.clone()
    student[..., 16] = 8.0
    loss, _, _ = answer_token_logit_distillation(student, labels, teacher)
    assert loss.item() > 0.1


def test_group_dro_increases_weight_for_high_risk_task() -> None:
    state = GroupDROCVaRState(6, alpha=0.25, eta=0.05)
    risks = torch.tensor([0.1, 0.2, 2.0, 3.0])
    tasks = torch.tensor([0, 0, 3, 3])
    loss, diagnostics = state.loss(risks, tasks)
    assert loss.item() > 0
    assert diagnostics["weights"][3] > diagnostics["weights"][0]
