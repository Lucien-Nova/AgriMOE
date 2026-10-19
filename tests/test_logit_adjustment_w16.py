import torch
from torch.nn import functional as F

from scripts.train_select_uft_r2s_logit_adjustment_w16 import (
    disease_cross_entropy,
    weighted_class_counts,
)


def test_weighted_class_counts_follow_replay_mass() -> None:
    targets = torch.tensor([0, 0, 1, 2, 2])
    weights = torch.tensor([0.2, 0.3, 0.1, 0.15, 0.25], dtype=torch.float64)

    observed = weighted_class_counts(targets, weights, classes=4)

    expected = torch.tensor([0.5, 0.1, 0.4, 0.0], dtype=torch.float64)
    assert torch.allclose(observed, expected)


def test_zero_tau_matches_standard_cross_entropy() -> None:
    logits = torch.tensor([[1.0, -0.5], [-0.2, 0.4]], requires_grad=True)
    targets = torch.tensor([0, 1])
    class_mass = torch.tensor([0.8, 0.2])

    adjusted = disease_cross_entropy(logits, targets, class_mass, tau=0.0)
    control = F.cross_entropy(logits, targets)

    assert torch.allclose(adjusted, control)


def test_positive_tau_penalizes_head_prior_during_training() -> None:
    logits = torch.zeros(2, 2)
    targets = torch.tensor([0, 1])
    class_mass = torch.tensor([0.9, 0.1])

    head_loss = disease_cross_entropy(logits[:1], targets[:1], class_mass, tau=0.25)
    tail_loss = disease_cross_entropy(logits[1:], targets[1:], class_mass, tau=0.25)

    assert tail_loss > head_loss
