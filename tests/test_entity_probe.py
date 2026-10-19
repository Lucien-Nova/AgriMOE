import torch

from agrimoe.models.language.entity_probe import (
    EntityProbe,
    effective_number_class_weights,
    focal_cross_entropy,
    logit_adjustment,
)


def test_entity_probe_and_long_tail_losses_are_finite() -> None:
    probe = EntityProbe(8, 3, hidden_dim=12, dropout=0.1)
    logits = probe(torch.randn(5, 8))
    counts = torch.tensor([100, 10, 1])
    weights = effective_number_class_weights(counts)
    loss = focal_cross_entropy(
        logits, torch.tensor([0, 1, 2, 0, 1]), class_weights=weights
    )
    assert logits.shape == (5, 3)
    assert torch.isfinite(loss)
    assert weights[2] > weights[1] > weights[0]
    assert logit_adjustment(counts)[0] > logit_adjustment(counts)[2]
