from __future__ import annotations

import torch
from torch import nn

from agrimoe.models.language.modality_isolated_bridge import RGBResidualTokenAdapter
from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss


def test_rgb_adapter_starts_as_exact_identity() -> None:
    adapter = RGBResidualTokenAdapter(4, 2)
    tokens = torch.randn(2, 3, 4)
    rgb_mask = torch.tensor([[True, False, False], [False, True, False]])

    adapted = adapter(tokens, rgb_mask)

    assert torch.equal(adapted, tokens)


def test_rgb_adapter_never_changes_unselected_tokens() -> None:
    adapter = RGBResidualTokenAdapter(4, 2)
    nn.init.constant_(adapter.up.weight, 0.5)
    nn.init.constant_(adapter.up.bias, 0.25)
    tokens = torch.randn(1, 3, 4)
    rgb_mask = torch.tensor([[True, False, False]])

    adapted = adapter(tokens, rgb_mask)

    assert not torch.equal(adapted[:, :1], tokens[:, :1])
    assert torch.equal(adapted[:, 1:], tokens[:, 1:])


def test_sample_balanced_objective_equalizes_answer_lengths() -> None:
    output = {
        "language_loss": torch.tensor(3.0),
        "per_sample_language_loss": torch.tensor([1.0, 5.0]),
        "stage2_loss": torch.tensor(2.0),
        "moe_loss": torch.tensor(0.5),
    }

    total, language = objective_aligned_loss(
        output,
        objective="sample-balanced",
        auxiliary_weight=0.2,
    )

    assert torch.equal(language, torch.tensor(3.0))
    assert torch.allclose(total, torch.tensor(3.9))


def test_standard_objective_preserves_existing_loss_definition() -> None:
    output = {
        "language_loss": torch.tensor(2.0),
        "per_sample_language_loss": torch.tensor([1.0, 5.0]),
        "stage2_loss": torch.tensor(1.5),
        "moe_loss": torch.tensor(0.1),
    }

    total, language = objective_aligned_loss(
        output,
        objective="standard",
        auxiliary_weight=0.2,
    )

    assert torch.equal(language, torch.tensor(2.0))
    assert torch.allclose(total, torch.tensor(2.4))
