import pytest
import torch

from agrimoe.models.language.local_entity_probe import (
    DualLocalEntityProbe,
    MaskedGatedAttentionPool,
    masked_visual_statistics,
)


def test_masked_visual_statistics_ignore_padding() -> None:
    tokens = torch.tensor(
        [[[1.0, 2.0], [3.0, 4.0], [100.0, 100.0]]]
    )
    mask = torch.tensor([[True, True, False]])
    observed = masked_visual_statistics(tokens, mask)
    expected = torch.tensor([[2.0, 3.0, 1.0, 1.0, 3.0, 4.0]])
    assert torch.allclose(observed, expected)


def test_local_attention_is_normalized_over_valid_tokens() -> None:
    pool = MaskedGatedAttentionPool(8, 12, 3)
    tokens = torch.randn(2, 5, 8)
    mask = torch.tensor(
        [[True, True, True, False, False], [True, True, True, True, True]]
    )
    pooled, attention = pool(tokens, mask)
    assert pooled.shape == (2, 24)
    assert attention.shape == (2, 5, 3)
    assert torch.allclose(attention.sum(dim=1), torch.ones(2, 3))
    assert torch.count_nonzero(attention[0, 3:]) == 0


def test_dual_probe_supports_hybrid_pooling_and_gradients() -> None:
    model = DualLocalEntityProbe(
        8,
        4,
        7,
        crop_pooling="global",
        disease_pooling="fused",
        pair_classes=5,
        hidden_dim=12,
        attention_hidden_dim=10,
        attention_heads=2,
    )
    tokens = torch.randn(3, 6, 8, requires_grad=True)
    mask = torch.ones(3, 6, dtype=torch.bool)
    output = model(tokens, mask)
    assert output["crop_logits"].shape == (3, 4)
    assert output["disease_logits"].shape == (3, 7)
    assert output["pair_logits"].shape == (3, 5)
    assert output["crop_attention"] is None
    assert output["disease_attention"].shape == (3, 6, 2)
    assert output["pair_attention"].shape == (3, 6, 2)
    (
        output["crop_logits"].sum()
        + output["disease_logits"].sum()
        + output["pair_logits"].sum()
    ).backward()
    assert torch.isfinite(tokens.grad).all()


def test_probe_rejects_fully_masked_sample() -> None:
    pool = MaskedGatedAttentionPool(4, 8, 2)
    with pytest.raises(ValueError, match="at least one"):
        pool(torch.randn(1, 3, 4), torch.zeros(1, 3, dtype=torch.bool))
