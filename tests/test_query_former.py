import pytest
import torch

from agrimoe.models.query_former import FixedQueryFormer


def build_model() -> FixedQueryFormer:
    return FixedQueryFormer(
        hidden_dim=32,
        num_queries=6,
        num_layers=2,
        num_heads=4,
        feedforward_dim=64,
        dropout=0.0,
    )


def test_fixed_query_former_shapes_attention_and_gradients() -> None:
    model = build_model()
    visual_tokens = torch.randn(3, 10, 32, requires_grad=True)
    visual_mask = torch.ones(3, 10, dtype=torch.bool)
    visual_mask[:, -2:] = False

    output = model(visual_tokens, visual_mask, return_attention=True)
    assert output["query_tokens"].shape == (3, 6, 32)
    assert len(output["attention_maps"]) == 2
    assert output["attention_maps"][0].shape == (3, 4, 6, 10)
    # Masked visual tokens must receive exactly zero cross-attention probability.
    assert output["attention_maps"][0][..., -2:].count_nonzero() == 0

    output["query_tokens"].square().mean().backward()
    assert torch.isfinite(visual_tokens.grad).all()
    assert torch.isfinite(model.learnable_queries.grad).all()


def test_fixed_query_former_rejects_fully_masked_samples() -> None:
    model = build_model()
    with pytest.raises(ValueError, match="at least one valid"):
        model(torch.randn(2, 5, 32), torch.zeros(2, 5, dtype=torch.bool))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for fp16 attention")
def test_fixed_query_former_supports_mixed_precision_cuda() -> None:
    model = build_model().cuda()
    visual_tokens = torch.randn(2, 8, 32, device="cuda")
    visual_mask = torch.ones(2, 8, dtype=torch.bool, device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        output = model(visual_tokens, visual_mask)
    assert torch.isfinite(output["query_tokens"]).all()
