from types import SimpleNamespace

import torch
from torch import nn

from agrimoe.models.language.qwen_bridge import (
    PredictedConceptLanguageResidual,
    PredictedConceptPrefix,
)


class TinyTokenizer:
    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        del add_special_tokens
        return [1 + sum(text.encode()) % 15]


class TinyLanguageModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embeddings = nn.Embedding(16, 8)
        self.config = SimpleNamespace(hidden_size=8)

    def get_input_embeddings(self) -> nn.Embedding:
        return self.embeddings


def build_residual() -> PredictedConceptLanguageResidual:
    return PredictedConceptLanguageResidual(
        TinyLanguageModel(),
        TinyTokenizer(),
        {
            "crop": ("apple", "corn", "rice"),
            "disease": ("healthy", "rust", "blight"),
        },
        {"crop": (0, 3), "disease": (3, 6)},
        top_k=2,
        temperature=0.5,
    )


def test_predicted_concept_residual_is_zero_initialized_and_differentiable() -> None:
    module = build_residual()
    visual_queries = torch.randn(2, 4, 8, requires_grad=True)
    query_mask = torch.ones(2, 4, dtype=torch.bool)
    logits = torch.randn(2, 6, requires_grad=True)
    parent = visual_queries.clone()
    output = module(visual_queries, query_mask, logits)
    assert torch.equal(output, parent)

    with torch.no_grad():
        module.gates.fill_(0.5)
    output = module(visual_queries, query_mask, logits)
    assert not torch.equal(output[:, :2], parent[:, :2])
    assert torch.equal(output[:, 2:], parent[:, 2:])
    output.sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0


def test_predicted_concept_residual_depends_only_on_predictions() -> None:
    module = build_residual()
    with torch.no_grad():
        module.gates.fill_(0.5)
    visual_queries = torch.randn(2, 4, 8)
    query_mask = torch.ones(2, 4, dtype=torch.bool)
    logits = torch.randn(2, 6)
    first = module(visual_queries, query_mask, logits)
    # There is intentionally no target-label argument: identical predictions must produce
    # identical prefixes regardless of any external supervision tensor.
    second = module(visual_queries, query_mask, logits.clone())
    assert torch.equal(first, second)


def test_predicted_concept_prefix_adds_four_differentiable_slots() -> None:
    module = PredictedConceptPrefix(
        TinyLanguageModel(),
        TinyTokenizer(),
        {
            "crop": ("apple", "corn", "rice"),
            "disease": ("healthy", "rust", "blight"),
        },
        {"crop": (0, 3), "disease": (3, 6)},
        top_k=2,
        temperature=0.5,
    )
    visual_queries = torch.randn(2, 4, 8)
    query_mask = torch.tensor([[True] * 4, [True, True, False, False]])
    logits = torch.randn(2, 6, requires_grad=True)
    output, output_mask = module(visual_queries, query_mask, logits)
    assert output.shape == (2, 8, 8)
    assert output_mask[:, :4].all()
    assert torch.equal(output[:, 4:], visual_queries)
    assert torch.equal(output_mask[:, 4:], query_mask)
    output[:, :4].sum().backward()
    assert logits.grad is not None
    assert torch.isfinite(logits.grad).all()
    assert logits.grad.abs().sum() > 0
