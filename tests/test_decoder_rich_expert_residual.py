from dataclasses import replace

import torch
from torch import nn

from agrimoe.models.language.decoder_rich_expert_residual import (
    AtomicExpertFeatureConcatenator,
    DirectRichExpertDecoderResidual,
)
from agrimoe.models.moe.semantic import SemanticRouterContext


class ContextFFN(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        self.context = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden_states)


def context(features: torch.Tensor) -> SemanticRouterContext:
    batch_size = len(features)
    return SemanticRouterContext(
        task_ids=torch.arange(batch_size),
        task_mask=torch.ones(batch_size, dtype=torch.bool),
        concept_targets=torch.zeros(batch_size, 1),
        concept_mask=torch.zeros(batch_size, 1, dtype=torch.bool),
        modality_ids=torch.zeros(batch_size, 1, dtype=torch.long),
        visual_mask=torch.ones(batch_size, 1, dtype=torch.bool),
        visual_summary=torch.zeros(batch_size, 4),
        decoder_expert_features=features,
    )


def test_zero_initialization_preserves_parent_exactly() -> None:
    base = ContextFFN(hidden_size=8)
    module = DirectRichExpertDecoderResidual(
        base, hidden_size=8, rank=4, num_tasks=3
    )
    base.context = context(torch.randn(2, AtomicExpertFeatureConcatenator.output_dim))
    hidden = torch.randn(2, 5, 8)

    assert torch.equal(module(hidden), base(hidden))


def test_direct_features_receive_gradient_and_suppress_to_parent() -> None:
    base = ContextFFN(hidden_size=8)
    module = DirectRichExpertDecoderResidual(
        base, hidden_size=8, rank=4, num_tasks=3
    )
    nn.init.normal_(module.output_projection.weight)
    nn.init.normal_(module.task_gate.weight)
    features = torch.randn(
        2, AtomicExpertFeatureConcatenator.output_dim, requires_grad=True
    )
    base.context = context(features)
    hidden = torch.randn(2, 5, 8)

    output = module(hidden)
    output.sum().backward()
    assert features.grad is not None
    assert features.grad.abs().sum() > 0

    base.context = replace(base.context, decoder_expert_features=features.detach())
    with module.without_expert_condition():
        assert torch.equal(module(hidden), base(hidden))
