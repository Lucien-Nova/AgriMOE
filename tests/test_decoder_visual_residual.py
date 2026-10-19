import torch
from torch import nn

from agrimoe.models.language.decoder_visual_residual import (
    TaskConditionedDecoderVisualResidual,
)
from agrimoe.models.moe.semantic import SemanticRouterContext


class ContextFFN(nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.linear = nn.Linear(hidden_size, hidden_size, bias=False)
        self.context = None

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.linear(hidden_states)


def context(visual: torch.Tensor) -> SemanticRouterContext:
    batch_size = len(visual)
    return SemanticRouterContext(
        task_ids=torch.tensor([0, 1], dtype=torch.long)[:batch_size],
        task_mask=torch.ones(batch_size, dtype=torch.bool),
        concept_targets=torch.zeros(batch_size, 1),
        concept_mask=torch.zeros(batch_size, 1, dtype=torch.bool),
        modality_ids=torch.zeros(batch_size, 1, dtype=torch.long),
        visual_mask=torch.ones(batch_size, 1, dtype=torch.bool),
        visual_summary=visual,
    )


def test_zero_initialization_preserves_parent_ffn_exactly() -> None:
    base = ContextFFN(hidden_size=6)
    module = TaskConditionedDecoderVisualResidual(
        base, hidden_size=6, visual_size=4, rank=3, num_tasks=2
    )
    base.context = context(torch.randn(2, 4))
    hidden = torch.randn(2, 5, 6)

    assert torch.equal(module(hidden), base(hidden))


def test_visual_suppression_removes_only_visual_conditioning() -> None:
    torch.manual_seed(7)
    base = ContextFFN(hidden_size=6)
    module = TaskConditionedDecoderVisualResidual(
        base, hidden_size=6, visual_size=4, rank=3, num_tasks=2
    )
    nn.init.normal_(module.output_projection.weight)
    hidden = torch.randn(2, 5, 6)
    first_visual = torch.randn(2, 4)
    second_visual = torch.randn(2, 4)

    base.context = context(first_visual)
    first = module(hidden)
    base.context = context(second_visual)
    second = module(hidden)
    with module.without_visual_condition():
        first_suppressed = module(hidden)
        base.context = context(first_visual)
        second_suppressed = module(hidden)

    assert not torch.allclose(first, second)
    assert torch.allclose(first_suppressed, second_suppressed)
