import torch
from torch import nn

from agrimoe.models.language.decoder_multiplicative_visual_residual import (
    MultiplicativeDecoderVisualResidual,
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


def test_zero_initialization_preserves_parent_exactly() -> None:
    base = ContextFFN(hidden_size=6)
    module = MultiplicativeDecoderVisualResidual(
        base, hidden_size=6, visual_size=4, rank=3, num_tasks=2
    )
    base.context = context(torch.randn(2, 4))
    hidden = torch.randn(2, 5, 6)

    assert torch.equal(module(hidden), base(hidden))


def test_zero_visual_summary_forces_zero_residual_after_training() -> None:
    torch.manual_seed(17)
    base = ContextFFN(hidden_size=6)
    module = MultiplicativeDecoderVisualResidual(
        base, hidden_size=6, visual_size=4, rank=3, num_tasks=2
    )
    nn.init.normal_(module.output_projection.weight)
    nn.init.normal_(module.task_gate.weight)
    hidden = torch.randn(2, 5, 6)
    base.context = context(torch.randn(2, 4))

    visual_output = module(hidden)
    with module.without_visual_condition():
        suppressed_output = module(hidden)

    assert not torch.allclose(visual_output, base(hidden))
    assert torch.equal(suppressed_output, base(hidden))


def test_decoder_summary_is_preferred_and_remains_differentiable() -> None:
    base = ContextFFN(hidden_size=6)
    module = MultiplicativeDecoderVisualResidual(
        base, hidden_size=6, visual_size=4, rank=3, num_tasks=2
    )
    nn.init.normal_(module.output_projection.weight)
    nn.init.normal_(module.task_gate.weight)
    decoder_summary = torch.randn(2, 4, requires_grad=True)
    base.context = context(torch.zeros(2, 4))
    base.context = type(base.context)(
        **{**base.context.__dict__, "decoder_visual_summary": decoder_summary}
    )

    module(torch.randn(2, 5, 6)).sum().backward()

    assert decoder_summary.grad is not None
    assert decoder_summary.grad.abs().sum() > 0
