"""Multiplicative visual residuals that cannot activate without visual evidence."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as functional

from agrimoe.models.moe.semantic import SemanticRouterContext


class MultiplicativeDecoderVisualResidual(nn.Module):
    """Gate token features multiplicatively with visual and task evidence."""

    def __init__(
        self,
        base_ffn: nn.Module,
        *,
        hidden_size: int,
        visual_size: int,
        rank: int,
        num_tasks: int,
    ) -> None:
        super().__init__()
        if min(hidden_size, visual_size, rank, num_tasks) <= 0:
            raise ValueError("multiplicative visual-residual dimensions must be positive")
        self.base_ffn = base_ffn
        self.hidden_norm = nn.LayerNorm(hidden_size)
        self.hidden_down = nn.Linear(hidden_size, rank, bias=False)
        # Non-affine normalization guarantees an all-zero visual summary remains zero.
        self.visual_norm = nn.LayerNorm(visual_size, elementwise_affine=False)
        self.visual_projection = nn.Linear(visual_size, rank, bias=False)
        self.task_gate = nn.Embedding(num_tasks, rank)
        self.output_projection = nn.Linear(rank, hidden_size, bias=False)
        self.gate_logit = nn.Parameter(torch.tensor(-2.0))
        self._suppress_visual_condition = False
        nn.init.zeros_(self.task_gate.weight)
        nn.init.zeros_(self.output_projection.weight)

    @property
    def context(self) -> SemanticRouterContext | None:
        return getattr(self.base_ffn, "context", None)

    @contextmanager
    def without_visual_condition(self) -> Iterator[None]:
        """Force a mathematically zero residual while retaining the text path."""

        previous = self._suppress_visual_condition
        self._suppress_visual_condition = True
        try:
            yield
        finally:
            self._suppress_visual_condition = previous

    def residual(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Return a residual that is identically zero for a zero visual summary."""

        context = self.context
        if context is None:
            raise RuntimeError("multiplicative visual residual requires router context")
        visual_summary = (
            context.decoder_visual_summary
            if context.decoder_visual_summary is not None
            else context.visual_summary
        )
        if visual_summary is None:
            raise RuntimeError("multiplicative visual residual requires a visual summary")
        visual_size = self.visual_norm.normalized_shape[0]
        if visual_summary.shape != (hidden_states.shape[0], visual_size):
            raise ValueError("visual summary does not align with decoder hidden states")
        if context.task_ids.shape != (hidden_states.shape[0],):
            raise ValueError("task IDs do not align with decoder hidden states")

        parameter_dtype = self.output_projection.weight.dtype
        hidden_features = functional.silu(
            self.hidden_down(self.hidden_norm(hidden_states.to(parameter_dtype)))
        )
        visual_summary = visual_summary.to(parameter_dtype)
        if self._suppress_visual_condition:
            visual_summary = torch.zeros_like(visual_summary)
        visual_features = torch.tanh(
            self.visual_projection(self.visual_norm(visual_summary))
        )
        task_ids = context.task_ids.clamp(min=0, max=self.task_gate.num_embeddings - 1)
        task_features = torch.sigmoid(self.task_gate(task_ids))
        task_features = task_features * context.task_mask[:, None].to(task_features.dtype)
        fused = hidden_features * visual_features[:, None, :] * task_features[:, None, :]
        residual = self.output_projection(fused)
        return residual * torch.sigmoid(self.gate_logit)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_output = self.base_ffn(hidden_states)
        residual = self.residual(hidden_states).to(base_output.dtype)
        return base_output + residual


__all__ = ["MultiplicativeDecoderVisualResidual"]
