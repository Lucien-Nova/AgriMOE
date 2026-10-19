"""Task-conditioned visual residuals for frozen Qwen FFN blocks."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager

import torch
from torch import nn
from torch.nn import functional as functional

from agrimoe.models.moe.semantic import SemanticRouterContext


class TaskConditionedDecoderVisualResidual(nn.Module):
    """Add a zero-initialized visual residual after one frozen decoder FFN."""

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
            raise ValueError("decoder visual-residual dimensions must be positive")
        self.base_ffn = base_ffn
        self.hidden_norm = nn.LayerNorm(hidden_size)
        self.hidden_down = nn.Linear(hidden_size, rank, bias=False)
        self.visual_norm = nn.LayerNorm(visual_size)
        self.visual_projection = nn.Linear(visual_size, rank, bias=False)
        self.task_embedding = nn.Embedding(num_tasks, rank)
        self.output_projection = nn.Linear(rank, hidden_size, bias=False)
        self.gate_logit = nn.Parameter(torch.tensor(-2.0))
        self._suppress_visual_condition = False
        # Exact zero initialization preserves the parent decoder before training.
        nn.init.zeros_(self.output_projection.weight)

    @property
    def context(self) -> SemanticRouterContext | None:
        """Reuse the immutable per-batch context already owned by the MoE FFN."""

        return getattr(self.base_ffn, "context", None)

    @contextmanager
    def without_visual_condition(self) -> Iterator[None]:
        """Retain task conditioning while removing the visual summary input."""

        previous = self._suppress_visual_condition
        self._suppress_visual_condition = True
        try:
            yield
        finally:
            self._suppress_visual_condition = previous

    def residual(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Compute the trainable residual from hidden, task, and visual states."""

        context = self.context
        if context is None:
            raise RuntimeError("decoder visual residual requires active router context")
        visual_summary = (
            context.decoder_visual_summary
            if context.decoder_visual_summary is not None
            else context.visual_summary
        )
        if visual_summary is None:
            raise RuntimeError("decoder visual residual requires a visual summary")
        if visual_summary.shape != (hidden_states.shape[0], self.visual_norm.normalized_shape[0]):
            raise ValueError("visual summary does not align with decoder hidden states")
        if context.task_ids.shape != (hidden_states.shape[0],):
            raise ValueError("task IDs do not align with decoder hidden states")

        parameter_dtype = self.output_projection.weight.dtype
        normalized = self.hidden_norm(hidden_states.to(parameter_dtype))
        hidden_features = self.hidden_down(normalized)
        visual_summary = visual_summary.to(parameter_dtype)
        if self._suppress_visual_condition:
            visual_summary = torch.zeros_like(visual_summary)
        visual_features = self.visual_projection(self.visual_norm(visual_summary))
        task_ids = context.task_ids.clamp(min=0, max=self.task_embedding.num_embeddings - 1)
        task_features = self.task_embedding(task_ids)
        task_features = task_features * context.task_mask[:, None].to(task_features.dtype)
        conditioned = hidden_features + visual_features[:, None, :] + task_features[:, None, :]
        residual = self.output_projection(functional.silu(conditioned))
        return residual * torch.sigmoid(self.gate_logit)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_output = self.base_ffn(hidden_states)
        residual = self.residual(hidden_states).to(base_output.dtype)
        return base_output + residual


__all__ = ["TaskConditionedDecoderVisualResidual"]
