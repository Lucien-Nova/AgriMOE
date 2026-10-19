"""Direct decoder residuals over the six selected atomic visual experts."""

from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

import torch
from torch import nn
from torch.nn import functional as functional

from agrimoe.data import Stage2Batch
from agrimoe.models.moe.semantic import SemanticRouterContext

from .expert_feature_visual_summary import FEATURE_DIMS, atomic_expert_features


class AtomicExpertFeatureConcatenator(nn.Module):
    """Concatenate the registered 1024-dimensional atomic feature set."""

    output_dim = sum(FEATURE_DIMS.values())

    def forward(
        self, batch: Stage2Batch, predictions: dict[str, Any]
    ) -> torch.Tensor:
        features, availability = atomic_expert_features(batch, predictions)
        parts = [
            features[name]
            * availability[name][:, None].to(features[name].dtype)
            for name in FEATURE_DIMS
        ]
        output = torch.cat(parts, dim=-1)
        if output.shape != (len(batch.visual_tokens), self.output_dim):
            raise ValueError("concatenated atomic expert features have invalid shape")
        return output


class DirectRichExpertDecoderResidual(nn.Module):
    """Inject rich visual experts directly after one frozen decoder FFN."""

    def __init__(
        self,
        base_ffn: nn.Module,
        *,
        hidden_size: int,
        rank: int,
        num_tasks: int,
    ) -> None:
        super().__init__()
        if min(hidden_size, rank, num_tasks) <= 0:
            raise ValueError("direct rich-expert residual dimensions must be positive")
        self.base_ffn = base_ffn
        self.hidden_norm = nn.LayerNorm(hidden_size)
        self.hidden_down = nn.Linear(hidden_size, rank, bias=False)
        self.feature_norms = nn.ModuleDict(
            {
                name: nn.LayerNorm(size, elementwise_affine=False)
                for name, size in FEATURE_DIMS.items()
            }
        )
        self.feature_projections = nn.ModuleDict(
            {
                name: nn.Linear(size, rank, bias=False)
                for name, size in FEATURE_DIMS.items()
            }
        )
        self.task_gate = nn.Embedding(num_tasks, rank)
        self.output_projection = nn.Linear(rank, hidden_size, bias=False)
        self.gate_logit = nn.Parameter(torch.tensor(-2.0))
        self._suppress_expert_condition = False
        nn.init.zeros_(self.task_gate.weight)
        nn.init.zeros_(self.output_projection.weight)

    @property
    def context(self) -> SemanticRouterContext | None:
        return getattr(self.base_ffn, "context", None)

    @contextmanager
    def without_expert_condition(self) -> Iterator[None]:
        previous = self._suppress_expert_condition
        self._suppress_expert_condition = True
        try:
            yield
        finally:
            self._suppress_expert_condition = previous

    def residual(self, hidden_states: torch.Tensor) -> torch.Tensor:
        context = self.context
        if context is None:
            raise RuntimeError("direct rich-expert residual requires router context")
        features = context.decoder_expert_features
        expected = (hidden_states.shape[0], AtomicExpertFeatureConcatenator.output_dim)
        if features is None or features.shape != expected:
            raise ValueError("direct rich-expert residual requires aligned atomic features")
        if context.task_ids.shape != (hidden_states.shape[0],):
            raise ValueError("task IDs do not align with decoder hidden states")
        parameter_dtype = self.output_projection.weight.dtype
        hidden = functional.silu(
            self.hidden_down(self.hidden_norm(hidden_states.to(parameter_dtype)))
        )
        features = features.to(parameter_dtype)
        if self._suppress_expert_condition:
            features = torch.zeros_like(features)
        projected = []
        start = 0
        for name, size in FEATURE_DIMS.items():
            block = features[:, start : start + size]
            projected.append(
                self.feature_projections[name](self.feature_norms[name](block))
            )
            start += size
        visual = torch.tanh(torch.stack(projected, dim=0).mean(dim=0))
        task_ids = context.task_ids.clamp(min=0, max=self.task_gate.num_embeddings - 1)
        task = torch.sigmoid(self.task_gate(task_ids))
        task = task * context.task_mask[:, None].to(task.dtype)
        fused = hidden * visual[:, None, :] * task[:, None, :]
        residual = self.output_projection(fused)
        return residual * torch.sigmoid(self.gate_logit)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        base_output = self.base_ffn(hidden_states)
        residual = self.residual(hidden_states).to(base_output.dtype)
        return base_output + residual


__all__ = ["AtomicExpertFeatureConcatenator", "DirectRichExpertDecoderResidual"]
