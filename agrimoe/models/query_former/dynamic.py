"""Configurable task-, concept-, and text-conditioned query generation."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn

QUERY_TYPE_IDS = {"base": 0, "task": 1, "concept": 2, "text": 3}


@dataclass(frozen=True)
class DynamicQueryConfig:
    """Query counts and condition ablations for one Stage 2 experiment."""

    base_queries: int = 16
    task_queries: int = 4
    concept_queries: int = 8
    text_queries: int = 4
    use_task: bool = True
    use_concept: bool = True
    use_text: bool = True
    fuse_text_into_base: bool = False

    def __post_init__(self) -> None:
        if self.base_queries <= 0:
            raise ValueError("base_queries must be positive")
        if min(self.task_queries, self.concept_queries, self.text_queries) < 0:
            raise ValueError("conditional query counts must be non-negative")
        if self.fuse_text_into_base and not self.use_text:
            raise ValueError("fused text conditioning requires use_text=True")
        if self.fuse_text_into_base and self.text_queries:
            raise ValueError("fused text conditioning cannot also allocate text query slots")


class DynamicQueryGenerator(nn.Module):
    """Concatenate shared base queries with enabled semantic conditional queries."""

    def __init__(self, hidden_dim: int, config: DynamicQueryConfig) -> None:
        super().__init__()
        if hidden_dim <= 0:
            raise ValueError("hidden_dim must be positive")
        self.hidden_dim = hidden_dim
        self.config = config
        self.condition_offsets = nn.ParameterDict(
            {
                name: nn.Parameter(torch.empty(count, hidden_dim))
                for name, count in (
                    ("task", config.task_queries),
                    ("concept", config.concept_queries),
                    ("text", config.text_queries),
                )
                if count > 0
            }
        )
        for offsets in self.condition_offsets.values():
            nn.init.normal_(offsets, std=0.02)
        self.condition_projections = nn.ModuleDict(
            {name: nn.Linear(hidden_dim, hidden_dim) for name in ("task", "concept", "text")}
        )
        # Linear projections start around O(1), while learnable queries use std=0.02. A small
        # trainable gate prevents multiple conditions from overwhelming the visual residual at
        # initialization, then lets training increase condition strength when it is useful.
        self.condition_scales = nn.ParameterDict(
            {
                name: nn.Parameter(torch.tensor(0.05))
                for name in ("task", "concept", "text")
            }
        )

    def forward(
        self,
        base_queries: torch.Tensor,
        *,
        task_embedding: torch.Tensor | None = None,
        task_mask: torch.Tensor | None = None,
        concept_embedding: torch.Tensor | None = None,
        concept_mask: torch.Tensor | None = None,
        text_embedding: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        concept_conditioning_enabled: bool = True,
    ) -> dict[str, torch.Tensor]:
        if base_queries.ndim not in {2, 3} or base_queries.shape[-1] != self.hidden_dim:
            raise ValueError("base_queries must have shape [Q,D] or [B,Q,D]")
        conditions = {
            "task": (task_embedding, task_mask, self.config.use_task),
            "concept": (
                concept_embedding,
                concept_mask,
                self.config.use_concept and concept_conditioning_enabled,
            ),
            "text": (text_embedding, text_mask, self.config.use_text),
        }
        batch_sizes = [
            embedding.shape[0]
            for embedding, _, enabled in conditions.values()
            if enabled and embedding is not None
        ]
        if base_queries.ndim == 3:
            batch_sizes.append(base_queries.shape[0])
        if not batch_sizes or len(set(batch_sizes)) != 1:
            raise ValueError("enabled conditions must define one consistent batch size")
        batch_size = batch_sizes[0]
        if base_queries.ndim == 2:
            if base_queries.shape[0] != self.config.base_queries:
                raise ValueError("base query count does not match DynamicQueryConfig")
            base_queries = base_queries[None].expand(batch_size, -1, -1)

        if self.config.fuse_text_into_base:
            text_embedding, text_mask, _ = conditions["text"]
            if text_embedding is None or text_mask is None:
                raise ValueError("fused text conditioning requires embedding and mask")
            if text_embedding.shape != (batch_size, self.hidden_dim):
                raise ValueError("text_embedding must have shape [B, D]")
            if text_mask.shape != (batch_size,) or text_mask.dtype != torch.bool:
                raise ValueError("text_mask must be bool with shape [B]")
            projected_text = torch.tanh(self.condition_projections["text"](text_embedding))
            # Preserve all generic visual-query slots. Dividing by sqrt(Q) keeps the total
            # residual energy comparable to a small dedicated text segment.
            text_residual = (
                self.condition_scales["text"]
                * projected_text
                / math.sqrt(base_queries.shape[1])
            )
            text_residual = text_residual.masked_fill(~text_mask[:, None], 0.0)
            base_queries = base_queries + text_residual[:, None, :]

        query_segments = [base_queries]
        valid_segments = [
            torch.ones(
                (batch_size, base_queries.shape[1]),
                dtype=torch.bool,
                device=base_queries.device,
            )
        ]
        type_segments = [
            torch.full(
                (batch_size, base_queries.shape[1]),
                QUERY_TYPE_IDS["base"],
                dtype=torch.long,
                device=base_queries.device,
            )
        ]

        for name, (embedding, available_mask, enabled) in conditions.items():
            count = getattr(self.config, f"{name}_queries")
            if name == "text" and self.config.fuse_text_into_base:
                continue
            if not enabled or count == 0:
                continue
            if embedding is None or available_mask is None:
                raise ValueError(f"enabled {name} conditioning requires embedding and mask")
            if embedding.shape != (batch_size, self.hidden_dim):
                raise ValueError(f"{name}_embedding must have shape [B, D]")
            if available_mask.shape != (batch_size,) or available_mask.dtype != torch.bool:
                raise ValueError(f"{name}_mask must be bool with shape [B]")
            projected = torch.tanh(self.condition_projections[name](embedding))
            # Every slot shares its condition vector but has a learned role-specific offset.
            segment = (
                self.condition_scales[name] * projected[:, None, :]
                + self.condition_offsets[name][None, :, :]
            )
            segment = segment.masked_fill(~available_mask[:, None, None], 0.0)
            query_segments.append(segment)
            valid_segments.append(available_mask[:, None].expand(-1, count))
            type_segments.append(
                torch.full(
                    (batch_size, count),
                    QUERY_TYPE_IDS[name],
                    dtype=torch.long,
                    device=base_queries.device,
                )
            )

        return {
            "dynamic_queries": torch.cat(query_segments, dim=1),
            "query_valid_mask": torch.cat(valid_segments, dim=1),
            "query_type_mask": torch.cat(type_segments, dim=1),
        }
