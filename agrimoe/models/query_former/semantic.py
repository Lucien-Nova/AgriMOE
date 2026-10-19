"""Task and agricultural concept encoders for dynamic query conditioning."""

from __future__ import annotations

import torch
from torch import nn


class TaskSemanticEncoder(nn.Module):
    """Fuse task IDs with optional precomputed natural-language task embeddings."""

    def __init__(self, num_tasks: int, hidden_dim: int, text_embedding_dim: int) -> None:
        super().__init__()
        if min(num_tasks, hidden_dim, text_embedding_dim) <= 0:
            raise ValueError("task encoder dimensions must be positive")
        self.num_tasks = num_tasks
        self.hidden_dim = hidden_dim
        self.task_embedding = nn.Embedding(num_tasks, hidden_dim)
        self.description_projection = nn.Linear(text_embedding_dim, hidden_dim)
        self.fusion_gate = nn.Linear(hidden_dim * 2, hidden_dim)
        self.output_norm = nn.LayerNorm(hidden_dim)
        self.missing_task = nn.Parameter(torch.zeros(hidden_dim))

    def forward(
        self,
        task_ids: torch.Tensor,
        task_mask: torch.Tensor,
        description_embeddings: torch.Tensor | None = None,
        description_mask: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if task_ids.ndim != 1 or task_mask.shape != task_ids.shape:
            raise ValueError("task_ids and task_mask must have shape [B]")
        if task_ids.dtype != torch.long or task_mask.dtype != torch.bool:
            raise TypeError("task_ids must be long and task_mask must be bool")
        if task_mask.any() and (
            task_ids[task_mask].min() < 0 or task_ids[task_mask].max() >= self.num_tasks
        ):
            raise ValueError("observed task IDs are outside the configured task vocabulary")

        batch_size = len(task_ids)
        safe_ids = task_ids.clamp(min=0, max=self.num_tasks - 1)
        id_embedding = self.task_embedding(safe_ids)
        id_embedding = torch.where(
            task_mask[:, None],
            id_embedding,
            self.missing_task[None].expand(batch_size, -1),
        )
        available = task_mask.clone()

        if description_embeddings is None:
            return self.output_norm(id_embedding), available
        if description_embeddings.ndim != 2 or description_embeddings.shape[0] != batch_size:
            raise ValueError("description_embeddings must have shape [B, text_dim]")
        if description_mask is None or description_mask.shape != task_mask.shape:
            raise ValueError("description_mask must have shape [B]")
        if description_mask.dtype != torch.bool:
            raise TypeError("description_mask must be bool")

        description = self.description_projection(description_embeddings)
        # The learned gate lets ID and natural-language semantics contribute per feature.
        gate = torch.sigmoid(self.fusion_gate(torch.cat((id_embedding, description), dim=-1)))
        fused = gate * id_embedding + (1.0 - gate) * description
        task_only = torch.where(task_mask[:, None], id_embedding, description)
        output = torch.where(
            (task_mask & description_mask)[:, None],
            fused,
            task_only,
        )
        available = task_mask | description_mask
        output = torch.where(
            available[:, None],
            output,
            self.missing_task[None].expand(batch_size, -1),
        )
        return self.output_norm(output), available


class AgriculturalConceptBank(nn.Module):
    """Aggregate observed positive concepts from a versioned multi-label vocabulary."""

    def __init__(self, vocabulary_size: int, hidden_dim: int) -> None:
        super().__init__()
        if min(vocabulary_size, hidden_dim) <= 0:
            raise ValueError("concept bank dimensions must be positive")
        self.vocabulary_size = vocabulary_size
        self.concept_embeddings = nn.Parameter(torch.empty(vocabulary_size, hidden_dim))
        nn.init.normal_(self.concept_embeddings, std=0.02)
        self.missing_concept = nn.Parameter(torch.zeros(hidden_dim))
        self.output_norm = nn.LayerNorm(hidden_dim)

    def forward(
        self,
        concept_targets: torch.Tensor,
        concept_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if concept_targets.ndim != 2 or concept_targets.shape[1] != self.vocabulary_size:
            raise ValueError("concept_targets must have shape [B, vocabulary_size]")
        if concept_mask.shape != concept_targets.shape or concept_mask.dtype != torch.bool:
            raise ValueError("concept_mask must be bool and match concept_targets")
        positive_weights = concept_targets.float() * concept_mask.float()
        positive_count = positive_weights.sum(dim=1, keepdim=True)
        pooled = positive_weights @ self.concept_embeddings
        pooled = pooled / positive_count.clamp_min(1.0)
        available = positive_count[:, 0] > 0
        pooled = torch.where(
            available[:, None],
            pooled,
            self.missing_concept[None].expand(len(pooled), -1),
        )
        return self.output_norm(pooled), available
