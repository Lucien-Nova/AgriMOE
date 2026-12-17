"""Stage 2 model joining projected visual tokens with semantic dynamic queries."""

from __future__ import annotations

import torch
from torch import nn

from agrimoe.models.fusion import MultimodalProjector

from .core import FixedQueryFormer
from .dynamic import DynamicQueryConfig, DynamicQueryGenerator
from .question_adapter import (
    R2SQuestionQueryAdapter,
    R2SVisualAnchor,
    R2SVisualConceptResidual,
)
from .semantic import AgriculturalConceptBank, TaskSemanticEncoder


class Stage2QueryModel(nn.Module):
    """Fixed or dynamic Query-Former baseline without binding to a specific LLM."""

    def __init__(
        self,
        visual_dim: int,
        hidden_dim: int,
        output_dim: int,
        num_tasks: int,
        concept_vocabulary_size: int,
        text_embedding_dim: int,
        query_config: DynamicQueryConfig,
        num_layers: int = 4,
        num_heads: int = 8,
    ) -> None:
        super().__init__()
        self.query_config = query_config
        self.visual_projector = MultimodalProjector(visual_dim, hidden_dim)
        self.task_encoder = TaskSemanticEncoder(
            num_tasks,
            hidden_dim,
            text_embedding_dim,
        )
        self.concept_bank = AgriculturalConceptBank(
            concept_vocabulary_size,
            hidden_dim,
        )
        self.text_projection = nn.Linear(text_embedding_dim, hidden_dim)
        self.query_former = FixedQueryFormer(
            hidden_dim=hidden_dim,
            num_queries=query_config.base_queries,
            num_layers=num_layers,
            num_heads=num_heads,
            feedforward_dim=hidden_dim * 4,
        )
        self.dynamic_generator = DynamicQueryGenerator(hidden_dim, query_config)
        self.output_projector = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, output_dim),
        )
        self.task_head = nn.Linear(hidden_dim, num_tasks)
        self.concept_head = nn.Linear(hidden_dim, concept_vocabulary_size)
        self.r2s_question_queries: R2SQuestionQueryAdapter | None = None
        self.r2s_visual_anchor: R2SVisualAnchor | None = None
        self.r2s_visual_concept_residual: R2SVisualConceptResidual | None = None
        self.use_concept_conditioning = True

    def set_concept_conditioning(self, enabled: bool) -> None:
        """Control label-derived concept queries without disabling concept supervision."""

        self.use_concept_conditioning = bool(enabled)

    def enable_r2s_repair(
        self, *, question_queries: int = 4, visual_anchor: bool = True
    ) -> None:
        """Install R2-S-only modules while retaining every accepted parent parameter."""

        if self.r2s_question_queries is not None or self.r2s_visual_anchor is not None:
            raise RuntimeError("R2-S Query-Former repair is already enabled")
        self.r2s_question_queries = R2SQuestionQueryAdapter(
            self.text_projection.in_features,
            self.query_former.hidden_dim,
            question_queries,
        )
        if visual_anchor:
            self.r2s_visual_anchor = R2SVisualAnchor(self.query_former.hidden_dim)

    def enable_visual_concept_residual(self) -> None:
        """Add a visual-only residual to concept logits without label-derived queries."""

        if self.r2s_visual_anchor is None:
            raise RuntimeError("visual concept residual requires the R2-S visual anchor")
        if self.r2s_visual_concept_residual is not None:
            raise RuntimeError("visual concept residual is already enabled")
        self.r2s_visual_concept_residual = R2SVisualConceptResidual(
            self.query_former.hidden_dim,
            self.concept_head.out_features,
        )

    def forward(
        self,
        visual_tokens: torch.Tensor,
        visual_mask: torch.Tensor,
        task_ids: torch.Tensor,
        task_mask: torch.Tensor,
        concept_targets: torch.Tensor,
        concept_mask: torch.Tensor,
        *,
        modality_ids: torch.Tensor | None = None,
        token_type_ids: torch.Tensor | None = None,
        task_description_embeddings: torch.Tensor | None = None,
        task_description_mask: torch.Tensor | None = None,
        text_embeddings: torch.Tensor | None = None,
        text_mask: torch.Tensor | None = None,
        return_attention: bool = False,
    ) -> dict[str, torch.Tensor | tuple[torch.Tensor, ...] | None]:
        projected_visual = self.visual_projector(
            visual_tokens,
            visual_mask,
            modality_ids,
            token_type_ids,
        )
        task_embedding, task_available = self.task_encoder(
            task_ids,
            task_mask,
            task_description_embeddings,
            task_description_mask,
        )
        concept_embedding, concept_available = self.concept_bank(
            concept_targets,
            concept_mask,
        )
        projected_text = None
        if text_embeddings is not None:
            projected_text = self.text_projection(text_embeddings)
            if text_mask is None:
                raise ValueError("text_mask is required with text_embeddings")

        generated = self.dynamic_generator(
            self.query_former.learnable_queries[None].expand(
                visual_tokens.shape[0], -1, -1
            ),
            task_embedding=task_embedding,
            task_mask=task_available,
            concept_embedding=concept_embedding,
            concept_mask=concept_available,
            text_embedding=projected_text,
            text_mask=text_mask,
            concept_conditioning_enabled=self.use_concept_conditioning,
        )
        dynamic_queries = generated["dynamic_queries"]
        query_valid_mask = generated["query_valid_mask"]
        query_type_mask = generated["query_type_mask"]
        if self.r2s_question_queries is not None:
            if text_embeddings is None or text_mask is None:
                raise ValueError("R2-S question queries require text embeddings and mask")
            question_queries, question_mask = self.r2s_question_queries(
                text_embeddings, text_mask
            )
            dynamic_queries = torch.cat((dynamic_queries, question_queries), dim=1)
            query_valid_mask = torch.cat((query_valid_mask, question_mask), dim=1)
            query_type_mask = torch.cat(
                (
                    query_type_mask,
                    torch.full_like(question_mask, 3, dtype=torch.long),
                ),
                dim=1,
            )
        query_output = self.query_former(
            projected_visual,
            visual_mask,
            initial_queries=dynamic_queries,
            query_mask=query_valid_mask,
            return_attention=return_attention,
        )
        query_tokens = query_output["query_tokens"]
        query_mask = query_valid_mask
        pooled_query = (query_tokens * query_mask[:, :, None]).sum(dim=1)
        pooled_query = pooled_query / query_mask.sum(dim=1, keepdim=True).clamp_min(1)
        visual_anchor = None
        if self.r2s_visual_anchor is not None:
            visual_anchor = self.r2s_visual_anchor(projected_visual, visual_mask)
            # Residual injection preserves the parent's sequence length and is exactly zero
            # before optimization, unlike appending a nominally zero token that shifts RoPE.
            anchored_first = query_tokens[:, :1] + (
                torch.tanh(self.r2s_visual_anchor.gate) * visual_anchor
            )[:, None, :]
            query_tokens = torch.cat(
                (anchored_first, query_tokens[:, 1:]), dim=1
            )
        projected_queries = self.output_projector(query_tokens)
        base_concept_logits = self.concept_head(pooled_query)
        visual_concept_residual_logits = None
        if self.r2s_visual_concept_residual is not None:
            if visual_anchor is None:
                raise RuntimeError("visual concept residual requires a visual anchor")
            visual_concept_residual_logits = self.r2s_visual_concept_residual(
                visual_anchor
            )
        concept_logits = (
            base_concept_logits
            if visual_concept_residual_logits is None
            else base_concept_logits + visual_concept_residual_logits
        )
        return {
            "query_tokens": query_tokens,
            "query_mask": query_mask,
            "query_type_mask": query_type_mask,
            "projected_queries": projected_queries,
            "pooled_query": pooled_query,
            "visual_anchor": visual_anchor,
            "task_logits": self.task_head(pooled_query),
            "concept_logits": concept_logits,
            "base_concept_logits": base_concept_logits,
            "visual_concept_residual_logits": visual_concept_residual_logits,
            "attention_maps": query_output["attention_maps"],
        }
