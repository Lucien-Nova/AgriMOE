"""Loss and diagnostic wrapper around the Stage 2 Query-Former model."""

from __future__ import annotations

import torch
import torch.nn.functional as functional
from torch import nn

from agrimoe.data import Stage2Batch
from agrimoe.losses import CrossModalInfoNCELoss, Stage1LossComposer

from .stage2_model import Stage2QueryModel


class Stage2TrainingModel(nn.Module):
    """Compute Stage 2A alignment and auxiliary losses without requiring an LLM."""

    def __init__(
        self,
        query_model: Stage2QueryModel,
        vtc_weight: float = 0.1,
        concept_weight: float = 0.2,
        task_weight: float = 0.1,
    ) -> None:
        super().__init__()
        if min(vtc_weight, concept_weight, task_weight) < 0:
            raise ValueError("Stage 2 loss weights must be non-negative")
        self.query_model = query_model
        self.vtc_loss = CrossModalInfoNCELoss(temperature=0.1)
        self.loss_composer = Stage1LossComposer(
            {
                "visual_text_contrastive": vtc_weight,
                "concept": concept_weight,
                "task": task_weight,
            }
        )

    def forward(self, batch: Stage2Batch) -> dict[str, object]:
        output = self.query_model(
            batch.visual_tokens,
            batch.visual_mask,
            batch.task_ids,
            batch.task_mask,
            batch.concept_targets,
            batch.concept_mask,
            modality_ids=batch.modality_ids,
            token_type_ids=batch.token_type_ids,
            text_embeddings=batch.text_embeddings,
            text_mask=batch.text_mask,
            return_attention=True,
        )
        zero = output["pooled_query"].sum() * 0.0

        task_loss = zero
        task_accuracy = zero.detach()
        if batch.task_mask.any():
            task_logits = output["task_logits"][batch.task_mask]
            task_targets = batch.task_ids[batch.task_mask]
            task_loss = functional.cross_entropy(task_logits.float(), task_targets)
            task_accuracy = (task_logits.argmax(dim=1) == task_targets).float().mean()

        concept_loss = zero
        if batch.concept_mask.any():
            raw_concept_loss = functional.binary_cross_entropy_with_logits(
                output["concept_logits"].float(),
                batch.concept_targets.float(),
                reduction="none",
            )
            concept_loss = raw_concept_loss.masked_select(batch.concept_mask).mean()

        visual_text_loss = zero
        text_features = None
        if batch.text_embeddings is not None and batch.text_mask.any():
            selected = batch.text_mask.nonzero(as_tuple=False).flatten().tolist()
            pair_ids = [batch.pair_ids[index] for index in selected]
            text_features = self.query_model.text_projection(batch.text_embeddings)[
                batch.text_mask
            ]
            visual_text_loss = self.vtc_loss(
                output["pooled_query"][batch.text_mask],
                text_features,
                pair_ids,
                pair_ids,
            )

        losses = self.loss_composer(
            {
                "visual_text_contrastive": visual_text_loss,
                "concept": concept_loss,
                "task": task_loss,
            }
        )
        attention_maps = output["attention_maps"]
        last_attention = attention_maps[-1]
        # [B,heads,Q,N] -> [B,N], averaged only for compact reproducible diagnostics.
        token_attention = last_attention.float().mean(dim=(1, 2))
        modality_attention = token_attention.new_zeros((len(token_attention), 3))
        for modality_id in range(3):
            modality_mask = (batch.modality_ids == modality_id) & batch.visual_mask
            modality_attention[:, modality_id] = (
                token_attention.masked_fill(~modality_mask, 0.0).sum(dim=1)
            )
        band_attention = token_attention.new_zeros(token_attention.shape)
        if batch.token_type_ids is not None:
            band_token_mask = (batch.token_type_ids == 1) & batch.visual_mask
            band_attention = token_attention.masked_fill(~band_token_mask, 0.0)

        normalized_queries = functional.normalize(output["pooled_query"].float(), dim=1)
        similarity = normalized_queries @ normalized_queries.transpose(0, 1)
        off_diagonal = ~torch.eye(len(similarity), dtype=torch.bool, device=similarity.device)
        query_similarity = (
            similarity.masked_select(off_diagonal).mean()
            if off_diagonal.any()
            else similarity.new_zeros(())
        )
        return {
            "losses": losses,
            "metrics": {
                "task_accuracy": task_accuracy,
                "query_similarity": query_similarity.detach(),
            },
            "predictions": {
                # Evaluators consume raw logits and representations so metrics are computed
                # over the full split rather than averaged independently per mini-batch.
                "task_logits": output["task_logits"],
                "concept_logits": output["concept_logits"],
                "base_concept_logits": output["base_concept_logits"],
                "visual_concept_residual_logits": output[
                    "visual_concept_residual_logits"
                ],
                "pooled_query": output["pooled_query"],
                "query_tokens": output["query_tokens"],
                "projected_queries": output["projected_queries"],
                "query_mask": output["query_mask"],
                "text_features": text_features,
                "visual_anchor": output["visual_anchor"],
            },
            "diagnostics": {
                "cross_attention": last_attention.detach(),
                "modality_attention": modality_attention.detach(),
                "band_attention": band_attention.detach(),
                "token_wavelengths": (
                    batch.token_wavelengths.detach()
                    if batch.token_wavelengths is not None
                    else None
                ),
                "query_type_mask": output["query_type_mask"].detach(),
                "sample_ids": batch.sample_ids,
            },
        }
