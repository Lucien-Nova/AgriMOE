"""End-to-end AgriMoE integration for a native Qwen2.5-VL backbone."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from agrimoe.data import MultimodalBatch, SemanticBatch, Stage2Batch
from agrimoe.models.moe import (
    AgriculturalBridgeContext,
    AgriculturalBridgeMoE,
    Qwen25VLPatchMergerBridge,
    agricultural_bridge_context_from_stage2,
    install_qwen25_vl_patch_merger_bridge,
    qwen25_vl_visual_module,
)
from agrimoe.models.query_former import Stage2TrainingModel

from .qwen_bridge import per_sample_causal_language_loss


@dataclass(frozen=True)
class Qwen25VLAgriMoEBatch:
    """Inputs shared by the agricultural branch and native Qwen2.5-VL path.

    ``question_input_ids`` must encode only the question, never the reference answer.
    ``qwen_inputs`` contains the native multimodal prompt tensors and deliberately excludes
    labels, which are stored separately so inference cannot accidentally receive targets.
    ``image_sample_ids`` maps every row of ``image_grid_thw`` to an agricultural sample and
    therefore also supports multiple or paired images per sample.
    """

    agricultural_images: MultimodalBatch
    semantics: SemanticBatch
    qwen_inputs: Mapping[str, torch.Tensor]
    question_input_ids: torch.Tensor
    question_attention_mask: torch.Tensor
    image_sample_ids: torch.Tensor
    answer_mode_ids: torch.Tensor
    labels: torch.Tensor | None = None

    def __post_init__(self) -> None:
        batch_size = len(self.agricultural_images.sample_ids)
        if self.semantics.task_ids.shape != (batch_size,):
            raise ValueError("semantic batch does not align with agricultural images")
        if "labels" in self.qwen_inputs:
            raise ValueError("qwen_inputs must not contain labels")
        required = {"input_ids", "pixel_values", "image_grid_thw"}
        missing = required.difference(self.qwen_inputs)
        if missing:
            raise ValueError(f"qwen_inputs are missing required tensors: {sorted(missing)}")
        if any(not isinstance(value, torch.Tensor) for value in self.qwen_inputs.values()):
            raise TypeError("every qwen_inputs value must be a tensor")

        input_ids = self.qwen_inputs["input_ids"]
        image_grid_thw = self.qwen_inputs["image_grid_thw"]
        if input_ids.ndim != 2 or input_ids.shape[0] != batch_size:
            raise ValueError("Qwen input_ids must have shape [B, S]")
        if input_ids.dtype != torch.long:
            raise TypeError("Qwen input_ids must use torch.long")
        if image_grid_thw.ndim != 2 or image_grid_thw.shape[1] != 3:
            raise ValueError("image_grid_thw must have shape [num_images, 3]")
        if self.image_sample_ids.shape != (image_grid_thw.shape[0],):
            raise ValueError("image_sample_ids must contain one ID per Qwen image")
        if self.image_sample_ids.dtype != torch.long:
            raise TypeError("image_sample_ids must use torch.long")
        if self.image_sample_ids.numel() and (
            (self.image_sample_ids < 0).any()
            or (self.image_sample_ids >= batch_size).any()
        ):
            raise ValueError("image_sample_ids contain an out-of-range sample index")
        image_counts = torch.bincount(self.image_sample_ids.cpu(), minlength=batch_size)
        if (image_counts == 0).any():
            raise ValueError("every agricultural sample requires at least one Qwen image")

        if self.question_input_ids.ndim != 2 or self.question_input_ids.shape[0] != batch_size:
            raise ValueError("question_input_ids must have shape [B, S_question]")
        if self.question_input_ids.dtype != torch.long:
            raise TypeError("question_input_ids must use torch.long")
        if self.question_attention_mask.shape != self.question_input_ids.shape:
            raise ValueError("question_attention_mask must match question_input_ids")
        if self.question_attention_mask.dtype != torch.bool:
            raise TypeError("question_attention_mask must use torch.bool")
        if not self.question_attention_mask.any(dim=1).all():
            raise ValueError("every sample requires at least one question token")
        if self.answer_mode_ids.shape != (batch_size,):
            raise ValueError("answer_mode_ids must have shape [B]")
        if self.answer_mode_ids.dtype != torch.long:
            raise TypeError("answer_mode_ids must use torch.long")
        if self.labels is not None:
            if self.labels.shape != input_ids.shape or self.labels.dtype != torch.long:
                raise ValueError("labels must be torch.long and match Qwen input_ids")
            if not self.labels.ne(-100).any(dim=1).all():
                raise ValueError("every training sample requires supervised answer tokens")

    def to(
        self,
        device: torch.device | str,
        *,
        non_blocking: bool = False,
    ) -> Qwen25VLAgriMoEBatch:
        """Return a copy with every tensor moved to one device."""

        def move(value: torch.Tensor) -> torch.Tensor:
            return value.to(device=device, non_blocking=non_blocking)

        return Qwen25VLAgriMoEBatch(
            agricultural_images=self.agricultural_images.to(
                device, non_blocking=non_blocking
            ),
            semantics=self.semantics.to(device),
            qwen_inputs={name: move(value) for name, value in self.qwen_inputs.items()},
            question_input_ids=move(self.question_input_ids),
            question_attention_mask=move(self.question_attention_mask),
            image_sample_ids=move(self.image_sample_ids),
            answer_mode_ids=move(self.answer_mode_ids),
            labels=move(self.labels) if self.labels is not None else None,
        )


class Qwen25VLAgriMoE(nn.Module):
    """Fuse the retained agricultural encoder into Qwen2.5-VL's visual stream.

    The wrapper changes only the native visual Patch Merger. It never replaces or wraps a
    language-layer FFN, so Qwen2.5-7B keeps its original dense decoder topology.
    """

    _RESERVED_QWEN_INPUTS = {"labels", "use_cache"}

    def __init__(
        self,
        visual_tokenizer: nn.Module,
        stage2_model: Stage2TrainingModel,
        language_model: nn.Module,
        bridge: AgriculturalBridgeMoE,
        *,
        auxiliary_weight: float = 0.2,
        balance_weight: float = 0.01,
    ) -> None:
        super().__init__()
        if auxiliary_weight < 0 or balance_weight < 0:
            raise ValueError("loss weights must be non-negative")
        if not hasattr(stage2_model, "query_model"):
            raise TypeError("stage2_model must expose its query_model")
        query_model = stage2_model.query_model
        if not hasattr(query_model, "set_concept_conditioning"):
            raise TypeError("query_model cannot disable target-concept conditioning")

        embedding_layer = language_model.get_input_embeddings()
        qwen_text_dim = int(embedding_layer.weight.shape[1])
        if int(query_model.text_projection.in_features) != qwen_text_dim:
            raise ValueError("Query-Former text width differs from native Qwen embeddings")
        query_output_dim = int(query_model.output_projector[-1].out_features)
        if query_output_dim != bridge.config.agricultural_dim:
            raise ValueError("Query-Former output width differs from bridge agricultural_dim")
        if query_output_dim != bridge.config.condition_dim:
            raise ValueError("pooled agricultural condition differs from bridge condition_dim")

        self.visual_tokenizer = visual_tokenizer
        self.stage2_model = stage2_model
        self.language_model = language_model
        self.auxiliary_weight = float(auxiliary_weight)
        self.balance_weight = float(balance_weight)
        query_model.set_concept_conditioning(False)
        install_qwen25_vl_patch_merger_bridge(language_model, bridge)

    @property
    def query_model(self) -> nn.Module:
        return self.stage2_model.query_model

    @property
    def patch_merger(self) -> Qwen25VLPatchMergerBridge:
        merger = qwen25_vl_visual_module(self.language_model).merger
        if not isinstance(merger, Qwen25VLPatchMergerBridge):
            raise RuntimeError("Qwen2.5-VL Patch Merger bridge is no longer installed")
        return merger

    @property
    def bridge(self) -> AgriculturalBridgeMoE:
        return self.patch_merger.bridge

    def _assert_safe_query_conditioning(self) -> None:
        if bool(self.query_model.use_concept_conditioning):
            raise RuntimeError(
                "target-concept conditioning must remain disabled in AgriMoE"
            )

    def _question_embeddings(self, batch: Qwen25VLAgriMoEBatch) -> torch.Tensor:
        embeddings = self.language_model.get_input_embeddings()(
            batch.question_input_ids
        )
        mask = batch.question_attention_mask[:, :, None].to(embeddings.dtype)
        pooled = (embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        target_dtype = self.query_model.text_projection.weight.dtype
        return pooled.to(dtype=target_dtype)

    def _stage2_batch(self, batch: Qwen25VLAgriMoEBatch) -> Stage2Batch:
        self._assert_safe_query_conditioning()
        visual = self.visual_tokenizer(batch.agricultural_images)
        question_embeddings = self._question_embeddings(batch)
        batch_size = len(batch.agricultural_images.sample_ids)
        return Stage2Batch(
            visual_tokens=visual.tokens,
            visual_mask=visual.mask,
            modality_ids=visual.modality_ids,
            task_ids=batch.semantics.task_ids,
            task_mask=batch.semantics.task_mask,
            task_descriptions=batch.semantics.task_descriptions,
            concept_targets=batch.semantics.concept_targets,
            concept_mask=batch.semantics.concept_mask,
            text_embeddings=question_embeddings,
            text_mask=torch.ones(
                batch_size, dtype=torch.bool, device=question_embeddings.device
            ),
            sample_ids=batch.agricultural_images.sample_ids,
            pair_ids=batch.agricultural_images.pair_ids,
            vocabulary_version=batch.semantics.vocabulary_version,
            token_type_ids=visual.token_type_ids,
            token_wavelengths=visual.wavelengths,
        )

    def prepare_bridge_context(
        self, batch: Qwen25VLAgriMoEBatch
    ) -> tuple[dict[str, Any], AgriculturalBridgeContext]:
        """Run the retained agricultural path and create one native-Qwen route context."""

        stage2_output = self.stage2_model(self._stage2_batch(batch))
        predictions = stage2_output["predictions"]
        projected_queries = predictions["projected_queries"]
        query_mask = predictions["query_mask"]
        semantic_condition = (
            projected_queries * query_mask[:, :, None].to(projected_queries.dtype)
        ).sum(dim=1)
        semantic_condition = semantic_condition / query_mask.sum(
            dim=1, keepdim=True
        ).clamp_min(1)
        spatial_merge_size = int(
            getattr(self.language_model.config.vision_config, "spatial_merge_size", 2)
        )
        context = agricultural_bridge_context_from_stage2(
            predictions,
            semantic_condition,
            batch.answer_mode_ids,
            batch.qwen_inputs["image_grid_thw"],
            batch.image_sample_ids,
            spatial_merge_size=spatial_merge_size,
        )
        return stage2_output, context

    def _qwen_arguments(self, batch: Qwen25VLAgriMoEBatch) -> dict[str, torch.Tensor]:
        forbidden = self._RESERVED_QWEN_INPUTS.intersection(batch.qwen_inputs)
        if forbidden:
            raise ValueError(f"reserved Qwen inputs were supplied: {sorted(forbidden)}")
        return dict(batch.qwen_inputs)

    def forward(self, batch: Qwen25VLAgriMoEBatch) -> dict[str, Any]:
        """Compute supervised language, Query-Former auxiliary and routing losses."""

        if batch.labels is None:
            raise ValueError("AgriMoE training forward requires labels")
        stage2_output, context = self.prepare_bridge_context(batch)
        with self.patch_merger.route(context):
            language_output = self.language_model(
                **self._qwen_arguments(batch),
                labels=batch.labels,
                use_cache=False,
            )
        diagnostics = self.patch_merger.last_diagnostics
        if diagnostics is None:
            raise RuntimeError("Qwen visual Patch Merger did not execute the Bridge-MoE")
        if language_output.loss is None:
            raise RuntimeError("native Qwen forward returned no supervised language loss")

        language_loss = language_output.loss.float()
        stage2_loss = stage2_output["losses"]["total"].float()
        balance_loss = diagnostics.balance_loss.float()
        total_loss = (
            language_loss
            + self.auxiliary_weight * stage2_loss
            + self.balance_weight * balance_loss
        )
        return {
            "loss": total_loss,
            "language_loss": language_loss,
            "per_sample_language_loss": per_sample_causal_language_loss(
                language_output.logits, batch.labels
            ),
            "stage2_loss": stage2_loss,
            "bridge_balance_loss": balance_loss,
            "bridge_diagnostics": diagnostics,
            "stage2_output": stage2_output,
            "language_output": language_output,
        }

    def generate(
        self,
        batch: Qwen25VLAgriMoEBatch,
        **generation_kwargs: Any,
    ) -> dict[str, Any]:
        """Generate with the same agricultural route, without accepting target labels."""

        if batch.labels is not None:
            raise ValueError("generation requires a label-free AgriMoE batch")
        stage2_output, context = self.prepare_bridge_context(batch)
        overlap = set(generation_kwargs).intersection(batch.qwen_inputs)
        if overlap:
            raise ValueError(f"duplicate generation arguments: {sorted(overlap)}")
        with self.patch_merger.route(context):
            sequences = self.language_model.generate(
                **self._qwen_arguments(batch),
                **generation_kwargs,
            )
        diagnostics = self.patch_merger.last_diagnostics
        if diagnostics is None:
            raise RuntimeError("Qwen generation did not execute the Bridge-MoE")
        return {
            "sequences": sequences,
            "bridge_diagnostics": diagnostics,
            "stage2_output": stage2_output,
        }


__all__ = ["Qwen25VLAgriMoE", "Qwen25VLAgriMoEBatch"]
