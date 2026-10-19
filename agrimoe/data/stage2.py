"""Stage 2 token-level samples used before dataset-specific image adapters are available."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .semantics import AgriculturalSemantics, ConceptVocabulary, SemanticCollator


@dataclass(frozen=True)
class Stage2Sample:
    """One visual-token sample with reviewed semantics and optional text features."""

    sample_id: str
    visual_tokens: torch.Tensor
    modality_ids: torch.Tensor
    semantics: AgriculturalSemantics
    text_embedding: torch.Tensor | None = None
    pair_id: str | None = None
    token_type_ids: torch.Tensor | None = None
    token_wavelengths: torch.Tensor | None = None

    def __post_init__(self) -> None:
        if not self.sample_id:
            raise ValueError("sample_id must be non-empty")
        if self.visual_tokens.ndim != 2:
            raise ValueError("visual_tokens must have shape [N, D]")
        if self.modality_ids.shape != self.visual_tokens.shape[:1]:
            raise ValueError("modality_ids must have shape [N]")
        if self.modality_ids.dtype != torch.long:
            raise TypeError("modality_ids must use torch.long")
        if self.text_embedding is not None and self.text_embedding.ndim != 1:
            raise ValueError("text_embedding must have shape [text_dim]")
        if self.token_type_ids is not None:
            if self.token_type_ids.shape != self.visual_tokens.shape[:1]:
                raise ValueError("token_type_ids must have shape [N]")
            if self.token_type_ids.dtype != torch.long:
                raise TypeError("token_type_ids must use torch.long")
        if self.token_wavelengths is not None:
            if self.token_wavelengths.shape != self.visual_tokens.shape[:1]:
                raise ValueError("token_wavelengths must have shape [N]")
            if not self.token_wavelengths.is_floating_point():
                raise TypeError("token_wavelengths must use a floating dtype")


def sinusoidal_temporal_embedding(
    day_offsets: torch.Tensor, feature_dim: int
) -> torch.Tensor:
    """Encode acquisition offsets in days without adding trainable cache parameters."""

    if day_offsets.ndim != 1 or not day_offsets.is_floating_point():
        raise ValueError("day_offsets must be a floating tensor with shape [T]")
    if feature_dim <= 0:
        raise ValueError("feature_dim must be positive")
    half_dim = (feature_dim + 1) // 2
    frequencies = torch.exp(
        torch.arange(half_dim, device=day_offsets.device, dtype=day_offsets.dtype)
        * (-math.log(10_000.0) / max(half_dim - 1, 1))
    )
    phases = (day_offsets / 365.25)[:, None] * frequencies[None, :]
    embedding = torch.cat((phases.sin(), phases.cos()), dim=1)
    return embedding[:, :feature_dim]


def merge_temporal_stage2_samples(
    acquisitions: list[Stage2Sample],
    day_offsets: torch.Tensor,
    *,
    sample_id: str,
    pair_id: str | None,
) -> Stage2Sample:
    """Concatenate acquisition tokens while retaining time, type and wavelength metadata."""

    if not acquisitions:
        raise ValueError("at least one acquisition is required")
    if day_offsets.shape != (len(acquisitions),):
        raise ValueError("day_offsets must contain one value per acquisition")
    feature_dims = {sample.visual_tokens.shape[1] for sample in acquisitions}
    if len(feature_dims) != 1:
        raise ValueError("all acquisitions must share one visual feature dimension")
    semantics = acquisitions[0].semantics
    text_embedding = acquisitions[0].text_embedding
    if any(sample.semantics != semantics for sample in acquisitions):
        raise ValueError("all acquisitions must share task and concept semantics")
    if any(
        (sample.text_embedding is None) != (text_embedding is None)
        for sample in acquisitions
    ):
        raise ValueError("all acquisitions must share text-embedding availability")

    temporal = sinusoidal_temporal_embedding(day_offsets, feature_dims.pop())
    token_parts = []
    modality_parts = []
    type_parts = []
    wavelength_parts = []
    has_types = any(sample.token_type_ids is not None for sample in acquisitions)
    has_wavelengths = any(sample.token_wavelengths is not None for sample in acquisitions)
    for time_index, sample in enumerate(acquisitions):
        token_parts.append(sample.visual_tokens + temporal[time_index])
        modality_parts.append(sample.modality_ids)
        if has_types:
            type_parts.append(
                sample.token_type_ids
                if sample.token_type_ids is not None
                else torch.zeros(len(sample.visual_tokens), dtype=torch.long)
            )
        if has_wavelengths:
            wavelength_parts.append(
                sample.token_wavelengths
                if sample.token_wavelengths is not None
                else sample.visual_tokens.new_full(
                    (len(sample.visual_tokens),), float("nan")
                )
            )
    return Stage2Sample(
        sample_id=sample_id,
        visual_tokens=torch.cat(token_parts),
        modality_ids=torch.cat(modality_parts),
        semantics=semantics,
        text_embedding=text_embedding,
        pair_id=pair_id,
        token_type_ids=torch.cat(type_parts) if has_types else None,
        token_wavelengths=torch.cat(wavelength_parts) if has_wavelengths else None,
    )


@dataclass(frozen=True)
class Stage2Batch:
    """Padded Stage 2 tensors; True masks always identify valid/observed values."""

    visual_tokens: torch.Tensor
    visual_mask: torch.Tensor
    modality_ids: torch.Tensor
    task_ids: torch.Tensor
    task_mask: torch.Tensor
    task_descriptions: tuple[str | None, ...]
    concept_targets: torch.Tensor
    concept_mask: torch.Tensor
    text_embeddings: torch.Tensor | None
    text_mask: torch.Tensor
    sample_ids: tuple[str, ...]
    pair_ids: tuple[str | None, ...]
    vocabulary_version: str
    token_type_ids: torch.Tensor | None = None
    token_wavelengths: torch.Tensor | None = None

    def to(self, device: torch.device | str) -> Stage2Batch:
        def move(value: torch.Tensor | None) -> torch.Tensor | None:
            return value.to(device) if value is not None else None

        return Stage2Batch(
            visual_tokens=self.visual_tokens.to(device),
            visual_mask=self.visual_mask.to(device),
            modality_ids=self.modality_ids.to(device),
            task_ids=self.task_ids.to(device),
            task_mask=self.task_mask.to(device),
            task_descriptions=self.task_descriptions,
            concept_targets=self.concept_targets.to(device),
            concept_mask=self.concept_mask.to(device),
            text_embeddings=move(self.text_embeddings),
            text_mask=self.text_mask.to(device),
            sample_ids=self.sample_ids,
            pair_ids=self.pair_ids,
            vocabulary_version=self.vocabulary_version,
            token_type_ids=move(self.token_type_ids),
            token_wavelengths=move(self.token_wavelengths),
        )


class Stage2Collator:
    """Pad variable visual-token sequences and collate versioned semantic targets."""

    def __init__(self, vocabulary: ConceptVocabulary) -> None:
        self.semantic_collator = SemanticCollator(vocabulary)

    def __call__(self, samples: list[Stage2Sample]) -> Stage2Batch:
        if not samples:
            raise ValueError("cannot collate an empty Stage 2 batch")
        feature_dims = {sample.visual_tokens.shape[1] for sample in samples}
        if len(feature_dims) != 1:
            raise ValueError("all visual token feature dimensions must match")
        max_tokens = max(len(sample.visual_tokens) for sample in samples)
        feature_dim = feature_dims.pop()
        reference = samples[0].visual_tokens
        visual_tokens = reference.new_zeros((len(samples), max_tokens, feature_dim))
        visual_mask = torch.zeros((len(samples), max_tokens), dtype=torch.bool)
        # Padding modality ID is -1 and is ignored wherever visual_mask=False.
        modality_ids = torch.full((len(samples), max_tokens), -1, dtype=torch.long)
        has_token_types = any(sample.token_type_ids is not None for sample in samples)
        has_wavelengths = any(sample.token_wavelengths is not None for sample in samples)
        token_type_ids = (
            torch.full((len(samples), max_tokens), -1, dtype=torch.long)
            if has_token_types
            else None
        )
        token_wavelengths = (
            reference.new_full((len(samples), max_tokens), float("nan"))
            if has_wavelengths
            else None
        )
        for index, sample in enumerate(samples):
            token_count = len(sample.visual_tokens)
            visual_tokens[index, :token_count] = sample.visual_tokens
            visual_mask[index, :token_count] = True
            modality_ids[index, :token_count] = sample.modality_ids
            if token_type_ids is not None:
                if sample.token_type_ids is None:
                    token_type_ids[index, :token_count] = 0
                else:
                    token_type_ids[index, :token_count] = sample.token_type_ids
            if token_wavelengths is not None and sample.token_wavelengths is not None:
                token_wavelengths[index, :token_count] = sample.token_wavelengths

        semantic_batch = self.semantic_collator([sample.semantics for sample in samples])
        present_text = [
            sample.text_embedding
            for sample in samples
            if sample.text_embedding is not None
        ]
        text_embeddings = None
        text_mask = torch.tensor(
            [sample.text_embedding is not None for sample in samples],
            dtype=torch.bool,
        )
        if present_text:
            text_dims = {embedding.shape[0] for embedding in present_text}
            if len(text_dims) != 1:
                raise ValueError("all text embedding dimensions must match")
            text_embeddings = present_text[0].new_zeros((len(samples), text_dims.pop()))
            for index, sample in enumerate(samples):
                if sample.text_embedding is not None:
                    text_embeddings[index] = sample.text_embedding

        return Stage2Batch(
            visual_tokens=visual_tokens,
            visual_mask=visual_mask,
            modality_ids=modality_ids,
            task_ids=semantic_batch.task_ids,
            task_mask=semantic_batch.task_mask,
            task_descriptions=semantic_batch.task_descriptions,
            concept_targets=semantic_batch.concept_targets,
            concept_mask=semantic_batch.concept_mask,
            text_embeddings=text_embeddings,
            text_mask=text_mask,
            sample_ids=tuple(sample.sample_id for sample in samples),
            pair_ids=tuple(sample.pair_id for sample in samples),
            vocabulary_version=semantic_batch.vocabulary_version,
            token_type_ids=token_type_ids,
            token_wavelengths=token_wavelengths,
        )
