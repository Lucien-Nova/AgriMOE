"""Versioned agricultural semantic annotations used by Stage 2 datasets."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch

CONCEPT_FIELDS = (
    "crop",
    "organ",
    "symptom",
    "disease",
    "growth",
    "spatial",
    "spectral",
)


@dataclass(frozen=True)
class AgriculturalSemantics:
    """Human-reviewed task and concept fields for one agricultural sample."""

    task_id: int | None = None
    task_description: str | None = None
    crop: tuple[str, ...] | None = None
    organ: tuple[str, ...] | None = None
    symptom: tuple[str, ...] | None = None
    disease: tuple[str, ...] | None = None
    growth: tuple[str, ...] | None = None
    spatial: tuple[str, ...] | None = None
    spectral: tuple[str, ...] | None = None

    def __post_init__(self) -> None:
        if self.task_id is not None and self.task_id < 0:
            raise ValueError("task_id must be non-negative when present")
        if self.task_description is not None and not self.task_description.strip():
            raise ValueError("task_description must be non-empty when present")
        for field_name in CONCEPT_FIELDS:
            values = getattr(self, field_name)
            if values is not None and any(not value.strip() for value in values):
                raise ValueError(f"{field_name} concepts must be non-empty strings")

    @classmethod
    def from_mapping(cls, values: dict[str, Any]) -> AgriculturalSemantics:
        """Build an annotation from audited dataset metadata without model generation."""

        arguments: dict[str, Any] = {
            "task_id": values.get("task_id"),
            "task_description": values.get("task_description"),
        }
        for field_name in CONCEPT_FIELDS:
            concepts = values.get(field_name)
            if concepts is None:
                arguments[field_name] = None
            elif isinstance(concepts, str):
                arguments[field_name] = (concepts,)
            else:
                arguments[field_name] = tuple(concepts)
        return cls(**arguments)


@dataclass(frozen=True)
class ConceptVocabulary:
    """Immutable, versioned concept categories with deterministic flat indices."""

    version: str
    categories: dict[str, tuple[str, ...]]

    def __post_init__(self) -> None:
        if not self.version.strip():
            raise ValueError("vocabulary version must be non-empty")
        if tuple(self.categories) != CONCEPT_FIELDS:
            raise ValueError(f"vocabulary categories must be ordered as {CONCEPT_FIELDS}")
        flattened = [term for terms in self.categories.values() for term in terms]
        if len(flattened) != len(set(flattened)):
            raise ValueError("concept terms must be globally unique")
        if any(not term.strip() for term in flattened):
            raise ValueError("concept terms must be non-empty")

    @property
    def size(self) -> int:
        return sum(len(terms) for terms in self.categories.values())

    @property
    def terms(self) -> tuple[str, ...]:
        return tuple(term for terms in self.categories.values() for term in terms)

    def encode(self, semantics: AgriculturalSemantics) -> tuple[torch.Tensor, torch.Tensor]:
        """Return multi-hot targets and an observed mask, both with shape [concept_count]."""

        targets = torch.zeros(self.size, dtype=torch.float32)
        observed_mask = torch.zeros(self.size, dtype=torch.bool)
        offset = 0
        for field_name, vocabulary_terms in self.categories.items():
            supplied_terms = getattr(semantics, field_name)
            width = len(vocabulary_terms)
            if supplied_terms is not None:
                # A supplied category marks all its terms observed: selected=True, others=False.
                observed_mask[offset : offset + width] = True
                vocabulary_lookup = {term: index for index, term in enumerate(vocabulary_terms)}
                unknown = set(supplied_terms).difference(vocabulary_lookup)
                if unknown:
                    raise ValueError(
                        f"unknown {field_name} concepts for {self.version}: {sorted(unknown)}"
                    )
                for term in supplied_terms:
                    targets[offset + vocabulary_lookup[term]] = 1.0
            offset += width
        return targets, observed_mask

    def save(self, path: str | Path) -> None:
        payload = {
            "version": self.version,
            "categories": {name: list(terms) for name, terms in self.categories.items()},
        }
        Path(path).write_text(json.dumps(payload, indent=2) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> ConceptVocabulary:
        payload = json.loads(Path(path).read_text())
        categories = {
            name: tuple(payload["categories"][name]) for name in CONCEPT_FIELDS
        }
        return cls(version=payload["version"], categories=categories)


@dataclass(frozen=True)
class SemanticBatch:
    """Batched task metadata and masked multi-label concept targets."""

    task_ids: torch.Tensor
    task_mask: torch.Tensor
    task_descriptions: tuple[str | None, ...]
    concept_targets: torch.Tensor
    concept_mask: torch.Tensor
    vocabulary_version: str

    def to(self, device: torch.device | str) -> SemanticBatch:
        return SemanticBatch(
            task_ids=self.task_ids.to(device),
            task_mask=self.task_mask.to(device),
            task_descriptions=self.task_descriptions,
            concept_targets=self.concept_targets.to(device),
            concept_mask=self.concept_mask.to(device),
            vocabulary_version=self.vocabulary_version,
        )


class SemanticCollator:
    """Collate reviewed semantics while preserving missing-task and missing-concept masks."""

    def __init__(self, vocabulary: ConceptVocabulary) -> None:
        self.vocabulary = vocabulary

    def __call__(self, samples: list[AgriculturalSemantics]) -> SemanticBatch:
        if not samples:
            raise ValueError("cannot collate an empty semantic batch")
        task_mask = torch.tensor(
            [sample.task_id is not None for sample in samples],
            dtype=torch.bool,
        )
        task_ids = torch.tensor(
            [sample.task_id if sample.task_id is not None else -1 for sample in samples],
            dtype=torch.long,
        )
        encoded = [self.vocabulary.encode(sample) for sample in samples]
        return SemanticBatch(
            task_ids=task_ids,
            task_mask=task_mask,
            task_descriptions=tuple(sample.task_description for sample in samples),
            concept_targets=torch.stack([item[0] for item in encoded]),
            concept_mask=torch.stack([item[1] for item in encoded]),
            vocabulary_version=self.vocabulary.version,
        )
