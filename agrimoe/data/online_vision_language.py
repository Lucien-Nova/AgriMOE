"""Raw-image vision-language batches for Stage 2B end-to-end visual fine-tuning."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as vision_functional

from .multimodal import MultimodalBatch, MultimodalCollator, UnifiedAgriSample
from .semantics import AgriculturalSemantics, ConceptVocabulary, SemanticBatch, SemanticCollator


@dataclass(frozen=True)
class OnlineVisionLanguageSample:
    """One supervised raw image retaining frozen Stage 2A text and semantic metadata."""

    image: UnifiedAgriSample
    semantics: AgriculturalSemantics
    text_embedding: torch.Tensor
    question: str
    answer: str
    sample_id: str
    pair_id: str | None
    dataset: str
    task_id: int

    def __post_init__(self) -> None:
        if not self.question.strip() or not self.answer.strip():
            raise ValueError("online vision-language question and answer must be non-empty")
        if self.text_embedding.ndim != 1:
            raise ValueError("online text_embedding must have shape [text_dim]")
        if not self.sample_id or not self.dataset or self.task_id < 0:
            raise ValueError("sample identity, dataset, and task must be valid")


@dataclass(frozen=True)
class OnlineVisionLanguageBatch:
    """Raw multimodal pixels plus the semantic fields needed to construct Stage 2 tokens."""

    images: MultimodalBatch
    semantics: SemanticBatch
    text_embeddings: torch.Tensor
    questions: tuple[str, ...]
    answers: tuple[str, ...]
    sample_ids: tuple[str, ...]
    pair_ids: tuple[str | None, ...]

    def to(self, device: torch.device | str) -> OnlineVisionLanguageBatch:
        return OnlineVisionLanguageBatch(
            images=self.images.to(device),
            semantics=self.semantics.to(device),
            text_embeddings=self.text_embeddings.to(device),
            questions=self.questions,
            answers=self.answers,
            sample_ids=self.sample_ids,
            pair_ids=self.pair_ids,
        )


class OnlineVisionLanguageCollator:
    """Collate raw RGB images while preserving Stage 2A semantic supervision exactly."""

    def __init__(self, vocabulary: ConceptVocabulary) -> None:
        self.image_collator = MultimodalCollator(variable_bands="pad")
        self.semantic_collator = SemanticCollator(vocabulary)

    def __call__(self, samples: list[OnlineVisionLanguageSample]) -> OnlineVisionLanguageBatch:
        if not samples:
            raise ValueError("cannot collate an empty online vision-language batch")
        text_dims = {sample.text_embedding.shape[0] for sample in samples}
        if len(text_dims) != 1:
            raise ValueError("all online text embeddings must share one dimension")
        return OnlineVisionLanguageBatch(
            images=self.image_collator([sample.image for sample in samples]),
            semantics=self.semantic_collator([sample.semantics for sample in samples]),
            text_embeddings=torch.stack([sample.text_embedding for sample in samples]),
            questions=tuple(sample.question for sample in samples),
            answers=tuple(sample.answer for sample in samples),
            sample_ids=tuple(sample.sample_id for sample in samples),
            pair_ids=tuple(sample.pair_id for sample in samples),
        )


class Stage2BOnlineDataset(Dataset[OnlineVisionLanguageSample]):
    """Load audited Stage 2B image paths lazily instead of caching detached visual tokens."""

    def __init__(
        self,
        records: list[dict[str, Any]],
        *,
        image_size: int = 224,
        verify_image_sha256: bool = False,
    ) -> None:
        if not records or image_size <= 0:
            raise ValueError("Stage 2B records and image_size must be non-empty and positive")
        self.records = records
        self.image_size = image_size
        self.verify_image_sha256 = verify_image_sha256

    def __len__(self) -> int:
        return len(self.records)

    @staticmethod
    def _sha256_file(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                digest.update(chunk)
        return digest.hexdigest()

    def __getitem__(self, index: int) -> OnlineVisionLanguageSample:
        record = self.records[index]
        image_path = Path(record["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"Stage 2B image is missing: {image_path}")
        if self.verify_image_sha256:
            expected = record.get("image_sha256")
            if not expected or self._sha256_file(image_path) != expected:
                raise ValueError(f"Stage 2B image SHA mismatch: {image_path}")
        with Image.open(image_path) as image:
            image = vision_functional.resize(
                image.convert("RGB"), [self.image_size, self.image_size]
            )
            rgb = vision_functional.pil_to_tensor(image).float().div_(255.0)
        pair_id = record.get("pair_id")
        image_sample = UnifiedAgriSample(
            sample_id=pair_id or record["sample_id"],
            rgb=rgb,
            sensor_id=f"{record['dataset']}-RGB",
            scale_id="plant-closeup",
            pair_id=pair_id,
            metadata={
                "source_dataset": record["dataset"],
                "official_split": record["split"],
                "image_path": str(image_path),
            },
        )
        return OnlineVisionLanguageSample(
            image=image_sample,
            semantics=record["semantics"],
            text_embedding=record["text_embedding"],
            question=record["question"],
            answer=record["answer"],
            sample_id=record["sample_id"],
            pair_id=pair_id,
            dataset=record["dataset"],
            task_id=int(record["task_id"]),
        )
