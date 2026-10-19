"""Leakage-safe EarthVQA training partitions for Stage-4 tuning."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as vision_functional

from .multimodal import UnifiedAgriSample
from .semantics import AgriculturalSemantics

EARTHVQA_TASKS = (
    "land_cover_description",
    "land_cover_presence",
    "spatial_relation",
    "geographic_context",
)
EARTHVQA_TASK_TO_STAGE4_ID = {
    "land_cover_description": 6,
    "land_cover_presence": 7,
    "spatial_relation": 8,
    "geographic_context": 9,
}


@dataclass(frozen=True)
class EarthVQAInstructionSample:
    """One EarthVQA question backed by an official Train image."""

    sample_id: str
    image: UnifiedAgriSample
    question: str
    answer: str
    semantics: AgriculturalSemantics
    question_type: str


def earthvqa_task_name(question_type: str) -> str:
    normalized = question_type.strip().lower()
    if "comprehensive" in normalized:
        return "land_cover_description"
    if "object situation" in normalized:
        return "spatial_relation"
    if normalized.startswith("basic"):
        return "land_cover_presence"
    return "geographic_context"


class EarthVQATrainDataset(Dataset):
    """Partition official EarthVQA Train by image without consuming official Val."""

    def __init__(
        self,
        root: str | Path,
        partition: str,
        *,
        development_fraction: float = 0.1,
        image_size: int = 224,
        max_samples: int | None = None,
        require_images: bool = True,
    ) -> None:
        if partition not in {"train", "development", "all"}:
            raise ValueError(f"unknown EarthVQA Train partition: {partition}")
        if not 0.0 < development_fraction < 1.0:
            raise ValueError("development_fraction must be in (0, 1)")
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self.root = Path(root)
        self.partition = partition
        self.image_size = image_size
        annotation_path = self.root / "Train_QA.json"
        payload = json.loads(annotation_path.read_text())
        records = []
        for image_name, questions in payload.items():
            assigned = self.image_partition(image_name, development_fraction)
            if partition != "all" and assigned != partition:
                continue
            for position, row in enumerate(questions):
                answer = str(row.get("Answer", "")).strip()
                question = str(row.get("Question", "")).strip()
                if not question or not answer:
                    continue
                records.append(
                    {
                        "sample_id": f"EarthVQA-Train:{image_name}:{position}",
                        "image_name": image_name,
                        "question": question,
                        "answer": answer,
                        "question_type": str(row.get("Type", "")),
                    }
                )
        if max_samples is not None:
            records = records[:max_samples]
        if not records:
            raise ValueError(f"EarthVQA partition is empty: {partition}")
        if require_images:
            missing = [
                record["image_name"]
                for record in records
                if not self.image_path(record["image_name"]).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"EarthVQA Train has {len(missing)} missing images; first={missing[0]}"
                )
        self.records = records

    @staticmethod
    def image_partition(image_name: str, development_fraction: float) -> str:
        # Hashing the official image name keeps every QA for one scene in one partition.
        bucket = int.from_bytes(hashlib.sha256(image_name.encode()).digest()[:8], "big")
        return "development" if bucket % 10_000 < round(development_fraction * 10_000) else "train"

    def image_path(self, image_name: str) -> Path:
        candidate = Path(image_name)
        if candidate.name != image_name or candidate.suffix.lower() != ".png":
            raise ValueError(f"unsafe EarthVQA image name: {image_name}")
        return self.root / "Train" / "images_png" / image_name

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> EarthVQAInstructionSample:
        record: dict[str, Any] = self.records[index]
        image_path = self.image_path(record["image_name"])
        with Image.open(image_path) as image:
            resized = vision_functional.resize(
                image.convert("RGB"), [self.image_size, self.image_size]
            )
            rgb = vision_functional.pil_to_tensor(resized).float().div_(255.0)
        task = earthvqa_task_name(record["question_type"])
        pair_id = f"earthvqa-train-image:{record['image_name']}"
        image_sample = UnifiedAgriSample(
            sample_id=pair_id,
            rgb=rgb,
            sensor_id="EarthVQA-RGB",
            scale_id="earth-observation-scene",
            pair_id=pair_id,
            metadata={
                "source_dataset": "EarthVQA",
                "official_split": "Train",
                "internal_partition": self.partition,
                "image_path": str(image_path),
            },
        )
        semantics = AgriculturalSemantics(
            task_id=EARTHVQA_TASK_TO_STAGE4_ID[task],
            task_description=task.replace("_", " "),
        )
        return EarthVQAInstructionSample(
            sample_id=record["sample_id"],
            image=image_sample,
            question=record["question"],
            answer=record["answer"],
            semantics=semantics,
            question_type=record["question_type"],
        )
