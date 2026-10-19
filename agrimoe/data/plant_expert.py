"""PlantExpertVQA RGB-question dataset backed by official Parquet splits."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import pyarrow.parquet as parquet
from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as vision_functional

from .multimodal import UnifiedAgriSample
from .semantics import AgriculturalSemantics

PLANT_EXPERT_TASKS = (
    "unspecified",
    "causal_reasoning",
    "comprehensive_description",
    "counterfactual_reasoning",
    "detailed_verification",
    "existence_sanity_check",
    "general_health_assessment",
    "plant_species_identification",
    "specific_disease_identification",
    "visual_attribute_grounding",
)
PLANT_EXPERT_TASK_TO_ID = {name: index for index, name in enumerate(PLANT_EXPERT_TASKS)}


def normalize_plant_expert_label(value: str) -> str:
    """Convert reviewed metadata strings to stable vocabulary keys."""

    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def plant_expert_task_name(question_category: str) -> str:
    normalized = normalize_plant_expert_label(question_category)
    if not normalized:
        return "unspecified"
    normalized = normalized.replace("_and_", "_")
    if normalized == "existence_sanity_check":
        return normalized
    if normalized not in PLANT_EXPERT_TASK_TO_ID:
        raise ValueError(f"unknown PlantExpertVQA question category: {question_category}")
    return normalized


@dataclass(frozen=True)
class PlantExpertInstructionSample:
    """One official PlantExpertVQA row joined to its local RGB image."""

    sample_id: str
    image: UnifiedAgriSample
    question: str
    answer: str
    semantics: AgriculturalSemantics
    severity: str | None
    cognitive_level: str | None
    answer_type: str | None
    dataset_source: str


class PlantExpertVQADataset(Dataset):
    """Load an official PlantExpertVQA split without changing its split assignment."""

    COLUMNS = (
        "qa_id",
        "image_id",
        "image_path",
        "crop",
        "disease",
        "category",
        "severity",
        "question_text",
        "answer",
        "answer_type",
        "question_category",
        "cognitive_level",
        "dataset_source",
    )

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        image_size: int = 224,
        max_samples: int | None = None,
        require_images: bool = True,
    ) -> None:
        if split not in {"train", "val", "test"}:
            raise ValueError(f"unknown PlantExpertVQA split: {split}")
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be positive")
        self.root = Path(root)
        self.split = split
        self.image_size = image_size
        table = parquet.read_table(
            self.root / "data" / f"{split}.parquet", columns=list(self.COLUMNS)
        )
        if max_samples is not None:
            table = table.slice(0, max_samples)
        self.records = table.to_pylist()
        if not self.records:
            raise ValueError(f"PlantExpertVQA {split} split is empty")
        if require_images:
            missing = [
                record["image_path"]
                for record in self.records
                if not self._image_path(record["image_path"]).is_file()
            ]
            if missing:
                raise FileNotFoundError(
                    f"PlantExpertVQA {split} has {len(missing)} missing images; first={missing[0]}"
                )

    def _image_path(self, raw_path: str) -> Path:
        parts = PurePosixPath(raw_path.replace("\\", "/")).parts
        if len(parts) != 2 or parts[0] != "images" or any(
            part in {"", ".", ".."} for part in parts
        ):
            raise ValueError(f"unsafe PlantExpertVQA image path: {raw_path}")
        return self.root.joinpath(*parts)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> PlantExpertInstructionSample:
        row = self.records[index]
        image_path = self._image_path(row["image_path"])
        if not image_path.is_file():
            raise FileNotFoundError(f"PlantExpertVQA image not found: {image_path}")
        with Image.open(image_path) as image:
            image = vision_functional.resize(
                image.convert("RGB"), [self.image_size, self.image_size]
            )
            rgb = vision_functional.pil_to_tensor(image).float().div_(255.0)

        crop = normalize_plant_expert_label(row["crop"])
        disease = normalize_plant_expert_label(row["disease"])
        crop_concept = None if crop in {"", "unknown"} else (crop,)
        disease_concept = None if disease in {"", "unknown"} else (disease,)
        task_name = plant_expert_task_name(row["question_category"])
        cognitive_level = row["cognitive_level"].strip() or None
        task_description = task_name.replace("_", " ")
        if cognitive_level is not None:
            task_description = f"{task_description}; {cognitive_level}"
        semantics = AgriculturalSemantics(
            task_id=PLANT_EXPERT_TASK_TO_ID[task_name],
            task_description=task_description,
            crop=crop_concept,
            disease=disease_concept,
        )
        pair_id = f"plant-expert-image:{row['image_id']}"
        image_sample = UnifiedAgriSample(
            sample_id=pair_id,
            rgb=rgb,
            sensor_id="PlantExpertVQA-RGB",
            scale_id="plant-closeup",
            pair_id=pair_id,
            metadata={
                "source_dataset": "PlantExpertVQA",
                "official_split": self.split,
                "image_path": str(image_path),
                "severity": row["severity"],
                "category": row["category"],
            },
        )
        return PlantExpertInstructionSample(
            sample_id=f"plant-expert-{row['qa_id']}",
            image=image_sample,
            question=row["question_text"].strip(),
            answer=row["answer"].strip(),
            semantics=semantics,
            severity=row["severity"].strip() or None,
            cognitive_level=cognitive_level,
            answer_type=row["answer_type"].strip() or None,
            dataset_source=row["dataset_source"],
        )
