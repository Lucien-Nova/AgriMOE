"""CDDM image-question dataset with leakage-safe deterministic splits."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image
from torch.utils.data import Dataset
from torchvision.transforms import functional as vision_functional

from .multimodal import UnifiedAgriSample
from .semantics import AgriculturalSemantics

CDDM_TASKS = (
    "image_description",
    "crop_identification",
    "disease_presence",
    "disease_identification",
    "symptom_description",
    "disease_diagnosis",
)
CDDM_TASK_TO_ID = {name: index for index, name in enumerate(CDDM_TASKS)}


@dataclass(frozen=True)
class CDDMInstructionSample:
    """One flattened visual question-answer pair with audited folder semantics."""

    sample_id: str
    image: UnifiedAgriSample
    question: str
    answer: str
    semantics: AgriculturalSemantics


def _concept_name(value: str) -> str:
    """Normalize reviewed CDDM folder labels to stable vocabulary keys."""

    return re.sub(r"[^a-z0-9]+", "_", value.strip().lower()).strip("_")


def classify_cddm_question(question: str) -> str:
    """Assign a deterministic task family without model-generated annotations."""

    normalized = question.lower()
    if any(term in normalized for term in ("symptom", "sign", "appearance")):
        return "symptom_description"
    if any(
        term in normalized
        for term in ("what plant", "which plant", "what crop", "which crop", "leaf from")
    ):
        return "crop_identification"
    if any(
        term in normalized
        for term in ("is this crop diseased", "is this plant diseased", "healthy or diseased")
    ):
        return "disease_presence"
    if any(
        term in normalized
        for term in ("what disease", "which disease", "identify the disease", "disease does")
    ):
        return "disease_identification"
    if any(term in normalized for term in ("content of this picture", "describe the image")):
        return "image_description"
    return "disease_diagnosis"


class CDDMDataset(Dataset):
    """Load CDDM LLaVA conversations or the official diagnosis evaluation JSON.

    Training conversations are split by normalized image path rather than annotation row. This
    keeps all questions about one leaf in exactly one split and prevents visual leakage.
    """

    def __init__(
        self,
        annotation_path: str | Path,
        image_root: str | Path,
        split: str,
        *,
        image_size: int = 224,
        train_fraction: float = 0.9,
        validation_fraction: float = 0.05,
        max_samples: int | None = None,
    ) -> None:
        if split not in {"train", "val", "test", "all"}:
            raise ValueError(f"unknown split: {split}")
        if image_size <= 0:
            raise ValueError("image_size must be positive")
        if not 0.0 < train_fraction < 1.0:
            raise ValueError("train_fraction must be in (0, 1)")
        if not 0.0 <= validation_fraction < 1.0 - train_fraction:
            raise ValueError("validation_fraction leaves no test partition")
        if max_samples is not None and max_samples <= 0:
            raise ValueError("max_samples must be positive")

        self.annotation_path = Path(annotation_path)
        self.image_root = Path(image_root)
        self.image_size = image_size
        payload = json.loads(self.annotation_path.read_text())
        if not isinstance(payload, list) or not payload:
            raise ValueError("CDDM annotation must be a non-empty JSON list")

        if "conversations" in payload[0]:
            records = self._flatten_conversations(payload)
            records = [
                record
                for record in records
                if split == "all"
                or self._image_split(
                    record["image_relative"], train_fraction, validation_fraction
                )
                == split
            ]
        else:
            if split not in {"test", "all"}:
                raise ValueError("CDDM diagnosis annotations only provide the official test split")
            records = self._flatten_diagnosis(payload)

        if max_samples is not None:
            records = records[:max_samples]
        if not records:
            raise ValueError(f"CDDM annotation contains no samples for split={split}")
        self.records = records

    @staticmethod
    def _image_split(
        image_relative: str,
        train_fraction: float,
        validation_fraction: float,
    ) -> str:
        # Use 10,000 buckets so the split is deterministic across machines and Python versions.
        digest = hashlib.sha256(image_relative.encode("utf-8")).digest()
        bucket = int.from_bytes(digest[:8], "big") % 10_000
        train_end = round(train_fraction * 10_000)
        validation_end = train_end + round(validation_fraction * 10_000)
        if bucket < train_end:
            return "train"
        if bucket < validation_end:
            return "val"
        return "test"

    @staticmethod
    def _relative_image_path(raw_path: str) -> str:
        normalized = raw_path.replace("\\", "/")
        marker = "/dataset/images/"
        if marker in normalized:
            relative = normalized.split(marker, maxsplit=1)[1]
        else:
            # Some official test rows retain the producer's absolute path. The final two
            # components are the reviewed class directory and image filename in CDDM-images.
            parts = PurePosixPath(normalized).parts
            if len(parts) < 2:
                raise ValueError(f"cannot normalize CDDM image path: {raw_path}")
            relative = "/".join(parts[-2:])
        parts = PurePosixPath(relative).parts
        if len(parts) != 2 or any(part in {"", ".", ".."} for part in parts):
            raise ValueError(f"unsafe or malformed CDDM image path: {raw_path}")
        return "/".join(parts)

    @classmethod
    def _flatten_conversations(cls, payload: list[dict[str, object]]) -> list[dict[str, str]]:
        records: list[dict[str, str]] = []
        for row in payload:
            conversation_id = str(row["id"])
            image_relative = cls._relative_image_path(str(row["image"]))
            turns = row["conversations"]
            if not isinstance(turns, list):
                raise TypeError("CDDM conversations must be a list")
            pending_question: str | None = None
            pair_index = 0
            for turn in turns:
                speaker = turn.get("from")
                value = str(turn.get("value", "")).replace("<image>", "").strip()
                if speaker == "human":
                    pending_question = value
                elif speaker == "gpt" and pending_question:
                    records.append(
                        {
                            "sample_id": f"cddm-{conversation_id}-{pair_index}",
                            "image_relative": image_relative,
                            "question": pending_question,
                            "answer": value,
                        }
                    )
                    pending_question = None
                    pair_index += 1
        return records

    @classmethod
    def _flatten_diagnosis(cls, payload: list[dict[str, object]]) -> list[dict[str, str]]:
        records = []
        for row in payload:
            records.append(
                {
                    "sample_id": f"cddm-{row['question_id']}",
                    "image_relative": cls._relative_image_path(str(row["image"])),
                    "question": str(row["question"]).strip(),
                    "answer": str(row["answer"]).strip(),
                }
            )
        return records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> CDDMInstructionSample:
        record = self.records[index]
        image_path = self.image_root / record["image_relative"]
        if not image_path.is_file():
            raise FileNotFoundError(f"CDDM image not found: {image_path}")
        with Image.open(image_path) as image:
            image = vision_functional.resize(
                image.convert("RGB"), [self.image_size, self.image_size]
            )
            rgb = vision_functional.pil_to_tensor(image).float().div_(255.0)

        class_name = PurePosixPath(record["image_relative"]).parts[0]
        if "," not in class_name:
            raise ValueError(f"CDDM class directory has no crop,disease pair: {class_name}")
        crop, disease = (_concept_name(part) for part in class_name.split(",", maxsplit=1))
        task = classify_cddm_question(record["question"])
        semantics = AgriculturalSemantics(
            task_id=CDDM_TASK_TO_ID[task],
            task_description=task.replace("_", " "),
            crop=(crop,),
            organ=("leaf",),
            disease=(disease,),
        )
        image_sample = UnifiedAgriSample(
            sample_id=f"cddm-image:{record['image_relative']}",
            rgb=rgb,
            sensor_id="CDDM-RGB",
            scale_id="plant-leaf-closeup",
            pair_id=f"cddm-image:{record['image_relative']}",
            metadata={"source_dataset": "CDDM", "image_path": str(image_path)},
        )
        return CDDMInstructionSample(
            sample_id=record["sample_id"],
            image=image_sample,
            question=record["question"],
            answer=record["answer"],
            semantics=semantics,
        )
