"""Join compact BigEarthNet.txt annotations with local Sentinel-2 image patches."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pyarrow.parquet as parquet
from torch.utils.data import Dataset

from .bigearthnet import BigEarthNetMSIPatchDataset
from .multimodal import UnifiedAgriSample


@dataclass(frozen=True)
class BigEarthNetInstructionSample:
    """One official instruction/answer row linked to its exact BigEarthNet V2 patch."""

    annotation_id: int
    image: UnifiedAgriSample
    instruction: str
    response: str
    annotation_type: str
    category: str | None
    official_split: str
    country: str
    season: str
    climate_zone: str


class BigEarthNetTextDataset(Dataset):
    """Load filtered BigEarthNet.txt rows without duplicating image files on disk."""

    def __init__(
        self,
        image_dataset: BigEarthNetMSIPatchDataset,
        annotation_parquet: str | Path,
        splits: tuple[str, ...] = ("train",),
        annotation_types: tuple[str, ...] | None = None,
        max_annotations_per_patch: int | None = None,
    ) -> None:
        if not splits:
            raise ValueError("at least one BigEarthNet.txt split is required")
        if max_annotations_per_patch is not None and max_annotations_per_patch <= 0:
            raise ValueError("max_annotations_per_patch must be positive")
        image_indices = {
            record["patch_id"]: index for index, record in enumerate(image_dataset.records)
        }
        table = parquet.read_table(annotation_parquet)
        records = []
        per_patch_counts: dict[str, int] = {}
        for row in table.to_pylist():
            patch_id = row["patch_id"]
            if patch_id not in image_indices or row["split"] not in splits:
                continue
            if annotation_types is not None and row["type"] not in annotation_types:
                continue
            count = per_patch_counts.get(patch_id, 0)
            if max_annotations_per_patch is not None and count >= max_annotations_per_patch:
                continue
            records.append((row, image_indices[patch_id]))
            per_patch_counts[patch_id] = count + 1
        if not records:
            raise ValueError("no BigEarthNet.txt annotations match the requested filters")
        self.image_dataset = image_dataset
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> BigEarthNetInstructionSample:
        row, image_index = self.records[index]
        category = row["category"]
        if category in {None, "None"}:
            category = None
        return BigEarthNetInstructionSample(
            annotation_id=int(row["ID"]),
            image=self.image_dataset[image_index],
            instruction=str(row["input"]),
            response=str(row["output"]),
            annotation_type=str(row["type"]),
            category=category,
            official_split=str(row["split"]),
            country=str(row["country"]),
            season=str(row["season"]),
            climate_zone=str(row["climate_zone"]),
        )
