from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet
import torch
from torch.utils.data import Dataset

from agrimoe.data import BigEarthNetTextDataset, UnifiedAgriSample
from agrimoe.models.language import HashedTextEncoder


class FakeImageDataset(Dataset):
    def __init__(self) -> None:
        self.records = [{"patch_id": "patch-a"}, {"patch_id": "patch-b"}]

    def __len__(self) -> int:
        return 2

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        patch_id = self.records[index]["patch_id"]
        return UnifiedAgriSample(sample_id=patch_id, msi=torch.rand(12, 4, 4))


def test_bigearthnet_text_dataset_filters_and_joins_exact_patch(tmp_path: Path) -> None:
    rows = [
        {
            "ID": 1,
            "patch_id": "patch-a",
            "input": "Is arable land present?",
            "output": "yes",
            "type": "binary",
            "category": "presence",
            "split": "train",
            "country": "Austria",
            "season": "Summer",
            "climate_zone": "Cold",
        },
        {
            "ID": 2,
            "patch_id": "patch-b",
            "input": "Describe the image.",
            "output": "Forest.",
            "type": "captioning",
            "category": None,
            "split": "validation",
            "country": "Finland",
            "season": "Winter",
            "climate_zone": "Cold",
        },
    ]
    path = tmp_path / "text.parquet"
    parquet.write_table(pa.Table.from_pylist(rows), path)
    dataset = BigEarthNetTextDataset(
        FakeImageDataset(),
        path,
        splits=("train",),
        annotation_types=("binary",),
    )
    sample = dataset[0]
    assert len(dataset) == 1
    assert sample.image.sample_id == "patch-a"
    assert sample.instruction == "Is arable land present?"
    assert sample.category == "presence"


def test_hashed_text_encoder_is_deterministic_and_finite() -> None:
    encoder = HashedTextEncoder(32)
    first = encoder("Arable land is present")
    second = encoder("Arable land is present")
    assert torch.equal(first, second)
    assert torch.isfinite(first).all()
    assert first.norm().isclose(torch.tensor(1.0))
