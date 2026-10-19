from pathlib import Path

import numpy as np
import torch
from PIL import Image

from agrimoe.data import AGRICULTURE_VISION_CLASSES, AgricultureVisionDataset


def write_fixture(root: Path, split: str, sample_id: str) -> None:
    directories = [
        root / split / "images" / "rgb",
        root / split / "images" / "nir",
        root / split / "masks",
        root / split / "boundaries",
    ]
    if split != "test":
        directories.extend(root / split / "labels" / name for name in AGRICULTURE_VISION_CLASSES)
    for directory in directories:
        directory.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (8, 6), color=(10, 20, 30)).save(
        root / split / "images" / "rgb" / f"{sample_id}.jpg"
    )
    Image.new("L", (8, 6), color=80).save(
        root / split / "images" / "nir" / f"{sample_id}.jpg"
    )
    binary = np.zeros((6, 8), dtype=np.uint8)
    binary[1:3, 2:5] = 255
    Image.fromarray(binary).save(root / split / "masks" / f"{sample_id}.png")
    Image.fromarray(binary).save(root / split / "boundaries" / f"{sample_id}.png")
    if split != "test":
        for class_name in AGRICULTURE_VISION_CLASSES:
            Image.fromarray(binary).save(
                root / split / "labels" / class_name / f"{sample_id}.png"
            )


def test_agriculture_vision_loads_aligned_rgb_nir_and_labels(tmp_path: Path) -> None:
    write_fixture(tmp_path, "train", "tile")

    sample = AgricultureVisionDataset(tmp_path, "train")[0]

    assert sample.rgb.shape == (3, 6, 8)
    assert sample.msi.shape == (1, 6, 8)
    assert sample.wavelengths["msi"].tolist() == [800.0]
    assert sample.target["labels"].shape == (9, 6, 8)
    assert sample.target["valid_mask"].dtype == torch.bool
    assert sample.pair_id == "agriculture-vision:tile"


def test_agriculture_vision_test_split_has_no_hidden_labels(tmp_path: Path) -> None:
    write_fixture(tmp_path, "test", "tile")

    sample = AgricultureVisionDataset(tmp_path, "test")[0]

    assert sample.target["labels"] is None
    assert sample.target["valid_mask"].shape == (6, 8)
