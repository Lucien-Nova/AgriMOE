from __future__ import annotations

from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet
from PIL import Image

from agrimoe.data import ConceptVocabulary, PlantExpertVQADataset


def write_split(root: Path, split: str, rows: list[dict[str, str]]) -> None:
    (root / "data").mkdir(parents=True, exist_ok=True)
    parquet.write_table(pa.Table.from_pylist(rows), root / "data" / f"{split}.parquet")


def make_row(**overrides: str) -> dict[str, str]:
    row = {
        "qa_id": "qa-1",
        "image_id": "leaf.jpg",
        "image_path": "images/leaf.jpg",
        "crop": "pepper bell",
        "disease": "bacterial spot",
        "category": "disease",
        "severity": "SEVERE",
        "question_text": "What disease is shown?",
        "answer": "Bacterial spot.",
        "answer_type": "open",
        "question_category": "Specific Disease Identification",
        "cognitive_level": "Level 2 (Analysis)",
        "dataset_source": "PlantVQA",
    }
    row.update(overrides)
    return row


def test_plant_expert_loads_official_split_and_semantics(tmp_path: Path) -> None:
    image_path = tmp_path / "images" / "leaf.jpg"
    image_path.parent.mkdir()
    Image.new("RGB", (12, 10), color=(30, 90, 20)).save(image_path)
    write_split(tmp_path, "val", [make_row()])

    sample = PlantExpertVQADataset(tmp_path, "val", image_size=16)[0]
    assert sample.image.rgb.shape == (3, 16, 16)
    assert sample.image.metadata["official_split"] == "val"
    assert sample.semantics.crop == ("pepper_bell",)
    assert sample.semantics.disease == ("bacterial_spot",)
    assert sample.semantics.task_description == (
        "specific disease identification; Level 2 (Analysis)"
    )
    assert sample.severity == "SEVERE"


def test_plant_expert_unknown_concepts_are_explicitly_missing(tmp_path: Path) -> None:
    image_path = tmp_path / "images" / "leaf.jpg"
    image_path.parent.mkdir()
    Image.new("RGB", (8, 8)).save(image_path)
    write_split(
        tmp_path,
        "test",
        [
            make_row(
                crop="unknown",
                disease="unknown",
                question_category="",
                cognitive_level="",
            )
        ],
    )

    sample = PlantExpertVQADataset(tmp_path, "test")[0]
    assert sample.semantics.crop is None
    assert sample.semantics.disease is None
    assert sample.semantics.task_id == 0
    assert sample.cognitive_level is None


def test_plant_expert_rejects_missing_or_unsafe_images(tmp_path: Path) -> None:
    write_split(tmp_path, "train", [make_row(image_path="../outside.jpg")])
    try:
        PlantExpertVQADataset(tmp_path, "train")
    except ValueError as error:
        assert "unsafe" in str(error)
    else:
        raise AssertionError("unsafe image path must fail")


def test_plant_expert_vocabulary_covers_reviewed_labels() -> None:
    vocabulary = ConceptVocabulary.load("configs/concepts/plant_expert_v1.json")
    assert vocabulary.version == "plant-expert-v1"
    assert "pepper_bell" in vocabulary.categories["crop"]
    assert "bacterial_spot" in vocabulary.categories["disease"]
