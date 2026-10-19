from __future__ import annotations

import json
from pathlib import Path

from PIL import Image

from agrimoe.data import CDDMDataset, ConceptVocabulary


def write_image(root: Path, category: str, name: str) -> None:
    path = root / category / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (12, 10), color=(20, 80, 40)).save(path)


def test_cddm_flattens_conversations_and_attaches_folder_semantics(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    write_image(image_root, "Tomato,Powdery Mildew", "leaf.jpg")
    annotation = tmp_path / "train.json"
    annotation.write_text(
        json.dumps(
            [
                {
                    "id": "conv-1",
                    "image": "/dataset/images/Tomato,Powdery Mildew/leaf.jpg",
                    "conversations": [
                        {"from": "human", "value": "<image>\nIs this crop diseased?"},
                        {"from": "gpt", "value": "Yes."},
                        {"from": "human", "value": "What disease does it have?"},
                        {"from": "gpt", "value": "Powdery mildew."},
                    ],
                }
            ]
        )
    )

    dataset = CDDMDataset(annotation, image_root, "all", image_size=16)
    assert len(dataset) == 2
    first, second = dataset[0], dataset[1]
    assert first.image.rgb.shape == (3, 16, 16)
    assert first.image.pair_id == second.image.pair_id
    assert first.semantics.crop == ("tomato",)
    assert first.semantics.organ == ("leaf",)
    assert first.semantics.disease == ("powdery_mildew",)
    assert first.semantics.task_description == "disease presence"
    assert second.semantics.task_description == "disease identification"


def test_cddm_normalizes_legacy_test_path_and_uses_official_test_split(tmp_path: Path) -> None:
    image_root = tmp_path / "images"
    write_image(image_root, "Apple,Healthy", "leaf.jpg")
    annotation = tmp_path / "diagnosis.json"
    annotation.write_text(
        json.dumps(
            [
                {
                    "question_id": "test-1",
                    "image": "/old/producer/path/Apple,Healthy/leaf.jpg",
                    "question": "What plant's leaf is this?",
                    "answer": "Apple.",
                }
            ]
        )
    )

    sample = CDDMDataset(annotation, image_root, "test")[0]
    assert sample.sample_id == "cddm-test-1"
    assert sample.semantics.crop == ("apple",)
    assert sample.semantics.disease == ("healthy",)
    assert sample.semantics.task_description == "crop identification"


def test_cddm_hash_split_keeps_each_image_in_one_partition(tmp_path: Path) -> None:
    rows = []
    for index in range(40):
        image = f"/dataset/images/Rice,Blast/leaf-{index}.jpg"
        rows.append(
            {
                "id": f"conv-{index}",
                "image": image,
                "conversations": [
                    {"from": "human", "value": "What disease is shown?"},
                    {"from": "gpt", "value": "Blast."},
                    {"from": "human", "value": "Is this crop diseased?"},
                    {"from": "gpt", "value": "Yes."},
                ],
            }
        )
    annotation = tmp_path / "train.json"
    annotation.write_text(json.dumps(rows))

    partitions = {
        split: CDDMDataset(annotation, tmp_path / "unused", split).records
        for split in ("train", "val", "test")
    }
    image_sets = {
        split: {record["image_relative"] for record in records}
        for split, records in partitions.items()
    }
    assert image_sets["train"].isdisjoint(image_sets["val"])
    assert image_sets["train"].isdisjoint(image_sets["test"])
    assert image_sets["val"].isdisjoint(image_sets["test"])
    # Both questions from one image must remain together in the same partition.
    assert all(len(records) % 2 == 0 for records in partitions.values())


def test_cddm_vocabulary_encodes_all_audited_folder_labels() -> None:
    vocabulary = ConceptVocabulary.load("configs/concepts/cddm_v1.json")
    assert vocabulary.version == "cddm-v1"
    assert "tomato" in vocabulary.categories["crop"]
    assert "powdery_mildew" in vocabulary.categories["disease"]
