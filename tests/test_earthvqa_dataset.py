import json
from pathlib import Path

import pytest
from PIL import Image

from agrimoe.data import EarthVQATrainDataset, earthvqa_task_name


def write_fixture(
    root: Path, image_names: tuple[str, ...] = ("scene_a.png", "scene_b.png")
) -> None:
    images = root / "Train" / "images_png"
    images.mkdir(parents=True)
    payload = {}
    for image_name in image_names:
        Image.new("RGB", (8, 8), color="green").save(images / image_name)
        payload[image_name] = [
            {"Type": "Basic Judging", "Question": "Is there a field?", "Answer": "Yes"},
            {
                "Type": "Comprehensive Analysis",
                "Question": "Describe the scene.",
                "Answer": "Agricultural land",
            },
        ]
    (root / "Train_QA.json").write_text(json.dumps(payload))


def test_earthvqa_all_partition_loads_rgb_and_extended_task(tmp_path: Path) -> None:
    write_fixture(tmp_path)
    dataset = EarthVQATrainDataset(tmp_path, "all")

    sample = dataset[0]

    assert len(dataset) == 4
    assert sample.image.rgb.shape == (3, 224, 224)
    assert sample.semantics.task_id == 7
    assert sample.image.metadata["official_split"] == "Train"


def test_earthvqa_hash_partition_keeps_scene_questions_together(tmp_path: Path) -> None:
    names_by_partition = {}
    for index in range(100):
        image_name = f"scene_{index}.png"
        partition = EarthVQATrainDataset.image_partition(image_name, 0.5)
        names_by_partition.setdefault(partition, image_name)
        if len(names_by_partition) == 2:
            break
    image_names = (names_by_partition["train"], names_by_partition["development"])
    write_fixture(tmp_path, image_names)
    train = EarthVQATrainDataset(tmp_path, "train", development_fraction=0.5)
    development = EarthVQATrainDataset(tmp_path, "development", development_fraction=0.5)
    train_images = {record["image_name"] for record in train.records}
    development_images = {record["image_name"] for record in development.records}

    assert train_images.isdisjoint(development_images)
    assert train_images | development_images == set(image_names)


@pytest.mark.parametrize(
    ("question_type", "task"),
    [
        ("Basic Counting", "land_cover_presence"),
        ("Object Situation Analysis", "spatial_relation"),
        ("Comprehensive Analysis", "land_cover_description"),
        ("Reasoning-based Judging", "geographic_context"),
    ],
)
def test_earthvqa_question_type_mapping(question_type: str, task: str) -> None:
    assert earthvqa_task_name(question_type) == task
