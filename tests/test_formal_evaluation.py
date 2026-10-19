from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet
import pytest

from agrimoe.data.formal import (
    FormalEvaluationSample,
    RetainedEvaluationDataset,
    file_sha256,
    formal_text_sha256,
)
from agrimoe.evaluation.formal import score_formal_predictions


def write_image(path: Path, content: bytes = b"fixture-image") -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path.resolve()


def write_manifest(
    path: Path,
    *,
    dataset: str,
    split: str,
    source: Path,
    question_id: str,
    question: str,
    task: str,
    images: list[Path],
) -> str:
    payload = {
        "format_version": 1,
        "scope": "synthetic retained loader fixture",
        "registry_sha256": "fixture-registry",
        "dataset": dataset,
        "split": split,
        "role": "fixed_test_candidate",
        "evidence_level": "B",
        "source_annotations": [str(source.resolve())],
        "source_annotation_sha256": {str(source.resolve()): file_sha256(source)},
        "source_question_count": 1,
        "retained_question_count": 1,
        "excluded_question_counts": {},
        "records": [
            {
                "sample_id": question_id,
                "question_id": question_id,
                "question_sha256": formal_text_sha256(question),
                "task_category": task,
                "images": [
                    {"index": index, "path": str(image), "sha256": file_sha256(image)}
                    for index, image in enumerate(images)
                ],
            }
        ],
    }
    path.write_text(json.dumps(payload))
    return file_sha256(path)


def test_cddm_retained_loader_resolves_source_and_image(tmp_path: Path) -> None:
    root = tmp_path / "CDDM"
    source = root / "test_dataset" / "disease_diagnosis.json"
    source.parent.mkdir(parents=True)
    source.write_text(
        json.dumps(
            [
                {
                    "question_id": "cddm-1",
                    "image": "/dataset/crop/leaf.jpg",
                    "question": "What disease is visible?",
                    "answer": "Rust",
                }
            ]
        )
    )
    image = write_image(root / "CDDM-images" / "crop" / "leaf.jpg")
    manifest = tmp_path / "cddm_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="CDDM",
        split="test_diagnosis",
        source=source,
        question_id="cddm-1",
        question="What disease is visible?",
        task="disease_diagnosis",
        images=[image],
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].answer == "Rust"
    assert dataset[0].image_paths == (image,)


def test_plantexpert_retained_loader_reads_parquet(tmp_path: Path) -> None:
    root = tmp_path / "PlantExpertVQA"
    source = root / "data" / "test.parquet"
    source.parent.mkdir(parents=True)
    image = write_image(root / "images" / "leaf.jpg")
    parquet.write_table(
        pa.Table.from_pylist(
            [
                {
                    "qa_id": "plant-1",
                    "image_path": "images/leaf.jpg",
                    "question_text": "Is the leaf healthy?",
                    "answer": "No",
                    "question_category": "Health Assessment",
                }
            ]
        ),
        source,
    )
    manifest = tmp_path / "plant_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="PlantExpertVQA",
        split="test",
        source=source,
        question_id="plant-1",
        question="Is the leaf healthy?",
        task="Health Assessment",
        images=[image],
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].question_id == "plant-1"
    assert dataset[0].answer_mode == "short"


def test_plantexpert_reasoning_uses_generation_budget(tmp_path: Path) -> None:
    root = tmp_path / "PlantExpertVQA"
    source = root / "data" / "test.parquet"
    source.parent.mkdir(parents=True)
    image = write_image(root / "images" / "leaf.jpg")
    parquet.write_table(
        pa.Table.from_pylist(
            [
                {
                    "qa_id": "plant-2",
                    "image_path": "images/leaf.jpg",
                    "question_text": "Why is the leaf yellow?",
                    "answer": "The symptoms indicate a viral infection.",
                    "question_category": "Causal Reasoning",
                }
            ]
        ),
        source,
    )
    manifest = tmp_path / "plant_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="PlantExpertVQA",
        split="test",
        source=source,
        question_id="plant-2",
        question="Why is the leaf yellow?",
        task="Causal Reasoning",
        images=[image],
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].answer_mode == "generation"


def test_earthvqa_retained_loader_reconstructs_question_id(tmp_path: Path) -> None:
    root = tmp_path / "EarthVQA"
    source = root / "Val_QA.json"
    root.mkdir()
    source.write_text(
        json.dumps(
            {
                "tile.png": [
                    {"Question": "Is water present?", "Answer": "Yes", "Type": "Judging"}
                ]
            }
        )
    )
    image = write_image(root / "Val" / "images_png" / "tile.png")
    manifest = tmp_path / "earth_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="EarthVQA",
        split="val",
        source=source,
        question_id="Val:tile.png:0",
        question="Is water present?",
        task="Judging",
        images=[image],
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].answer == "Yes"


def test_earthvqa_basic_counting_preserves_percentage_range(tmp_path: Path) -> None:
    root = tmp_path / "EarthVQA"
    source = root / "Val_QA.json"
    root.mkdir()
    source.write_text(
        json.dumps(
            {
                "tile.png": [
                    {
                        "Question": "What percentage is water?",
                        "Answer": "20%-30%",
                        "Type": "Basic Counting",
                    }
                ]
            }
        )
    )
    image = write_image(root / "Val" / "images_png" / "tile.png")
    manifest = tmp_path / "earth_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="EarthVQA",
        split="val",
        source=source,
        question_id="Val:tile.png:0",
        question="What percentage is water?",
        task="Basic Counting",
        images=[image],
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].answer_mode == "numeric_range"


def test_agmmu_retained_loader_preserves_multi_image_order(tmp_path: Path) -> None:
    root = tmp_path / "AgMMU"
    source = root / "agmmu_e_filtered_hf1.json"
    root.mkdir()
    source.write_text(
        json.dumps(
            [
                {
                    "faq-id": 42,
                    "question": "Which image shows a pest?",
                    "answer": "The second image",
                    "qtype": "pest",
                    "images": [
                        "./dataset/AgMMU/images/first.png",
                        "./dataset/AgMMU/images/second.png",
                    ],
                }
            ]
        )
    )
    images = [
        write_image(root / "images" / "first.png", b"first"),
        write_image(root / "images" / "second.png", b"second"),
    ]
    manifest = tmp_path / "agmmu_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="AgMMU",
        split="filtered_eval",
        source=source,
        question_id="42",
        question="Which image shows a pest?",
        task="pest",
        images=images,
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].image_paths == tuple(images)
    assert dataset[0].answer_mode == "choice"
    assert dataset[0].options == ()


def test_agromind_retained_loader_resolves_option_images(tmp_path: Path) -> None:
    root = tmp_path / "AgroMind"
    source = root / "AR.json"
    root.mkdir()
    source.write_text(
        json.dumps(
            [
                {
                    "item_id": 7,
                    "question": "Which image contains rust?",
                    "answer": "B",
                    "options": {"A": "./images/a.jpg", "B": "./images/b.jpg"},
                }
            ]
        )
    )
    images = [
        write_image(root / "images" / "a.jpg", b"a"),
        write_image(root / "images" / "b.jpg", b"b"),
    ]
    manifest = tmp_path / "agromind_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="AgroMind",
        split="AR",
        source=source,
        question_id="AR:7:0",
        question="Which image contains rust?",
        task="AR",
        images=images,
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].answer == "B"
    assert dataset[0].answer_mode == "choice"
    assert dataset[0].valid_letters == ("A", "B")
    assert dataset[0].options == ("image A", "image B")
    assert dataset[0].image_labels == ("A", "B")


def test_agromind_retained_loader_marks_list_answers_as_multi_choice(
    tmp_path: Path,
) -> None:
    root = tmp_path / "AgroMind"
    source = root / "AR.json"
    root.mkdir()
    source.write_text(
        json.dumps(
            [
                {
                    "item_id": 8,
                    "question": "Which anomalies are visible?",
                    "answer": "['A', 'C']",
                    "options": {"A": "cloud", "B": "water", "C": "weed"},
                    "image_path": "images/field.jpg",
                }
            ]
        )
    )
    image = write_image(root / "images" / "field.jpg")
    manifest = tmp_path / "agromind_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="AgroMind",
        split="AR",
        source=source,
        question_id="AR:8:0",
        question="Which anomalies are visible?",
        task="AR",
        images=[image],
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].answer_mode == "multi_choice"
    assert dataset[0].valid_letters == ("A", "B", "C")


def test_agromind_retained_loader_marks_detection_as_bbox(tmp_path: Path) -> None:
    root = tmp_path / "AgroMind"
    source = root / "BD.json"
    root.mkdir()
    source.write_text(
        json.dumps(
            [
                {
                    "item_id": 9,
                    "question": "Find the corner coordinates of the cultivated area.",
                    "answer": [0.1, 0.2, 0.8, 0.9],
                    "image_path": "images/field.jpg",
                }
            ]
        )
    )
    image = write_image(root / "images" / "field.jpg")
    manifest = tmp_path / "agromind_manifest.json"
    digest = write_manifest(
        manifest,
        dataset="AgroMind",
        split="BD",
        source=source,
        question_id="BD:9:0",
        question="Find the corner coordinates of the cultivated area.",
        task="BD",
        images=[image],
    )

    dataset = RetainedEvaluationDataset(manifest, expected_manifest_sha256=digest)

    assert dataset[0].answer_mode == "bbox"


def test_retained_loader_rejects_manifest_sha_mismatch(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")

    with pytest.raises(ValueError, match="manifest SHA mismatch"):
        RetainedEvaluationDataset(manifest, expected_manifest_sha256="wrong")


def test_formal_scorer_requires_exact_prediction_ids() -> None:
    samples = [
        FormalEvaluationSample(
            sample_id="1",
            question_id="q1",
            dataset="fixture",
            split="test",
            task_category="mcq",
            question="Choose one",
            answer="B",
            image_paths=(),
        ),
        FormalEvaluationSample(
            sample_id="2",
            question_id="q2",
            dataset="fixture",
            split="test",
            task_category="open",
            question="Name the disease",
            answer="Leaf rust",
            image_paths=(),
        ),
    ]

    report = score_formal_predictions(
        samples, {"q1": "The answer is B.", "q2": "leaf rust"}
    )

    assert report["overall"]["multiple_choice_accuracy"] == 1.0
    assert report["overall"]["token_f1"] == pytest.approx(0.7)
    assert report["by_task"]["open"]["exact_match"] == 1.0
    with pytest.raises(ValueError, match="do not exactly match"):
        score_formal_predictions(samples, {"q1": "B", "unexpected": "value"})
