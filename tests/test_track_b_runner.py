from __future__ import annotations

import json
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as parquet

from agrimoe.data.formal import formal_text_sha256
from agrimoe.data.track_b import (
    TrackBSample,
    balanced_interleave,
    load_cddm_manifest,
    load_plantexpert_manifest,
)
from agrimoe.trainers.track_b_runner import qwen_messages, qwen_unified_learning_rates


def test_cddm_manifest_resolution_and_qwen_message(tmp_path: Path) -> None:
    image = tmp_path / "leaf.jpg"
    image.write_bytes(b"image")
    source = tmp_path / "source.json"
    source.write_text(
        json.dumps(
            [
                {
                    "id": "conversation",
                    "image": "/dataset/leaf.jpg",
                    "conversations": [
                        {"from": "human", "value": "<image>\nWhat disease is visible?"},
                        {"from": "gpt", "value": "Leaf rust."},
                    ],
                }
            ]
        )
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "question_id": "conversation:0",
                        "image_reference": str(image),
                        "source_annotation": str(source),
                        "question_sha256": formal_text_sha256("What disease is visible?"),
                        "answer_sha256": formal_text_sha256("Leaf rust."),
                        "task": "diagnosis",
                    }
                ]
            }
        )
    )

    sample = load_cddm_manifest(manifest)[0]
    messages = qwen_messages(sample, answer=sample.answer)

    assert sample.question == "What disease is visible?"
    assert sample.dataset == "CDDM"
    assert messages[1]["content"][0]["type"] == "image"
    assert messages[-1] == {"role": "assistant", "content": "Leaf rust."}


def test_plantexpert_manifest_resolution_preserves_answer_mode(tmp_path: Path) -> None:
    image = tmp_path / "leaf.jpg"
    image.write_bytes(b"image")
    source = tmp_path / "train.parquet"
    parquet.write_table(
        pa.Table.from_pylist(
            [
                {
                    "qa_id": "plant-1",
                    "question_text": "Why is the leaf yellow?",
                    "answer": "The visible chlorosis suggests disease.",
                    "question_category": "Causal Reasoning",
                }
            ]
        ),
        source,
    )
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "records": [
                    {
                        "question_id": "plant-1",
                        "image_reference": str(image),
                        "source_annotation": str(source),
                        "question_sha256": formal_text_sha256("Why is the leaf yellow?"),
                        "answer_sha256": formal_text_sha256(
                            "The visible chlorosis suggests disease."
                        ),
                        "task": "diagnostic_reasoning",
                    }
                ]
            }
        )
    )

    sample = load_plantexpert_manifest(manifest)[0]

    assert sample.dataset == "PlantExpertVQA"
    assert sample.answer_mode == "generation"
    assert sample.task == "diagnostic_reasoning"


def test_balanced_interleave_is_deterministic_and_lossless(tmp_path: Path) -> None:
    def sample(dataset: str, index: int) -> TrackBSample:
        return TrackBSample(
            question_id=f"{dataset}-{index}",
            dataset=dataset,
            image_path=tmp_path / f"{dataset}-{index}.jpg",
            question="q",
            answer="a",
            task="task",
        )

    groups = {
        "CDDM": [sample("CDDM", index) for index in range(3)],
        "PlantExpertVQA": [sample("PlantExpertVQA", index) for index in range(4)],
    }

    first = balanced_interleave(groups, seed=7, epoch=0)
    second = balanced_interleave(groups, seed=7, epoch=0)

    assert [item.question_id for item in first] == [item.question_id for item in second]
    assert {item.question_id for item in first} == {
        item.question_id for samples in groups.values() for item in samples
    }
    assert [item.dataset for item in first[:6]] == [
        "CDDM",
        "PlantExpertVQA",
        "CDDM",
        "PlantExpertVQA",
        "CDDM",
        "PlantExpertVQA",
    ]


def test_unified_qwen_scheduler_matches_frozen_phase_boundary() -> None:
    kwargs = {
        "warmup_updates": 38,
        "first_epoch_updates": 188,
        "warmup_bridge_learning_rate": 2e-5,
        "adaptation_learning_rate": 1e-5,
    }

    assert qwen_unified_learning_rates(1, **kwargs) == (2e-5 / 38, 0.0)
    assert qwen_unified_learning_rates(38, **kwargs) == (2e-5, 0.0)
    assert qwen_unified_learning_rates(188, **kwargs) == (2e-5, 0.0)
    assert qwen_unified_learning_rates(189, **kwargs) == (1e-5, 1e-5)
