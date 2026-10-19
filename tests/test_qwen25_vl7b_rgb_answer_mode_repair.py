from __future__ import annotations

from collections import Counter

from scripts.prepare_qwen25_vl7b_rgb_answer_mode_repair_manifest import (
    development_contract_mode,
    identity_without_answer_mode,
    repair_records,
)


def record(dataset: str, task_id: int, mode: str, position: int) -> dict:
    return {
        "sample_id": f"sample-{position}",
        "image_sha256": f"sha-{position}",
        "dataset": dataset,
        "split": "train",
        "task_id": task_id,
        "answer_mode": mode,
        "answer_mode_id": 5 if mode == "short" else 6,
        "question": f"question-{position}",
        "answer": f"answer-{position}",
    }


def test_development_contract_is_dataset_specific() -> None:
    assert all(development_contract_mode("CDDM", task) == "generation" for task in range(6))
    assert [development_contract_mode("PlantExpertVQA", task) for task in range(6)] == [
        "generation",
        "short",
        "short",
        "generation",
        "generation",
        "generation",
    ]


def test_repair_changes_only_answer_mode_fields_and_preserves_order() -> None:
    source = []
    position = 0
    for dataset in ("CDDM", "PlantExpertVQA"):
        for task_id in range(6):
            old_mode = "short" if task_id in {1, 2, 3} else "generation"
            source.append(record(dataset, task_id, old_mode, position))
            position += 1
    repaired, changes = repair_records(source)
    assert len(changes) == 4
    assert Counter(row["answer_mode"] for row in repaired) == {
        "generation": 10,
        "short": 2,
    }
    assert identity_without_answer_mode(source) == identity_without_answer_mode(repaired)
    for left, right in zip(source, repaired):
        differences = {
            key for key in set(left) | set(right) if left.get(key) != right.get(key)
        }
        assert differences <= {"answer_mode", "answer_mode_id"}
