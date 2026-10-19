from __future__ import annotations

from collections import Counter

from scripts.prepare_qwen25_vl7b_rgb_scale3072_manifest import select_scale_records


def source_record(dataset: str, task_id: int, position: int) -> dict:
    return {
        "sample_id": f"{dataset}-{task_id}-{position}",
        "image_sha256": f"sha-{dataset}-{task_id}-{position}",
        "image_path": __file__,
        "dataset": dataset,
        "split": "train",
        "task_id": task_id,
        "question": "question",
        "answer": "answer",
        "text_embedding": [1.0],
    }


def test_scale_selection_is_balanced_corrected_and_train_only() -> None:
    source = [
        source_record(dataset, task_id, position)
        for dataset in ("CDDM", "PlantExpertVQA")
        for task_id in range(6)
        for position in range(5)
    ]
    selected = select_scale_records(source, per_bucket=4)
    assert len(selected) == 48
    assert set(
        Counter((row["dataset"], row["task_id"]) for row in selected).values()
    ) == {4}
    assert Counter(row["answer_mode"] for row in selected) == {
        "generation": 40,
        "short": 8,
    }
    assert all(row["split"] == "train" for row in selected)
    assert all("text_embedding" not in row for row in selected)


def test_scale_selection_uses_deterministic_prefix_per_bucket() -> None:
    source = [
        source_record(dataset, task_id, position)
        for dataset in ("CDDM", "PlantExpertVQA")
        for task_id in range(6)
        for position in range(5)
    ]
    selected = select_scale_records(source, per_bucket=4)
    ids = {row["sample_id"] for row in selected}
    assert all(
        f"{dataset}-{task_id}-4" not in ids
        for dataset in ("CDDM", "PlantExpertVQA")
        for task_id in range(6)
    )
