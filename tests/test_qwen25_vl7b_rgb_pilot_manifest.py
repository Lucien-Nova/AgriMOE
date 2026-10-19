from __future__ import annotations

from scripts.prepare_qwen25_vl7b_rgb_pilot_manifest import (
    DATASETS,
    PER_BUCKET,
    TASK_IDS,
    mode_for_task,
    ordered_identity,
    select_records,
)


def records() -> list[dict[str, object]]:
    output = []
    for dataset in DATASETS:
        for task_id in TASK_IDS:
            for index in range(PER_BUCKET + 1):
                output.append(
                    {
                        "sample_id": f"{dataset}-{task_id}-{index}",
                        "pair_id": f"pair-{dataset}-{task_id}-{index}",
                        "dataset": dataset,
                        "split": "train",
                        "task_id": task_id,
                        "question": "question",
                        "answer": "answer",
                        "image_path": "/image.jpg",
                        "image_sha256": f"sha-{dataset}-{task_id}-{index}",
                        "semantics": object(),
                        "text_embedding": object(),
                    }
                )
    return output


def test_select_records_is_balanced_deterministic_and_drops_legacy_text() -> None:
    first = select_records(records())
    second = select_records(records())

    assert len(first) == len(DATASETS) * len(TASK_IDS) * PER_BUCKET
    assert [record["sample_id"] for record in first] == [
        record["sample_id"] for record in second
    ]
    assert all("text_embedding" not in record for record in first)
    assert len({record["sample_id"] for record in first}) == len(first)
    assert ordered_identity(first) == ordered_identity(second)


def test_answer_mode_mapping_is_task_only_and_label_blind() -> None:
    assert [mode_for_task(task_id) for task_id in TASK_IDS] == [
        "generation",
        "short",
        "short",
        "short",
        "generation",
        "generation",
    ]
