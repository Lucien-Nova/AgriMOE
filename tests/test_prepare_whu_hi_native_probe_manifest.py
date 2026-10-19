from __future__ import annotations

import pytest

from scripts.prepare_whu_hi_native_probe_manifest import stratified_non_test_records


def records() -> list[dict]:
    return [
        {
            "sample_id": f"class-{label}-{index}",
            "dominant_label": label,
            "split": "train" if index < 3 else "val",
        }
        for label in (1, 2, 3)
        for index in range(5)
    ]


def test_stratified_split_preserves_every_record_and_class() -> None:
    output, audit = stratified_non_test_records(records(), 17, 0.2)
    assert len(output) == 15
    assert len({record["sample_id"] for record in output}) == 15
    assert audit["split_counts"] == {"train": 12, "val": 3}
    assert all(values == {"total": 5, "train": 4, "development": 1}
               for values in audit["class_counts"].values())


def test_stratified_split_is_deterministic() -> None:
    first, _ = stratified_non_test_records(records(), 17, 0.2)
    second, _ = stratified_non_test_records(list(reversed(records())), 17, 0.2)
    first_assignments = {record["sample_id"]: record["split"] for record in first}
    second_assignments = {record["sample_id"]: record["split"] for record in second}
    assert first_assignments == second_assignments


def test_stratified_split_rejects_test_records() -> None:
    source = records()
    source[0]["split"] = "test"
    with pytest.raises(PermissionError, match="non-Train/Development"):
        stratified_non_test_records(source, 17, 0.2)
