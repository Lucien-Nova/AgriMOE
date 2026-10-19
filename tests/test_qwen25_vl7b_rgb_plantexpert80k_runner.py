from __future__ import annotations

from pathlib import Path

import pytest
import torch

from agrimoe.data.semantics import AgriculturalSemantics
from agrimoe.data.stage4_cache import sha256_file
from scripts import train_qwen25_vl7b_rgb_plantexpert80k as runner


def record(position: int, *, split: str = "train") -> dict:
    return {
        "sample_id": f"sample-{position}",
        "image_sha256": f"sha-{position}",
        "dataset": "PlantExpertVQA",
        "split": split,
        "task_id": position,
        "answer_mode": "generation" if position == 0 else "short",
        "visual_group_id": f"group-{position}",
        "semantics": AgriculturalSemantics(task_id=position),
    }


def payload(records: list[dict]) -> dict:
    return {
        "status": runner.EXPECTED_MANIFEST_STATUS,
        "records": records,
        "ordered_identity_sha256": runner.ordered_identity(records),
        "development_records_selected": 0,
        "test_records_selected": 0,
    }


def test_loader_enforces_train_balance_and_unique_visual_groups(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "EXPECTED_RECORDS", 2)
    monkeypatch.setattr(runner, "EXPECTED_TASK_COUNTS", {0: 1, 1: 1})
    monkeypatch.setattr(runner, "EXPECTED_MODE_COUNTS", {"generation": 1, "short": 1})
    path = tmp_path / "manifest.pt"
    torch.save(payload([record(0), record(1)]), path)
    rows, audit = runner.load_plantexpert80k_manifest(path, sha256_file(path))
    assert len(rows) == 2
    assert audit["unique_visual_group_count"] == 2


def test_loader_rejects_non_train_rows(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(runner, "EXPECTED_RECORDS", 2)
    path = tmp_path / "manifest.pt"
    torch.save(payload([record(0), record(1, split="test")]), path)
    with pytest.raises(PermissionError, match="non-Train"):
        runner.load_plantexpert80k_manifest(path, sha256_file(path))
