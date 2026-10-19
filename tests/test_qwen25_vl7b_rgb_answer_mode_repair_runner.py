from __future__ import annotations

from pathlib import Path

import pytest
import torch

from agrimoe.data.stage4_cache import sha256_file
from scripts.train_qwen25_vl7b_rgb_answer_mode_repair import load_repaired_manifest


def payload() -> dict:
    records = []
    for position in range(768):
        mode = "generation" if position < 640 else "short"
        records.append(
            {
                "sample_id": f"sample-{position}",
                "image_sha256": f"sha-{position}",
                "dataset": "CDDM" if position < 384 else "PlantExpertVQA",
                "split": "train",
                "task_id": position % 6,
                "answer_mode": mode,
            }
        )
    import hashlib

    identity = hashlib.sha256(
        "\n".join(
            "\t".join(
                (
                    row["sample_id"],
                    row["image_sha256"],
                    row["dataset"],
                    str(row["task_id"]),
                    row["answer_mode"],
                )
            )
            for row in records
        ).encode()
    ).hexdigest()
    return {
        "format_version": 1,
        "status": "QWEN25_VL7B_RGB_ANSWER_MODE_REPAIR_MANIFEST_FROZEN",
        "records": records,
        "ordered_identity_sha256": identity,
        "identity_without_answer_mode_sha256": "identity",
        "changed_record_count": 256,
        "changed_fields": ["answer_mode", "answer_mode_id"],
        "development_records_selected": 0,
        "test_records_selected": 0,
    }


def test_loader_accepts_only_the_repaired_train_contract(tmp_path: Path) -> None:
    path = tmp_path / "manifest.pt"
    torch.save(payload(), path)
    records, audit = load_repaired_manifest(path, sha256_file(path))
    assert len(records) == 768
    assert audit["changed_record_count"] == 256
    assert audit["answer_mode_counts"] == {"generation": 640, "short": 128}


def test_loader_rejects_non_train_rows(tmp_path: Path) -> None:
    value = payload()
    value["records"][0]["split"] = "development"
    path = tmp_path / "manifest.pt"
    torch.save(value, path)
    with pytest.raises(PermissionError, match="non-Train"):
        load_repaired_manifest(path, sha256_file(path))
