from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from agrimoe.data.stage4_cache import sha256_file
from scripts.train_qwen25_vl7b_rgb_scale3072 import load_scale_manifest


def payload() -> dict:
    records = []
    for dataset in ("CDDM", "PlantExpertVQA"):
        for task_id in range(6):
            mode = (
                "short"
                if dataset == "PlantExpertVQA" and task_id in {1, 2}
                else "generation"
            )
            for position in range(256):
                records.append(
                    {
                        "sample_id": f"{dataset}-{task_id}-{position}",
                        "image_sha256": f"sha-{dataset}-{task_id}-{position}",
                        "dataset": dataset,
                        "split": "train",
                        "task_id": task_id,
                        "answer_mode": mode,
                    }
                )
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
        "status": "QWEN25_VL7B_RGB_SCALE3072_TRAIN_MANIFEST_FROZEN",
        "records": records,
        "per_bucket": 256,
        "pilot_subset_count": 768,
        "ordered_identity_sha256": identity,
        "identity_without_answer_mode_sha256": "identity",
        "development_records_selected": 0,
        "test_records_selected": 0,
    }


def test_scale_loader_accepts_only_registered_train_contract(tmp_path: Path) -> None:
    path = tmp_path / "manifest.pt"
    torch.save(payload(), path)
    records, audit = load_scale_manifest(path, sha256_file(path))
    assert len(records) == 3_072
    assert audit["per_bucket"] == 256
    assert audit["answer_mode_counts"] == {"generation": 2_560, "short": 512}


def test_scale_loader_rejects_non_train_rows(tmp_path: Path) -> None:
    value = payload()
    value["records"][0]["split"] = "development"
    path = tmp_path / "manifest.pt"
    torch.save(value, path)
    with pytest.raises(PermissionError, match="non-Train"):
        load_scale_manifest(path, sha256_file(path))
