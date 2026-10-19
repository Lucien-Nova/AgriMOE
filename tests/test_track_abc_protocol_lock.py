from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pytest

from scripts.validate_track_abc_protocol_lock import (
    manifest_records,
    record_image_keys,
    validate_manifest,
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_manifest_records_supports_container_and_list(tmp_path: Path) -> None:
    container = tmp_path / "container.json"
    bare = tmp_path / "bare.json"
    container.write_text(json.dumps({"records": [{"question_id": "a"}]}))
    bare.write_text(json.dumps([{"question_id": "b"}]))

    assert manifest_records(container)[0]["question_id"] == "a"
    assert manifest_records(bare)[0]["question_id"] == "b"


def test_record_image_keys_supports_training_and_retained_formats() -> None:
    record = {
        "image_key": "train.jpg",
        "image_reference": "train-absolute.jpg",
        "images": [{"path": "test.jpg", "sha256": "test-sha"}],
    }

    assert record_image_keys(record) == {"train.jpg", "train-absolute.jpg", "test-sha"}


def test_validate_manifest_rejects_identity_drift(tmp_path: Path) -> None:
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"records": [{"image_key": "leaf.jpg"}]}))
    entry = {
        "dataset": "fixture",
        "path": str(manifest),
        "sha256": digest(manifest),
        "records": 1,
    }

    assert validate_manifest(entry, tmp_path)["records"] == 1
    entry["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        validate_manifest(entry, tmp_path)
