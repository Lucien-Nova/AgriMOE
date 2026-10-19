import json
import socket
from pathlib import Path

import pytest
import torch

from agrimoe.data.formal import formal_text_sha256
from agrimoe.data.stage4_cache import (
    BuildLock,
    atomic_torch_save,
    read_jsonl_slice,
    sha256_file,
    shard_specs,
    write_jsonl_atomic,
)
from scripts.audit_stage4_resumable_cache import spectral_task_ids
from scripts.build_stage4_resumable_cache import pending_specs
from scripts.prepare_stage4_resolved_records import base_record


def test_jsonl_slices_follow_deterministic_shard_boundaries(tmp_path: Path) -> None:
    path = tmp_path / "records.jsonl"
    records = [{"position": index} for index in range(7)]
    write_jsonl_atomic(path, records)

    specs = shard_specs("train", len(records), shard_size=3)

    assert [(spec.start, spec.stop) for spec in specs] == [(0, 3), (3, 6), (6, 7)]
    assert read_jsonl_slice(path, specs[1].start, specs[1].stop) == records[3:6]


def test_completed_shard_is_reused_without_rewrite(tmp_path: Path) -> None:
    source = tmp_path / "train.jsonl"
    write_jsonl_atomic(source, [{"question_id": "q0"}])
    spec = shard_specs("train", 1, 1)[0]
    shard = tmp_path / "visual" / f"{spec.name}.pt"
    atomic_torch_save(shard, {"value": torch.ones(2)})
    original_sha = sha256_file(shard)
    state = {
        "visual_shards": {spec.name: {"sha256": original_sha}},
    }

    pending = pending_specs([(source, spec)], tmp_path, state, "visual")

    assert pending == []
    assert sha256_file(shard) == original_sha


def test_inconsistent_completed_shard_stops_recovery(tmp_path: Path) -> None:
    source = tmp_path / "train.jsonl"
    write_jsonl_atomic(source, [{"question_id": "q0"}])
    spec = shard_specs("train", 1, 1)[0]
    shard = tmp_path / "text" / f"{spec.name}.pt"
    atomic_torch_save(shard, {"value": torch.ones(2)})
    state = {"text_shards": {spec.name: {"sha256": "0" * 64}}}

    with pytest.raises(ValueError, match="integrity mismatch"):
        pending_specs([(source, spec)], tmp_path, state, "text")


def test_build_lock_recovers_dead_local_owner(tmp_path: Path) -> None:
    lock_path = tmp_path / "build.lock"
    lock_path.write_text(
        json.dumps({"pid": 2_147_483_647, "hostname": socket.gethostname()})
    )

    with BuildLock(lock_path):
        assert lock_path.is_file()

    assert not lock_path.exists()


def test_resolved_record_rechecks_frozen_text_hashes(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n")
    question = "What crop is shown?"
    answer = "Rice."
    source = {
        "question_id": "q1",
        "image_key": "image-1",
        "task": "plant_identification",
        "question_sha256": formal_text_sha256(question),
        "answer_sha256": formal_text_sha256(answer),
        "image_reference": "/dataset/image.jpg",
    }
    manifest = {"dataset": "CDDM", "partition": "train"}

    record = base_record(manifest, manifest_path, source, question, answer)

    assert record["task_id"] == 1
    assert record["question"] == question
    assert record["manifest_sha256"] == sha256_file(manifest_path)


def test_resolved_record_preserves_legacy_numeric_zero_answer(tmp_path: Path) -> None:
    manifest_path = tmp_path / "manifest.json"
    manifest_path.write_text("{}\n")
    source = {
        "question_id": "q-zero",
        "image_key": "image-zero",
        "task": "geographic_context",
        "question_sha256": formal_text_sha256("How many fields?"),
        "answer_sha256": formal_text_sha256(0),
        "image_reference": "/dataset/image.jpg",
    }
    manifest = {"dataset": "EarthVQA", "partition": "development"}

    record = base_record(manifest, manifest_path, source, "How many fields?", 0)

    assert record["answer"] == "0"
    assert record["legacy_numeric_zero_answer_hash"]


def test_spectral_task_audit_reads_per_record_task_ids() -> None:
    index = {
        "partitions": {
            "train": {
                "SICKLE": [
                    {"task_id": 10},
                    {"task_id": 11},
                ],
                "WHU-Hi-HongHu": [{"task_id": 12}],
            }
        }
    }

    assert spectral_task_ids(index) == {10, 11, 12}
