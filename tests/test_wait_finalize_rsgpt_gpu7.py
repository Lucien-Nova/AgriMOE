import importlib.util
import json
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "watcher", Path(__file__).parents[1] / "scripts/wait_finalize_rsgpt_gpu7.py"
)
worker = importlib.util.module_from_spec(spec)
spec.loader.exec_module(worker)


def test_process_detector_ignores_shells_and_scoring_but_detects_shard(tmp_path):
    for pid, args in [
        ("100", ["bash", "-c", f"python -m {worker.ENTRY} --mode shard1"]),
        ("101", ["python", "-m", worker.ENTRY, "--mode", "finalize"]),
        ("102", ["python", "-m", worker.ENTRY, "--mode", "shard1"]),
    ]:
        folder = tmp_path / pid
        folder.mkdir()
        (folder / "cmdline").write_bytes(("\0".join(args) + "\0").encode())
    assert worker.active_writers(tmp_path) == [102]


def test_completion_hash_count_and_registration_are_required(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    folder = tmp_path / "shard"
    folder.mkdir()
    config = {
        "shard_outputs": {"shard1": "shard"},
        "ranges": {"shard1": [1, 3]},
        "config_sha256": "registered",
        "inherited_v1_config_sha256": "parent",
    }
    assert worker.shard_ready(config, "shard1") is False
    raw = folder / "predictions.jsonl"
    raw.write_text("{}\n{}\n")
    done = {
        "status": "RSGPT_GPU245_SHARD1_COMPLETE",
        "row_count": 2,
        "parameter_updates": 0,
        "config_sha256": "registered",
        "predictions_sha256": worker.sha(raw),
    }
    marker = folder / "completion.json"
    marker.write_text(json.dumps(done))
    assert worker.shard_ready(config, "shard1") is True
    done["config_sha256"] = "wrong"
    marker.write_text(json.dumps(done))
    with pytest.raises(ValueError, match="contract differs"):
        worker.shard_ready(config, "shard1")
    done["config_sha256"] = "registered"
    marker.write_text(json.dumps(done))
    raw.write_text("changed")
    with pytest.raises(ValueError, match="artifact changed"):
        worker.shard_ready(config, "shard1")


def test_merged_seal_must_bind_actual_bytes_and_new_config(tmp_path):
    raw = tmp_path / "predictions.jsonl"
    raw.write_text("{}\n")
    seal = {
        "sample_count": 1,
        "parallel_config_sha256": "new",
        "parameter_updates": 0,
        "predictions_sha256": worker.sha(raw),
    }
    (tmp_path / "predictions_complete.json").write_text(json.dumps(seal))
    assert worker.verify_main(tmp_path, {"total_count": 1, "config_sha256": "new"}) == seal
    with pytest.raises(ValueError, match="seal differs"):
        worker.verify_main(tmp_path, {"total_count": 1, "config_sha256": "old"})
