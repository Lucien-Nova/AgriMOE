import json
from pathlib import Path

import pytest

from scripts import run_rsgpt_shard1_gpu5_handoff as worker


def row(i):
    return {
        "sample_id": str(i),
        "dataset": "d",
        "split": "test",
        "question_id": str(i),
        "model_id": worker.base.MODEL_ID,
        "checkpoint_sha256": "checkpoint",
    }


def test_upstream_requires_complete_sealed_same_checkpoint(tmp_path, monkeypatch):
    monkeypatch.setattr(worker.base, "ROOT", tmp_path)
    config = {
        "shard_outputs": {"shard2": "upstream"},
        "ranges": {"shard2": [1, 3]},
        "inherited_v1_config_sha256": "parent",
    }
    job = {"checkpoint_artifact": {"sha256": "checkpoint"}}
    records = [{"dataset": "d", "split": "test", "question_id": str(i)} for i in range(3)]
    folder = tmp_path / "upstream"
    folder.mkdir()
    with pytest.raises(RuntimeError, match="not completed"):
        worker.verify_upstream(config, job, records)
    raw = folder / "predictions.jsonl"
    raw.write_text("\n".join(json.dumps(row(i)) for i in [1, 2]) + "\n")
    identity = {
        "config_sha256": "parent",
        "model_id": worker.base.MODEL_ID,
        "checkpoint_sha256": "checkpoint",
        "gpu_uuid": worker.GPU5,
        "start": 1,
        "end": 3,
    }
    (folder / "identity.json").write_text(json.dumps(identity))
    completed = {
        "status": "RSGPT_GPU245_SHARD2_COMPLETE",
        "config_sha256": "parent",
        "row_count": 2,
        "predictions_sha256": worker.base.runner.digest(raw),
        "parameter_updates": 0,
    }
    (folder / "completion.json").write_text(json.dumps(completed))
    assert worker.verify_upstream(config, job, records) == completed
    with raw.open("a") as f:
        f.write(" ")
    with pytest.raises(ValueError, match="seal differs"):
        worker.verify_upstream(config, job, records)


def test_handoff_refuses_foreign_gpu_processes(monkeypatch):
    from scripts import run_w35_native_dense_fallback_gpu5 as resource

    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def occupied(config):
        assert resource.GPU5_UUID == worker.GPU5
        assert config["shared_gpu_allowed"] is False
        raise RuntimeError("Foreign GPU5 process")

    monkeypatch.setattr(resource, "require_gpu5", occupied)
    with pytest.raises(RuntimeError, match="Foreign"):
        worker.resources({"shared_gpu_allowed": False, "minimum_free_mib": 30000})


def test_duplicate_detection_ignores_waiting_shell_but_refuses_python_worker(tmp_path):
    shell = tmp_path / "100"
    shell.mkdir()
    (shell / "cmdline").write_bytes(
        b"bash\x00-c\x00python -m scripts.run_rsgpt_parallel_gpu245_resume_v2 --mode shard1; sleep86400\x00"
    )
    worker.refuse_duplicate_shard1(tmp_path)
    process = tmp_path / "101"
    process.mkdir()
    (process / "cmdline").write_bytes(
        b"/env/bin/python\x00-m\x00scripts.run_rsgpt_parallel_gpu245_resume_v2\x00--mode\x00shard1\x00"
    )
    with pytest.raises(PermissionError, match="still live"):
        worker.refuse_duplicate_shard1(tmp_path)
