import copy
import json

import pytest

from scripts import queue_w35_equal_exposure_outputs as queue


def test_waits_only_for_exact_training_identity_and_accepts_exit():
    launch = {"start_ticks": "123", "command": ["python", "registered.py"]}
    actual = {"state": "S", "start_ticks": "123", "argv": launch["command"]}
    assert queue.training_still_running(actual, launch)
    assert not queue.training_still_running(None, launch)
    assert not queue.training_still_running({**actual, "state": "Z", "argv": []}, launch)
    with pytest.raises(ValueError, match="reused"):
        queue.training_still_running({**actual, "start_ticks": "124"}, launch)
    with pytest.raises(ValueError, match="command"):
        queue.training_still_running({**actual, "argv": ["unrelated"]}, launch)


def test_queue_has_no_automatic_resource_retry_training_or_promotion():
    for key in (
        "automatic_restart",
        "automatic_training",
        "automatic_promotion",
        "stops_other_processes",
        "resource_wait_after_training",
    ):
        assert queue.FIXED[key] is False
    assert queue.FIXED["maximum_training_wait_seconds"] == 21600
    assert queue.FIXED["poll_seconds"] == 30


def test_coordinator_never_exposes_gpu(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(PermissionError):
        queue.load_request(tmp_path / "x.json", "wrong")


def test_binding_missing_artifact_does_not_invent_path_or_hash(tmp_path):
    with pytest.raises(FileNotFoundError):
        queue.bind(tmp_path / "not-created.pt")


def test_terminal_builder_keeps_every_shared_snapshot_without_reading_scores(tmp_path, monkeypatch):
    monkeypatch.setattr(queue, "ROOT", tmp_path)
    monkeypatch.setattr(queue, "LOGDIR", tmp_path / "logs")
    train = {"output": "training", "audit_output": "audit", "allowed_cotenant": {"pid": 7}}
    monkeypatch.setattr(queue.runner.training_runner, "verify_config", lambda *a: train)
    out = tmp_path / "training"
    out.mkdir()
    audit = tmp_path / "audit"
    audit.mkdir()
    for name in ("audit.json", "small_train_pack.pt"):
        (audit / name).write_text("{}")
    training = {
        "status": "TRAIN_EQUAL_EXPOSURE_CONTROLLED_COMPLETED",
        "config_sha256": queue.runner.TRAIN_SHA,
        "development_forwards": 0,
        "test_forwards": 0,
        "automatic_model_replacement": False,
        "common_exposures": [64, 128],
        "arms": {},
    }
    for arm in queue.runner.ARMS:
        snapshots = []
        for exposure in (0, 64, 128):
            step = exposure // queue.runner.ACCUMULATION[arm]
            path = out / f"{arm}_step_{step:04d}_delta.pt"
            path.write_text(f"synthetic-{arm}-{step}")
            snapshots.append({"step": step, "exposures": exposure, **queue.bind(path)})
            if step:
                (out / f"{arm}_monitor_step_{step:04d}.json").write_text("{}")
        training["arms"][arm] = {
            "snapshots": snapshots,
            "best_step": 0,
            "metrics": "must not consult",
            "checks": {"frozen_parameters_unchanged": True, "persistent_buffers_unchanged": True},
        }
        for suffix in (
            "model_audit.json",
            "training.jsonl",
            "exposure_plan.json",
            "snapshots.json",
            "monitor_before.json",
            "monitor_history.jsonl",
            "cleanup.json",
        ):
            (out / f"{arm}_{suffix}").write_text("{}")
    (out / "result.json").write_text(json.dumps(training))
    (out / "completion.json").write_text("{}")
    public = tmp_path / "public.json"
    public.write_text(
        json.dumps(
            {
                "baseline_predictions": {"parent": {"path": "old.jsonl"}},
                "source_result": {"path": "old-result.json"},
            }
        )
    )
    request = {
        "public_source_config": queue.bind(public),
        "training_config": {},
        "protocol": {},
        "implementation": [],
    }
    original = copy.deepcopy(training)
    config = queue.build_output_registration(request, "d" * 64)
    assert len(config["cases"]) == 5 and config["sample_request_budget"] == 1660
    assert [c["sample_exposures"] for c in config["cases"]] == [0, 64, 64, 128, 128]
    assert set(config["training_files"]["accumulation_4"]["monitor_reports"]) == {"16", "32"}
    assert set(config["training_files"]["accumulation_32"]["monitor_reports"]) == {"2", "4"}
    assert json.loads((out / "result.json").read_text()) == original
    assert config["automatic_training"] is False and config["automatic_promotion"] is False
