"""Resource-only continuation contracts; synthetic rows and no real GPU/signals."""

import copy
import dataclasses
import json
import signal
from pathlib import Path

import pytest
from PIL import Image

from agrimoe.evaluation.formal_runner import FormalRunnerSample, _prediction_row, inference_view
from scripts import run_external_shared_test as runner


def lane_fixture():
    seed = 20260912
    gpu, uuid = runner.recovery.LANES[seed]
    return {
        "gpu_index": gpu,
        "gpu_uuid": uuid,
        "cotenants": [{"pid": 11, "start_ticks": "123", "argv": ["python", "other.py"]}],
        "old_waiter": {
            "pid": 99,
            "start_ticks": "456",
            "argv": [
                runner.PYTHON,
                "-u",
                "scripts/run_external_qwen_channel_recovery_lane.py",
                "--lock",
                str(runner.RECOVERY),
                "--sha256",
                runner.RECOVERY_SHA,
                "--seed",
                str(seed),
            ],
        },
        "prefix": {"path": "fixture", "sha256": "fixture"},
    }


def status_fixture(lane):
    return {
        "lock_sha256": runner.RECOVERY_SHA,
        "seed": 20260912,
        "gpu_index": lane["gpu_index"],
        "gpu_uuid": lane["gpu_uuid"],
        "lane_pid": lane["old_waiter"]["pid"],
        "phase": "WAITING_FOR_FREE_GPU",
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("parameter_updates", False),
        ("test_based_selection", True),
        ("holdout_allowed", True),
        ("sample_count", 332),
        ("batch_size", 2),
        ("cuda_memory_fraction", 0.8),
        ("runtime_min_free_mib", 0),
        ("decode_change", "candidate scoring"),
        ("automatic_retry", True),
        ("family_order", ["llava", "qwen"]),
    ],
)
def test_registration_invariants_fail_before_loading_sources(tmp_path, monkeypatch, field, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**runner.FIXED, field: value}))
    monkeypatch.setattr(runner, "REGISTRATION", path)
    with pytest.raises(ValueError, match=field):
        runner.load_registration(path, runner.core.digest(path))


def test_path_and_hash_are_bound(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="Wrong resource"):
        runner.load_registration(path, runner.core.digest(path))
    monkeypatch.setattr(runner, "REGISTRATION", path)
    with pytest.raises(ValueError, match="artifact changed"):
        runner.load_registration(path, "wrong")


def test_lane_gpu_identity_and_old_waiter_are_not_arbitrary():
    lane = lane_fixture()
    runner.validate_lane_resources(lane, 20260912)
    for field, value in [
        ("gpu_index", 4),
        ("gpu_uuid", "GPU-wrong"),
        ("cotenants", []),
        ("cotenants", lane["cotenants"] * 2),
    ]:
        with pytest.raises(ValueError):
            runner.validate_lane_resources({**lane, field: value}, 20260912)
    lane["old_waiter"]["argv"][-1] = "20260913"
    with pytest.raises(ValueError, match="coordinator"):
        runner.validate_lane_resources(lane, 20260912)


def test_handoff_requires_idle_and_no_children():
    lane = lane_fixture()
    status = status_fixture(lane)
    runner.validate_idle_status(status, lane, 20260912, [])
    with pytest.raises(ValueError, match="phase"):
        runner.validate_idle_status({**status, "phase": "RUNNING"}, lane, 20260912, [])
    with pytest.raises(RuntimeError, match="children"):
        runner.validate_idle_status(status, lane, 20260912, [123])
    with pytest.raises(ValueError, match="lane_pid"):
        runner.validate_idle_status({**status, "lane_pid": 100}, lane, 20260912, [])


@pytest.mark.parametrize("busy", [False, True])
def test_handoff_race_guard_signals_only_exact_own_waiter(tmp_path, monkeypatch, busy):
    lane = lane_fixture()
    evidence = tmp_path / "evidence"
    evidence.mkdir()
    monkeypatch.setattr(runner, "EVIDENCE", evidence)
    monkeypatch.setattr(runner.core, "ROOT", tmp_path)
    (evidence / "preflight_20260912.json").write_text(
        json.dumps(
            {
                "status": "SHARED_TEST_CPU_PREFLIGHT_PASS",
                "config_sha256": "lock",
                "seed": 20260912,
                "sample_count": runner.core.TOTAL,
                "model_forwards": 0,
                "parameter_updates": 0,
            }
        )
    )
    status = tmp_path / "outputs/external_qwen_channel_recovery_20260908_v1"
    status.mkdir(parents=True)
    (status / "lane_gpu3_status.json").write_text(json.dumps(status_fixture(lane)))
    fake_proc = tmp_path / "proc/99/task/99"
    fake_proc.mkdir(parents=True)
    (fake_proc / "children").write_text("123" if busy else "")
    monkeypatch.setattr(
        runner,
        "Path",
        lambda value: (
            tmp_path / str(value).lstrip("/") if str(value).startswith("/proc/") else Path(value)
        ),
    )
    events = []
    state = {"value": "S"}

    def send(fd, sig):
        assert fd == 777
        events.append(sig)
        if sig == signal.SIGSTOP:
            state["value"] = "T"
        elif sig == signal.SIGTERM:
            state["value"] = "Z"
        elif sig == signal.SIGCONT and state["value"] == "T":
            state["value"] = "S"

    monkeypatch.setattr(
        runner.os, "pidfd_open", lambda pid: 777 if pid == 99 else None, raising=False
    )
    monkeypatch.setattr(runner.os, "close", lambda fd: events.append(("close", fd)))
    monkeypatch.setattr(runner.signal, "pidfd_send_signal", send, raising=False)
    monkeypatch.setattr(
        runner, "process_record", lambda pid: {**lane["old_waiter"], "state": state["value"]}
    )
    monkeypatch.setattr(runner, "load_registration", lambda *args: None)
    if busy:
        with pytest.raises(RuntimeError, match="children"):
            runner.replace_idle_waiter({"lanes": {"20260912": lane}}, 20260912, "lock")
        assert signal.SIGTERM not in events
        assert state["value"] == "S"
        assert not (evidence / "handoff_20260912.json").exists()
    else:
        runner.replace_idle_waiter({"lanes": {"20260912": lane}}, 20260912, "lock")
        assert events[:3] == [signal.SIGSTOP, signal.SIGTERM, signal.SIGCONT]
        saved = json.loads((evidence / "handoff_20260912.json").read_text())
        assert saved["model_processes_stopped"] == []
        assert saved["inference_children_at_handoff"] == []


@pytest.mark.parametrize(
    "family,multi", [("qwen", False), ("qwen", True), ("llava", False), ("llava", True)]
)
def test_generation_matches_frozen_requests_and_strips_reference(tmp_path, family, multi):
    paths = []
    for i in range(2 if multi else 1):
        path = tmp_path / f"{i}.png"
        Image.new("RGB", (10 + i, 12), color=(10, 20, 30)).save(path)
        paths.append(path)
    sample = FormalRunnerSample(
        sample_id="id",
        question_id="question",
        dataset="fixture",
        split="test",
        task_category="count",
        question="How many?",
        reference="SECRET_ANSWER",
        image_paths=tuple(paths),
        answer_mode="numeric",
        image_labels=tuple(f"Image {i + 1}" for i in range(len(paths))),
    )
    expected_prompt = runner.recovery.make_prompt(sample)
    expected_view = inference_view(sample)
    grid_sha = None
    if family == "llava":
        expected_view, grid_sha = runner.original.grid_view(expected_view, tmp_path / "expected")
    calls = []

    class Adapter:
        native_multi_image = family == "qwen"

        def generate(self, view, prompt):
            assert not hasattr(view, "reference")
            assert "SECRET_ANSWER" not in repr(prompt)
            assert prompt == expected_prompt
            assert dataclasses.replace(view, image_paths=()) == dataclasses.replace(
                expected_view, image_paths=()
            )
            assert [p.read_bytes() for p in view.image_paths] == [
                p.read_bytes() for p in expected_view.image_paths
            ]
            calls.append(view)
            return "2"

    before = copy.deepcopy(sample)
    result = runner.generate_row(Adapter(), sample, family, tmp_path / "new")
    model_id = "llava_v1_5_7b" if family == "llava" else runner.recovery.MODEL_ID
    assert result == {**_prediction_row(sample, "2", model_id=model_id), "grid_sha256": grid_sha}
    assert len(calls) == 1 and sample == before


def test_unknown_family_is_not_llava(tmp_path):
    with pytest.raises(ValueError, match="family"):
        runner.generate_row(None, None, "unknown", tmp_path)


def test_completion_needs_matching_summary_policy_and_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "OUTPUT_ROOT", tmp_path)
    config = {"lanes": {"20260912": lane_fixture()}}
    source = {
        "jobs": {
            "llava_20260912": {"model_id": "llava_v1_5_7b", "training_summary": {"sha256": "train"}}
        }
    }
    identity = runner.identity_for(config, source, 20260912, "llava", "lock")
    output = tmp_path / "llava/seed_20260912"
    output.mkdir(parents=True)
    (output / "predictions.jsonl").write_text("synthetic fixture\n")
    (output / "execution_identity.json").write_text(json.dumps(identity))
    sha = runner.core.digest(output / "predictions.jsonl")
    report = {
        "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
        "identity": identity,
        "model_id": "llava_v1_5_7b",
        "seed": 20260912,
        "sample_count": runner.core.TOTAL,
        "predictions_sha256": sha,
        "policy_audit": {
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "test_based_selection": False,
            "holdout_used": False,
        },
    }
    report_path = output / "formal_test_summary.json"
    report_path.write_text(json.dumps(report))
    completion = {
        "status": "COMPLETED",
        "identity": identity,
        "sample_count": runner.core.TOTAL,
        "parameter_updates": 0,
        "test_based_selection": False,
        "predictions_sha256": sha,
        "formal_summary_sha256": runner.core.digest(report_path),
    }
    (output / "completion.json").write_text(json.dumps(completion))
    runner.verify_completed(config, source, 20260912, "llava", "lock")
    report["policy_audit"]["parameter_updates"] = 1
    report_path.write_text(json.dumps(report))
    with pytest.raises(ValueError, match="parameter_updates"):
        runner.verify_completed(config, source, 20260912, "llava", "lock")
