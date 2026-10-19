"""Synthetic continuation and capacity checks; no actual GPUs or process signals."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_external_gpu3_remaining_test as runner
from scripts.external_shared_capacity import capacity_readiness


def capacity(processes, *, free=26000, starting=True):
    return capacity_readiness(
        {"gpu_uuid": "GPU-fixture", "free_mib": free, "processes": processes},
        "GPU-fixture",
        own_pid=11,
        own_uid=1006,
        starting=starting,
        minimum_free_mib=26000,
    )


def test_foreign_new_processes_observed_without_pid_allowlist_or_mutation():
    processes = [{"pid": 21, "uid": 1010}, {"pid": 22, "uid": 1015}]
    original = copy.deepcopy(processes)
    result = capacity(processes)
    assert result["ready"] and result["foreign_processes_observed_not_signaled"] == processes
    assert processes == original
    assert capacity([])["ready"]
    assert not capacity(processes, free=25999)["ready"]


def test_same_account_unknown_work_is_not_silently_shared():
    assert not capacity([{"pid": 12, "uid": 1006}])["ready"]
    assert not capacity([{"pid": 11, "uid": 1006}])["ready"]
    assert capacity([{"pid": 11, "uid": 1006}], starting=False)["ready"]
    with pytest.raises(ValueError, match="ownership"):
        capacity([{"pid": 11, "uid": 1010}], starting=False)


@pytest.mark.parametrize(
    "field,value", [("pid", True), ("pid", 0), ("uid", True), ("uid", None), ("uid", -1)]
)
def test_invalid_process_ownership_fails_closed(field, value):
    with pytest.raises(ValueError):
        capacity([{**{"pid": 21, "uid": 1010}, field: value}])


@pytest.mark.parametrize("free", [True, -1, "26000", 26000.0])
def test_invalid_memory_accounting(free):
    with pytest.raises(ValueError):
        capacity([], free=free)


def test_wrong_uuid_and_duplicate_pid_fail():
    with pytest.raises(ValueError, match="UUID"):
        capacity_readiness(
            {"gpu_uuid": "GPU-wrong"},
            "GPU-fixture",
            own_pid=11,
            own_uid=1006,
            starting=True,
            minimum_free_mib=1,
        )
    with pytest.raises(ValueError, match="duplicate"):
        capacity([{"pid": 21, "uid": 1010}] * 2)
    with pytest.raises(ValueError, match="mapping"):
        capacity([None])


@pytest.fixture
def source_fixture(tmp_path, monkeypatch):
    source_root, evidence = tmp_path / "old_output", tmp_path / "old_evidence"
    monkeypatch.setattr(runner.legacy, "OUTPUT_ROOT", source_root)
    monkeypatch.setattr(runner.legacy, "EVIDENCE", evidence)
    target = tmp_path / "config.json"
    monkeypatch.setattr(runner, "REGISTRATION", target)

    def bound(path):
        return {"path": str(path), "sha256": runner.core.digest(path)}

    def write(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))
        return bound(path)

    prefix = source_root / "qwen" / f"seed_{runner.SEED}" / "predictions.jsonl"
    prefix.parent.mkdir(parents=True)
    base = tmp_path / "r3.jsonl"
    base.write_bytes(b'{"fixture":"base"}\n')
    prefix.write_bytes(base.read_bytes() + b'{"fixture":"tail"}\n')
    inherited = {"prefix": bound(base), "prefix_bytes": base.stat().st_size}
    parent = {"lanes": {str(runner.SEED): inherited}}
    source = {"jobs": {f"qwen_{runner.SEED}": {"training_summary": {"sha256": "train"}}}}
    config = {
        **runner.FIXED,
        "source_shared": runner.SOURCE,
        "implementation": [bound(p) for p in runner.IMPLEMENTATION],
        "prefix": bound(prefix),
        "prefix_bytes": prefix.stat().st_size,
        "prefix_identity": write(
            prefix.parent / "execution_identity.json",
            runner.legacy.identity_for(parent, source, runner.SEED, "qwen", runner.SOURCE_SHA),
        ),
        "source_failure": write(
            evidence / f"failed_qwen_{runner.SEED}.json",
            {
                "status": "FAILED_NO_AUTOMATIC_RETRY",
                "config_sha256": runner.SOURCE_SHA,
                "job": f"qwen_{runner.SEED}",
                "error_type": "RuntimeError",
                "parameter_updates": 0,
                "error": "Shared GPU guard rejected this experiment: synthetic resource event",
            },
        ),
        "source_live_audit": write(
            evidence / "live_launch_audit.json",
            {
                "lanes": {
                    str(runner.SEED): {
                        "coordinator": {"pid": 99, "start_ticks": "100"},
                        "child": {"pid": 100, "start_ticks": "101"},
                    }
                }
            },
        ),
        "protocol": write(tmp_path / "protocol.json", {"synthetic": True}),
    }
    write(target, config)
    calls = []
    monkeypatch.setattr(
        runner.legacy,
        "load_registration",
        lambda *a: (calls.append(a), (parent, {}, source, {}))[1],
    )
    monkeypatch.setattr(runner.legacy, "process_record", lambda _: None)
    return target, config, calls


def test_bound_current_prefix_and_actual_resource_failure_required(source_fixture):
    target, expected, calls = source_fixture
    config, _, _ = runner.load_registration(target, runner.core.digest(target))
    assert config == expected and len(calls) == 1
    assert config["qwen_new_prediction_requests"] == 868


@pytest.mark.parametrize(
    "field,value",
    [
        ("seed", 20260913),
        ("batch_size", 2),
        ("prefix_count", 185175),
        ("qwen_new_prediction_requests", 2700),
        ("parameter_updates", False),
        ("test_based_selection", True),
        ("automatic_retry", True),
        ("runtime_min_free_mib", 0),
        ("cuda_memory_fraction", 0.9),
        ("weights_inputs_prompt_decoding_scorer_changed", True),
        ("unexpected", True),
    ],
)
def test_no_silent_budget_or_inference_changes(source_fixture, field, value):
    target, config, calls = source_fixture
    target.write_text(json.dumps({**config, field: value}))
    with pytest.raises(ValueError):
        runner.load_registration(target, runner.core.digest(target))
    assert not calls


def test_changed_prefix_bytes_fail_before_inference(source_fixture):
    target, config, _ = source_fixture
    with Path(config["prefix"]["path"]).open("ab") as stream:
        stream.write(b"changed\n")
    with pytest.raises(ValueError):
        runner.load_registration(target, runner.core.digest(target))


@pytest.mark.parametrize("state,ticks", [("R", "100"), ("Z", "different")])
def test_live_or_reused_old_pid_is_never_stopped_or_ignored(monkeypatch, state, ticks):
    monkeypatch.setattr(
        runner.legacy, "process_record", lambda pid: {"state": state, "start_ticks": ticks}
    )
    audit = {
        "lanes": {
            str(runner.SEED): {
                "coordinator": {"pid": 99, "start_ticks": "100"},
                "child": {"pid": 100, "start_ticks": "101"},
            }
        }
    }
    with pytest.raises(RuntimeError):
        runner.require_old_processes_exited(audit)


@pytest.mark.parametrize("family", ["qwen", "llava"])
def test_model_constructor_arguments_preserve_frozen_wrappers(monkeypatch, family):
    calls = []

    class Adapter:
        def __init__(self, *args, **kwargs):
            calls.append((args, kwargs))
            self.processor = object()

    name = "Qwen25VLFormalAdapter" if family == "qwen" else "Llava15FormalAdapter"
    monkeypatch.setitem(
        sys.modules, f"agrimoe.models.formal_vlm.{family}", SimpleNamespace(**{name: Adapter})
    )
    model = {
        "path": "base",
        "min_pixels": 123,
        "max_pixels": 456,
        "source_root": "source",
        "vision_tower_path": "tower",
    }
    adapter = runner.adapter_for(family, {"checkpoint": {"path": "/checkpoint"}}, {"model": model})
    expected = {"adapter_path": Path("/checkpoint")}
    if family == "qwen":
        expected.update(min_pixels=123, max_pixels=456)
        assert isinstance(adapter.processor, runner.core.ChannelsLastProcessor)
    else:
        expected.update(source_root=runner.ROOT / "source", vision_tower_path=runner.ROOT / "tower")
    assert calls == [((runner.ROOT / "base",), expected)]


@pytest.mark.parametrize(
    "exit_code,valid_summary,expected_launches", [(1, False, 1), (0, False, 1), (0, True, 2)]
)
def test_lane_serializes_process_exit_and_full_summary_before_next_family(
    tmp_path, monkeypatch, exit_code, valid_summary, expected_launches
):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    # Finish ordinary library discovery before replacing only the model launcher.
    from agrimoe.evaluation.formal_runner import _atomic_json

    assert callable(_atomic_json)
    evidence, logdir = tmp_path / "evidence", tmp_path / "logs"
    evidence.mkdir()
    (evidence / "preflight.json").write_text("synthetic")
    monkeypatch.setattr(runner, "EVIDENCE", evidence)
    monkeypatch.setattr(runner, "LOGDIR", logdir)
    monkeypatch.setattr(
        sys, "argv", ["runner", "--config", "/fixture", "--sha256", "fixture", "--mode", "lane"]
    )
    monkeypatch.setattr(runner, "load_registration", lambda *a: (runner.FIXED, {}, {}))
    monkeypatch.setattr(runner, "resource", lambda *a, **kw: {"ready": True})
    events, commands = [], []

    def popen(command, **kwargs):
        family = command[command.index("--family") + 1]
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == runner.GPU_UUID
        commands.append(command)
        events.append(f"launch:{family}")
        return SimpleNamespace(
            pid=123, wait=lambda: (events.append(f"exit:{family}"), exit_code)[1]
        )

    def verify(c, s, family, sha):
        events.append(f"verify:{family}")
        if not valid_summary:
            raise ValueError("Synthetic incomplete summary")

    monkeypatch.setattr(runner.subprocess, "Popen", popen)
    monkeypatch.setattr(runner, "verify_completed", verify)
    if exit_code or not valid_summary:
        with pytest.raises((ValueError, RuntimeError)):
            runner.main()
    else:
        runner.main()
        assert events == [
            "launch:qwen",
            "exit:qwen",
            "verify:qwen",
            "launch:llava",
            "exit:llava",
            "verify:llava",
        ]
    assert len(commands) == expected_launches
    before = len(commands)
    with pytest.raises(FileExistsError):
        runner.main()
    assert len(commands) == before
