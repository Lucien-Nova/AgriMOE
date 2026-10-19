"""Synthetic terminal artifacts; no real GPU, prediction, labels or process signals."""

import copy
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import report_w35_equal_exposure_outputs_v2 as runner


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def bind(path):
    return {"path": str(path), "sha256": runner.legacy.sha256(path)}


@pytest.fixture
def registered(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    target = tmp_path / "report_config.json"
    monkeypatch.setattr(runner, "REGISTRATION", target)
    out, logdir = tmp_path / "output", tmp_path / "logs"
    out.mkdir()
    logdir.mkdir()
    cases = [{"name": "parent"}] + [{"name": f"candidate-{i}"} for i in range(10)]
    run = SimpleNamespace(
        digest=runner.EXECUTION["sha256"],
        record={"path_mapping": {}, "failure_evidence": {}},
        config={"output": str(out), "logdir": str(logdir), "gpu_uuid": "GPU-fixture"},
        training={"common_exposures": [64, 128, 192, 256, 320]},
        cases=cases,
        bound={"frozen": {"runtime_snapshot": {"path": "unused", "sha256": "unused"}}},
    )
    write(out / "cpu_audit.json", {"training_cleanup_observations": {}})
    cpu = runner.execution.cpu_binding(
        run,
        {
            **runner.execution.BOUNDARY,
            "sample_ids_sha256": runner.execution.v1.source.json_digest(
                [str(i) for i in range(332)]
            ),
        },
    )
    write(logdir / "v2_cpu_audit.json", cpu)
    launch = {
        "pid": 3295392,
        "start_ticks": "339128876",
        "command": [
            "/home/remote/anaconda3/envs/GFM/bin/python",
            "-u",
            "scripts/evaluate_w35_equal_exposure_outputs_v2.py",
            "--config",
            runner.EXECUTION["path"],
            "--sha256",
            runner.EXECUTION["sha256"],
            "--mode",
            "gpu",
        ],
        "v2_config_sha256": runner.EXECUTION["sha256"],
        "artifact_source_config_sha256": runner.execution.SOURCE_SHA,
        "cuda_visible_devices": "GPU-fixture",
    }
    write(logdir / "gpu_launch.json", launch)
    config = {
        **runner.FIXED,
        "execution": runner.EXECUTION,
        "implementation": [bind(p) for p in runner.IMPLEMENTATION],
        "gpu_launch": bind(logdir / "gpu_launch.json"),
        "cpu_audit": bind(logdir / "v2_cpu_audit.json"),
    }
    write(target, config)
    calls = []

    def load_run(path, digest, mode):
        calls.append((path, digest, mode))
        return run

    monkeypatch.setattr(runner.execution, "load_registration", load_run)
    reg = runner.load_registration(target, runner.legacy.sha256(target))
    write(logdir / "report_preflight.json", runner.preflight_value(reg))
    return reg, calls


def terminal_fixture(reg):
    out, logdir = Path(reg.run.config["output"]), Path(reg.run.config["logdir"])
    raw = [
        {
            "sample_id": str(i),
            "dataset": "fixture",
            "task_category": "task",
            "answer_mode": "short",
            "prediction": "synthetic",
        }
        for i in range(332)
    ]
    for case in reg.run.cases:
        for kind in ("raw", "scored"):
            rows = raw if kind == "raw" else [{**r, "reference": "synthetic"} for r in raw]
            path = out / "gpu" / f"{case['name']}_{kind}.jsonl"
            path.parent.mkdir(exist_ok=True)
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    audits = {
        c["name"]: {
            "sample_count": 332,
            "parameters_unchanged": True,
            "buffers_unchanged": True,
            "high_level_calls": {"generation_calls": 239, "candidate_score_calls": 93},
            "baseline_replayed_exactly": c["name"] == "parent",
        }
        for c in reg.run.cases
    }
    result = {
        "status": "EQUAL_EXPOSURE_COMPLETE_MONITOR_OUTPUTS_COMPLETED",
        "config_sha256": runner.execution.SOURCE_SHA,
        "sample_count": 332,
        "cases": reg.run.cases,
        "sample_requests": 3652,
        "model_collected": True,
        "automatic_promotion": False,
        **runner.execution.v1.ZERO_WORK,
        "case_audits": audits,
        "metrics": {c["name"]: {} for c in reg.run.cases},
        "common_exposures": reg.run.training["common_exposures"],
    }
    write(out / "result.json", result)
    for name in ("resource_launch.json", "model_identity.json"):
        write(out / "gpu" / name, {})
    write(
        out / "public_output_barrier.json",
        {
            "status": "ALL_COMMON_CASES_SAVED_BEFORE_REFERENCE_SCORING",
            "config_sha256": runner.execution.SOURCE_SHA,
            "sample_count": 332,
            "cases": reg.run.cases,
            **runner.execution.v1.ZERO_WORK,
            "artifacts_sha256": {
                f"gpu/{c['name']}_raw.jsonl": runner.legacy.sha256(
                    out / "gpu" / f"{c['name']}_raw.jsonl"
                )
                for c in reg.run.cases
            },
        },
    )
    hashes = {
        str(p.relative_to(out)): runner.legacy.sha256(p) for p in out.rglob("*") if p.is_file()
    }
    write(
        out / "completion.json",
        {
            "status": "COMPLETED",
            "config_sha256": runner.execution.SOURCE_SHA,
            "sample_count": 332,
            "cases": reg.run.cases,
            "artifacts_sha256": hashes,
            **runner.execution.v1.ZERO_WORK,
        },
    )
    write(
        out / "state.json",
        {
            "phase": "COMPLETED_REQUIRES_FULL_GATE_REVIEW",
            "config_sha256": runner.execution.SOURCE_SHA,
            **runner.execution.v1.ZERO_WORK,
        },
    )
    write(logdir / "v2_completion.json", runner.execution.completion_binding(reg.run))
    return result


def test_load_binds_all_three_identities_and_no_terminal_access(registered):
    reg, calls = registered
    assert calls == [(Path(runner.EXECUTION["path"]), runner.EXECUTION["sha256"], "cpu")]
    assert runner.identity(reg)["report_config_sha256"] == reg.digest
    assert runner.identity(reg)["execution_config_sha256"] == runner.EXECUTION["sha256"]
    assert runner.identity(reg)["artifact_source_config_sha256"] == runner.execution.SOURCE_SHA
    runner.verify_preflight(reg)
    assert not (Path(reg.run.config["output"]) / "completion.json").exists()


@pytest.mark.parametrize(
    "field,value",
    [
        ("sample_count", 331),
        ("case_count", 2),
        ("sample_request_budget", 664),
        ("new_model_forwards", 1),
        ("parameter_updates", False),
        ("test_forwards", 1),
        ("automatic_retry", True),
        ("automatic_training", True),
        ("automatic_promotion", True),
        ("scorer_change", "tolerance"),
        ("gpu_uuid", "anything"),
    ],
)
def test_scope_overrides_fail_before_execution_source(registered, field, value):
    reg, calls = registered
    calls.clear()
    value_config = {**reg.config, field: value}
    write(reg.path, value_config)
    with pytest.raises(ValueError):
        runner.load_registration(reg.path, runner.legacy.sha256(reg.path))
    assert not calls


def test_cpu_visibility_and_hash_drift_fail_closed(registered, monkeypatch):
    reg, _ = registered
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(PermissionError):
        runner.load_registration(reg.path, reg.digest)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError):
        runner.load_registration(reg.path, "wrong")
    write(Path(reg.config["gpu_launch"]["path"]), {"pid": 99})
    with pytest.raises(ValueError):
        runner.load_registration(reg.path, reg.digest)


def test_live_process_blocks_even_reading_terminal_files(registered, monkeypatch):
    reg, _ = registered
    monkeypatch.setattr(runner, "running", lambda _: True)
    with pytest.raises(RuntimeError, match="still running"):
        runner.terminal(reg)
    assert not (Path(reg.run.config["output"]) / "completion.json").exists()


def test_complete_all_case_legacy_coverage_and_v2_identity_pass(registered, monkeypatch):
    reg, _ = registered
    expected = terminal_fixture(reg)
    monkeypatch.setattr(runner, "running", lambda _: False)
    result, scored = runner.terminal(reg)
    assert result == expected and len(scored) == 11
    assert sum(len(rows) for rows in scored.values()) == 3652


@pytest.mark.parametrize(
    "fault", ["provenance", "state", "prediction", "missing_case", "cpu_order"]
)
def test_incomplete_or_changed_terminal_never_accepted(registered, monkeypatch, fault):
    reg, _ = registered
    terminal_fixture(reg)
    monkeypatch.setattr(runner, "running", lambda _: False)
    out, logdir = Path(reg.run.config["output"]), Path(reg.run.config["logdir"])
    if fault == "provenance":
        write(logdir / "v2_completion.json", {"status": "V2_OUTPUTS_COMPLETED"})
    elif fault == "state":
        write(out / "state.json", {"phase": "RUNNING"})
    elif fault == "prediction":
        with (out / "gpu/parent_raw.jsonl").open("a") as stream:
            stream.write("{}\n")
    elif fault == "missing_case":
        (out / "gpu/candidate-9_raw.jsonl").unlink()
    else:
        reg.cpu["preflight"]["sample_ids_sha256"] = "0" * 64
    with pytest.raises((ValueError, FileNotFoundError)):
        runner.terminal(reg)


def test_process_pid_reuse_is_not_treated_as_completion(registered, monkeypatch):
    reg, _ = registered
    monkeypatch.setattr(
        runner.process_checks,
        "process_identity",
        lambda _: {"state": "R", "start_ticks": "different", "argv": reg.launch["command"]},
    )
    with pytest.raises(ValueError, match="reused"):
        runner.running(reg)


def test_wait_observes_same_handle_until_exit_and_never_restarts(registered, monkeypatch):
    reg, _ = registered
    live = iter((True, True, False))
    seen, waits = [], []
    monkeypatch.setattr(runner, "running", lambda actual: (seen.append(actual), next(live))[1])
    events = []
    runner.wait_for_exit(
        reg, lambda *a, **k: events.append((a, k)), monotonic=lambda: 0, sleep=waits.append
    )
    assert seen == [reg, reg, reg] and waits == [30, 30]
    assert all(item[1]["gpu_pid"] == reg.launch["pid"] for item in events)


def test_wait_timeout_does_not_imply_gpu_termination(registered, monkeypatch):
    reg, _ = registered
    ticks = iter((0, 259200))
    monkeypatch.setattr(runner, "running", lambda _: True)
    with pytest.raises(TimeoutError, match="no process stopped or restarted"):
        runner.wait_for_exit(
            reg,
            lambda *a, **k: None,
            monotonic=lambda: next(ticks),
            sleep=lambda _: pytest.fail("slept after deadline"),
        )


def test_full_report_preserves_metrics_and_writes_explicit_provenance(registered, monkeypatch):
    reg, _ = registered
    terminal_fixture(reg)
    monkeypatch.setattr(runner, "running", lambda _: False)
    events = []
    metrics = {c["name"]: {"fixture": True} for c in reg.run.cases}

    def compute(actual, result, scored):
        assert actual is reg and len(scored) == 11
        events.append("all_3652_verified_before_scoring")
        return metrics, {"candidates_for_development_registration": []}

    monkeypatch.setattr(runner, "compute_analysis", compute)
    monkeypatch.setattr(
        runner.legacy,
        "render_report",
        lambda m, *a: (
            "unchanged complete report\n" if m == metrics else pytest.fail("changed metrics")
        ),
    )
    runner.report(reg)
    out = Path(reg.run.config["output"])
    completion = json.loads((out / "report_completion.json").read_text())
    assert completion["report_config_sha256"] == reg.digest
    assert completion["execution_config_sha256"] == reg.run.digest
    assert completion["artifact_source_config_sha256"] == runner.execution.SOURCE_SHA
    assert completion["new_model_forwards"] == 0
    assert events == ["all_3652_verified_before_scoring"]
    before = (out / "report.md").read_bytes()
    assert "不是完整Development" in before.decode()
    with pytest.raises(FileExistsError):
        runner.report(reg)
    assert (out / "report.md").read_bytes() == before


def test_scorer_and_parent_metrics_must_replay_exactly(registered, monkeypatch):
    import scripts
    from scripts import w35_equal_exposure_report as analysis_helper

    reg, _ = registered
    model_snapshot = Path(reg.run.config["logdir"]) / "runtime.json"
    write(model_snapshot, {})
    reg.run.bound["frozen"]["runtime_snapshot"] = bind(model_snapshot)
    monkeypatch.setattr(runner.execution.v1, "install_registered_bridge", lambda _: None)
    common = SimpleNamespace(grouped_metrics=lambda rows: {"fixture": len(rows)})
    module_name = "evaluate_uft_r2s_w24_development_answer_modes"
    monkeypatch.setitem(sys.modules, f"scripts.{module_name}", common)
    monkeypatch.setattr(scripts, module_name, common, raising=False)
    monkeypatch.setattr(analysis_helper, "analyze_cases", lambda m, c, t: {"complete": len(m)})
    parent = Path(reg.run.config["logdir"]) / "parent_metrics.json"
    write(parent, {"cases": {"parent": {"metrics": {"aligned_native": {"fixture": 332}}}}})
    reg.run.config["parent_metrics_result"] = bind(parent)
    scored = {c["name"]: list(range(332)) for c in reg.run.cases}
    metrics = {name: {"fixture": 332} for name in scored}
    result = {"metrics": copy.deepcopy(metrics)}
    assert runner.compute_analysis(reg, result, scored) == (metrics, {"complete": 11})
    result["metrics"]["parent"]["fixture"] = 331
    with pytest.raises(ValueError, match="did not reproduce"):
        runner.compute_analysis(reg, result, scored)
    result["metrics"] = copy.deepcopy(metrics)
    write(parent, {"cases": {"parent": {"metrics": {"aligned_native": {"fixture": 331}}}}})
    reg.run.config["parent_metrics_result"] = bind(parent)
    with pytest.raises(ValueError, match="did not reproduce"):
        runner.compute_analysis(reg, result, scored)
