"""Synthetic terminal evidence; no live predictions, labels or GPU execution."""

import copy
import json
from types import SimpleNamespace

import pytest
import torch

from scripts import audit_w35_role_clip_outputs as audit


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def terminal(tmp_path):
    cases = [{"name": "parent"}] + [{"name": f"case{i}"} for i in range(7)]
    result = {
        "status": "ROLE_CLIP_COMPLETE_MONITOR_OUTPUTS_COMPLETED",
        "config_sha256": audit.CONFIG_SHA,
        "cpu_audit_sha256": audit.CPU_SHA,
        "cases": cases,
        "aliases": {},
        "sample_count": 332,
        "sample_requests": 2656,
        "high_level_calls": {"generation_calls": 1912, "candidate_score_calls": 744},
        "internal_autoregressive_calls": "not instrumented",
        "model_collected": True,
        "automatic_promotion": False,
        "automatic_training": False,
        **audit.runner.ZERO,
        "metrics": {c["name"]: {} for c in cases},
        "case_audits": {
            c["name"]: {
                "sample_count": 332,
                "high_level_calls": {"generation_calls": 239, "candidate_score_calls": 93},
                "parameters_unchanged": True,
                "buffers_unchanged": True,
                "baseline_replayed_exactly": c["name"] == "parent",
                "new_prediction_requests": 332,
                "inherited_predictions": 0,
                "frozen_value_object_controller_guard": True,
            }
            for c in cases
        },
    }
    for name in (
        "cpu_audit.json",
        "analysis.json",
        "gpu/resource_launch.json",
        "gpu/model_identity.json",
    ):
        write(tmp_path / name, {})
    write(tmp_path / "result.json", result)
    (tmp_path / "report.md").write_text("report")
    raw_hashes = {}
    for case in cases:
        for suffix in ("raw.jsonl", "scored.jsonl", "value_guard.json"):
            path = tmp_path / f"gpu/{case['name']}_{suffix}"
            write(path, {})
            if suffix == "raw.jsonl":
                raw_hashes[str(path.relative_to(tmp_path))] = audit.runner.sha256(path)
    write(
        tmp_path / "public_output_barrier.json",
        {
            "status": "ALL_CASES_SAVED_BEFORE_REFERENCE_SCORING",
            "config_sha256": audit.CONFIG_SHA,
            "cases": cases,
            "sample_count": 332,
            "artifacts_sha256": raw_hashes,
            **audit.runner.ZERO,
        },
    )
    hashes = {
        str(p.relative_to(tmp_path)): audit.runner.sha256(p)
        for p in tmp_path.rglob("*")
        if p.is_file()
    }
    write(
        tmp_path / "completion.json",
        {
            "status": "COMPLETED",
            "config_sha256": audit.CONFIG_SHA,
            "cpu_audit_sha256": audit.CPU_SHA,
            "sample_requests": 2656,
            "artifacts_sha256": hashes,
            **audit.runner.ZERO,
        },
    )
    write(
        tmp_path / "state.json",
        {
            "phase": "COMPLETED_REQUIRES_REVIEW",
            "config_sha256": audit.CONFIG_SHA,
            **audit.runner.ZERO,
        },
    )
    return tmp_path, cases, result


def test_live_process_refuses_without_wait(monkeypatch):
    monkeypatch.setattr(audit.evidence, "process_running", lambda pid, ticks: True)
    monkeypatch.setattr(audit.time, "sleep", lambda _: pytest.fail("unexpected sleep"))
    with pytest.raises(RuntimeError, match="still running"):
        audit.wait_for_terminal(False)


def test_wait_polls_same_identity_until_exit(monkeypatch):
    responses = iter([True, True, False])
    seen, sleeps = [], []

    def running(pid, ticks):
        seen.append((pid, ticks))
        return next(responses)

    monkeypatch.setattr(audit.evidence, "process_running", running)
    monkeypatch.setattr(audit.time, "sleep", sleeps.append)
    audit.wait_for_terminal(True)
    assert seen == [(audit.PID, audit.START)] * 3 and sleeps == [60, 60]


def test_no_terminal_reads_while_process_live(monkeypatch):
    monkeypatch.setattr(audit.evidence, "process_running", lambda *args: True)
    monkeypatch.setattr(
        audit.runner, "load_registration", lambda *a: pytest.fail("early terminal read")
    )
    with pytest.raises(ValueError, match="must be terminal"):
        audit.audit(audit.evidence.Inputs(), {})


def test_visibility_guard_before_reads(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(ValueError, match="empty visibility"):
        audit.load_registration("/absent", "a" * 64, audit.evidence.Inputs())


def test_terminal_artifact_coverage(terminal, monkeypatch):
    path, cases, result = terminal
    monkeypatch.setattr(audit, "CPU_SHA", audit.runner.sha256(path / "cpu_audit.json"))
    for filename in ("completion.json", "result.json"):
        data = json.loads((path / filename).read_text())
        data["cpu_audit_sha256"] = audit.CPU_SHA
        write(path / filename, data)
    completion = json.loads((path / "completion.json").read_text())
    completion["artifacts_sha256"]["result.json"] = audit.runner.sha256(path / "result.json")
    write(path / "completion.json", completion)
    loaded = audit.terminal_files(audit.evidence.Inputs(), path, cases)
    assert loaded["sample_requests"] == result["sample_requests"] == 2656


@pytest.mark.parametrize(
    "fault", ["missing", "extra", "tamper", "failed", "path_escape", "partial"]
)
def test_terminal_files_reject_incomplete_or_changed_evidence(terminal, fault):
    path, cases, _ = terminal
    if fault == "missing":
        (path / "gpu/case6_raw.jsonl").unlink()
    elif fault == "extra":
        write(path / "unexpected.json", {})
    elif fault == "tamper":
        (path / "report.md").write_text("changed")
    elif fault == "failed":
        write(path / "state.json", {"phase": "FAILED_NO_AUTOMATIC_RESTART"})
    else:
        completion = json.loads((path / "completion.json").read_text())
        if fault == "path_escape":
            completion["artifacts_sha256"]["../escaped"] = "a" * 64
        else:
            completion["sample_requests"] = 2655
        write(path / "completion.json", completion)
    with pytest.raises((ValueError, FileNotFoundError)):
        audit.terminal_files(audit.evidence.Inputs(), path, cases)


def test_accounting_valid(terminal):
    _, cases, result = terminal
    audit.validate_accounting(result, cases, {})


@pytest.mark.parametrize(
    "change",
    [
        lambda r: r.update(parameter_updates=1),
        lambda r: r.update(test_forwards=1),
        lambda r: r.update(automatic_promotion=True),
        lambda r: r.update(sample_requests=2655),
        lambda r: r["high_level_calls"].update(generation_calls=1911),
        lambda r: r["case_audits"]["case6"].update(inherited_predictions=1),
        lambda r: r["case_audits"]["case6"].update(new_prediction_requests=331),
        lambda r: r["case_audits"]["case6"].update(frozen_value_object_controller_guard=False),
        lambda r: r["case_audits"]["parent"].update(baseline_replayed_exactly=False),
        lambda r: r["metrics"].pop("case6"),
    ],
)
def test_bad_accounting_rejected(terminal, change):
    _, cases, result = terminal
    change(result)
    with pytest.raises(ValueError):
        audit.validate_accounting(result, cases, {})


@pytest.fixture
def rows():
    raw = [
        dict(
            sample_id=str(i),
            prediction="x",
            candidates=[],
            candidate_scores=None,
            decoder_variant="aligned_native",
        )
        for i in range(332)
    ]
    plans = [
        dict(sample_id=str(i), question="public", candidates={"aligned_native": []})
        for i in range(332)
    ]
    prepared = dict(
        plans=plans, records=[dict(sample=SimpleNamespace(answer=f"ref{i}")) for i in range(332)]
    )
    scored = [{**row, "reference": f"ref{i}"} for i, row in enumerate(raw)]
    return raw, scored, prepared


def test_rows_and_references_match(rows):
    audit.validate_rows(*rows)


@pytest.mark.parametrize("fault", ["reference", "prediction", "raw_label", "order", "partial"])
def test_row_tampering_rejected(rows, fault):
    raw, scored, prepared = rows
    if fault in ("reference", "prediction"):
        scored[-1][fault] = "changed"
    elif fault == "raw_label":
        raw[0]["reference"] = "leak"
    elif fault == "order":
        scored.reverse()
    else:
        scored.pop()
    with pytest.raises(ValueError):
        audit.validate_rows(raw, scored, prepared)


@pytest.fixture
def guards():
    p = torch.tensor([1.0])
    q = torch.tensor([2.0])
    digest = audit.runner.role.tensor_digest
    parent = {
        "parameters": {
            n: dict(object_id=i, requires_grad=False) for i, n in enumerate(("role", "outside"))
        },
        "frozen_value_sha256": {"role": digest(p, torch), "outside": digest(q, torch)},
        "persistent_buffer_sha256": {"buf": "fixed"},
        "router_flags": {
            "__moe_controller.router_locked": True,
            "__moe_controller.layers.0.active_noise": 0,
        },
    }
    candidate = copy.deepcopy(parent)
    candidate["frozen_value_sha256"]["role"] = digest(q, torch)
    return dict(parent=parent, candidate=candidate), dict(
        step0={"role": p}, states={"candidate": {"role": q}}
    )


def test_guard_replays_delta_values_and_frozen_identity(guards):
    audit.validate_guards(*guards, torch)


@pytest.mark.parametrize("fault", ["value", "outside", "object", "buffer", "controller", "missing"])
def test_saved_guard_tamper_rejected(guards, fault):
    values, prepared = guards
    candidate = values["candidate"]
    if fault in ("value", "outside"):
        candidate["frozen_value_sha256"]["role" if fault == "value" else "outside"] = "changed"
    elif fault == "object":
        candidate["parameters"]["role"]["object_id"] = 999
    elif fault == "buffer":
        candidate["persistent_buffer_sha256"]["buf"] = "changed"
    elif fault == "controller":
        candidate["router_flags"]["__moe_controller.router_locked"] = False
    else:
        del candidate["frozen_value_sha256"]["outside"]
    with pytest.raises(ValueError):
        audit.validate_guards(values, prepared, torch)
