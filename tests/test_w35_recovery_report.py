"""Recovery reporter tests using synthetic data only."""

from types import SimpleNamespace

import pytest

from scripts import report_w35_recovery_outputs as report


def test_gpu_visibility_rejected_before_io(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(PermissionError, match="empty CUDA"):
        report.load_registration(tmp_path / "absent", "unused")


def test_live_gpu_prevents_all_terminal_reads(monkeypatch):
    monkeypatch.setattr(report, "running", lambda _: True)
    with pytest.raises(RuntimeError, match="no terminal scores"):
        report.read_terminal({}, None, None)


@pytest.mark.parametrize("name", ["analysis.json", "report.md", "report_completion.json"])
def test_partial_or_complete_report_cannot_be_overwritten(tmp_path, name):
    (tmp_path / name).touch()
    with pytest.raises(FileExistsError, match="Never overwrite"):
        report.require_empty_report(tmp_path)


def test_render_replaces_incorrect_fresh_call_claim(monkeypatch):
    monkeypatch.setattr(
        report.legacy,
        "render_report",
        lambda *a: "每case239次generation API+93次candidate-score API；底层自回归forward未计量。",
    )
    run = SimpleNamespace(cases=[], training={}, digest="execution-digest")
    text = report.render_report({}, run, {}, "result-digest", "report-digest")
    assert "每case239" not in text
    assert "6个完整历史案例复用" in text
    assert "1195次generation与465次candidate-score" in text
    assert "不代表完整Development通过" in text


def test_changed_legacy_accounting_requires_review(monkeypatch):
    monkeypatch.setattr(report.legacy, "render_report", lambda *a: "changed")
    with pytest.raises(ValueError, match="accounting paragraph changed"):
        report.render_report({}, SimpleNamespace(cases=[], training={}, digest=""), {}, "", "")


def test_bound_process_identity_is_checked(monkeypatch):
    monkeypatch.setattr(
        report.processes,
        "process_identity",
        lambda _: {
            "state": "R",
            "start_ticks": "123",
            "argv": ["different-command"],
        },
    )
    with pytest.raises(ValueError, match="command identity changed"):
        report.running({"gpu_launch": {"pid": 1, "start_ticks": "123", "command": ["expected"]}})
