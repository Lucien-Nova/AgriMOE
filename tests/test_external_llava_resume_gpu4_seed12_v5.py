import os
from types import SimpleNamespace

import pytest

from scripts import resume_external_llava_seed12_gpu4_v5 as resume


def test_fixed_work_budget():
    assert resume.FIXED["prefix_count"] == 130115
    assert resume.FIXED["prefix_count"] + resume.FIXED["new_prediction_requests"] == 188743
    assert not resume.FIXED["automatic_retry"]
    assert resume.FIXED["launch_min_free_mib"] == 26000


def test_registration_inherits_exact_complete_v4_prefix():
    config = resume.registration_template()
    assert config["prefix"]["path"] == str((resume.previous.OUT / "predictions.jsonl").resolve())
    assert config["prefix_bytes"] == 113579356
    assert config["supersedes_resource_race"]["last_durable_status_count"] == 130100
    assert config["supersedes_resource_race"]["post_status_rows"] == 15
    assert config["resource_fix"]["scientific_change"] is False


def test_prefix_is_not_recomputed(tmp_path, monkeypatch):
    path = tmp_path / "prefix.jsonl"
    path.write_text("{}\n{}\n")
    seen = []
    monkeypatch.setattr(resume, "validate_row", lambda r, s, i: seen.append(i))
    assert len(resume.read_prefix(path, [None, None], 2)) == 2
    assert seen == [0, 1]


@pytest.mark.parametrize("content", ["{}", "{}\n\n", "{}\n{}\n{}\n", "{}\n"])
def test_partial_extra_short_prefix_rejected(tmp_path, monkeypatch, content):
    path = tmp_path / "prefix.jsonl"
    path.write_text(content)
    monkeypatch.setattr(resume, "validate_row", lambda *a: None)
    with pytest.raises(ValueError):
        resume.read_prefix(path, [None, None], 2)


def test_wrong_model_rejected(monkeypatch):
    public = dict(
        dataset="d", split="s", sample_id="a", question_id="q", task_category="t", image_paths=["p"]
    )
    sample = SimpleNamespace(
        question="q",
        answer_mode="short",
        options=[],
        valid_letters=[],
        image_labels=[],
        image_paths=["p"],
        reference="r",
    )
    monkeypatch.setattr(resume.recovery, "sample_public", lambda *a: public)
    row = {**public, "model_id": "wrong"}
    with pytest.raises(ValueError):
        resume.validate_row(row, sample, 0)


def test_pid_reuse_does_not_wait_for_unrelated_process(monkeypatch):
    monkeypatch.setattr(
        resume.legacy, "process_record", lambda pid: {"start_ticks": "2", "state": "R"}
    )
    assert not resume.running({"pid": 123, "start_ticks": "1"})


def test_owner_snapshot_ignores_only_a_pid_that_has_exited(monkeypatch):
    def uid(pid):
        if pid == 22:
            raise FileNotFoundError
        return 1001

    monkeypatch.setattr(resume, "process_uid", uid)
    records, vanished = resume.ownership_records({"pids": [11, 22]})
    assert records == [{"pid": 11, "uid": 1001}]
    assert vanished == [22]


def test_resource_race_is_audited_without_weakening_same_uid_guard(monkeypatch):
    snapshot = {"gpu_uuid": resume.GPU, "free_mib": 30000, "pids": [11, 22]}
    monkeypatch.setattr(resume.recovery, "gpu_snapshot", lambda _gpu: snapshot)

    def foreign_then_vanished(pid):
        if pid == 22:
            raise ProcessLookupError
        return os.getuid() + 1

    monkeypatch.setattr(resume, "process_uid", foreign_then_vanished)
    ready = resume.resource(resume.FIXED, starting=True)
    assert ready["ready"] is True
    assert ready["vanished_pids_during_snapshot"] == [22]
    assert ready["foreign_processes_observed_not_signaled"] == [{"pid": 11, "uid": os.getuid() + 1}]

    monkeypatch.setattr(resume, "process_uid", lambda _pid: os.getuid())
    blocked = resume.resource(resume.FIXED, starting=False, required=False)
    assert blocked["ready"] is False
    assert blocked["unregistered_same_uid_pids"] == [11, 22]


@pytest.mark.parametrize("pids", [None, [1, 1], [0], ["1"]])
def test_malformed_owner_snapshot_fails_closed(pids):
    with pytest.raises(ValueError):
        resume.ownership_records({"pids": pids})
