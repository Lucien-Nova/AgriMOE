from types import SimpleNamespace

import pytest

from scripts import resume_external_llava_seed12_gpu3_v2 as resume


def test_fixed_work_budget():
    assert resume.FIXED["prefix_count"] == 111137
    assert resume.FIXED["prefix_count"] + resume.FIXED["new_prediction_requests"] == 188743
    assert not resume.FIXED["automatic_retry"]
    assert resume.FIXED["launch_min_free_mib"] == 26000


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
