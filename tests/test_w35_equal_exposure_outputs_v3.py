"""CPU tests for the versioned raw-output recovery boundary."""

import json

import pytest

from scripts import evaluate_w35_equal_exposure_outputs_v3 as recovery


def test_registered_reuse_cases_are_exactly_the_six_complete_cases():
    assert recovery.COMPLETE_CASES == (
        "parent",
        "accumulation_4_exposure_0064",
        "accumulation_32_exposure_0064",
        "accumulation_4_exposure_0128",
        "accumulation_32_exposure_0128",
        "accumulation_4_exposure_0192",
    )
    assert "accumulation_32_exposure_0192" not in recovery.COMPLETE_CASES


def test_complete_loader_rejects_partial_prefix(tmp_path, monkeypatch):
    old = tmp_path / "old" / "gpu"
    old.mkdir(parents=True)
    path = old / "parent_raw.jsonl"
    path.write_text(json.dumps({"sample_id": "a"}) + "\n")
    monkeypatch.setattr(recovery, "OLD_OUTPUT", tmp_path / "old")
    with pytest.raises(ValueError, match="complete ordered identity match"):
        recovery._load_complete_rows("parent", ["a", "b"])


def test_complete_loader_rejects_reference_field(tmp_path, monkeypatch):
    old = tmp_path / "old" / "gpu"
    old.mkdir(parents=True)
    (old / "parent_raw.jsonl").write_text(
        json.dumps({"sample_id": "a", "reference": "private"}) + "\n"
    )
    monkeypatch.setattr(recovery, "OLD_OUTPUT", tmp_path / "old")
    with pytest.raises(ValueError, match="reference-free boundary"):
        recovery._load_complete_rows("parent", ["a"])
