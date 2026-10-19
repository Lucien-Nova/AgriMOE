import pytest

from scripts import evaluate_w35_equal_exposure_outputs_v7 as resume


def sample():
    plan = {"sample_id": "a", "question": "q", "candidates": []}
    row = {
        "sample_id": "a",
        "prediction": "x",
        "candidates": [],
        "candidate_scores": [],
        "decoder_variant": "aligned_native",
    }
    return plan, row


def test_correct_prefix(monkeypatch):
    monkeypatch.setattr(resume.v1.source, "validate_prediction", lambda *a: None)
    plan, row = sample()
    resume.validate_prefix([row], [plan], 1)


@pytest.mark.parametrize("change", ["reference", "order", "length", "extra"])
def test_reject_bad_prefix(change, monkeypatch):
    monkeypatch.setattr(resume.v1.source, "validate_prediction", lambda *a: None)
    plan, row = sample()
    if change == "reference":
        row["reference"] = "x"
    elif change == "order":
        row["sample_id"] = "b"
    elif change == "extra":
        row["extra"] = True
    with pytest.raises(ValueError):
        resume.validate_prefix([row], [plan], 2 if change == "length" else 1)


def test_paths_preserve_v6():
    assert "20260910_v7" in str(resume.OUT)
    assert "prefixes_v7" in resume.PREFIX["path"]
