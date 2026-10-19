import pytest

from scripts import run_external_track_c_agrillava_formal_test as runner


def test_score_complete_uses_compound_identity_without_changing_source_rows():
    rows = [
        {
            "sample_id": "same-image.png",
            "dataset": "EarthVQA",
            "split": "val",
            "question_id": str(index),
        }
        for index in range(2)
    ]
    observed = []

    def scorer(scoring_rows):
        ids = [row["sample_id"] for row in scoring_rows]
        assert len(ids) == len(set(ids))
        observed.append(ids)
        return {"sample_count": len(scoring_rows), "per_sample": []}

    result = runner.score_complete(rows, scorer)
    assert result["sample_count"] == 2
    assert result["by_dataset"]["EarthVQA"]["sample_count"] == 2
    assert rows[0]["sample_id"] == "same-image.png"
    assert observed[0] == [
        '["EarthVQA","val","0"]',
        '["EarthVQA","val","1"]',
    ]


def test_validate_samples_uses_dataset_split_question_identity():
    class Sample:
        dataset = "EarthVQA"
        split = "val"

        def __init__(self, question_id):
            self.question_id = question_id

    runner.validate_samples([Sample("1"), Sample("2")], 2)
    with pytest.raises(ValueError, match="uniqueness"):
        runner.validate_samples([Sample("1"), Sample("1")], 2)
