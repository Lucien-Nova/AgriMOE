import numpy as np
import pytest

from agrimoe.evaluation.formal_vlm import paired_stratified_bootstrap
from scripts import audit_agrimoe_formal_comparison as worker


def reference(dataset="a", question_id="1"):
    return {
        "dataset": dataset,
        "split": "test",
        "question_id": question_id,
        "task_category": "health",
        "answer_mode": "short",
        "reference": "healthy",
        "options": [],
        "valid_letters": [],
    }


def test_compound_id_keeps_cross_dataset_raw_id_collisions_distinct():
    rows = worker.reference_templates([reference("a"), reference("b")])
    assert rows[0]["sample_id"] != rows[1]["sample_id"]
    with pytest.raises(ValueError, match="duplicate compound identity"):
        worker.reference_templates([reference(), reference()])


def test_scoring_rows_reject_identity_schema_or_reference_drift():
    template = worker.reference_templates([reference()])[0]
    raw = {**reference(), "prediction": "healthy"}
    assert worker.scoring_row(raw, template, formal=True)["prediction"] == "healthy"
    raw["dataset"] = "other"
    with pytest.raises(ValueError, match="identity"):
        worker.scoring_row(raw, template, formal=False)
    raw["dataset"] = "a"
    raw["reference"] = "diseased"
    with pytest.raises(ValueError, match="reference schema"):
        worker.scoring_row(raw, template, formal=True)


def test_matrix_bootstrap_matches_registered_implementation():
    candidate = [
        {
            "sample_id": str(i),
            "dataset": "a" if i < 3 else "b",
            "task_category": "task",
            "metric": float(i % 3 == 0),
        }
        for i in range(7)
    ]
    baseline = [{**r, "metric": float(i % 2 == 0)} for i, r in enumerate(candidate)]
    difference = np.asarray([[a["metric"] - b["metric"]] for a, b in zip(candidate, baseline)])
    groups = [np.arange(3), np.arange(3, 7)]
    expected = paired_stratified_bootstrap(candidate, baseline, metric="metric", repeats=99, seed=8)
    observed = worker.paired_matrix_bootstrap(difference, groups, repeats=99, seed=8)[0]
    assert observed.keys() == expected.keys()
    for key in ("difference", "ci95_lower", "ci95_upper", "two_sided_p"):
        assert observed[key] == pytest.approx(expected[key], abs=1e-12)


def test_invalid_strata_or_nonfinite_values_are_rejected():
    with pytest.raises(ValueError, match="partition"):
        worker.paired_matrix_bootstrap(np.ones((3, 1)), [np.array([0, 1])], repeats=10, seed=0)
    with pytest.raises(ValueError, match="Invalid"):
        worker.paired_matrix_bootstrap(np.array([[np.nan]]), [np.array([0])], repeats=10, seed=0)


def test_micro_macro_and_reproduction_failure():
    values = np.asarray([[1] * 5, [1] * 5, [0] * 5], dtype=float)
    summary = worker.summarize(values, [np.array([0, 1]), np.array([2])])
    assert summary["micro"]["task_correct"] == pytest.approx(2 / 3)
    assert summary["macro_task"]["task_correct"] == 0.5
    worker.verify_summary(summary, summary)
    wrong = {level: dict(metrics) for level, metrics in summary.items()}
    wrong["micro"]["token_f1"] = 0
    with pytest.raises(ValueError, match="reproduction failed"):
        worker.verify_summary(summary, wrong)
