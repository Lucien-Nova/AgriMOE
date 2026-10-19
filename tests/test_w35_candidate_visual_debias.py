import copy
import json

import pytest

from scripts import analyze_w35_candidate_visual_debias as runner
from scripts import w35_candidate_visual_debias as probe


def row(sample_id="fixture", scores=None):
    scores = [-1.0, -2.0] if scores is None else scores
    return {
        "sample_id": sample_id,
        "dataset": "fixture",
        "task_category": "task_1",
        "task_id": 1,
        "answer_mode": "short",
        "options": [],
        "valid_letters": [],
        "max_new_tokens": 32,
        "prediction": ["yes", "no"][probe.argmax(scores)],
        "candidates": ["yes", "no"],
        "candidate_scores": scores,
        "decoder_variant": "aligned_native",
    }


def test_fixed_subtraction_not_addition_and_inputs_not_mutated():
    matched, donor = row(), row(scores=[-1.5, -5.0])
    before = copy.deepcopy((matched, donor))
    transformed, detail = probe.transform_pair(matched, donor)
    assert transformed["prediction"] == "no"
    assert transformed["candidate_scores"] == [0.5, 3.0]
    assert detail["prediction_changed"] is True
    assert (matched, donor) == before


def test_no_reference_or_extra_label_may_cross_transform_boundary():
    for forbidden in ("reference", "answer", "gold", "concept_labels"):
        invalid = {**row(), forbidden: "never-consult"}
        with pytest.raises(ValueError, match="reference-free"):
            probe.transform_pair(invalid, row())
        with pytest.raises(ValueError, match="reference-free"):
            probe.transform_pair(row(), invalid)


@pytest.mark.parametrize(
    "field,value",
    [
        ("sample_id", "wrong"),
        ("dataset", "wrong"),
        ("task_id", 2),
        ("answer_mode", "numeric"),
        ("options", ["a", "b"]),
        ("max_new_tokens", 16),
    ],
)
def test_public_identity_drift_rejected(field, value):
    invalid = row()
    invalid[field] = value
    with pytest.raises(ValueError, match="identity"):
        probe.transform_pair(row(), invalid)


def test_candidate_order_must_match_even_when_source_prediction_is_valid():
    donor = row()
    donor["candidates"] = ["no", "yes"]
    donor["prediction"] = "no"
    with pytest.raises(ValueError, match="order"):
        probe.transform_pair(row(), donor)


@pytest.mark.parametrize("score", [float("nan"), float("inf"), -float("inf"), True, "0"])
def test_scores_must_be_finite_numeric_not_bool(score):
    invalid = row()
    invalid["candidate_scores"][0] = score
    with pytest.raises(ValueError, match="numeric"):
        probe.transform_pair(invalid, row())


def test_no_new_candidates_or_normalization_for_native_generation():
    matched = row()
    matched.update(
        candidates=[],
        candidate_scores=None,
        prediction="  Keep CASE and spacing.  ",
        answer_mode="generation",
        max_new_tokens=96,
    )
    donor = {**matched, "prediction": "different wrong-image text"}
    transformed, detail = probe.transform_pair(matched, donor)
    assert transformed == matched and detail["has_candidates"] is False
    assert detail["prediction_changed"] is False
    bad = row()
    bad["answer_mode"] = "generation"
    with pytest.raises(ValueError, match="Open generation"):
        probe.transform_pair(bad, bad)


def test_first_original_candidate_wins_exact_tie_without_epsilon_search():
    transformed, detail = probe.transform_pair(row(), row())
    assert transformed["candidate_scores"] == [0.0, 0.0]
    assert transformed["prediction"] == "yes"
    assert detail["difference_top_tie_count"] == 2
    assert detail["difference_top_margin"] == 0


def test_candidate_independent_score_offset_does_not_change_difference_winner():
    donor = row(scores=[-1.5, -5.0])
    first, _ = probe.transform_pair(row(), donor)
    shifted = row(scores=[v + 7 for v in donor["candidate_scores"]])
    second, _ = probe.transform_pair(row(), shifted)
    assert first["prediction"] == second["prediction"]


def test_complete_cohort_order_and_uniqueness_mandatory():
    values = [row("a"), row("b")]
    for left, right in [
        (values[:1], values),
        (values, list(reversed(values))),
        ([values[0], values[0]], values),
    ]:
        with pytest.raises(ValueError):
            probe.transform_cohort(left, right, expected_count=2)
    outputs, details = probe.transform_cohort(values, values, expected_count=2)
    assert set(outputs) == set(probe.VARIANTS)
    assert [r["sample_id"] for r in outputs["matched_minus_donor"]] == ["a", "b"]
    assert probe.public_summary(details)["candidate_request_count"] == 2


def test_engineering_screen_is_fixed_and_not_automatic_promotion():
    difference = {
        "macro_dataset_task": 0.001,
        "answer_mode": {"short": 0.0, "generation": 0.0, "numeric": -0.02},
        "dataset": {"fixture": -0.03},
    }
    result = probe.diagnostic_screen(difference)
    assert result["favorable_diagnostic_signal"] is True
    assert result["automatic_promotion"] is False and result["automatic_training"] is False
    difference["answer_mode"]["short"] = -0.0001
    assert probe.diagnostic_screen(difference)["favorable_diagnostic_signal"] is False


def public_fixture():
    values = [row(str(index)) for index in range(332)]
    outputs, details = probe.transform_cohort(values, values, expected_count=332)
    return (
        {case: copy.deepcopy(outputs) for case in runner.source.CASES},
        {case: copy.deepcopy(details) for case in runner.source.CASES},
    )


def test_all_four_public_outputs_required_before_reference_access(tmp_path):
    cases, details = public_fixture()
    with pytest.raises(FileNotFoundError):
        runner.read_references_after_barrier(tmp_path, {}, {}, {})
    barrier = runner.write_public_barrier(tmp_path, cases, details, "fixed-sha")
    assert len(barrier["artifacts_sha256"]) == 6
    assert (tmp_path / "public_output_barrier.json").exists()
    for path in tmp_path.glob("*_public.jsonl"):
        values = [json.loads(line) for line in path.read_text().splitlines()]
        assert len(values) == 332 and all("reference" not in r for r in values)
    with pytest.raises(FileExistsError):
        runner.write_public_barrier(tmp_path, cases, details, "fixed-sha")


def test_public_barrier_rejects_reference_and_incomplete_cases(tmp_path):
    cases, details = public_fixture()
    with pytest.raises(ValueError, match="Both fixed cases"):
        runner.write_public_barrier(tmp_path, {"parent": cases["parent"]}, details, "sha")
    cases["parent"]["matched"][0]["reference"] = "forbidden"
    with pytest.raises(ValueError, match="reference-free"):
        runner.write_public_barrier(tmp_path, cases, details, "sha")
    assert not (tmp_path / "public_output_barrier.json").exists()


def test_wrong_config_hash_and_gpu_visibility_rejected_before_work(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text("{}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(PermissionError, match="CPU-only"):
        runner.load_registration(path, "invalid")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(ValueError):
        runner.load_registration(path, "invalid")


def test_alpha_cannot_be_replaced_by_float_or_bool(tmp_path, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config = {
        "status": "TRAIN_CANDIDATE_VISUAL_DEBIAS_REGISTERED",
        "sample_count": 332,
        "cases": runner.source.CASES,
        "variants": probe.VARIANTS,
        "formula": "matched_score - donor_score",
        "donor_condition": runner.source.CONDITIONS[1],
        "tie_break": "first_original_candidate_index",
        "automatic_promotion": False,
        "automatic_training": False,
        **runner.ZERO_WORK,
    }
    path = tmp_path / "config.json"
    for alpha in (1.0, True, 0.5):
        path.write_text(json.dumps({**config, "alpha": alpha}))
        with pytest.raises(ValueError, match="alpha"):
            runner.load_registration(path, runner.sha256(path))


def test_subtraction_overflow_rejected_instead_of_selecting_infinite_winner():
    with pytest.raises(ValueError, match="numeric"):
        probe.transform_pair(row(scores=[1e308, 0.0]), row(scores=[-1e308, -1.0]))


def test_saved_public_output_drift_blocks_reference_read(tmp_path):
    cases, details = public_fixture()
    barrier = runner.write_public_barrier(tmp_path, cases, details, "fixed-sha")
    artifact = tmp_path / next(iter(barrier["artifacts_sha256"]))
    with artifact.open("a") as stream:
        stream.write("\n")
    with pytest.raises(ValueError):
        runner.read_references_after_barrier(tmp_path, barrier, {}, {})
