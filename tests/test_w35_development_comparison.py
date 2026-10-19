import json

import pytest

from scripts import aggregate_w35_development_comparison as reporting
from scripts.aggregate_w35_development_comparison import (
    COUNTS,
    MODELS,
    digest,
    render_markdown,
    require_aligned,
    require_candidate_decisions,
    result_after_completion,
)


def row(sample_id="sample"):
    return {
        "sample_id": sample_id, "dataset": "EarthVQA", "task_category": "spatial_relation",
        "answer_mode": "short", "reference": "left", "options": [], "valid_letters": [],
        "prompt_sha256": "h", "max_new_tokens": 32,
    }


def test_complete_unique_aligned_references_are_required():
    expected = [row("a"), row("b")]
    require_aligned(expected, expected)
    for invalid in ([row("a")], [row("a"), row("a")], [row("b"), row("a")],
                    [row("a"), {**row("b"), "reference": "changed"}]):
        with pytest.raises(ValueError):
            require_aligned(invalid, expected)


def test_candidate_decoder_is_recomputed_without_reference_or_prior_selection():
    frozen = {**row(), "candidate_group": "EarthVQA::8::short",
              "train_candidates": ["left", "right"], "prediction": "left"}
    observed = {**frozen, "prediction": "right", "candidate_scores": [-2.0, -1.0]}
    require_candidate_decisions([observed], [frozen])
    for invalid in ({**observed, "prediction": "left"},
                    {**observed, "candidate_scores": [float("nan"), -1.0]},
                    {**observed, "train_candidates": ["left", "other"]}):
        with pytest.raises(ValueError):
            require_candidate_decisions([invalid], [frozen])


def test_result_is_not_accepted_without_completion_and_exact_content_hash(tmp_path):
    identity = {"config_sha256": "fixed", "model_id": "fixture"}
    kwargs = {"status": "completed", "identity": identity, "count": 1}
    with pytest.raises(FileNotFoundError):
        result_after_completion(tmp_path, **kwargs)
    result = {"status": "completed", "identity": identity, "sample_count": 1,
              "parameter_updates": 0, "test_forwards": 0, "reference_passed_to_model": False}
    path = tmp_path / "result.json"
    path.write_text(json.dumps(result))
    completion = {"status": "completed", "identity": identity, "sample_count": 1,
                  "parameter_updates": 0, "test_forwards": 0, "result_sha256": digest(path)}
    (tmp_path / "completion.json").write_text(json.dumps(completion))
    assert result_after_completion(tmp_path, **kwargs) == result
    path.write_text(json.dumps({**result, "sample_count": 2}))
    with pytest.raises(ValueError):
        result_after_completion(tmp_path, **kwargs)


def test_markdown_separates_full_modality_and_does_not_claim_test_or_equal_budget():
    metric = {"overall": {"per_sample": [{}]}, "primary": {
        "macro_dataset_task": 0.5, "answer_mode": {"generation": 0.4, "short": 0.3},
        "dataset": dict.fromkeys(COUNTS, 0.5),
    }, "by_dataset": {dataset: {"per_sample": [{}]} for dataset in COUNTS}}
    metrics = dict.fromkeys(("agrimoe", *MODELS), metric)
    comparisons = {name: {"paired_macro_dataset_task_bootstrap": {
        "difference": 0.01, "ci95_lower": -0.01, "ci95_upper": 0.03
    }} for name in MODELS}
    text = render_markdown(metrics, metric, comparisons, {"minimum_short_task_correct": False})
    assert "RGB-common" in text and "Full-modality" in text
    assert "不填零" in text and "不属于同训练预算 Track B" in text
    assert "不授权正式 Test" in text and "minimum_short_task_correct" in text
    assert "W36 不参与任何输出选择" in text


def test_render_accepts_the_actual_shared_scorer_schema():
    from scripts.evaluate_uft_r2s_w24_development_answer_modes import grouped_metrics

    rows = [{**row(f"{dataset}-{mode}"), "dataset": dataset, "answer_mode": mode,
             "prediction": "left"}
            for dataset in COUNTS for mode in ("generation", "short")]
    metric = grouped_metrics(rows)
    metrics = dict.fromkeys(("agrimoe", *MODELS), metric)
    comparisons = {name: {"paired_macro_dataset_task_bootstrap": {
        "difference": 0.0, "ci95_lower": 0.0, "ci95_upper": 0.0
    }} for name in MODELS}
    text = render_markdown(metrics, metric, comparisons, {"gate": True})
    assert "Full-modality" in text and "| CDDM | 2 |" in text


def test_wait_tracks_process_identity_not_stale_state_files(monkeypatch):
    ticks = iter(["original", "original", "reused"])
    sleeps = []
    monkeypatch.setattr(reporting, "process_start_ticks", lambda pid: next(ticks))
    monkeypatch.setattr(reporting.time, "sleep", sleeps.append)
    reporting.wait_for_queue(123, "original")
    assert sleeps == [30, 30]
