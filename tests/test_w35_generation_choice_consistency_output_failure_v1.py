import json

import pytest

from scripts import diagnose_w35_generation_choice_consistency_output_failure_v1 as diagnosis


def simple_normalize(value: str) -> str:
    return " ".join(value.lower().replace(".", "").split())


def test_change_class_separates_case_format_boundary_and_content():
    assert diagnosis.change_class("Same", "Same", simple_normalize) == "exact_same"
    assert diagnosis.change_class("Leaf", "leaf", simple_normalize) == "case_only"
    assert diagnosis.change_class("Leaf.", "Leaf", simple_normalize) == "normalization_only"
    assert (
        diagnosis.change_class("healthy leaf", "healthy leaf today", simple_normalize)
        == "termination_boundary_proxy"
    )
    assert (
        diagnosis.change_class("healthy leaf", "diseased leaf", simple_normalize)
        == "content_divergence"
    )


def test_teacher_forced_decomposition_separates_content_and_eos():
    common = {
        "sample_id": "sample",
        "answer_mode": "generation",
        "dataset": "D",
        "task_category": "T",
        "content_tokens": 3,
        "original_content_tokens": 3,
        "first_token_ce": 1.0,
    }
    before_row = {**common, "gold_ce": 1.0, "content_ce": 1.0, "eos_ce": 1.0}
    after_row = {
        **common,
        "gold_ce": 1.025,
        "content_ce": 0.9,
        "eos_ce": 1.4,
        "first_token_ce": 1.2,
    }
    before = {"count": 332, "rows": [before_row] * 178 + [_other(i) for i in range(154)]}
    after = {"count": 332, "rows": [after_row] * 178 + [_other(i) for i in range(154)]}
    result = diagnosis.teacher_forced_decomposition(before, after)
    assert result["mean_gold_ce_delta"] == pytest.approx(0.025)
    assert result["mean_content_contribution"] == pytest.approx(-0.075)
    assert result["mean_eos_contribution"] == pytest.approx(0.1)
    assert result["mean_first_token_ce_delta"] == pytest.approx(0.2)


def _other(index: int) -> dict:
    return {
        "sample_id": f"other-{index}",
        "answer_mode": "short",
        "dataset": "D",
        "task_category": "T",
    }


def test_consistency_strength_reports_observed_objective_ratio():
    counts = [
        {"generation": 14, "short": 12, "choice": 2, "numeric": 3, "numeric_range": 1},
        {"generation": 16, "short": 9, "choice": 3, "numeric": 2, "numeric_range": 2},
        {"generation": 14, "short": 13, "choice": 2, "numeric": 2, "numeric_range": 1},
        {"generation": 15, "short": 10, "choice": 3, "numeric": 3, "numeric_range": 1},
    ]
    steps = []
    for step, modes in enumerate(counts, 1):
        samples = []
        for mode, count in modes.items():
            for _ in range(count):
                sample = {"answer_mode": mode}
                if mode == "generation":
                    sample.update(
                        parent_consistency_weight=1.0,
                        parent_token_kl=0.02,
                        parent_consistency_contribution=0.02,
                        optimized_total_before_consistency=1.0,
                    )
                samples.append(sample)
        steps.append(
            {
                "step": step,
                "samples": samples,
                "clip_applied": True,
                "total_grad_norm_before_clip": 2.0,
            }
        )
    result = diagnosis.consistency_strength(steps)
    assert result["generation_consistency_exposures"] == 59
    assert result["consistency_to_pre_objective_ratio"] == pytest.approx(0.02)


def test_validate_prediction_pair_rejects_reference_in_raw():
    raw = [_prediction(i) for i in range(332)]
    scored = [{**row, "reference": "leaf"} for row in raw]
    diagnosis.validate_prediction_pair(raw, scored, "fixture")
    raw[0]["reference"] = "leak"
    with pytest.raises(ValueError, match="raw leakage"):
        diagnosis.validate_prediction_pair(raw, scored, "fixture")


def test_reused_output_boundary_does_not_claim_zero_model_forwards():
    counters = {
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
        "sample_requests": 332,
    }
    diagnosis.validate_zero_counters(
        counters,
        diagnosis.REUSED_OUTPUT_ZERO,
        "fixture",
    )
    counters["development_forwards"] = 1
    with pytest.raises(ValueError, match="fixture: development_forwards"):
        diagnosis.validate_zero_counters(
            counters,
            diagnosis.REUSED_OUTPUT_ZERO,
            "fixture",
        )


def _prediction(index: int) -> dict:
    return {
        "sample_id": f"sample-{index}",
        "dataset": "D",
        "task_category": "T",
        "answer_mode": "generation",
        "prediction": "leaf",
    }


def test_publish_refuses_to_overwrite_and_hashes_outputs(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"x": 1}))
    inputs = diagnosis.Inputs()
    inputs.bind({"path": str(source), "sha256": diagnosis.sha256(source)})
    output = tmp_path / "out"
    analysis = {
        "status": "FIXTURE",
        "failed_gate": {
            "parent_macro_dataset_task": 0.4,
            "candidate_macro_dataset_task": 0.5,
            "macro_dataset_task_delta": 0.1,
            "parent_generation_token_f1": 0.5,
            "candidate_generation_token_f1": 0.49,
            "generation_token_f1_delta": -0.01,
            "parent_short_task_correct": 0.3,
            "candidate_short_task_correct": 0.4,
            "short_task_correct_delta": 0.1,
        },
        "generation_output": {
            "count": 1,
            "changed": 1,
            "better": 0,
            "equal": 0,
            "worse": 1,
            "change_classes": {"content_divergence": 1},
            "parent_token_f1": 0.5,
            "candidate_token_f1": 0.49,
            "mean_token_f1_delta": -0.01,
            "mean_rouge_l_delta": -0.01,
            "mean_normalized_token_delta": 0.0,
            "parent_reference_overlap": 1,
            "candidate_reference_overlap": 0,
            "by_dataset_task": {},
        },
        "teacher_forced_generation": {
            "mean_gold_ce_delta": -0.01,
            "mean_content_contribution": -0.02,
            "mean_eos_contribution": 0.01,
            "mean_first_token_ce_delta": 0.01,
            "gold_ce_better": 1,
            "gold_ce_equal": 0,
            "gold_ce_worse": 0,
        },
        "training_consistency_strength": {
            "generation_consistency_exposures": 1,
            "generation_consistency_weight": 1.0,
            "mean_parent_token_kl": 0.01,
            "consistency_to_pre_objective_ratio": 0.01,
        },
    }
    diagnosis.publish(output, analysis, inputs)
    completion = json.loads((output / "completion.json").read_text())
    assert completion["analysis_sha256"] == diagnosis.sha256(output / "analysis.json")
    assert completion["report_sha256"] == diagnosis.sha256(output / "report.md")
    assert completion["development_forwards"] == completion["test_forwards"] == 0
    with pytest.raises(FileExistsError):
        diagnosis.publish(output, analysis, inputs)
