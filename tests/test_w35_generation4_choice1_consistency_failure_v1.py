import copy
import json

import pytest

from scripts import diagnose_w35_generation4_choice1_consistency_failure_v1 as diagnosis


def sample(mode, index):
    weight = diagnosis.CONSISTENCY_WEIGHTS.get(mode, 0.0)
    kl = 0.02 if mode in diagnosis.CONSISTENCY_WEIGHTS else 0.0
    return {
        "sample_id": str(index),
        "answer_mode": mode,
        "parent_token_kl": kl,
        "parent_consistency_weight": weight,
        "parent_consistency_weights": dict(diagnosis.CONSISTENCY_WEIGHTS),
        "parent_consistency_contribution": weight * kl,
        "optimized_total_before_consistency": 1.0,
    }


def training_rows():
    selected_counts = [
        {"short": 12, "generation": 14, "numeric": 3, "choice": 2, "numeric_range": 1},
        {"short": 9, "generation": 16, "numeric": 2, "choice": 3, "numeric_range": 2},
    ]
    rows = []
    index = 0
    for step, counts in enumerate(selected_counts, 1):
        samples = []
        for mode, count in counts.items():
            for _ in range(count):
                samples.append(sample(mode, index))
                index += 1
        rows.append({"step": step, "samples": samples, "clip_applied": True})
    for step in (3, 4):
        rows.append(
            {
                "step": step,
                "samples": [sample("generation", index + offset) for offset in range(32)],
                "clip_applied": True,
            }
        )
        index += 32
    return rows


def test_selected_consistency_strength_uses_only_step2_candidate_exposure():
    result = diagnosis.selected_consistency_strength(training_rows())
    assert result["optimizer_updates"] == 2
    assert result["sample_exposures"] == 64
    assert result["generation_consistency_exposures"] == 30
    assert result["generation_consistency_weight"] == 4.0
    assert result["choice_consistency_weight"] == 1.0
    assert result["consistency_to_pre_objective_ratio"] == pytest.approx(0.08)


@pytest.mark.parametrize(
    "field,value",
    [
        ("parent_consistency_weight", 1.0),
        ("parent_consistency_contribution", 0.02),
        ("parent_consistency_weights", {"generation": 1.0, "choice": 1.0}),
    ],
)
def test_selected_consistency_strength_rejects_weight_drift(field, value):
    rows = training_rows()
    generation = next(
        item for item in rows[0]["samples"] if item["answer_mode"] == "generation"
    )
    generation[field] = value
    with pytest.raises(ValueError):
        diagnosis.selected_consistency_strength(rows)


def paired_rows():
    modes = ["generation"] * 178 + ["short"] * 109 + ["choice"] * 4
    modes += ["numeric"] * 25 + ["numeric_range"] * 16
    parent = []
    candidate = []
    for index, mode in enumerate(modes):
        common = {
            "sample_id": str(index),
            "dataset": "D",
            "task_category": "T",
            "task_id": 0,
            "answer_mode": mode,
            "reference": "reference",
            "options": [],
            "valid_letters": [],
            "max_new_tokens": 8,
        }
        parent.append({**common, "prediction": "parent"})
        candidate.append({**common, "prediction": "candidate"})
    return parent, candidate


def test_mode_selective_composition_routes_without_reference_oracle():
    parent, candidate = paired_rows()
    rows, counts = diagnosis.compose_mode_selective(parent, candidate)
    assert counts == {"parent_generation": 178, "residual": 154}
    assert all(row["prediction"] == "parent" for row in rows[:178])
    assert all(row["prediction"] == "candidate" for row in rows[178:])


def test_mode_selective_composition_rejects_pair_drift():
    parent, candidate = paired_rows()
    changed = copy.deepcopy(candidate)
    changed[0]["answer_mode"] = "short"
    with pytest.raises(ValueError, match="identity"):
        diagnosis.compose_mode_selective(parent, changed)


def test_publish_is_fresh_and_hashes_outputs(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"x": 1}))
    inputs = diagnosis.base.Inputs()
    inputs.bind({"path": str(source), "sha256": diagnosis.base.sha256(source)})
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
        "answer_mode_conditioned_residual_counterfactual": {
            "primary": {
                "macro_dataset_task": 0.51,
                "answer_mode": {"generation": 0.5, "short": 0.4},
            },
            "screen": {"output_screen_pass": True},
        },
    }
    diagnosis.publish(output, analysis, inputs)
    completion = json.loads((output / "completion.json").read_text())
    assert completion["analysis_sha256"] == diagnosis.base.sha256(output / "analysis.json")
    with pytest.raises(FileExistsError):
        diagnosis.publish(output, analysis, inputs)
