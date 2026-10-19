import json

import pytest

from scripts.analyze_w35_generation_weight_failure_v1 import training_diagnosis


def training_row(step, mode="generation"):
    roles = ("bridge", "lora", "residual")
    return {
        "step": step,
        "clip_applied": True,
        "samples": [{"sample_id": f"{step}-{index}", "answer_mode": mode} for index in range(32)],
        "role_gradient_norms_before_clip": {
            "bridge": 2.0, "lora": 3.0, "residual": 0.1
        },
        "actual_parameter_update": {
            role: {"delta_l2": 0.01, "relative_delta": 0.001 * (index + 1)}
            for index, role in enumerate(roles)
        },
    }


def test_training_diagnosis_recomputes_budget_and_role_order(tmp_path):
    path = tmp_path / "training.jsonl"
    path.write_text("".join(json.dumps(training_row(step)) + "\n" for step in range(1, 5)))
    result = training_diagnosis(path)
    assert result["updates"] == 4
    assert result["sample_exposures"] == 128
    assert result["dominant_gradient_roles"] == ["lora", "bridge"]
    assert result["largest_relative_update_role"] == "residual"


def test_training_diagnosis_rejects_unclipped_or_incomplete_run(tmp_path):
    rows = [training_row(step) for step in range(1, 5)]
    rows[2]["clip_applied"] = False
    path = tmp_path / "training.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    with pytest.raises(ValueError, match="clipping"):
        training_diagnosis(path)
