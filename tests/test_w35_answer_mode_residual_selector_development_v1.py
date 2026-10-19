from __future__ import annotations

import copy
import json

import pytest

from scripts.evaluate_w35_answer_mode_residual_selector_development_v1 import (
    FINAL_SELECTION,
    GATES,
    compose_routes,
    create_output_barrier,
    development_gate_checks,
    final_selection_checks,
    load_route_progress,
    route_positions,
    validate_config,
)


def _plan(sample_id: str, mode: str) -> dict:
    return {
        "sample_id": sample_id,
        "dataset": "dataset",
        "task_category": "task",
        "task_id": 1,
        "answer_mode": mode,
        "question": "public question",
        "options": [],
        "valid_letters": [],
        "max_new_tokens": 8,
        "candidates": {"aligned_native": []},
    }


def _row(plan: dict, prediction: str) -> dict:
    return {
        **{key: value for key, value in plan.items() if key not in {"question", "candidates"}},
        "prediction": prediction,
        "candidates": [],
        "candidate_scores": None,
        "decoder_variant": "aligned_native",
    }


class _Source:
    @staticmethod
    def validate_prediction(row, plan):
        assert row["decoder_variant"] == "aligned_native"
        assert plan["answer_mode"] in {"generation", "short"}


def _config() -> dict:
    return {
        "schema_version": 1,
        "status": "AGRIMOE_ANSWER_MODE_RESIDUAL_DEVELOPMENT_PREREGISTERED",
        "scope": "Complete 4,867-row Development; no Test or parameter updates",
        "external_model_name": "AgriMoE",
        "sample_count": 4867,
        "batch_size": 1,
        "seed": 7,
        "routing_input": "predeclared_answer_mode_from_public_prompt_contract",
        "generation_delta_scale": 0.0,
        "non_generation_delta_scale": 1.0,
        "decoder_variant": "aligned_native",
        "reference_passed_to_model": False,
        "input_concepts": "unavailable",
        "parameter_updates": 0,
        "test_forwards": 0,
        "formal_test_authorized": False,
        "automatic_promotion": False,
        "gpu_uuid": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
        "development_high_level_request_budget": 4867,
        "gates": GATES,
        "final_selection_policy": FINAL_SELECTION,
        "source_output_config": {
            "path": "source",
            "sha256": "51a663bbd6f5234aa2a12043c0a1eb8a7d7e0be97ee1a4c0f4b5a484096e178a",
        },
    }


def test_config_freezes_router_gate_and_test_boundary() -> None:
    config = _config()
    validate_config(config)
    for key, value in (
        ("sample_count", 100),
        ("generation_delta_scale", 1.0),
        ("reference_passed_to_model", True),
        ("test_forwards", 1),
        ("gates", {**GATES, "minimum_macro_dataset_task": 0.1}),
    ):
        changed = copy.deepcopy(config)
        changed[key] = value
        with pytest.raises(ValueError):
            validate_config(changed)


def test_routes_are_fixed_by_answer_mode() -> None:
    plans = [_plan("g", "generation"), _plan("s", "short")]
    assert route_positions(plans) == {"parent": [0], "residual": [1]}


def test_progress_and_composition_preserve_public_order(tmp_path, monkeypatch) -> None:
    plans = [_plan(str(index), "generation" if index % 2 == 0 else "short") for index in range(4)]
    parent = [_row(plans[index], "parent") for index in (0, 2)]
    residual = [_row(plans[index], "residual") for index in (1, 3)]
    path = tmp_path / "parent.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in parent))
    assert load_route_progress(path, [0, 2], plans, _Source) == parent
    monkeypatch.setattr(
        "scripts.evaluate_w35_answer_mode_residual_selector_development_v1.SAMPLE_COUNT", 4
    )
    rows = compose_routes(parent, residual, plans, _Source)
    assert [row["sample_id"] for row in rows] == ["0", "1", "2", "3"]
    assert [row["prediction"] for row in rows] == [
        "parent",
        "residual",
        "parent",
        "residual",
    ]


def test_progress_rejects_reference_leak(tmp_path) -> None:
    plan = _plan("g", "generation")
    path = tmp_path / "rows.jsonl"
    path.write_text(json.dumps({**_row(plan, "x"), "reference": "gold"}) + "\n")
    with pytest.raises(ValueError, match="Reference-free"):
        load_route_progress(path, [0], [plan], _Source)


def test_output_barrier_contains_only_raw_hash(tmp_path, monkeypatch) -> None:
    plans = [_plan("g", "generation"), _plan("s", "short")]
    rows = [_row(plan, "prediction") for plan in plans]
    monkeypatch.setattr(
        "scripts.evaluate_w35_answer_mode_residual_selector_development_v1.SAMPLE_COUNT", 2
    )
    barrier = create_output_barrier(tmp_path, rows, plans, _Source, "f" * 64)
    assert barrier["status"] == "ALL_4867_OUTPUTS_SAVED_BEFORE_REFERENCE_SCORING"
    assert "reference" not in (tmp_path / "selector_raw.jsonl").read_text()


def _primary(macro: float, generation: float, short: float) -> dict:
    return {
        "macro_dataset_task": macro,
        "answer_mode": {
            "generation": generation,
            "short": short,
            "choice": 0.5,
            "numeric": 0.5,
            "numeric_range": 0.5,
        },
        "dataset": {"dataset": 0.5},
    }


def test_gate_and_final_selection_are_separate() -> None:
    control = _primary(0.4, 0.42, 0.4)
    candidate = _primary(0.5, 0.51, 0.4)
    checks = development_gate_checks(candidate, control, sample_count=4867)
    assert all(checks.values())
    frozen = _primary(0.49, 0.50, 0.4)
    assert all(final_selection_checks(candidate, frozen, True).values())
    assert not all(final_selection_checks(candidate, frozen, False).values())
