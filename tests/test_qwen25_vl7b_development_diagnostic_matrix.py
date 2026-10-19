from __future__ import annotations

import pytest

from scripts.summarize_qwen25_vl7b_development_diagnostics import (
    build_summary,
    validate_report,
)


def arm(score: float, *, routing: bool = True) -> dict:
    return {
        "metrics": {
            "primary": {
                "macro_dataset_task": score,
                "answer_mode": {"generation": score + 0.01, "short": score - 0.01},
            }
        },
        "routing": (
            {"task_expert_mutual_information": 0.02} if routing else None
        ),
        "visual_dependence": {
            "macro_dataset_task_drop": 0.03,
            "prediction_change_fraction": 0.5,
        },
    }


def report(arms: dict, *, selected: str | None = None) -> dict:
    return {
        "sample_count": 4_867,
        "arms": arms,
        "selected_candidate": selected,
        "policy_audit": {
            "partition": "development",
            "parameter_updates": 0,
            "test_forwards": 0,
            "test_for_model_selection": False,
        },
    }


def inputs(selected: str | None = None) -> tuple[dict, dict, dict, dict]:
    base = report(
        {"b0_dense_continue": arm(0.20), "b1_warm_moe": arm(0.19)}
    )
    c1 = report(
        {"b0_dense_continue": arm(0.20), "b1_warm_moe": arm(0.24)}
    )
    native = report(
        {
            "a0_native": arm(0.18, routing=False),
            "a1_dense_bridge": arm(0.22),
        }
    )
    scale = report(
        {"b1_warm_moe": arm(0.50), "b2_warm_moe_gate": arm(0.51)},
        selected=selected,
    )
    return base, c1, native, scale


def test_complete_selected_scale_candidate_authorizes_only_multimodal_next_stage() -> None:
    summary = build_summary(*inputs(selected="b2_warm_moe_gate"))
    assert summary["multimodal_extension_authorized"] is True
    assert summary["next_stage"] == "MSI_HSI_PAIRED_TRAIN_ONLY_EXTENSION"
    assert summary["policy_audit"]["test_forwards"] == 0
    assert summary["causal_differences"]["dense_bridge_minus_native"] == pytest.approx(
        0.04
    )
    assert summary["causal_differences"][
        "answer_mode_repair_c1_minus_initial_moe"
    ] == pytest.approx(0.05)


def test_no_scale_candidate_returns_to_rgb_without_authorizing_test() -> None:
    summary = build_summary(*inputs(selected=None))
    assert summary["status"] == "QWEN25_VL7B_RGB_NO_DELIVERY_CANDIDATE"
    assert summary["multimodal_extension_authorized"] is False
    assert summary["next_stage"] == "RETURN_TO_RGB_TRAIN_ONLY_TUNING"
    assert summary["policy_audit"]["test_forwards"] == 0


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("sample_count", 4_866),
        ("partition", "test"),
        ("parameter_updates", 1),
        ("test_forwards", 1),
        ("test_for_model_selection", True),
    ],
)
def test_report_validation_rejects_incomplete_or_test_contaminated_inputs(
    field: str, value: object
) -> None:
    value_report = report({"a": arm(0.2)})
    if field == "sample_count":
        value_report[field] = value
    else:
        value_report["policy_audit"][field] = value
    with pytest.raises(ValueError, match="Development-only"):
        validate_report(value_report, label="bad", expected_arms={"a"})


def test_invalid_selected_candidate_is_rejected() -> None:
    with pytest.raises(ValueError, match="selected candidate"):
        build_summary(*inputs(selected="unknown"))
