from __future__ import annotations

import pytest

from scripts.prepare_qwen25_vl7b_rgb_scale3072_protocol import (
    SCALE_ARMS,
    validate_c1_development_report,
)


def report() -> dict:
    return {
        "status": "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_NO_SPARSE_CANDIDATE",
        "sample_count": 4_867,
        "protocol": {"sha256": "protocol-sha"},
        "arms": {
            "b1_warm_moe": {
                "metrics": {
                    "sample_count": 4_867,
                    "primary": {"macro_dataset_task": 0.22},
                }
            }
        },
        "policy_audit": {
            "parameter_updates": 0,
            "test_forwards": 0,
            "test_for_model_selection": False,
        },
    }


def test_c1_report_validator_accepts_complete_development_only_result() -> None:
    assert validate_c1_development_report(
        report(), protocol_sha256="protocol-sha"
    ) == pytest.approx(0.22)


def test_scale_arms_form_equal_exposure_gate_control() -> None:
    assert SCALE_ARMS == ("b1_warm_moe", "b2_warm_moe_gate")


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("root", "sample_count", 4_866),
        ("protocol", "sha256", "wrong"),
        ("policy_audit", "parameter_updates", 1),
        ("policy_audit", "test_forwards", 1),
        ("policy_audit", "test_for_model_selection", True),
    ],
)
def test_c1_report_validator_rejects_incomplete_or_test_touched_result(
    section: str, key: str, value: object
) -> None:
    value_report = report()
    if section == "root":
        value_report[key] = value
    else:
        value_report[section][key] = value
    with pytest.raises(ValueError, match="Development-only"):
        validate_c1_development_report(
            value_report, protocol_sha256="protocol-sha"
        )
