from __future__ import annotations

from scripts import evaluate_w35_accum32_horizon128_three_eighths_outputs_gpu5_v1 as runner


def test_registration_template_changes_only_followup_surface() -> None:
    config = runner.registration_template()
    assert config["status"] == "W35_ACCUM32_HORIZON128_THREE_EIGHTHS_DELTA_OUTPUTS_REGISTERED"
    assert config["gpu_uuid"] == runner.source_gpu5.GPU_UUID
    assert config["decoder_variant"] == "aligned_native"
    assert config["sample_count"] == 332
    assert config["sample_request_budget"] == 664
    assert config["parameter_updates"] == 0
    assert config["development_forwards"] == 0
    assert config["test_forwards"] == 0
    assert [case["name"] for case in config["cases"]] == ["parent", runner.contract.CASE]


def test_registered_half_checkpoint_matches_proposal_identity() -> None:
    config = runner.registration_template()
    assert config["cases"][1]["checkpoint"] == config["half_checkpoint"]
    assert config["cases"][1]["delta_scale"] == 0.375
