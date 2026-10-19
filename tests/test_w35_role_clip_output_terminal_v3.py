"""CPU-only V3 registration plumbing tests."""

from scripts import audit_w35_role_clip_outputs_v3 as repair


def test_registration_keeps_original_and_v2_evidence_separate():
    config = repair.registration_template()
    assert config["source_registration"] == repair.v2.V1_REGISTRATION
    assert config["v2_registration"] == repair.V2_REGISTRATION
    assert config["source_registration"] != config["v2_registration"]
    assert config["repairs"] == [
        "json_integer_exposure_keys_only",
        "pass_original_full_config_to_v1_audit",
    ]
    assert not config["automatic_promotion"] and not config["automatic_training"]
    assert all(config[key] == 0 for key in repair.v1.ZERO)


def test_v2_inputs_preserves_pair_key_canonicalization(tmp_path):
    path = tmp_path / "analysis.json"
    path.write_text('{"pairs":{"64":{},"128":{},"192":{}}}')
    old_root = repair.v2.ROOT
    old_output = repair.v1.runner.OUTPUT
    try:
        repair.v2.ROOT = tmp_path
        repair.v1.runner.OUTPUT = "."
        value = repair.v2.Inputs().json(path)
    finally:
        repair.v2.ROOT = old_root
        repair.v1.runner.OUTPUT = old_output
    assert set(value["pairs"]) == {64, 128, 192}
