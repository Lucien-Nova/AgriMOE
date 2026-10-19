import copy
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import (
    evaluate_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_outputs_v1 as runner,
)


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def test_template_is_read_only_and_registers_exactly_two_cases(capsys):
    runner.main(["--print-registration-template"])
    config = json.loads(capsys.readouterr().out)
    assert config["status"] == (
        "W35_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_OUTPUTS_REGISTERED"
    )
    assert config["case_count"] == 2
    assert config["sample_request_budget"] == 332
    assert config["paired_prediction_row_count"] == 664
    assert config["inherited_prediction_count"] == 332
    assert [case["name"] for case in config["cases"]] == [
        "parent",
        "accumulation_32_horizon128_generation4_choice1_consistency_exposure_0064",
    ]
    assert config["output_review_policy"]["ce_eligibility"] == (
        "generation4_choice1_consistency_single_arm_audited_ce_best_only"
    )


@pytest.mark.parametrize("mode,visible", [("cpu", "0"), ("gpu", ""), ("gpu", "2")])
def test_visibility_rejected_before_artifact_reads(mode, visible, monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", visible)
    with pytest.raises((ValueError, PermissionError)):
        runner.load_registration(Path("/absent"), "f" * 64, mode)


def test_manifest_checks_every_hash_and_duplicate(tmp_path):
    paths = [tmp_path / f"artifact-{index}" for index in range(2)]
    for path in paths:
        path.write_text(path.name)
    manifest = {
        "status": (
            "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_GPU5_TERMINAL_AUDIT_PASS"
        ),
        "consumed_artifacts": [runner.binding(path) for path in paths],
    }
    assert len(runner.verify_input_manifest(manifest)) == 2
    manifest["consumed_artifacts"].append(manifest["consumed_artifacts"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        runner.verify_input_manifest(manifest)


def completed_identities():
    launch = {
        "screen": "agrimoe_gen4_choice1_gpu5_v1",
        "config": runner.terminal.TRAIN_CONFIG,
        "config_sha256": runner.terminal.TRAIN_CONFIG_SHA,
        "runner": ("scripts/run_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_v1.py"),
        "gpu_uuid": runner.FIXED["gpu_uuid"],
        "mode": "gpu",
        "background_log": (
            "logs/w35_accum32_horizon128_generation4_choice1_consistency_gpu5_20260914_v1/gpu_run.log"
        ),
        "parameter_updates_before_launch": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    completion = {
        "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_COMPLETED",
        "config_sha256": runner.terminal.TRAIN_CONFIG_SHA,
        "development_forwards": 0,
        "test_forwards": 0,
        "optimizer_updates": 4,
    }
    terminal_completion = {
        "status": (
            "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_GPU5_TERMINAL_AUDIT_PASS"
        ),
        "automatic_promotion": False,
        "new_model_forwards": 0,
        "parameter_updates": 0,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    return launch, completion, terminal_completion


def test_pidless_launch_requires_both_completed_publications():
    values = completed_identities()
    runner.verify_completed_training_identity(*values)
    for index, key in ((0, "gpu_uuid"), (1, "optimizer_updates"), (2, "status")):
        changed = copy.deepcopy(values)
        changed[index][key] = "drift"
        with pytest.raises((TypeError, ValueError)):
            runner.verify_completed_training_identity(*changed)


def test_resource_wrapper_checks_each_prediction(monkeypatch):
    events = []
    result = ({"prediction": "x"}, {"generation_calls": 1})
    monkeypatch.setattr(
        runner.training_runner,
        "ensure_gpu",
        lambda config, starting: events.append((config, starting)),
    )
    visual = SimpleNamespace(predict_aligned_native=lambda *args, **kwargs: result)
    wrapped = runner.ResourceCheckedVisual(visual, {"resource": "bound"})
    assert wrapped.predict_aligned_native("model", "batch", "plan") is result
    assert events == [({"resource": "bound"}, False)]


def test_raw_output_barrier_rejects_reference_or_incomplete_case(tmp_path, monkeypatch):
    plans = [
        {"sample_id": str(index), "question": "public", "candidates": {"aligned_native": []}}
        for index in range(332)
    ]
    rows = [
        {
            "sample_id": str(index),
            "prediction": "output",
            "candidates": [],
            "candidate_scores": None,
            "decoder_variant": "aligned_native",
        }
        for index in range(332)
    ]
    cases = [{"name": "parent"}, {"name": "candidate"}]
    reg = SimpleNamespace(cases=cases, digest="f" * 64)
    prepared = {"plans": plans, "records": []}
    raw = {case["name"]: copy.deepcopy(rows) for case in cases}
    (tmp_path / "gpu").mkdir()
    for name, values in raw.items():
        (tmp_path / "gpu" / f"{name}_raw.jsonl").write_text(
            "".join(json.dumps(row) + "\n" for row in values)
        )
    monkeypatch.setattr(runner.shared, "attach_references", lambda *args: "attached")
    assert runner.output_barrier(tmp_path, raw, reg, prepared) == "attached"
    raw["candidate"][0]["reference"] = "forbidden"
    with pytest.raises(ValueError):
        runner.output_barrier(tmp_path, raw, reg, prepared)


def test_parent_materialization_is_reference_free_and_uses_no_request(tmp_path):
    plans = [
        {"sample_id": str(index), "question": "public", "candidates": {"aligned_native": []}}
        for index in range(332)
    ]
    rows = [
        {
            "sample_id": str(index),
            "prediction": "output",
            "candidates": [],
            "candidate_scores": None,
            "decoder_variant": "aligned_native",
        }
        for index in range(332)
    ]
    audit = runner.materialize_inherited_parent(tmp_path, rows, plans)
    assert audit["new_prediction_requests"] == 0
    assert audit["inherited_predictions"] == 332
    assert audit["high_level_calls"] == {
        "generation_calls": 0,
        "candidate_score_calls": 0,
    }
    assert "reference" not in (tmp_path / "parent_raw.jsonl").read_text()


def test_gpu_requires_bound_cpu_audit_and_fresh_output(tmp_path, monkeypatch):
    monkeypatch.setattr(runner, "ROOT", tmp_path)
    reg = SimpleNamespace(config={"output": "out"})
    prepared = {"cpu": {"config_sha256": "bound"}}
    out = tmp_path / "out"
    out.mkdir()
    runner.write_json(out / "cpu_audit.json", prepared["cpu"])
    digest = runner.sha256(out / "cpu_audit.json")
    runner.verify_cpu(reg, prepared, digest)
    with pytest.raises(ValueError):
        runner.verify_cpu(reg, prepared, None)
    (out / "gpu").mkdir()
    with pytest.raises(FileExistsError):
        runner.verify_cpu(reg, prepared, digest)
