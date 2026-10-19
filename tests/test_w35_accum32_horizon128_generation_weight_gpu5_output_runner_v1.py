import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import evaluate_w35_accum32_horizon128_generation_weight_gpu5_outputs_v1 as runner


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")


def test_template_is_read_only_and_registers_exactly_two_cases(capsys):
    runner.main(["--print-registration-template"])
    config = json.loads(capsys.readouterr().out)
    assert config["status"] == "W35_ACCUM32_HORIZON128_GENERATION_WEIGHT_OUTPUTS_REGISTERED"
    assert config["case_count"] == 2
    assert config["sample_request_budget"] == 664
    assert [case["name"] for case in config["cases"]] == [
        "parent",
        "accumulation_32_horizon128_generation_weight_exposure_0128",
    ]
    assert config["output_review_policy"]["ce_eligibility"] == (
        "generation_weight_single_arm_audited_ce_best_only"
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
        "status": "TRAIN_ACCUM32_HORIZON128_GENERATION_WEIGHT_TERMINAL_AUDIT_PASS",
        "consumed_artifacts": [runner.binding(path) for path in paths],
    }
    assert len(runner.verify_input_manifest(manifest)) == 2
    manifest["consumed_artifacts"].append(manifest["consumed_artifacts"][0])
    with pytest.raises(ValueError, match="Duplicate"):
        runner.verify_input_manifest(manifest)


def test_live_training_identity_blocks_terminal_consumption(monkeypatch):
    monkeypatch.setattr(runner.terminal, "wait_for_exit", lambda *args: (_ for _ in ()).throw(RuntimeError("active")))
    launch = {
        "gpu_uuid": runner.FIXED["gpu_uuid"],
        "runner": {"pid": 1, "start_ticks": "2"},
    }
    monkeypatch.setattr(runner.source, "read_bound", lambda entry: launch)
    with pytest.raises(RuntimeError, match="active"):
        runner.require_exited({"path": "virtual", "sha256": "f" * 64})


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
