from dataclasses import dataclass
import importlib.util
from pathlib import Path

import pytest
import torch

SPEC = importlib.util.spec_from_file_location(
    "balanced_expansion_eval", Path(__file__).resolve().parents[1]
    / "scripts/evaluate_agrimoe_balanced_expansion_dev.py",
)
assert SPEC and SPEC.loader
dev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dev)


ACCEPTANCE = {
    "minimum_gain_vs_control": 0.02,
    "paired_bootstrap_ci_lower_must_exceed": 0.0,
    "maximum_cddm_or_plantexpert_drop": 0.02,
    "maximum_answer_mode_drop": 0.03,
}


def metrics(score, correct=0.0):
    return {"overall": {"per_sample": [
        {"sample_id": str(index), "dataset": dataset, "task_category": "task",
         "answer_mode": mode, "token_f1": score, "task_correct": correct}
        for index, (dataset, mode) in enumerate([
            ("CDDM", "generation"), ("PlantExpertVQA", "short_answer"),
            ("BigEarthNet-S2", "short_answer"),
        ])
    ]}}


def test_primary_uses_token_f1_for_all_modes_and_real_bootstrap():
    arms = {dev.ARMS[0]: metrics(0.4, correct=1),
            dev.ARMS[1]: metrics(0.42, correct=0)}
    result = dev.compare(arms, ACCEPTANCE)
    assert result["passed"]
    assert result["gain"] == pytest.approx(0.02)
    assert result["bootstrap"]["ci95_lower"] == pytest.approx(0.02)
    assert result["bootstrap"]["ci95_upper"] == pytest.approx(0.02)
    assert result["bootstrap"]["repeats"] == 2000
    assert result["bootstrap"]["seed"] == 20261013
    assert "two_sided_p" in result["bootstrap"]


def test_macro_is_dataset_task_not_micro():
    rows = metrics(0.0)["overall"]["per_sample"]
    rows[0]["token_f1"] = 1.0
    rows.extend([{**rows[0], "sample_id": "extra"} for _ in range(8)])
    assert dev.token_summary(rows)["macro_dataset_task_token_f1"] == pytest.approx(1 / 3)


@pytest.mark.parametrize("ci_lower,passed", [(0.0, False), (0.001, True)])
def test_ci_must_be_strictly_positive(monkeypatch, ci_lower, passed):
    monkeypatch.setattr(dev.common, "paired_stratified_bootstrap", lambda *a, **k: {
        "ci95_lower": ci_lower, "ci95_upper": 0.05, "two_sided_p": 0.05,
    })
    result = dev.compare({dev.ARMS[0]: metrics(0.4), dev.ARMS[1]: metrics(0.45)}, ACCEPTANCE)
    assert result["passed"] is passed


def test_dataset_and_mode_drop_gates(monkeypatch):
    monkeypatch.setattr(dev.common, "paired_stratified_bootstrap", lambda *a, **k: {
        "ci95_lower": 0.01, "ci95_upper": 0.2, "two_sided_p": 0.01,
    })
    baseline, candidate = metrics(0.4), metrics(0.9)
    candidate["overall"]["per_sample"][0]["token_f1"] = 0.36
    result = dev.compare({dev.ARMS[0]: baseline, dev.ARMS[1]: candidate}, ACCEPTANCE)
    assert result["checks"]["minimum_gain"]
    assert not result["checks"]["cddm_plant_no_large_drop"]
    assert not result["checks"]["each_mode_no_large_drop"]
    assert not result["passed"]


def test_ci_schema_and_duplicate_ids_rejected(monkeypatch):
    arms = {dev.ARMS[0]: metrics(0.4), dev.ARMS[1]: metrics(0.5)}
    monkeypatch.setattr(dev.common, "paired_stratified_bootstrap", lambda *a, **k: {"ci": [0, 1]})
    with pytest.raises(ValueError, match="CI schema"):
        dev.compare(arms, ACCEPTANCE)
    rows = arms[dev.ARMS[1]]["overall"]["per_sample"]
    rows[1]["sample_id"] = rows[0]["sample_id"]
    with pytest.raises(ValueError, match="duplicate"):
        dev.compare(arms, ACCEPTANCE)


def test_selection_is_immutable(tmp_path):
    path = tmp_path / "selection.json"
    dev.freeze_json(path, {"ordered_sample_ids": ["a", "b"]})
    dev.freeze_json(path, {"ordered_sample_ids": ["a", "b"]})
    with pytest.raises(ValueError, match="frozen artifact differs"):
        dev.freeze_json(path, {"ordered_sample_ids": ["b", "a"]})


def test_run_requires_prepare_and_does_not_enable_grad(monkeypatch):
    def prepare(*args, **kwargs):
        assert kwargs["require_existing"] is True
        assert not torch.is_grad_enabled()
        raise ValueError("stop before GPU")

    monkeypatch.setattr(dev, "prepare", prepare)
    with pytest.raises(ValueError, match="stop before GPU"):
        dev.run(dev.DEFAULT_EVALUATION_CONFIG, "cuda:0")


def test_gpu_guard_before_cuda(monkeypatch):
    inference = {"shared_gpu_user_authorized": True,
                 "foreign_processes_must_not_be_signaled": True,
                 "gpu_uuid": "GPU-registered", "physical_gpu": 5,
                 "minimum_free_memory_before_load_mib": 24000, "memory_fraction": 0.45}
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "5")
    with pytest.raises(ValueError, match="UUID"):
        dev.gpu_guard(inference, "cuda:0")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-registered")
    monkeypatch.setattr(dev.subprocess, "check_output", lambda *a, **k: "5, GPU-registered, 23999\n")
    with pytest.raises(ValueError, match="free memory"):
        dev.gpu_guard(inference, "cuda:0")
    monkeypatch.setattr(dev.subprocess, "check_output", lambda *a, **k: "5, GPU-registered, 24000\n")
    calls = []
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: calls.append(a))
    dev.gpu_guard(inference, "cuda:0")
    assert calls == [(0.45, 0)]


def test_unsupported_task_is_missing_and_concepts_are_blinded():
    @dataclass
    class Semantics:
        task_id: int
        task_description: str = "task"

    @dataclass
    class Stage:
        semantics: Semantics

    @dataclass
    class Sample:
        stage2: Stage

    sample = Sample(Stage(Semantics(6)))
    cleaned = dev.compatible_task_sample(sample)
    assert cleaned.stage2.semantics.task_id is None
    assert sample.stage2.semantics.task_id == 6
    supported = Sample(Stage(Semantics(5)))
    assert dev.compatible_task_sample(supported) is supported


def test_no_result_overwrite_or_run_without_validate(tmp_path, monkeypatch):
    monkeypatch.setattr(dev, "ROOT", tmp_path)
    output = tmp_path / "outputs/agrimoe_balanced_expansion_development_20261012_v1"
    output.mkdir(parents=True)
    monkeypatch.setattr(dev, "load_registration", lambda p: (
        {"output_dir": str(output.relative_to(tmp_path))}, {},
    ))
    with pytest.raises(ValueError, match="CPU validate first"):
        dev.prepare(tmp_path / "config.json", require_existing=True)
    (output / "result.json").write_text("{}")
    with pytest.raises(FileExistsError, match="overwrite"):
        dev.prepare(tmp_path / "config.json")
