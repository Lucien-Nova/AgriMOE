from __future__ import annotations

import copy
import random

import numpy as np
import pytest
import torch

from scripts import agrimoe_replay_evidence_v2 as e


def inputs():
    rows = [
        {"sample_id": "first", "prediction": "answer"},
        {"sample_id": "second", "prediction": "other"},
    ]
    bank = {"lora": torch.tensor([1.0, 2.0]), "frozen": torch.tensor([3.0])}
    return (
        rows,
        bank,
        {"predictions": copy.deepcopy(rows), "bank": {n: v.clone() for n, v in bank.items()}},
    )


def phases(tmp_path, rows, bank):
    e.persist_stage(
        tmp_path,
        "control_training",
        {"receipts.json": [{"position": 0}], "reports.json": [{"step": 1}]},
        {"checkpoint.pt": {"trainable_model": bank}},
    )
    e.persist_stage(
        tmp_path,
        "control_generation",
        {"predictions.json": rows, "request_trace.json": [{"kind": "gen", "position": 0}]},
    )


def test_replay_failure_keeps_both_weight_and_prediction_differences(tmp_path):
    rows, bank, expected = inputs()
    rows[1]["prediction"] = "changed"
    bank["lora"][0] += 1e-5
    phases(tmp_path, rows, bank)
    with pytest.raises(ValueError, match="diagnostics persisted"):
        e.check_replay(tmp_path, rows, bank, expected)
    q = e.d.read(tmp_path / "control_replay_diagnostics.json")
    assert not q["passed"] and q["different_prediction_rows"] == 1
    assert q["different_weight_tensors"] == q["different_weight_elements"] == 1
    assert 0 < q["max_abs_weight_delta"] < 1e-4
    assert not q["weights_exact"] and not q["predictions_exact"]
    assert e.verify_stage(tmp_path, "control_training")
    assert e.verify_stage(tmp_path, "control_generation")
    assert e.d.read(tmp_path / "stages/control_generation/predictions.json") == rows
    assert torch.equal(
        torch.load(tmp_path / "stages/control_training/checkpoint.pt", weights_only=False)[
            "trainable_model"
        ]["lora"],
        bank["lora"],
    )


@pytest.mark.parametrize(
    "mutation", ["none", "identity", "count", "dtype", "shape", "nonfinite", "zero_reference"]
)
def test_exact_diagnostics_do_not_relax_replay_or_emit_nan(mutation):
    rows, bank, expected = inputs()
    if mutation == "identity":
        rows.reverse()
    elif mutation == "count":
        rows.pop()
    elif mutation == "dtype":
        bank["lora"] = bank["lora"].double()
    elif mutation == "shape":
        bank["lora"] = bank["lora"][:1]
    elif mutation == "nonfinite":
        bank["lora"][0] = float("nan")
    elif mutation == "zero_reference":
        expected["bank"]["lora"].zero_()
        expected["bank"]["frozen"].zero_()
    q = e.replay_diagnostics(rows, bank, expected)
    assert q["passed"] == (mutation == "none")
    if mutation in ("identity", "count"):
        assert q["different_prediction_rows"] is None
    if mutation == "nonfinite":
        assert not q["bank_finite"] and q["max_abs_weight_delta"] is None
    if mutation == "zero_reference":
        assert q["relative_l2_weight_delta"] is None
    import json

    json.dumps(q, allow_nan=False)


def test_stage_writes_are_exclusive_and_tamper_blocks_comparison(tmp_path):
    rows, bank, expected = inputs()
    phases(tmp_path, rows, bank)
    with pytest.raises(FileExistsError):
        phases(tmp_path, rows, bank)
    (tmp_path / "stages/control_generation/predictions.json").write_text("[]")
    with pytest.raises(ValueError, match="seal mismatch"):
        e.check_replay(tmp_path, rows, bank, expected)
    assert not (tmp_path / "control_replay_diagnostics.json").exists()


@pytest.mark.parametrize("name", ["../escape", "other", "control_training/../../outside"])
def test_stage_names_cannot_escape_output(tmp_path, name):
    with pytest.raises(ValueError):
        e.persist_stage(tmp_path, name, {"value.json": {}})
    assert not (tmp_path / "stages").exists()


def test_stage_manifest_is_required_and_covers_every_completed_artifact(tmp_path):
    for stage in e.STAGES:
        e.persist_stage(tmp_path, stage, {"value.json": {"stage": stage}})
    e.complete_stages(tmp_path)
    e.verify_stages(tmp_path)
    (tmp_path / "stages/candidate_training/value.json").write_text("{}")
    with pytest.raises(ValueError):
        e.verify_stages(tmp_path)


def test_partial_stage_cannot_masquerade_as_complete(tmp_path):
    p = tmp_path / "stages/control_training"
    p.mkdir(parents=True)
    (p / "reports.json").write_text("[]")
    with pytest.raises(FileNotFoundError):
        e.verify_stage(tmp_path, "control_training")
    with pytest.raises(FileNotFoundError):
        e.complete_stages(tmp_path)
    assert not (tmp_path / "stages_manifest.json").exists()


def test_snapshot_is_observational_and_does_not_initialize_cuda(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    monkeypatch.setattr(torch.cuda, "get_rng_state_all", lambda: pytest.fail("CUDA touched"))
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", "unrecognized-value-must-not-be-logged")
    flags = torch.are_deterministic_algorithms_enabled()
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    a = e.execution_snapshot()
    b = e.execution_snapshot()
    assert a == b and not a["cuda_initialized"] and a["deterministic_algorithms"] == flags
    assert a["cublas_workspace_config"] == "UNRECOGNIZED"
    random.random()
    c = e.execution_snapshot()
    assert a["rng_sha256"] != c["rng_sha256"]
    assert "unrecognized-value" not in str(c)


def test_stage_checkpoint_comparison_includes_optimizer_moments():
    value = {
        "trainable_model": {"w": torch.ones(1)},
        "optimizer_states": {"w": {"step": torch.tensor(1.0), "exp_avg": torch.ones(1)}},
    }
    assert e.exact_tree(value, copy.deepcopy(value))
    changed = copy.deepcopy(value)
    changed["optimizer_states"]["w"]["exp_avg"] += 1
    assert not e.exact_tree(value, changed)
    assert not e.exact_tree(torch.ones(1), torch.ones(1, dtype=torch.float64))
