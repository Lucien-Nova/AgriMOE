import copy
from pathlib import Path

import pytest
import torch
from torch import nn

from scripts import agrimoe_deterministic_update_v1 as policy
from scripts import agrimoe_replay_evidence_v2 as evidence
from scripts import train_agrimoe_content_replay_sft_v3 as s

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/development/agrimoe_content_replay_strict_20261104_v3.json"
)


@pytest.mark.parametrize("field", ["policy", "roles", "retry", "seed", "generation", "sampling"])
def test_registration_refuses_unsupported_change(field):
    c = s.d.read(CONFIG)
    s.validate(c, True)
    if field == "policy":
        c["execution_policy"] = "default"
    elif field == "roles":
        c["training"]["roles"]["control"] = ["bridge"]
    elif field == "retry":
        c["budget"]["automatic_retries"] = 1
    elif field == "seed":
        c["seed"] += 1
    elif field == "generation":
        c["generation"]["max_new_tokens"] = 128
    else:
        c["sampling"]["plant_task_quotas"]["candidate"][0] = 4
    with pytest.raises(ValueError):
        s.validate(c, True)


def exercise(step_class):
    torch.manual_seed(3)
    model = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
    stepper = step_class(model, optimizer, list(dict(model.named_parameters())))
    for _ in range(3):

        def losses():
            for _ in range(32):
                yield model(torch.ones(1, 2)).square().mean()

        stepper.step(losses, 32)
    return model


def test_control_first_two_steps_exact_then_continues(tmp_path):
    records = []
    exercise(policy.observing_stepper(records))
    expected = records[:68]
    exercise(s.checked_probe_stepper(tmp_path, expected))
    r = s.d.read(tmp_path / "deterministic_replay.json")
    assert r["passed"] and r["observed"] == expected
    assert len(r["observed"]) == 68


def test_control_first_two_steps_mismatch_is_durable_failure(tmp_path):
    with pytest.raises(ValueError, match="Strict first-two"):
        exercise(s.checked_probe_stepper(tmp_path, []))
    assert not s.d.read(tmp_path / "deterministic_replay.json")["passed"]


def test_strict_snapshot_rejects_backend_drift(monkeypatch):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    with policy.strict_determinism():
        snapshot = evidence.execution_snapshot()
        s.require_strict_snapshot(snapshot)
        for key in ("deterministic_algorithms", "cuda_math_sdp", "cudnn_deterministic"):
            wrong = copy.deepcopy(snapshot)
            wrong[key] = False
            with pytest.raises(ValueError):
                s.require_strict_snapshot(wrong)
        wrong = copy.deepcopy(snapshot)
        wrong["cuda_flash_sdp"] = True
        with pytest.raises(ValueError):
            s.require_strict_snapshot(wrong)


def test_only_new_same_policy_baseline_is_sealed(tmp_path):
    rows = [{"sample_id": "fixture", "prediction": "deterministic answer"}]
    s.replication.freeze_baseline(tmp_path, rows, None, "f" * 64, {"sha256": "a" * 64})
    assert s.d.read(tmp_path / "baseline_predictions.json") == rows
    assert s.d.read(tmp_path / "baseline_seal.json")["sealed_before_training"]


@pytest.mark.parametrize("failure", ["training_integrity", "generation_integrity"])
def test_v3_worker_preserves_real_failure_stage(tmp_path, monkeypatch, failure):
    import test_content_replay_sft_v2 as fixture

    monkeypatch.setattr(fixture, "s", s)
    out, lease, c, path, trained = fixture.worker_fixture(tmp_path, monkeypatch, failure)
    monkeypatch.setattr(s, "require_strict_snapshot", lambda q: None)
    try:
        with pytest.raises(ValueError):
            s.worker(c, path, tmp_path)
    finally:
        lease.close()
    if failure == "training_integrity":
        assert trained == ["control"]
        evidence.verify_stage(out, "control_training")
    else:
        assert not trained
        evidence.verify_stage(out, "baseline_generation")
    assert not (out / "candidate.pt").exists()
