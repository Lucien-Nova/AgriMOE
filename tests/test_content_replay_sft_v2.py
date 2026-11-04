from __future__ import annotations

from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import agrimoe_replay_evidence_v2 as e
from scripts import train_agrimoe_content_replay_sft_v2 as s
from scripts.diagnose_agrimoe_update_stability_v1 import fingerprint

CONFIG = (
    Path(__file__).resolve().parents[1]
    / "configs/development/agrimoe_content_replay_sft_20261104_v2.json"
)


@pytest.mark.parametrize("mode", ["run", "worker", "audit"])
def test_repair_registration_cannot_launch_or_reuse_old_authorization(mode, monkeypatch):
    c = s.d.read(CONFIG)
    assert not c["execution_enabled"] and not c["approved_by_user"]
    s.validate(c)
    monkeypatch.setattr(
        "sys.argv",
        ["worker", "--mode", mode, "--config", str(CONFIG), "--config-sha256", s.d.digest(CONFIG)],
    )
    for name in ("run", "worker", "audit"):
        monkeypatch.setattr(s, name, lambda *a: pytest.fail("GPU entry called without approval"))
    with pytest.raises(ValueError, match="approval"):
        s.main()


def worker_fixture(tmp_path, monkeypatch, failure):
    """Exercise the production worker on CPU with synthetic model/forward boundaries."""
    from scripts import agrimoe_arm_integrity_v1 as integrity
    from scripts import diagnose_agrimoe_prefix_ablation_v1 as prefix
    from scripts import diagnose_agrimoe_update_stability_v1 as legacy
    from scripts import train_agrimoe_mean_residual_v1 as requests

    out = tmp_path / "run"
    out.mkdir()
    lease = (out / "launcher.lock").open("x")
    monkeypatch.setenv("AGRIMOE_CONTENT_REPLAY_WORKER", str(out))
    monkeypatch.setenv("AGRIMOE_CONTENT_REPLAY_LEASE", str(lease.fileno()))
    monkeypatch.setattr(s, "validate", lambda *a: out)
    monkeypatch.setattr(legacy, "tree_digest", lambda: "a" * 64)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda *a: SimpleNamespace(uuid=s.RESOURCE["gpu_uuid"], total_memory=48 * 1024**3),
    )
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    monkeypatch.setattr(torch.cuda, "set_per_process_memory_fraction", lambda *a: None)
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 1)
    monkeypatch.setattr(torch, "autocast", lambda *a, **kw: nullcontext())
    # Avoid CUDA initialization in this integration test; real training is covered separately.
    monkeypatch.setattr(
        e, "execution_snapshot", lambda: {"rng_sha256": "fixture", "cuda_initialized": False}
    )

    class Model(nn.Module):
        def __init__(self):
            super().__init__()
            self.bridge = nn.Linear(2, 2, bias=False)
            self.lora = nn.Linear(2, 2, bias=False)
            self.cached_visual_prefix_residual = nn.Module()
            self.cached_visual_prefix_residual.projection = nn.Linear(2, 2, bias=False)
            self.calls = 0

        def generate(self, batch, **kw):
            self.calls += 1
            if failure == "generation_integrity":
                with torch.no_grad():
                    self.lora.weight.add_(1)
            return [
                "wrong"
                if failure == "baseline" or (failure != "none" and self.calls > 1)
                else "answer"
            ]

    model = Model().eval()
    model.requires_grad_(False)
    parent = {n: v.detach().clone() for n, v in model.state_dict().items()}

    def put(name, value):
        p = tmp_path / name
        s.d.write(p, value)
        return {"path": str(p), "sha256": s.d.digest(p)}

    def save(name, value):
        p = tmp_path / name
        torch.save(value, p)
        return {"path": str(p), "sha256": s.d.digest(p)}

    checkpoint = save("parent.pt", {"trainable_model": parent})
    roles = {"bridge": ["bridge.weight"], "lora": ["lora.weight"]}
    audit = put("roles.json", {"trainable_names": roles})
    pc = put("parent_config.json", {"bindings": {"optimizer_audit": audit}})
    c = {
        "checkpoint": checkpoint,
        "semantic_targets": save("targets.pt", {"spec": {}, "tables": {}}),
        "source_tree_sha256": "a" * 64,
    }
    config = tmp_path / "config.json"
    s.d.write(config, c)
    (out / "registration.json").write_bytes(config.read_bytes())
    s.d.write(out / "provenance.json", {"synthetic_cpu_fixture": True})
    sample = SimpleNamespace(
        stage2=SimpleNamespace(sample_id="fixture", visual_tokens=torch.ones(1, 2))
    )
    expected = [{"sample_id": "fixture", "prediction": "answer"}]
    baseline = {"initial_full": fingerprint(model.state_dict())}
    historical_bank = {n: v.clone() for n, v in parent.items()}
    if failure == "none":
        historical_bank["lora.weight"].add_(0.001)
    monkeypatch.setattr(
        s,
        "inputs",
        lambda *a: (
            {},
            {},
            {"parent_registration": pc},
            [sample],
            [sample],
            [{"sample_id": "fixture", "reference": "answer"}],
            {a: [[0]] for a in s.ARMS},
            expected,
            baseline,
            {"predictions": expected, "bank": historical_bank},
        ),
    )

    class Batch:
        answers = ("__INFERENCE_ONLY__",)
        questions = ("Question?",)
        stage2 = SimpleNamespace(visual_tokens=torch.ones(1, 1, 2))

        def to(self, *a):
            return self

    crop = SimpleNamespace(base=SimpleNamespace(blind=lambda x: x), mode_guard=lambda m: None)
    blind = SimpleNamespace(assert_label_blind=lambda x: None)
    monkeypatch.setattr(s.d, "load_model", lambda *a: (model, lambda x: Batch(), crop, blind))
    monkeypatch.setattr(prefix, "runtime_contract", lambda m: {"any_training": m.training})
    monkeypatch.setattr(
        integrity, "capture_arm_integrity", lambda m, n: {"controls": {}, "frozen_sha256": "f" * 64}
    )

    def assert_integrity(m, b):
        if failure == "training_integrity":
            raise ValueError("Frozen fixture changed")
        return b

    monkeypatch.setattr(integrity, "assert_arm_integrity", assert_integrity)

    class Requests:
        def __init__(self, *a):
            self.records = []

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def begin(self, kind, arm, condition, pos):
            self.active = {
                "kind": kind,
                "arm": arm,
                "condition": condition,
                "position": pos,
                "stage2": 1,
                "lm": 1,
            }

        def end(self):
            self.records.append(self.active)

    monkeypatch.setattr(requests, "Requests", Requests)
    monkeypatch.setattr(
        s, "trace_budget", lambda rows, plans: s.prior.trace_budget(rows, plans, 1, arms=s.ARMS)
    )
    trained = []

    def train(m, names, train, collator, observed, arm, *a, **kw):
        trained.append(arm)
        with torch.no_grad():
            m.lora.weight.add_(0.001)
        observed.begin("train", arm, "correct", 0)
        observed.end()
        return (
            [{"step": 1, "optimizer_updates": 1}],
            [{"sample_id": "fixture", "answer_token_ids": [2, 3], "position": 0}],
            {"lora.weight": {"step": torch.tensor(1.0)}},
        )

    monkeypatch.setattr(s.training, "train_arm", train)
    return out, lease, c, config, trained


@pytest.mark.parametrize(
    "failure", ["baseline", "control", "training_integrity", "generation_integrity"]
)
def test_actual_worker_preserves_stage_evidence_before_each_failure(tmp_path, monkeypatch, failure):
    out, lease, c, path, trained = worker_fixture(tmp_path, monkeypatch, failure)
    try:
        with pytest.raises(ValueError):
            s.worker(c, path, tmp_path)
    finally:
        lease.close()
    assert not (out / "candidate.pt").exists() and not (out / "measurement_seal.json").exists()
    assert e.verify_stage(out, "setup")
    if failure in ("baseline", "generation_integrity"):
        assert trained == []
        assert e.verify_stage(out, "baseline_generation")
        assert not (out / "stages/control_training").exists()
    else:
        assert trained == ["control"]
        assert e.verify_stage(out, "control_training")
        p = out / "stages/control_training"
        assert e.d.read(p / "reports.json") == [{"step": 1, "optimizer_updates": 1}]
        assert e.d.read(p / "receipts.json")[0]["answer_token_ids"] == [2, 3]
        if failure == "control":
            assert e.verify_stage(out, "control_generation")
            q = e.d.read(out / "control_replay_diagnostics.json")
            assert q["different_prediction_rows"] == 1 and q["different_weight_tensors"] == 1
        else:
            assert not (out / "stages/control_generation").exists()


def test_worker_success_seals_all_stages_and_final_artifacts(tmp_path, monkeypatch):
    out, lease, c, path, trained = worker_fixture(tmp_path, monkeypatch, "none")
    try:
        s.worker(c, path, tmp_path)
    finally:
        lease.close()
    assert trained == ["control", "candidate"]
    e.verify_stages(out)
    seal = s.d.read(out / "measurement_seal.json")
    assert set(seal) == set(s.SEALED)
    assert all(s.d.digest(out / n) == h for n, h in seal.items())
    assert s.d.read(out / "control_replay_diagnostics.json")["passed"]
    assert s.d.read(out / "private_predictions.json")["candidate"] == [
        {"sample_id": "fixture", "prediction": "answer"}
    ]
