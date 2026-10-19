"""CPU mocks only: no cache, real checkpoint, CUDA context, or model forward."""
from dataclasses import dataclass, replace
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from scripts import validate_agrimoe_task_isolation_shared_v1 as live


def dump(path, value):
    path.write_text(json.dumps(value))


@dataclass
class Sample:
    sample_id: str
    task: int
    answer: str = "REFERENCE_MUST_NOT_BE_USED"


class Batch(list):
    def to(self, device):
        assert str(device) == "cpu"
        return self


class Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("small", torch.tensor(0.))
        self.calls = []

    def generate(self, batch, **kwargs):
        assert not torch.is_grad_enabled()
        assert not self.training
        assert all(s.answer == "__INFERENCE_ONLY__" for s in batch)
        assert kwargs == {"max_new_tokens": 96, "min_new_tokens": 2}
        context = [s.sample_id for s in batch]
        self.calls.append((self.small.item(), context))
        return [f"{self.small.item()}:{context}:{s.sample_id}" for s in batch]


def test_full_mixed_batch_two_banks_then_public_routing(tmp_path, monkeypatch):
    from scripts import agrimoe_development_repair as repair

    monkeypatch.setattr(repair, "sanitize_sample", lambda s, **kw: replace(s))
    monkeypatch.setattr(live.source, "_sample_id", lambda s: s.sample_id)
    monkeypatch.setattr(live.source, "_task_key", lambda s: f"public::task{s.task}")
    samples = [Sample("a", 1), Sample("b", 0), Sample("c", 2), Sample("d", 1)]
    model = Model().eval()
    bank = live.TaskAdapterBank(model, {"small": torch.tensor(1.)}, {"small": torch.tensor(2.)})
    for name in ("prepare.json", "registration.json"):
        dump(tmp_path / name, {})
    banks = {"parent": {"sha256": "parent"}, "adapted": {"sha256": "adapted"}}
    live.generate(model, bank, samples, Batch, "cpu", tmp_path, banks)
    assert model.calls == [(2., ["a", "b"]), (1., ["a", "b"]),
                           (2., ["c", "d"]), (1., ["c", "d"])]
    parent, adapted, isolated = [live.read(tmp_path / f"{n}_raw.json")["rows"]
                                  for n in ("parent", "adapted", "isolated")]
    assert isolated == [parent[0], adapted[1], adapted[2], parent[3]]
    provenance = live.read(tmp_path / "provenance.json")
    assert [p["task_id"] for p in provenance] == [1, 0, 2, 1]
    assert [p["bank"] for p in provenance] == ["parent", "adapted", "adapted", "parent"]
    assert all(p["checkpoint"] == banks[p["bank"]] for p in provenance)
    assert all(s.answer == "REFERENCE_MUST_NOT_BE_USED" for s in samples)
    seal = live.read(tmp_path / "prediction_seal.json")
    assert seal["sealed_before_scoring"] is True
    assert all(live.audit.sha256_file(tmp_path / n) == sha for n, sha in seal["artifacts"].items())


def prepared_run(tmp_path, monkeypatch):
    config = {"output_dir": str(tmp_path)}
    prepared = {"banks": {}}
    dump(tmp_path / "prepare.json", prepared)
    dump(tmp_path / "registration.json", config)
    monkeypatch.setattr(live, "snapshot", lambda c: (prepared, ({}, {}, tmp_path)))
    return config


@pytest.mark.parametrize("reason", ["GPU has compute applications", "GPU free memory below floor", "registered GPU not found"])
def test_unavailable_is_retryable_without_attempt_or_forward(tmp_path, monkeypatch, reason):
    config = prepared_run(tmp_path, monkeypatch)
    config["resource"] = {"gpu_uuid": "registered"}
    dump(tmp_path / "registration.json", config)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "registered")
    monkeypatch.delenv("CUDA_DEVICE_ORDER", raising=False)
    checks = []
    def unavailable(resource):
        checks.append(resource)
        raise RuntimeError(reason)
    monkeypatch.setattr(live.source, "check_gpu_resource", unavailable)
    monkeypatch.setattr(live.visual, "data", lambda *_: pytest.fail("cache must not load"))
    monkeypatch.setattr(live, "build", lambda *_: pytest.fail("model must not build"))
    for _ in range(2):
        with pytest.raises(RuntimeError, match="RESOURCE_UNAVAILABLE"):
            live.run(config)
    assert len(checks) == 2
    assert {p.name for p in tmp_path.iterdir()} == {"prepare.json", "registration.json"}


def test_environment_guard_before_gpu_query(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "wrong")
    monkeypatch.setattr(live.source, "check_gpu_resource", lambda *_: pytest.fail("must reject env first"))
    with pytest.raises(RuntimeError, match="RESOURCE_UNAVAILABLE.*CUDA_VISIBLE_DEVICES"):
        live.resource_guard({"resource": {"gpu_uuid": "registered"}})


@pytest.mark.parametrize("artifact", ["run_started.lock", "failure.json", "result.json", "exit_code.txt", "prediction_seal.json"])
def test_attempt_artifacts_refuse_retry_before_resource_check(tmp_path, monkeypatch, artifact):
    (tmp_path / artifact).touch()
    monkeypatch.setattr(live, "snapshot", lambda *_: pytest.fail("must refuse first"))
    with pytest.raises(ValueError, match="already started"):
        live.run({"output_dir": str(tmp_path)})


def test_post_resource_failure_is_permanent(tmp_path, monkeypatch):
    config = prepared_run(tmp_path, monkeypatch)
    monkeypatch.setattr(live, "resource_guard", lambda *_: None)
    monkeypatch.setattr(live.torch.cuda, "is_available", lambda: False)
    with pytest.raises(ValueError, match="one CUDA"):
        live.run(config)
    assert (tmp_path / "run_started.lock").exists()
    assert live.read(tmp_path / "failure.json")["status"] == "FAILED"
    assert live.read(tmp_path / "pipeline_status.json")["phase"] == "FAILED"
    with pytest.raises(ValueError, match="already started"):
        live.run(config)


def test_prepared_tampering_rejected_before_resources(tmp_path, monkeypatch):
    config = prepared_run(tmp_path, monkeypatch)
    dump(tmp_path / "prepare.json", {"runtime": "changed"})
    monkeypatch.setattr(live, "resource_guard", lambda *_: pytest.fail("prepared check first"))
    with pytest.raises(ValueError, match="prepared/runtime changed"):
        live.run(config)
    assert not (tmp_path / "run_started.lock").exists()


def test_seal_required_and_verified_before_references(tmp_path, monkeypatch):
    monkeypatch.setattr(live.source, "_score_seal", lambda *_: pytest.fail("references accessed before seal"))
    with pytest.raises(FileNotFoundError):
        live.score(tmp_path, [], tmp_path)
    raw = tmp_path / "parent_raw.json"
    dump(raw, {})
    dump(tmp_path / "prediction_seal.json", {"sealed_before_scoring": True,
         "artifacts": {raw.name: "0" * 64}})
    with pytest.raises(ValueError):
        live.score(tmp_path, [], tmp_path)


def test_prepare_hash_only_and_exclusive(tmp_path, monkeypatch):
    out = tmp_path / "new"
    prepared = {"runtime": {"scripts/a.py": "sha"}, "inputs": {}, "banks": {}}
    monkeypatch.setattr(live, "snapshot", lambda c: (prepared, None))
    monkeypatch.setattr(live.torch, "load", lambda *_a, **_k: pytest.fail("no checkpoint load"))
    monkeypatch.setattr(live.visual, "data", lambda *_: pytest.fail("no cache load"))
    config = {"output_dir": str(out)}
    assert live.prepare(config) == prepared
    assert live.read(out / "pipeline_status.json")["phase"] == "PREPARED"
    with pytest.raises(FileExistsError):
        live.prepare(config)


def shared_config():
    return {"shared_authorization": "user_explicit_gpu0", "resource": {
        "gpu_uuid": live.GPU0_UUID, "require_no_compute_apps": False,
        "min_free_bytes": 24000 * 1024**2, "cuda_allocator_cap_bytes": live.ALLOCATOR_CAP_BYTES}}


def test_shared_contract_valid():
    live.validate_resource_contract(shared_config())


@pytest.mark.parametrize("field,value", [("gpu_uuid", "GPU-wrong"),
    ("require_no_compute_apps", True), ("min_free_bytes", 23999 * 1024**2),
    ("cuda_allocator_cap_bytes", 21 * 1024**3)])
def test_shared_contract_cannot_relax(field, value):
    config = shared_config()
    config["resource"][field] = value
    with pytest.raises(ValueError):
        live.validate_resource_contract(config)


def test_shared_requires_authorization():
    config = shared_config()
    config.pop("shared_authorization")
    with pytest.raises(ValueError, match="authorization"):
        live.validate_resource_contract(config)


def test_allocator_cap_set_before_model_allocation(monkeypatch):
    calls = []
    monkeypatch.setattr(live.torch.cuda, "get_device_properties", lambda _: SimpleNamespace(total_memory=40 * 1024**3))
    monkeypatch.setattr(live.torch.cuda, "set_per_process_memory_fraction", lambda fraction, device: calls.append((fraction, device)))
    live.apply_allocator_cap(shared_config())
    assert calls == [(0.5, 0)]
