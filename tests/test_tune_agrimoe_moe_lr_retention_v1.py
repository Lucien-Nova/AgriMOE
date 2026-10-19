from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import tune_agrimoe_moe_lr_retention_v1 as pilot


def spec(path):
    return {"path": str(path), "sha256": pilot.source.sha256_file(path)}


def write(path, value):
    pilot.source._write_json(path, value)
    return path


def test_contract_and_only_single_learning_rate_difference():
    assert pilot.SCHEMA == "agrimoe.moe_lr_retention.v1"
    assert pilot.TRAINING == pilot.connector.TRAINING
    assert pilot.ARMS == ("joint", "moe_lr_quarter")
    assert pilot.GROUP_LEARNING_RATES["joint"] == dict.fromkeys(("bridge", "lora", "moe"), 1e-4)
    assert pilot.GROUP_LEARNING_RATES["moe_lr_quarter"] == {"bridge": 1e-4, "lora": 1e-4, "moe": 2.5e-5}
    assert pilot.GATE["apply_to"] == ["joint_vs_moe_lr_quarter", "frozen_parent_vs_moe_lr_quarter"]
    assert pilot.SCOPE["promote"] is False


@pytest.mark.parametrize("arm", pilot.ARMS)
def test_all_registered_roles_train_with_actual_lr_and_fresh_optimizer(arm):
    model = nn.ModuleDict({role: nn.Linear(2, 2) for role in ("bridge", "lora", "moe", "base")})
    names = {role: [f"{role}.weight", f"{role}.bias"] for role in ("bridge", "lora", "moe")}
    active = pilot.activate_roles(model, names, arm)
    params = dict(model.named_parameters())
    optimizer = torch.optim.AdamW([
        {"name": role, "params": [params[name] for name in group], "lr": pilot.GROUP_LEARNING_RATES[arm][role]}
        for role, group in active.items()], betas=(.9, .999), eps=1e-8, weight_decay=.01)
    assert not optimizer.state
    assert pilot.actual_learning_rates(optimizer) == pilot.GROUP_LEARNING_RATES[arm]
    assert active == names
    assert all(param.requires_grad == (not name.startswith("base.")) for name, param in params.items())
    with pytest.raises(ValueError, match="unknown"):
        pilot.activate_roles(model, names, "connector_only")
    with pytest.raises(ValueError, match="topology"):
        pilot.activate_roles(model, {**names, "moe": names["bridge"]}, arm)


def test_both_gates_have_strict_ci_and_inclusive_other_boundaries():
    comparison = {"paired_macro_token_f1": {"gain": .02, "ci_lower": .0001, "max_task_drop": -.02},
                  "before": {"micro_token_f1": .4}, "after": {"micro_token_f1": .4}}
    assert pilot.acceptance(comparison)
    for key, value in (("gain", .019), ("ci_lower", 0), ("max_task_drop", -.021)):
        changed = deepcopy(comparison)
        changed["paired_macro_token_f1"][key] = value
        assert not pilot.acceptance(changed)
    changed = deepcopy(comparison)
    changed["after"]["micro_token_f1"] = .399
    assert not pilot.acceptance(changed)


def test_selection_and_fingerprint_reuse_parent_contract():
    samples = [SimpleNamespace(stage2=SimpleNamespace(sample_id=f"{dataset}::{i}::{q}", pair_id=str(i)))
               for i in range(270) for dataset in ("a", "b") for q in (0, 1)]
    chosen = pilot.select_train(samples)
    assert len(chosen) == 512
    assert len({(s.stage2.sample_id.split("::")[0], s.stage2.pair_id) for s in chosen}) == 512
    with pytest.raises(ValueError, match="512 unique"):
        pilot.select_train(samples[:10])
    state = {"a": torch.ones(2, dtype=torch.bfloat16), "b": torch.tensor(1.)}
    before = pilot.tensor_fingerprint(state, ["b", "a"])
    assert before == pilot.tensor_fingerprint(state, ["a", "b"])
    state["a"][0] = 2
    assert before != pilot.tensor_fingerprint(state, state)


@dataclass
class Sample:
    stage2: object
    answer: str
    answer_mode: str = "choice"
    valid_letters: tuple = ("A", "B")


def test_inference_sentinel_preserves_candidates_and_original_references():
    sample = Sample(SimpleNamespace(sample_id="a::1"), "private answer")
    inferred = pilot.inference_samples([sample])[0]
    assert inferred.answer == "__INFERENCE_ONLY__"
    assert sample.answer == "private answer"
    assert inferred.valid_letters == sample.valid_letters
    assert inferred.stage2 is sample.stage2
    assert inferred.answer_mode == sample.answer_mode


@pytest.mark.parametrize("field", ("schema", "training", "group_learning_rates", "gate", "scope"))
def test_validate_rejects_contract_drift_before_loading_inputs(field):
    config = {"schema": pilot.SCHEMA, "training": deepcopy(pilot.TRAINING),
              "group_learning_rates": deepcopy(pilot.GROUP_LEARNING_RATES),
              "gate": deepcopy(pilot.GATE), "scope": deepcopy(pilot.SCOPE)}
    config[field] = None
    with pytest.raises(ValueError, match="fixed"):
        pilot.validate(config)


def test_frozen_inputs_include_nested_models_runtime_and_rollback_registration(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    for directory in ("scripts", "agrimoe", "qwen"):
        (tmp_path / directory).mkdir()
    runtime = tmp_path / "scripts" / "runtime.py"
    runtime.write_text("# runtime\n")
    audit_runtime = tmp_path / "scripts" / "independent_auditor.py"
    audit_runtime.write_text("# stable auditor\n")
    model = tmp_path / "agrimoe" / "model.py"
    model.write_text("# model\n")
    shard = tmp_path / "qwen" / "weights.bin"
    shard.write_bytes(b"model")
    leaf = tmp_path / "checkpoint.bin"
    leaf.write_bytes(b"checkpoint")
    nested = write(tmp_path / "nested.json", {"input": spec(leaf)})
    result = write(tmp_path / "result.json", {"status": "COMPLETE"})
    registration = write(tmp_path / "registration.json", {"source_registration": spec(nested)})
    old = {"qwen": {"path": str(shard.parent), "files": {shard.name: spec(shard)["sha256"]}}}
    frozen = pilot.frozen_inputs({"rollback_result": spec(result)}, {"source_registration": spec(nested)}, {}, old)
    for path in (runtime, audit_runtime, model, shard, leaf, nested, registration, result):
        assert frozen[str(path)] == spec(path)["sha256"]
    runtime.write_text("# changed\n")
    assert pilot.frozen_inputs({"rollback_result": spec(result)}, {}, {}, old) != frozen
    leaf.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pilot.frozen_inputs({"rollback_result": spec(result)}, {}, {}, old)


def test_identity_hash_and_protected_asset_drift_fail_closed(monkeypatch):
    record = {"train_ids": ["a"], "inputs_sha256": {"file": "hash"}, "protected_assets": ["asset"]}
    monkeypatch.setattr(pilot, "prepared_record", lambda *args: record)
    pilot.verify_prepared({}, {}, {}, {}, {}, [], [], deepcopy(record))
    for field in record:
        prepared = deepcopy(record)
        prepared[field] = None
        with pytest.raises(ValueError, match="prepared identity/hash/protected"):
            pilot.verify_prepared({}, {}, {}, {}, {}, [], [], prepared)


def test_common_seal_three_comparisons_and_tamper_before_scoring(tmp_path, monkeypatch):
    samples = [Sample(SimpleNamespace(sample_id=f"a::{i}", semantics=SimpleNamespace(task_id=0)), "A")
               for i in range(256)]
    rows = [{"sample_id": s.stage2.sample_id, "task": "a::task0", "prediction": "A"} for s in samples]
    prediction = {"status": "SEALED", "ordered_id_hash": pilot.contracts.identity(samples), "rows": rows}
    parent = write(tmp_path / "baseline.json", prediction)
    write(tmp_path / "registration.json", {})
    write(tmp_path / "prepare.json", {})
    write(tmp_path / "protected_assets_before.json", [])
    for arm in pilot.ARMS:
        folder = tmp_path / arm
        folder.mkdir()
        write(folder / "predictions.json", prediction)
        for name in ("checkpoint_final.pt", "updates.json", "optimizer_start_audit.json", "frozen_parameter_audit.json"):
            (folder / name).write_text("{}")
    seal = pilot.seal_predictions(tmp_path, samples, {"baseline_predictions": parent})
    assert seal["sealed_before_scoring"]
    assert "parent_reference.json" in seal["artifacts"]
    comparisons = pilot.score_sealed(tmp_path, samples)
    assert set(comparisons) == {"joint_vs_moe_lr_quarter", "frozen_parent_vs_moe_lr_quarter", "joint_vs_parent"}
    assert all(not pilot.acceptance(comparisons[name]) for name in pilot.GATE["apply_to"])
    (tmp_path / "moe_lr_quarter" / "predictions.json").write_text("{}")
    monkeypatch.setattr(pilot.source, "_score_seal", lambda *args: pytest.fail("scoring before seal verification"))
    with pytest.raises(ValueError, match="common prediction seal changed"):
        pilot.score_sealed(tmp_path, samples)


def test_existing_run_rejected_without_gpu_or_appending(tmp_path, monkeypatch):
    config = {"output_dir": str(tmp_path)}
    write(tmp_path / "registration.json", config)
    lock = tmp_path / "run_started.lock"
    lock.write_text("original")
    monkeypatch.setattr(pilot, "validate", lambda config: ({}, {}, {}, {}))
    monkeypatch.setattr(pilot, "data", lambda old: pytest.fail("existing run must not read data"))
    monkeypatch.setattr(pilot.source, "check_gpu_resource", lambda resource: pytest.fail("GPU touched"))
    with pytest.raises(ValueError, match="no append/retry"):
        pilot.run(config)
    assert lock.read_text() == "original"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["registration.json", "run_started.lock"]


def test_native_json_is_hash_only_even_when_manifest_registers_it(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    native = write(tmp_path / "native_references.json", {"references": ["DO_NOT_PARSE"]})
    manifest = write(tmp_path / "manifest.json", {"assets": [spec(native)]})
    result = write(tmp_path / "result.json", {})
    write(tmp_path / "registration.json", {})
    original_read = Path.read_text

    def guarded_read(path, *args, **kwargs):
        if path == native:
            pytest.fail("Native references JSON was parsed")
        return original_read(path, *args, **kwargs)

    monkeypatch.setattr(Path, "read_text", guarded_read)
    old = {"inputs": {"protected_assets_manifest": spec(manifest)}, "qwen": {"path": str(tmp_path), "files": {}}}
    frozen = pilot.frozen_inputs({"rollback_result": spec(result), "extra_asset": spec(native)}, {}, {}, old)
    assert frozen[str(native)] == spec(native)["sha256"]
    native.write_text("changed reference bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pilot.frozen_inputs({"rollback_result": spec(result)}, {}, {}, old)


def test_first_run_failure_is_recorded_and_all_further_calls_do_not_append(tmp_path, monkeypatch):
    config = {"output_dir": str(tmp_path)}
    calls = []

    def failing_run(config):
        calls.append("train")
        (tmp_path / "run_started.lock").write_text("started")
        raise FloatingPointError("nonfinite loss; no automatic retraining")

    monkeypatch.setattr(pilot, "_run", failing_run)
    with pytest.raises(FloatingPointError, match="nonfinite"):
        pilot.run(config)
    failure = (tmp_path / "failure.json").read_bytes()
    assert b'"automatic_retraining": false' in failure
    with pytest.raises(ValueError, match="no append/retry"):
        pilot.run(config)
    assert calls == ["train"]
    assert (tmp_path / "failure.json").read_bytes() == failure


def test_preflight_failure_also_blocks_retry_without_starting_training(tmp_path, monkeypatch):
    def fail(config):
        raise ValueError("prepared hash changed")

    monkeypatch.setattr(pilot, "_run", fail)
    with pytest.raises(ValueError, match="prepared hash"):
        pilot.run({"output_dir": str(tmp_path)})
    assert not (tmp_path / "run_started.lock").exists()
    assert (tmp_path / "failure.json").exists()
    with pytest.raises(ValueError, match="no append/retry"):
        pilot.run({"output_dir": str(tmp_path)})
