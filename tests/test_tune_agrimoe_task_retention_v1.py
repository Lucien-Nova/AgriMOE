from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from torch import nn

from scripts import tune_agrimoe_task_retention_v1 as pilot


def spec(path):
    return {"path": str(path), "sha256": pilot.source.sha256_file(path)}


def write(path, value):
    pilot.source._write_json(path, value)
    return path


def test_contract_only_task_weight_loss_changes():
    assert pilot.SCHEMA == "agrimoe.task_retention.v1"
    assert pilot.TRAINING == pilot.connector.TRAINING
    assert pilot.ARMS == ("joint", "plant_weight2")
    assert pilot.GROUP_LEARNING_RATES["joint"] == dict.fromkeys(("bridge", "lora", "moe"), 1e-4)
    assert pilot.GROUP_LEARNING_RATES["plant_weight2"] == {"bridge": 1e-4, "lora": 1e-4, "moe": 1e-4}
    assert pilot.GATE["apply_to"] == ["joint_vs_plant_weight2", "frozen_parent_vs_plant_weight2"]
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
    assert pilot.select_train is pilot.connector.select_train
    assert pilot.data is pilot.connector.data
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


@pytest.mark.parametrize("field", ("schema", "training", "group_learning_rates", "gate", "scope", "weight_contract"))
def test_validate_rejects_contract_drift_before_loading_inputs(field):
    config = {"schema": pilot.SCHEMA, "training": deepcopy(pilot.TRAINING),
              "group_learning_rates": deepcopy(pilot.GROUP_LEARNING_RATES),
              "gate": deepcopy(pilot.GATE), "scope": deepcopy(pilot.SCOPE),
              "weight_contract": deepcopy(pilot.WEIGHT_CONTRACT)}
    config[field] = None
    with pytest.raises(ValueError, match="fixed"):
        pilot.validate(config)


def source_specs(tmp_path):
    folder = tmp_path / "previous"
    folder.mkdir(exist_ok=True)
    prepare = write(folder / "prepare.json", {"train_id_sha256": pilot.SOURCE_TRAIN_ID_SHA256})
    registration = write(folder / "registration.json", {"output_dir": str(folder)})
    audit = write(folder / "audit.json", {"prepare_sha256": spec(prepare)["sha256"]})
    return {"source_registration": spec(registration), "source_audit": spec(audit)}


def test_frozen_inputs_include_nested_models_runtime_and_source_prepare(tmp_path, monkeypatch):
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
    config = {**source_specs(tmp_path), "source_result": spec(result)}
    frozen = pilot.frozen_inputs(config, {"source_registration": spec(nested)}, {}, old)
    for path in (runtime, audit_runtime, model, shard, leaf, nested, result):
        assert frozen[str(path)] == spec(path)["sha256"]
    runtime.write_text("# changed\n")
    assert pilot.frozen_inputs(config, {}, {}, old) != frozen
    leaf.write_bytes(b"tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pilot.frozen_inputs(config, {"source_registration": spec(nested)}, {}, old)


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
        for name in ("checkpoint_final.pt", "updates.json", "optimizer_start_audit.json", "frozen_parameter_audit.json", "initial_small_checkpoint.pt"):
            (folder / name).write_text("{}")
    seal = pilot.seal_predictions(tmp_path, samples, {"baseline_predictions": parent})
    assert seal["sealed_before_scoring"]
    assert "parent_reference.json" in seal["artifacts"]
    comparisons = pilot.score_sealed(tmp_path, samples)
    assert set(comparisons) == {"joint_vs_plant_weight2", "frozen_parent_vs_plant_weight2", "joint_vs_parent"}
    assert all(not pilot.acceptance(comparisons[name]) for name in pilot.GATE["apply_to"])
    (tmp_path / "plant_weight2" / "predictions.json").write_text("{}")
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
    config = {**source_specs(tmp_path), "source_result": spec(result), "extra_asset": spec(native)}
    frozen = pilot.frozen_inputs(config, {}, {}, old)
    assert frozen[str(native)] == spec(native)["sha256"]
    native.write_text("changed reference bytes")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pilot.frozen_inputs(config, {}, {}, old)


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


def _prediction(values):
    return {"per_sample_language_loss": torch.tensor(values, dtype=torch.float32, requires_grad=True),
            "stage2_loss": torch.tensor(3.0), "moe_loss": torch.tensor(0.25)}


def test_control_uses_registered_objective_exactly_and_candidate_normalizes_fixed_train_mean():
    control = _prediction([1.0, 3.0])
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
    reference = _prediction([1.0, 3.0])
    expected, expected_language = objective_aligned_loss(reference, objective="sample-balanced", auxiliary_weight=0.0)
    expected.backward()
    actual, actual_language = pilot.weighted_objective(control, [1, 0], [1.0, 1.0], 1.0)
    assert torch.equal(actual, expected)
    assert torch.equal(actual_language, expected_language)
    actual.backward()
    assert torch.equal(control["per_sample_language_loss"].grad,
                       reference["per_sample_language_loss"].grad)

    candidate = _prediction([2.0, 4.0])
    loss, language = pilot.weighted_objective(candidate, [0, 0], [1.0, 1.0], 1.5)
    assert torch.allclose(language, torch.tensor(2.0))
    assert torch.allclose(loss, torch.tensor(2.25))
    loss.backward()
    assert torch.allclose(candidate["per_sample_language_loss"].grad,
                          torch.tensor([1 / 3, 1 / 3]))


def test_plant_weight2_weights_and_fixed_normalizer_are_arm_specific():
    samples = [SimpleNamespace(stage2=SimpleNamespace(semantics=SimpleNamespace(task_id=i % 2),
                                                       sample_id=f"s::{i}", pair_id=i))
               for i in range(512)]
    task_ids, weights, normalizer = pilot.train_weights(samples, "joint")
    assert weights == [1.0] * 512 and normalizer == 1.0
    task_ids, weights, normalizer = pilot.train_weights(samples, "plant_weight2")
    assert weights.count(2.0) == 256 and weights.count(1.0) == 256
    assert normalizer == 1.5


@pytest.mark.parametrize("task_ids,weights,normalizer,match", [
    ([1], [-1.0], 1.0, "positive"),
    ([1], [float("nan")], 1.0, "positive"),
    ([1], [1.0], 0.0, "normalizer"),
    ([1], [1.0, 1.0], 1.0, "length"),
])
def test_invalid_weight_contract_is_rejected(task_ids, weights, normalizer, match):
    with pytest.raises(ValueError, match=match):
        pilot.weighted_objective(_prediction([1.0]), task_ids, weights, normalizer)


def test_nonfinite_language_loss_and_shape_are_rejected():
    with pytest.raises(ValueError, match="finite"):
        pilot.weighted_objective(_prediction([float("inf")]), [0], [1.0], 1.0)
    with pytest.raises(ValueError, match="shape"):
        pilot.weighted_objective(_prediction([1.0, 2.0]), [0], [1.0], 1.0)


@pytest.mark.parametrize("task_id", [-1, 6, 1.0, 1.5, True, "1", torch.tensor(1.5)])
def test_public_task_id_rejects_invalid_mapping(task_id):
    sample = SimpleNamespace(stage2=SimpleNamespace(semantics=SimpleNamespace(task_id=task_id)))
    with pytest.raises(ValueError, match="task_id"):
        pilot.sample_task_id(sample)


def test_public_integer_tensor_scalar_is_explicitly_supported():
    sample = SimpleNamespace(stage2=SimpleNamespace(semantics=SimpleNamespace(task_id=torch.tensor(1))))
    assert pilot.sample_task_id(sample) == 1


@pytest.mark.parametrize("ids,weights,normalizer", [
    ([6], [1.0], 1.0), ([True], [1.0], 1.0), ([1.5], [1.0], 1.0),
    ([1], [0.0], 1.0), ([1], [1.0], float("inf")), ([1], [1.0], -1.0),
])
def test_objective_rejects_invalid_inputs(ids, weights, normalizer):
    with pytest.raises(ValueError):
        pilot.weighted_objective(_prediction([1.0]), ids, weights, normalizer)


@pytest.mark.parametrize("name", ["moe_loss", "stage2_loss"])
def test_objective_rejects_nonfinite_regularizers(name):
    prediction = _prediction([1.0])
    prediction[name] = torch.tensor(float("nan"))
    with pytest.raises(ValueError, match="finite"):
        pilot.weighted_objective(prediction, [0], [1.0], 1.0)


def test_manifest_size_specs_are_directly_hashed_and_transitively_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(pilot, "ROOT", tmp_path)
    config = source_specs(tmp_path)
    leaf = tmp_path / "Test_answers.json"
    leaf.write_text("not JSON; hash only")
    leaf_spec = {**spec(leaf), "size": leaf.stat().st_size}
    manifest = write(tmp_path / "paper.json", {"artifacts": [leaf_spec]})
    config["paper_evidence_manifests"] = [{**spec(manifest), "size": manifest.stat().st_size}]
    old = {"qwen": {"path": str(tmp_path), "files": {}}}
    frozen = pilot.frozen_inputs(config, {}, {}, old)
    assert frozen[str(leaf)] == leaf_spec["sha256"]
    assert frozen[str(manifest)] == spec(manifest)["sha256"]
    with pytest.raises(ValueError, match="size mismatch"):
        pilot.checked({**leaf_spec, "size": leaf_spec["size"] + 1})
    leaf.write_text("tampered")
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        pilot.frozen_inputs(config, {}, {}, old)


def test_prepare_train_ids_and_hash_must_equal_the_previous_fixed_cohort(tmp_path, monkeypatch):
    samples = [SimpleNamespace(stage2=SimpleNamespace(sample_id=f"a::{i}",
                         semantics=SimpleNamespace(task_id=i % 6))) for i in range(512)]
    calibration = samples[:256]
    ids = [pilot.source._sample_id(sample) for sample in samples]
    source_prepare = {"train_ids": ids, "train_id_sha256": pilot.SOURCE_TRAIN_ID_SHA256}
    monkeypatch.setattr(pilot, "_source_prepare", lambda config: source_prepare)
    monkeypatch.setattr(pilot.contracts, "identity", lambda rows: (
        pilot.SOURCE_TRAIN_ID_SHA256 if len(rows) == 512 else "calibration"))
    audit_path = write(tmp_path / "optimizer.json", {"trainable_names": {
        "bridge": ["bridge.weight"], "lora": ["lora.weight"], "moe": ["moe.weight"]}})
    monkeypatch.setattr(pilot, "frozen_inputs", lambda *args: {})
    monkeypatch.setattr(pilot, "runtime_files", lambda: [])
    monkeypatch.setattr(pilot.source, "protected_assets", lambda old: [])
    record = pilot.prepared_record({}, {}, {"cohort_id_sha256": "calibration"},
                                   {"optimizer_audit": audit_path}, {}, samples, calibration)
    assert record["train_id_sha256"] == "1cd7f97322f49a9dabdf439f1b4f9cde93dc319ce89ebdb3db8d9eb27f9474d7"
    assert record["train_ids"] == source_prepare["train_ids"]
    assert record["train_task_ids"] == [i % 6 for i in range(512)]
    assert record["weight_contract"] == pilot.WEIGHT_CONTRACT
    assert record["train_weights"] == [2.0 if task == 1 else 1.0 for task in record["train_task_ids"]]
    assert "weights" not in record and "task_ids" not in record
    assert "base_frozen_runtime_fingerprints" not in record
    assert "task_weight_contract" not in record
    assert sum(record["counts"].values()) == 512
    source_prepare["train_ids"] = list(reversed(ids))
    with pytest.raises(ValueError, match="Train IDs differ"):
        pilot.prepared_record({}, {}, {"cohort_id_sha256": "calibration"}, {}, {}, samples, calibration)
    source_prepare["train_ids"] = ids
    monkeypatch.setattr(pilot.contracts, "identity", lambda rows: "wrong" if len(rows) == 512 else "calibration")
    with pytest.raises(ValueError, match="Train IDs differ"):
        pilot.prepared_record({}, {}, {"cohort_id_sha256": "calibration"}, {}, {}, samples, calibration)


def validated_config_fixture(tmp_path, monkeypatch, manifest_counts=(32, 56, 39)):
    artifact = write(tmp_path / "asset.json", {})
    manifests = [spec(write(tmp_path / f"paper_{count}.json", {
        "artifacts": [{**spec(artifact), "size": artifact.stat().st_size}] * count}))
        for count in manifest_counts]
    gpu_uuid = "GPU-abd59f3c-32e3-aeca-8b87-94720edc5d25"
    registration = write(tmp_path / "source.json", {
        "schema": "agrimoe.moe_lr_retention.v1", "paper_evidence_manifests": manifests[:2],
        "resource": {"gpu_uuid": gpu_uuid}})
    result = write(tmp_path / "result.json", {
        "schema": "agrimoe.moe_lr_retention.result.v1", "status": "COMPLETE", "promote": False,
        "continue_gate_passed": False,
        "gate_results": dict.fromkeys(pilot.previous.GATE["apply_to"], False),
        "next_step": "STOP_THIS_RECIPE_NO_SCALE_NO_CONFIRMATION"})
    audit = write(tmp_path / "audit.json", {
        "schema": "agrimoe.moe_lr_retention.completion_audit.v3", "status": "AUDIT_PASS",
        "promote": False, "continue_gate_passed": False,
        "result_sha256": spec(result)["sha256"], "registration_sha256": spec(registration)["sha256"]})
    nested = ({"nested": True}, {"prior": True}, {"paths": True}, {"old": True})
    calls = []
    monkeypatch.setattr(pilot.previous, "validate", lambda value: calls.append(value) or nested)
    config = {"schema": pilot.SCHEMA, "training": deepcopy(pilot.TRAINING),
              "group_learning_rates": deepcopy(pilot.GROUP_LEARNING_RATES),
              "weight_contract": deepcopy(pilot.WEIGHT_CONTRACT),
              "scope": deepcopy(pilot.SCOPE), "gate": deepcopy(pilot.GATE),
              "source_registration": spec(registration), "source_result": spec(result),
              "source_audit": spec(audit), "paper_evidence_manifests": manifests,
              "code": {name: spec(pilot.ROOT / name) for name in pilot.REQUIRED_CODE},
              "resource": {"gpu_uuid": gpu_uuid, "min_free_bytes": 30000 * 1024 * 1024,
                           "require_no_compute_apps": True},
              "output_dir": str(tmp_path / "new_run")}
    return config, nested, calls


@pytest.mark.parametrize("manifest_counts", [(32, 56, 39), (56, 32, 39)])
def test_validate_reuses_previous_validator_and_nested_paths(tmp_path, monkeypatch, manifest_counts):
    config, nested, calls = validated_config_fixture(tmp_path, monkeypatch, manifest_counts)
    assert pilot.validate(config) == nested
    assert calls[0]["schema"] == "agrimoe.moe_lr_retention.v1"


@pytest.mark.parametrize("field,value", [
    ("status", "FAILED"), ("continue_gate_passed", True),
    ("next_step", "REGISTER_SCALE_AND_THREE_SEEDS"),
])
def test_validate_requires_completed_failed_source_recipe(tmp_path, monkeypatch, field, value):
    import json
    config, _, _ = validated_config_fixture(tmp_path, monkeypatch)
    path = Path(config["source_result"]["path"])
    result = json.loads(path.read_text())
    result[field] = value
    write(path, result)
    config["source_result"] = spec(path)
    audit_path = Path(config["source_audit"]["path"])
    audit = json.loads(audit_path.read_text())
    audit["result_sha256"] = config["source_result"]["sha256"]
    write(audit_path, audit)
    config["source_audit"] = spec(audit_path)
    with pytest.raises(ValueError, match="source|previous"):
        pilot.validate(config)


def test_validate_rejects_audit_result_hash_binding_drift(tmp_path, monkeypatch):
    import json
    config, _, _ = validated_config_fixture(tmp_path, monkeypatch)
    path = Path(config["source_audit"]["path"])
    audit = json.loads(path.read_text())
    audit["result_sha256"] = "0" * 64
    write(path, audit)
    config["source_audit"] = spec(path)
    with pytest.raises(ValueError, match="audit hash"):
        pilot.validate(config)


def test_initial_small_cpu_fingerprint_is_independently_recomputable():
    state = {"moe.weight": torch.ones(2, dtype=torch.bfloat16), "bridge.bias": torch.zeros(2)}
    assert pilot.initial_small_fingerprint(state) == pilot.tensor_fingerprint(state, sorted(state))
    changed = {name: value.clone() for name, value in state.items()}
    changed["moe.weight"][0] = 2
    assert pilot.initial_small_fingerprint(state) != pilot.initial_small_fingerprint(changed)


@pytest.mark.parametrize("mutation", ["missing", "extra", "schema"])
def test_score_seal_rejects_nonexact_artifact_set_before_scoring(tmp_path, monkeypatch, mutation):
    import json
    samples = []
    write(tmp_path / "registration.json", {})
    names = {f"{arm}/{name}" for arm in pilot.ARMS for name in pilot.SEALED_FILES}
    names |= set(pilot.COMMON_SEALED_FILES)
    artifacts = {}
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(exist_ok=True)
        write(path, {})
        artifacts[name] = spec(path)["sha256"]
    seal = {"schema": "agrimoe.task_retention.seal.v1", "sealed_before_scoring": True,
            "artifacts": artifacts, "registration_sha256": spec(tmp_path / "registration.json")["sha256"],
            "cohort_id_sha256": pilot.contracts.identity(samples)}
    if mutation == "missing":
        del artifacts["joint/initial_small_checkpoint.pt"]
    elif mutation == "extra":
        artifacts["../arbitrary.json"] = "0" * 64
    else:
        seal["schema"] = "wrong"
    write(tmp_path / "prediction_seal.json", seal)
    monkeypatch.setattr(pilot.source, "_score_seal", lambda *args: pytest.fail("scoring before expected-set verification"))
    with pytest.raises(ValueError, match="common prediction seal changed"):
        pilot.score_sealed(tmp_path, samples)
    assert "checkpoint_final.pt.sentinel" not in pilot.SEALED_FILES
    assert "initial_small_checkpoint.pt" in pilot.SEALED_FILES


def test_validate_rejects_wrong_manifest_counts(tmp_path, monkeypatch):
    config, _, _ = validated_config_fixture(tmp_path, monkeypatch, (56, 32, 38))
    with pytest.raises(ValueError, match="manifest count"):
        pilot.validate(config)


def test_validate_preserves_inherited_manifest_order(tmp_path, monkeypatch):
    config, _, _ = validated_config_fixture(tmp_path, monkeypatch, (56, 32, 39))
    config["paper_evidence_manifests"][:2] = reversed(config["paper_evidence_manifests"][:2])
    with pytest.raises(ValueError, match="inherited unchanged"):
        pilot.validate(config)
