import copy
import importlib.util
import json
import math
from pathlib import Path

import pytest
import torch

_spec = importlib.util.spec_from_file_location(
    "moe_lr_audit", Path(__file__).resolve().parents[1] / "scripts" /
    "audit_agrimoe_moe_lr_retention_v1.py",
)
audit = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(audit)


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2))
    return path


def spec(path):
    return {"path": str(path), "sha256": audit.sha256_file(path)}


def state_fixture(arm):
    initial = {role + ".weight": torch.ones(2) for role in ("bridge", "lora", "moe")}
    roles = {role: [role + ".weight"] for role in ("bridge", "lora", "moe")}
    active = roles
    frozen = sorted(set(initial) - {n for ns in active.values() for n in ns})
    fingerprint = audit.tensor_fingerprint(initial, frozen)
    start = {"arm": arm, "active_names": active, "frozen_names": frozen,
             "group_learning_rates": {r: (2.5e-5 if arm == "moe_lr_quarter" and r == "moe" else 1e-4) for r in roles},
             "fresh_optimizer_state_entries": 0,
             "initial_fingerprint": audit.tensor_fingerprint(initial, list(initial)),
             "frozen_fingerprint": fingerprint, "training_capacity_factor": [1.25],
             "trainable_parameter_count": sum(initial[n].numel() for ns in active.values() for n in ns)}
    final = {"arm": arm, "updates": 64,
             "trainable_model": {n: v + (1 if n not in frozen else 0) for n, v in initial.items()}}
    frozen_audit = {"unchanged": True, "before": fingerprint, "after": fingerprint}
    return initial, final, start, frozen_audit, roles


def trace(ids, active, arm="joint"):
    return [{"update": i, "exposures": i * 8, "sample_ids": ids[(i - 1) * 8:i * 8],
             "group_learning_rates": {r: audit.GROUP_LEARNING_RATES[arm][r] for r in active},
             "mean_loss": 1., "moe_loss": .1, "preclip_global_norm": 1.,
             "roles": {r: {"registered_tensors": len(ns), "gradient_tensors": len(ns),
                           "changed_tensors": len(ns), "preclip_norm": 1.,
                           "update_norm": .1, "parameter_norm": 2.} for r, ns in active.items()}}
            for i in range(1, 65)]


def rows(prediction):
    return [{"sample_id": f"dataset::{i}", "task": f"dataset::task{i % 2}",
             "prediction": prediction, "reference": "healthy leaf",
             "token_f1": audit.answer_token_f1(prediction, "healthy leaf")} for i in range(256)]


def raw(scored):
    raw_rows = [{k: r[k] for k in ("sample_id", "task", "prediction")} for r in scored]
    return {"status": "SEALED", "rows": raw_rows,
            "ordered_id_hash": audit.id_hash([r["sample_id"] for r in scored])}


@pytest.mark.parametrize("arm", audit.ARMS)
def test_trace_exact_unique_one_pass(arm):
    ids = [f"train::{i}" for i in range(512)]
    active = state_fixture(arm)[2]["active_names"]
    history = trace(ids, active, arm)
    result = audit.validate_trace(history, ids, active, arm)
    assert result["finite_gradient_steps"] == result["nonzero_update_steps"] == 64
    for bad in (history[:-1], history[::-1]):
        with pytest.raises(ValueError):
            audit.validate_trace(bad, ids, active)
    changed = copy.deepcopy(history)
    changed[2]["sample_ids"].reverse()
    with pytest.raises(ValueError, match="ordered"):
        audit.validate_trace(changed, ids, active, arm)
    with pytest.raises(ValueError, match="budget"):
        audit.validate_trace(history, ids[:-1] + [ids[0]], active)


@pytest.mark.parametrize("field,value", [("preclip_norm", float("nan")), ("update_norm", 0.),
                                         ("changed_tensors", 0), ("gradient_tensors", 0)])
def test_trace_rejects_nonfinite_or_zero_updates(field, value):
    ids = [str(i) for i in range(512)]
    active = {"bridge": ["bridge.weight"]}
    history = trace(ids, active)
    history[40]["roles"]["bridge"][field] = value
    with pytest.raises(ValueError):
        audit.validate_trace(history, ids, active)


@pytest.mark.parametrize("arm", audit.ARMS)
def test_checkpoint_topology_fresh_state_and_actual_change(arm):
    args = state_fixture(arm)
    assert audit.validate_checkpoint(*args, arm)["changed_active_tensors"]["bridge"] == 1
    bad = copy.deepcopy(args)
    bad[2]["fresh_optimizer_state_entries"] = 1
    with pytest.raises(ValueError, match="moments"):
        audit.validate_checkpoint(*bad, arm)
    bad = copy.deepcopy(args)
    bad[1]["trainable_model"].pop("moe.weight")
    with pytest.raises(ValueError, match="keyset"):
        audit.validate_checkpoint(*bad, arm)
    bad = copy.deepcopy(args)
    bad[2]["frozen_names"] = ["bridge.weight"]
    with pytest.raises(ValueError, match="frozen list"):
        audit.validate_checkpoint(*bad, arm)
    bad = copy.deepcopy(args)
    bad[1]["trainable_model"]["bridge.weight"] = bad[0]["bridge.weight"].clone()
    with pytest.raises(ValueError, match="did not change"):
        audit.validate_checkpoint(*bad, arm)


@pytest.mark.parametrize("arm", audit.ARMS)
@pytest.mark.parametrize("role", ["bridge", "lora", "moe"])
def test_exact_group_learning_rates(arm, role):
    args = state_fixture(arm)
    args[2]["group_learning_rates"][role] *= 2
    with pytest.raises(ValueError, match="learning rates"):
        audit.validate_checkpoint(*args, arm)


def test_cpu_checkpoint_loader(tmp_path, monkeypatch):
    path = tmp_path / "tiny.pt"
    torch.save({"trainable_model": {"x": torch.ones(2, dtype=torch.bfloat16)}}, path)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    assert audit.load_small_checkpoint(path)["trainable_model"]["x"].device.type == "cpu"
    with path.open("wb") as stream:
        stream.truncate(128 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="large"):
        audit.load_small_checkpoint(path)


def test_independent_metrics_bootstrap_and_both_gates():
    before, after = rows("wrong"), rows("healthy leaf")
    comparison = audit.compare(before, after)
    assert comparison == audit.compare(before, after)
    assert comparison["after"]["micro_exact_match"] == 1.
    assert comparison["paired_macro_token_f1"]["gain"] == 1.
    assert comparison["paired_macro_token_f1"]["ci_lower"] == 1.
    assert comparison["paired_macro_token_f1"]["repeats"] == 2000
    assert comparison["paired_macro_token_f1"]["seed"] == 20261013
    assert audit.gate(comparison)
    assert not (audit.gate(comparison) and audit.gate(audit.compare(after, after)))
    for key, value in (("gain", .019), ("ci_lower", 0.), ("max_task_drop", -.021)):
        changed = copy.deepcopy(comparison)
        changed["paired_macro_token_f1"][key] = value
        assert not audit.gate(changed)
    changed = copy.deepcopy(comparison)
    changed["after"]["micro_token_f1"] = -.01
    assert not audit.gate(changed)
    assert audit.answer_token_f1("Leaf leaf disease!", "leaf disease") == pytest.approx(.8)
    assert audit.normalized_exact_match("Healthy, LEAF!", "healthy leaf") == 1.
    assert audit.answer_token_f1("", "") == 1.
    assert math.isfinite(audit.answer_token_f1("", "leaf"))


def test_macro_weights_tasks_not_samples():
    cohort = rows("wrong")[:3]
    cohort[0]["prediction"] = "healthy leaf"
    cohort[0]["task"] = "a::task0"
    cohort[1]["task"] = cohort[2]["task"] = "a::task1"
    values = audit.metrics(cohort)
    assert values["micro_token_f1"] == pytest.approx(1 / 3)
    assert values["macro_dataset_task_token_f1"] == .5


def test_raw_scored_alignment_and_reference_pairing():
    scored = rows("healthy leaf")
    sealed = raw(scored)
    assert audit.validate_rows(sealed, scored, sealed["ordered_id_hash"]) == scored
    changed = copy.deepcopy(scored)
    changed[0]["sample_id"] = "wrong"
    with pytest.raises(ValueError, match="raw/scored"):
        audit.validate_rows(sealed, changed, sealed["ordered_id_hash"])
    changed = copy.deepcopy(scored)
    changed[0]["token_f1"] = .2
    with pytest.raises(ValueError, match="F1"):
        audit.validate_rows(sealed, changed, sealed["ordered_id_hash"])
    changed = copy.deepcopy(scored)
    changed[0]["reference"] = "disease"
    with pytest.raises(ValueError, match="reference"):
        audit.compare(scored, changed)


def completed_fixture(tmp_path):
    out = tmp_path / "outputs" / "agrimoe_connector_alignment_20261013_v2"
    baseline_dir = tmp_path / "old" / "fixed"
    initial, _, _, _, roles = state_fixture("joint")
    baseline_dir.mkdir(parents=True)
    torch.save({"trainable_model": initial}, baseline_dir / "checkpoint_final.pt")
    parent = rows("wrong")
    write(baseline_dir / "predictions.json", raw(parent))
    write(baseline_dir / "predictions_scored.json", parent)
    optimizer = write(baseline_dir / "optimizer_start_audit.json", {"trainable_names": roles})
    evidence = [spec(baseline_dir / "predictions_scored.json")]
    for i in range(19):
        evidence.append(spec(write(tmp_path / "evidence" / f"{i}.json", {"index": i})))
    evidence_path = write(tmp_path / "old20.json", {"artifacts": evidence})
    assets = [spec(write(tmp_path / "protected" / f"{i}.json", {"index": i})) for i in range(9)]
    assets_path = write(tmp_path / "assets.json", {"assets": assets})
    old = write(tmp_path / "old_registration.json", {"inputs": {"protected_assets_manifest": spec(assets_path)}})
    baseline_seal = write(tmp_path / "baseline_seal.json", {"sealed_before_scoring": True,
        "artifacts": {"fixed/predictions.json": audit.sha256_file(baseline_dir / "predictions.json"),
                      "fixed/checkpoint_final.pt": audit.sha256_file(baseline_dir / "checkpoint_final.pt")}})
    prior = write(tmp_path / "prior.json", {"cohort_id_sha256": raw(parent)["ordered_id_hash"],
        "artifacts": {"source_registration": spec(old), "baseline_seal": spec(baseline_seal),
                      "baseline_predictions": spec(baseline_dir / "predictions.json"),
                      "checkpoint": spec(baseline_dir / "checkpoint_final.pt"),
                      "optimizer_audit": spec(optimizer), "prior_evidence_manifest": spec(evidence_path)}})
    visual = write(tmp_path / "visual.json", {"contract_registration": spec(prior)})
    visual_result = write(tmp_path / "visual_result.json", {"status": "COMPLETE"})
    visual_audit = write(tmp_path / "visual_audit.json", {"status": "AUDIT_PASS"})
    code = tmp_path / "sealed_code.py"
    code.write_text("# synthetic registered code\n")
    config = {"schema": "agrimoe.moe_lr_retention.v1", "training": audit.TRAINING,
              "gate": audit.GATE, "scope": audit.SCOPE, "output_dir": str(out),
              "code": {"fixture": spec(code)}, "visual_path_registration": spec(visual),
              "visual_path_result": spec(visual_result), "visual_path_audit": spec(visual_audit)}
    parent_registration = write(tmp_path / "parent_registration.json", {
        k: config[k] for k in ("visual_path_registration", "visual_path_result", "visual_path_audit")})
    config["parent_registration"] = spec(parent_registration)
    config["group_learning_rates"] = audit.GROUP_LEARNING_RATES
    rollback_dir = tmp_path / "rollback"
    write(rollback_dir / "registration.json", {
        "artifacts": {"connector_registration": spec(parent_registration)}, "code": {}})
    rollback_result = write(rollback_dir / "result.json", {"status": "COMPLETE", "promote": False,
        "total_optimizer_updates": 0, "joint_predictions_reproduced": True})
    config["rollback_result"] = spec(rollback_result)
    config["rollback_audit"] = spec(write(rollback_dir / "audit.json", {
        "status": "AUDIT_PASS", "promote": False, "optimizer_updates": 0,
        "result_sha256": audit.sha256_file(rollback_result)}))
    config["paper_evidence_manifests"] = []
    for count in (32, 56):
        items = [spec(write(tmp_path / "paper" / str(count) / f"{i}.json", {"i": i}))
                 for i in range(count)]
        config["paper_evidence_manifests"].append(spec(write(
            tmp_path / f"paper{count}.json", {"artifacts": items})))
    config_path = write(tmp_path / "config_v2.json", config)
    write(out / "registration.json", config)
    ids = [f"{dataset}::{i}" for dataset in ("a", "b") for i in range(256)]
    all_inputs = {str(code): audit.sha256_file(code)}
    seen = set()
    def collect(value):
        if isinstance(value, dict):
            if {"path", "sha256"} <= set(value):
                path = Path(value["path"])
                all_inputs[str(path.resolve())] = value["sha256"]
                if path.suffix == ".json" and path not in seen:
                    seen.add(path)
                    collect(audit.read_json(path))
            else:
                for item in value.values():
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)
    collect(config)
    all_inputs[str((rollback_dir / "registration.json").resolve())] = audit.sha256_file(rollback_dir / "registration.json")
    collect(audit.read_json(rollback_dir / "registration.json"))
    verified = [{**item, "size": Path(item["path"]).stat().st_size} for item in assets]
    write(out / "prepare.json", {"train_ids": ids,
        "groups": roles, "calibration_ids": [r["sample_id"] for r in parent],
        "protected_assets": verified, "train_id_sha256": audit.id_hash(ids),
        "calibration_id_sha256": raw(parent)["ordered_id_hash"], "unique_train_count": 512,
        "calibration_count": 256, "inputs_sha256": all_inputs})
    scored = {"joint": parent, "moe_lr_quarter": rows("healthy leaf")}
    for arm in audit.ARMS:
        folder = out / arm
        _, final, start, frozen, _ = state_fixture(arm)
        write(folder / "optimizer_start_audit.json", start)
        write(folder / "frozen_parameter_audit.json", frozen)
        write(folder / "updates.json", trace(ids, start["active_names"], arm))
        write(folder / "predictions.json", raw(scored[arm]))
        torch.save(final, folder / "checkpoint_final.pt")
    seal = {"sealed_before_scoring": True, "registration_sha256": audit.sha256_file(out / "registration.json"),
            "artifacts": {f"{arm}/{name}": audit.sha256_file(out / arm / name)
                          for arm in audit.ARMS for name in audit.SEALED_FILES}}
    write(out / "parent_reference.json", raw(parent))
    verified = [{**item, "size": Path(item["path"]).stat().st_size} for item in assets]
    write(out / "protected_assets_before.json", verified)
    seal["cohort_id_sha256"] = raw(parent)["ordered_id_hash"]
    for name in ("parent_reference.json", "prepare.json", "protected_assets_before.json"):
        seal["artifacts"][name] = audit.sha256_file(out / name)
    write(out / "prediction_seal.json", seal)
    write(out / "parent_scored.json", parent)
    for arm in audit.ARMS:
        write(out / arm / "scored.json", scored[arm])
    verified = [{**s, "size": Path(s["path"]).stat().st_size} for s in assets]
    write(out / "protected_assets_before.json", verified)
    write(out / "protected_assets_verified.json", verified)
    comparison = audit.compare(parent, scored["moe_lr_quarter"])
    write(out / "result.json", {"schema": "agrimoe.moe_lr_retention.result.v1", "status": "COMPLETE",
        "arms": list(audit.ARMS), "protected_assets_unchanged": True,
        **{k: config[k] for k in ("parent_registration", "rollback_result", "rollback_audit")}, "scope": audit.SCOPE, "training": audit.TRAINING,
        "promote": False, "comparisons": {"joint_vs_moe_lr_quarter": comparison,
        "frozen_parent_vs_moe_lr_quarter": comparison, "joint_vs_parent": audit.compare(parent, parent)},
        "gate": audit.GATE, "gate_results": {k: True for k in audit.GATE["apply_to"]},
        "group_learning_rates": audit.GROUP_LEARNING_RATES,
        "actual_group_learning_rates": audit.GROUP_LEARNING_RATES,
        "initial_fingerprint": audit.tensor_fingerprint(initial, list(initial)),
        "train_id_sha256": audit.id_hash(ids), "calibration_id_sha256": raw(parent)["ordered_id_hash"],
        "prediction_seal_sha256": audit.sha256_file(out / "prediction_seal.json"),
        "artifacts": seal["artifacts"],
        "continue_gate_passed": True, "total_optimizer_updates": 128, "total_train_exposures": 1024,
        "unique_train_count_per_arm": 512, "calibration_count_per_arm": 256,
        "initial_weights_equal": True, "next_step": "REGISTER_SCALE_AND_THREE_SEEDS"})
    write(out / "pipeline_status.json", {"phase": "COMPLETE"})
    (out / "exit_code.txt").write_text("0\n")
    return config_path, out


def test_full_cpu_audit_dynamic_v2_output_and_exclusive_report(tmp_path, monkeypatch):
    config, out = completed_fixture(tmp_path)
    before = {p: audit.sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    report = audit.audit(config)
    assert report["status"] == "AUDIT_PASS" and report["promote"] is False
    assert report["verification_model_forwards"] == 0
    assert report["arms"]["moe_lr_quarter"]["checkpoint"]["frozen_tensor_count"] == 0
    assert len(report["protected_assets"]) == 9
    assert len(report["prior_evidence_artifacts"]) == 20
    assert set(p for p in tmp_path.rglob("*") if p.is_file()) - set(before) == {out / "completion_audit.json"}
    assert all(audit.sha256_file(p) == digest for p, digest in before.items())
    with pytest.raises(ValueError, match="already exists"):
        audit.audit(config)


@pytest.mark.parametrize("failure", ["incomplete", "exit", "seal", "hash", "registration"])
def test_fail_closed_before_any_reference_read(tmp_path, monkeypatch, failure):
    config, out = completed_fixture(tmp_path)
    if failure == "incomplete":
        write(out / "pipeline_status.json", {"phase": "TRAIN"})
    elif failure == "exit":
        (out / "exit_code.txt").write_text("1")
    elif failure == "seal":
        value = audit.read_json(out / "prediction_seal.json")
        value["artifacts"].pop("joint/updates.json")
        write(out / "prediction_seal.json", value)
    elif failure == "hash":
        (out / "joint" / "predictions.json").write_text("tampered")
    else:
        value = audit.read_json(out / "registration.json")
        value["scope"]["promote"] = True
        write(out / "registration.json", value)
    original = audit.read_json

    def guarded(path):
        assert "scored" not in Path(path).name, "reference read before prerequisites"
        return original(path)

    monkeypatch.setattr(audit, "read_json", guarded)
    with pytest.raises(ValueError):
        audit.audit(config)
    assert not (out / "completion_audit.json").exists()


@pytest.mark.parametrize("target", ["code", "old20", "protected", "gate"])
def test_integrity_failures_never_write_report(tmp_path, target):
    config, out = completed_fixture(tmp_path)
    if target == "code":
        (tmp_path / "sealed_code.py").write_text("changed")
    elif target == "old20":
        (tmp_path / "evidence" / "0.json").write_text("changed")
    elif target == "protected":
        (tmp_path / "protected" / "0.json").write_text("changed")
    else:
        result = audit.read_json(out / "result.json")
        result["continue_gate_passed"] = False
        write(out / "result.json", result)
    with pytest.raises(ValueError):
        audit.audit(config)
    assert not (out / "completion_audit.json").exists()


@pytest.mark.parametrize("value", ["NaN", "Infinity", "1e999"])
def test_json_rejects_nonfinite_numbers(tmp_path, value):
    path = tmp_path / "bad.json"
    path.write_text('{"value": ' + value + '}')
    with pytest.raises(ValueError, match="nonfinite"):
        audit.read_json(path)


@pytest.mark.parametrize("target", ["paper32", "paper56", "inputs", "lr_step", "parent",
                                    "joint_vs_parent", "dtype", "nonfinite", "all_roles"])
def test_retention_specific_failures_preserve_all_reports(tmp_path, target):
    config_path, out = completed_fixture(tmp_path)
    config = audit.read_json(config_path)
    if target.startswith("paper"):
        (tmp_path / "paper" / target[5:] / "0.json").write_text("modified")
    elif target == "inputs":
        prepare = audit.read_json(out / "prepare.json")
        prepare["inputs_sha256"].pop(str(tmp_path / "sealed_code.py"))
        write(out / "prepare.json", prepare)
    elif target == "lr_step":
        steps = audit.read_json(out / "moe_lr_quarter" / "updates.json")
        steps[31]["group_learning_rates"]["moe"] = 1e-4
        write(out / "moe_lr_quarter" / "updates.json", steps)
    elif target == "parent":
        rows = audit.read_json(out / "parent_scored.json")
        rows[0]["prediction"] = "changed"
        write(out / "parent_scored.json", rows)
    elif target == "joint_vs_parent":
        result = audit.read_json(out / "result.json")
        result["comparisons"]["joint_vs_parent"]["paired_macro_token_f1"]["gain"] = 1.
        write(out / "result.json", result)
    else:
        path = out / "moe_lr_quarter" / "checkpoint_final.pt"
        final = audit.load_small_checkpoint(path)
        if target == "dtype":
            final["trainable_model"]["moe.weight"] = torch.ones(2, dtype=torch.float64)
        elif target == "nonfinite":
            final["trainable_model"]["moe.weight"][0] = float("inf")
        else:
            final["trainable_model"]["moe.weight"] = torch.ones(2)
        torch.save(final, path)
    # Re-seal mutated runtime evidence so semantic checks, not just hashes, are exercised.
    seal = audit.read_json(out / "prediction_seal.json")
    for name in seal["artifacts"]:
        seal["artifacts"][name] = audit.sha256_file(out / name)
    write(out / "prediction_seal.json", seal)
    # Preserve ordering evidence after resealing; never modify original parent evidence.
    import os
    for path in (out / "joint" / "scored.json", out / "moe_lr_quarter" / "scored.json",
                 out / "parent_scored.json"):
        os.utime(path, ns=(seal_time := (out / "prediction_seal.json").stat().st_mtime_ns,
                          seal_time))
    old_hashes = {p: audit.sha256_file(p) for p in tmp_path.rglob("*") if p.is_file()}
    with pytest.raises(ValueError):
        audit.audit(config_path)
    assert not (out / "completion_audit.json").exists()
    assert all(audit.sha256_file(p) == digest for p, digest in old_hashes.items())


def test_native_test_and_paper_assets_hash_only_and_weights_only(tmp_path, monkeypatch):
    config, out = completed_fixture(tmp_path)
    original_read = audit.read_json
    original_load = torch.load
    def guarded_read(path):
        path = Path(path)
        assert not path.is_relative_to(tmp_path / "paper")
        assert not path.is_relative_to(tmp_path / "protected")
        return original_read(path)
    def guarded_load(path, **kwargs):
        assert kwargs == {"map_location": "cpu", "weights_only": True}
        return original_load(path, **kwargs)
    monkeypatch.setattr(audit, "read_json", guarded_read)
    monkeypatch.setattr(torch, "load", guarded_load)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("GPU queried"))
    report = audit.audit(config)
    assert len(report["paper_evidence_artifacts"]) == 88
    assert report["arms"]["moe_lr_quarter"]["checkpoint"]["changed_active_tensors"] == {
        "bridge": 1, "lora": 1, "moe": 1}
    assert (out / "completion_audit.json").is_file()
