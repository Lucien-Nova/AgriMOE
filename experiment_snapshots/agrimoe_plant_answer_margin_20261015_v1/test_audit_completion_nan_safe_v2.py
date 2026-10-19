import copy
from dataclasses import dataclass
from types import SimpleNamespace

import pytest
import torch

from scripts import agrimoe_plant_answer_pack_v1 as science
import audit_completion_nan_safe_v2 as audit


@dataclass
class Sample:
    stage2: object
    question: str
    answer: str
    answer_mode: str = "generation"


@pytest.fixture
def pack():
    samples = []
    for source in science.SOURCES:
        for entity in science.ENTITIES:
            for slot in range(5):
                index = len(samples)
                answer = entity if source == "plantexpertvqa" else f"This is a {entity} leaf."
                stage = SimpleNamespace(sample_id=f"{source}::{entity}_{slot}", pair_id=f"image{index}",
                                        semantics=SimpleNamespace(task_id=1), visual_tokens=torch.tensor([[float(index)]]))
                samples.append(Sample(stage, "What plant is this?", answer))
    return science.build_pack(samples)


def trace(pack, arm):
    meta = pack["metadata"]
    ids = [meta["train"][i]["sample_id"] for i in meta["stream_indices"]]
    return [{"update": i + 1, "sample_ids": ids[i * 8:(i + 1) * 8],
             "positive_lm": 1., "negative_lm": 2., "margin_penalty": 0.,
             "moe_loss": .1, "mean_loss": 1.1, "preclip_global_norm": 0.}
            for i in range(64)]


def test_pack_cpu_and_negative_provenance(pack, monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    report = audit.validate_pack(pack)
    assert report["train_count"] == 64
    assert report["probe_count"] == 16


@pytest.mark.parametrize("mutation", ["donor", "answer", "target", "overlap", "hash", "balance", "stream", "counts"])
def test_pack_rejects_corruption(pack, mutation):
    meta = pack["metadata"]
    if mutation == "donor":
        meta["probe"][0]["negative_donor_id"] = meta["probe"][1]["sample_id"]
    elif mutation == "answer":
        pack["negative_train"][0].answer = "changed"
    elif mutation == "target":
        pack["negative_probe"][0].question = "Changed?"
    elif mutation == "overlap":
        pack["probe"][0].stage2.visual_tokens = pack["train"][0].stage2.visual_tokens
        meta["probe"][0]["visual_sha256"] = science.visual_sha(pack["probe"][0])
    elif mutation == "hash":
        meta["train_id_sha256"] = "0" * 64
    elif mutation == "balance":
        meta["selected_entities"]["cddm"][0] = "not_an_entity"
    elif mutation == "stream":
        meta["stream_indices"][0] = meta["stream_indices"][1]
    else:
        meta["exposure_counts"] = {}
    with pytest.raises(ValueError):
        audit.validate_pack(pack)


@pytest.mark.parametrize("arm", audit.ARMS)
def test_trace_accepts_zero_margin_and_no_positive_gradient_requirement(pack, arm):
    steps = trace(pack, arm)
    report = audit.validate_trace(steps, pack["metadata"], arm)
    assert report["positive_margin_steps"] == 0
    steps[0]["margin_penalty"] = .4
    if arm == "answer_margin":
        steps[0]["mean_loss"] += .04
    assert audit.validate_trace(steps, pack["metadata"], arm)["updates"] == 64


@pytest.mark.parametrize("field", ["positive_lm", "negative_lm", "margin_penalty", "moe_loss", "mean_loss", "preclip_global_norm"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), True])
def test_trace_nonfinite(pack, field, value):
    steps = trace(pack, "plant_ce")
    steps[3][field] = value
    with pytest.raises(ValueError):
        audit.validate_trace(steps, pack["metadata"], "plant_ce")


@pytest.mark.parametrize("mutation", ["length", "order", "ids", "objective", "hinge", "arm"])
def test_trace_contract(pack, mutation):
    steps = trace(pack, "answer_margin")
    arm = "answer_margin"
    if mutation == "length":
        steps.pop()
    elif mutation == "order":
        steps.reverse()
    elif mutation == "ids":
        steps[0]["sample_ids"].reverse()
    elif mutation == "objective":
        steps[0]["mean_loss"] = 5.
    elif mutation == "hinge":
        steps[0]["negative_lm"] = .5
    else:
        arm = "joint"
    with pytest.raises(ValueError):
        audit.validate_trace(steps, pack["metadata"], arm)


def cohorts():
    rows = [{"sample_id": f"{source}::{i}", "task": f"{source}::task1",
             "prediction": "wrong", "reference": f"crop{i}"}
            for source, count in (("cddm", 22), ("plantexpertvqa", 21)) for i in range(count)]
    cached = [{"sample_id": f"other::{i}", "task": "other::task2", "prediction": "a", "reference": "a"}
              for i in range(213)]
    result = {}
    for arm in ("parent",) + audit.ARMS:
        for condition in ("correct", "zero_visual", "wrong_visual"):
            result[f"{arm}_{condition}"] = copy.deepcopy(rows)
        if arm == "answer_margin":
            for row in result[f"{arm}_correct"]:
                row["prediction"] = row["reference"]
        result[f"{arm}_composite"] = copy.deepcopy(result[f"{arm}_correct"] + cached)
    return result


def test_evaluation_all_gates_and_reproducibility(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    data = cohorts()
    report = audit.compute_evaluation(data, True)
    assert report == audit.compute_evaluation(data, True)
    assert report["gate_passed"] and not report["promote"]
    assert report["comparisons"]["candidate_vs_parent"]["source_counts"] == {"cddm": 22, "plantexpertvqa": 21}
    assert report["comparisons"]["candidate_vs_plant_ce"]["ci_lower"] == 1.
    assert not audit.compute_evaluation(data, False)["gate_passed"]


def test_evaluation_micro_not_equal_source_macro():
    data = cohorts()
    for row in data["parent_correct"]:
        if row["sample_id"].startswith("plantexpertvqa"):
            row["prediction"] = row["reference"]
    data["parent_composite"][:43] = copy.deepcopy(data["parent_correct"])
    report = audit.compute_evaluation(data, True)
    comparison = report["comparisons"]["candidate_vs_parent"]
    assert comparison["gain"] == pytest.approx(22 / 43)
    assert comparison["ci_lower"] == pytest.approx(22 / 43)
    assert report["metrics"]["parent_correct"]["micro_token_f1"] == pytest.approx(21 / 43)


@pytest.mark.parametrize("mutation", ["reference", "order", "cached", "fresh", "missing"])
def test_evaluation_rejects_unpaired_or_changed_composites(mutation):
    data = cohorts()
    if mutation == "reference":
        data["parent_zero_visual"][0]["reference"] = "different"
    elif mutation == "order":
        data["parent_wrong_visual"].reverse()
    elif mutation == "cached":
        data["plant_ce_composite"][-1]["prediction"] = "changed"
    elif mutation == "fresh":
        data["answer_margin_composite"][0]["prediction"] = "changed"
    else:
        del data["parent_correct"]
    with pytest.raises(ValueError):
        audit.compute_evaluation(data, True)


def dump(path, value):
    import json
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, allow_nan=False))


def payload(rows):
    return {"status": "SEALED", "rows": rows,
            "ordered_id_hash": science.identity([r["sample_id"] for r in rows])}


def diagnostic_fixture(folder, pack, initial, learned):
    from scripts import audit_agrimoe_connector_alignment_v1 as base
    rows = [{"sample_id": science.sample_id(s), "task": science.sample_id(s).split("::")[0] + "::task1",
             "prediction": s.answer if learned else "wrong"} for s in pack["train"] + pack["probe"]]
    dump(folder / "raw.json", payload(rows))
    nll = [{"sample_id": r["sample_id"], "condition": "correct", "positive_lm": 1., "negative_lm": 2.} for r in rows]
    if initial:
        for condition in ("zero_visual", "wrong_visual"):
            nll.extend({"sample_id": r["sample_id"], "condition": condition, "positive_lm": 1., "negative_lm": 2.} for r in rows[64:])
        dump(folder / "donors.json", [])
    dump(folder / "nll.json", nll)
    dump(folder / "seal.json", {"sealed_before_scoring": True,
         "artifacts": {n: base.sha256_file(folder / n) for n in ("raw.json", "nll.json")}})
    scored = [{**r, "reference": s.answer} for r, s in zip(rows, pack["train"] + pack["probe"])]
    dump(folder / "scored.json", scored)
    summary = {"train": base.metrics(scored[:64]), "probe": base.metrics(scored[64:]),
               "teacher_forced_sample_forwards": 224 if initial else 160, "fresh_generations": 80,
               "finite_losses": True, "mean_positive_lm": 1., "mean_negative_lm": 2.}
    dump(folder / "summary.json", summary)
    return summary


@pytest.fixture
def stopped_run(tmp_path, pack):
    from scripts import audit_agrimoe_connector_alignment_v1 as base
    out = tmp_path / "out"
    code_names = ["scripts/agrimoe_plant_answer_pack_v1.py", "scripts/audit_agrimoe_plant_answer_margin_v1.py",
                  "scripts/tune_agrimoe_plant_answer_margin_v1.py", "tests/test_agrimoe_plant_answer_pack_v1.py",
                  "tests/test_audit_agrimoe_plant_answer_margin_v1.py", "tests/test_tune_agrimoe_plant_answer_margin_v1.py"]
    code = {n: {"path": str(base.ROOT / n), "sha256": base.sha256_file(base.ROOT / n)} for n in code_names}
    selection_path = tmp_path / "selection.json"
    dump(selection_path, pack["metadata"])
    selection_spec = {"path": str(selection_path), "sha256": base.sha256_file(selection_path)}
    config = {"selection_audit": selection_spec, "schema": "agrimoe.plant_answer_margin.v1", "output_dir": str(out), "promote": False,
              "scope": {"development_only": True, "previously_consumed": True, "formal_test_used": False,
                        "native_references_read": False, "independent_confirmation": False, "sota_claim_supported": False},
              "code": code}
    for key, constant in (("selection", science.SELECTION), ("training", science.TRAINING), ("objective", science.OBJECTIVE),
                          ("diagnostic_gate", science.DIAGNOSTIC_GATE), ("gate", science.GATE), ("budget", science.BUDGET)):
        config[key] = constant
    dump(out / "registration.json", config)
    config_path = tmp_path / "config.json"
    dump(config_path, config)
    torch.save(pack, out / "pack.pt")
    dump(out / "pack_metadata.json", pack["metadata"])
    runtime = {str(p.relative_to(base.ROOT)): base.sha256_file(p)
               for directory in ("scripts", "agrimoe", "tests") for p in sorted((base.ROOT / directory).rglob("*"))
               if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"}
    prepared = {"config": config, "runtime": runtime,
                "inputs": {str(base.checked(spec).resolve()): spec["sha256"] for spec in code.values()},
                "banks": {}, "pack_sha256": base.sha256_file(out / "pack.pt")}
    prepared["inputs"][str(selection_path)] = selection_spec["sha256"]
    dump(out / "prepare.json", prepared)
    summary = diagnostic_fixture(out / "parent_diagnostic", pack, True, True)
    dump(out / "prediction_seal.json", {"sealed_before_scoring": True,
         "registration_sha256": base.sha256_file(out / "registration.json"),
         "artifacts": {str(p.relative_to(out)): base.sha256_file(p) for p in out.rglob("*") if p.is_file()}})
    result = {"status": "STOP_DIAGNOSTIC_NO_TRAIN", "promote": False, "diagnostic": summary,
              "optimizer_updates": 0, "training_teacher_forced_sample_forwards": 0,
              "train_diagnostic_teacher_forced_sample_forwards": 224, "train_diagnostic_generations": 80,
              "dev_fresh_generations": 0, "total_fresh_generations": 80, "dev_references_read": False,
              "formal_test_used": False, "native_references_read": False, "independent_confirmation": False,
              "sota_claim_supported": False}
    dump(out / "result.json", result)
    dump(out / "pipeline_status.json", {"phase": result["status"], "optimizer_updates": 0})
    for name in ("exit_code.txt", "process_exit_code.txt"):
        (out / name).write_text("0\n")
    return config_path, out


def test_stop_audit_and_no_overwrite(stopped_run, monkeypatch):
    config, out = stopped_run
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    report = audit.audit(config)
    assert report["status"] == "AUDIT_PASS"
    assert report["run_status"] == "STOP_DIAGNOSTIC_NO_TRAIN"
    assert (out / "completion_audit.json").is_file()
    with pytest.raises(ValueError, match="already exists"):
        audit.audit(config)


@pytest.mark.parametrize("mutation", ["exit", "process", "runtime", "seal", "pack", "budget", "dev"])
def test_audit_fails_closed(stopped_run, mutation):
    import json
    config, out = stopped_run
    if mutation in ("exit", "process"):
        (out / ("exit_code.txt" if mutation == "exit" else "process_exit_code.txt")).write_text("1")
    elif mutation == "runtime":
        prep = json.loads((out / "prepare.json").read_text())
        prep["runtime"]["scripts/nonexistent.py"] = "0" * 64
        dump(out / "prepare.json", prep)
    elif mutation == "seal":
        (out / "parent_diagnostic/nll.json").write_text("[]")
    elif mutation == "pack":
        with (out / "pack.pt").open("ab") as stream:
            stream.write(b"changed")
    elif mutation == "budget":
        result = json.loads((out / "result.json").read_text())
        result["optimizer_updates"] = 128
        dump(out / "result.json", result)
    else:
        dump(out / "parent_correct_scored.json", [])
    with pytest.raises(ValueError):
        audit.audit(config)
    assert not (out / "completion_audit.json").exists()


def context_fixture():
    data = cohorts()
    calibration = [{k: r[k] for k in ("sample_id", "task", "prediction")} for r in data["parent_composite"]]
    raw = {key: [{k: r[k] for k in ("sample_id", "task", "prediction")} for r in rows]
           for key, rows in data.items() if not key.endswith("composite")}
    contexts = {}
    for key, rows in raw.items():
        lookup = {r["sample_id"]: r for r in rows}
        contexts[key] = [{"batch_offset": offset,
                          "rows": [lookup.get(r["sample_id"], r) for r in calibration[offset:offset + 2]]}
                         for offset in range(0, 44, 2)]
    return contexts, list(range(0, 44, 2)), calibration, raw


def test_contexts_exact_396_and_filtered43():
    args = context_fixture()
    assert audit.validate_contexts(*args)["fresh_generations"] == 396
    args[0]["parent_correct"][0]["rows"].pop()
    with pytest.raises(ValueError, match="complete batch2"):
        audit.validate_contexts(*args)


def test_diagnostic_summary_cannot_be_forged(tmp_path, pack):
    diagnostic_fixture(tmp_path, pack, True, False)
    assert audit.validate_diagnostic(tmp_path, pack, True)["train"]["micro_exact_match"] == 0
    dump(tmp_path / "summary.json", {})
    with pytest.raises(ValueError, match="summary"):
        audit.validate_diagnostic(tmp_path, pack, True)


@pytest.mark.parametrize("mutation", [None, "reference", "task", "unbound_reference", "seal_before_reference"])
def test_complete_cpu_audit(stopped_run, pack, monkeypatch, mutation):
    from scripts import audit_agrimoe_connector_alignment_v1 as base
    config_path, out = stopped_run
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU queried"))
    config = base.read_json(config_path)
    prep = base.read_json(out / "prepare.json")
    parent = {name: torch.ones(1) for name in ("bridge.weight", "lora.weight", "moe.weight", "frozen.weight")}
    live = out.parent / "live"
    live.mkdir()
    bank = live / "parent.pt"
    torch.save({"trainable_model": parent}, bank)
    spec = {"path": str(bank), "sha256": base.sha256_file(bank)}
    prep["banks"] = {"parent": spec, "adapted": spec}
    prep["inputs"][str(bank)] = spec["sha256"]
    prep["live_output"] = str(live)
    data = cohorts()
    dump(live / "parent_scored.json", data["parent_composite"])
    manifest_path = live / "manifest.json"
    dump(manifest_path, {"artifacts": [] if mutation == "unbound_reference" else [
        {"path": str(live / "parent_scored.json"), "sha256": base.sha256_file(live / "parent_scored.json")}]})
    config["parent_live_manifest"] = {"path": str(manifest_path), "sha256": base.sha256_file(manifest_path)}
    prep["config"] = config
    prep["inputs"][str(manifest_path)] = config["parent_live_manifest"]["sha256"]
    dump(config_path, config)
    dump(out / "registration.json", config)
    for arm in ("parent", "adapted"):
        rows = data["parent_composite"]
        raw = [{k: r[k] for k in ("sample_id", "task", "prediction")} for r in rows]
        path = live / (arm + "_raw.json")
        dump(path, payload(raw))
        prep["inputs"][str(path)] = base.sha256_file(path)
    prep["calibration_id_sha256"] = science.identity([r["sample_id"] for r in raw])
    prep["dev_batch_offsets"] = list(range(0, 44, 2))
    dump(out / "prepare.json", prep)
    diagnostic_fixture(out / "parent_diagnostic", pack, True, False)
    active = {role: [role + ".weight"] for role in ("bridge", "lora", "moe")}
    for arm in audit.ARMS:
        folder = out / arm
        folder.mkdir()
        final = {n: t + (0 if n.startswith("frozen") else 1) for n, t in parent.items()}
        torch.save({"arm": arm, "updates": 0, "trainable_model": parent}, folder / "initial_small_checkpoint.pt")
        torch.save({"arm": arm, "updates": 64, "trainable_model": final}, folder / "checkpoint_final.pt")
        dump(folder / "optimizer_start_audit.json", {
            "active_names": active, "fresh_optimizer_state_entries": 0,
            "initial_small_fingerprint": base.tensor_fingerprint(parent, list(parent)),
            "frozen_names": ["frozen.weight"], "frozen_fingerprint": "a" * 64,
            "training_capacity_factor": [1.25], "group_learning_rates": {r: 1e-4 for r in active}})
        dump(folder / "frozen_parameter_audit.json", {"unchanged": True, "before": "a" * 64, "after": "a" * 64})
        steps = trace(pack, arm)
        for step in steps:
            step["micro_trace"] = [{"sample_ids": step["sample_ids"][i:i + 2],
                "positive_lm": [1., 1.], "negative_lm": [2., 2.], "margin_penalty": 0.,
                "moe_loss": .1, "mean_loss": 1.1, "negative_regularizer_weight": 0.} for i in range(0, 8, 2)]
            step["roles"] = {r: {"registered_tensors": 1, "gradient_tensors": 1, "changed_tensors": 1,
                                 "preclip_norm": 1., "update_norm": .1, "parameter_norm": 1.} for r in active}
        dump(folder / "updates.json", steps)
        diagnostic_fixture(out / (arm + "_diagnostic"), pack, False, True)
    contexts, offsets, calibration, raw_plants = context_fixture()
    dump(out / "dev_context_raw.json", contexts)
    provenance = {}
    for key, scored in data.items():
        raw = [{k: r[k] for k in ("sample_id", "task", "prediction")} for r in scored]
        dump(out / (key + "_raw.json"), payload(raw))
        if key.endswith("_composite"):
            arm = key[:-len("_composite")]
            fresh = {r["sample_id"] for r in raw_plants[arm + "_correct"]}
            bank_sha = spec["sha256"] if arm == "parent" else base.sha256_file(out / arm / "checkpoint_final.pt")
            provenance[key] = [{"sample_id": r["sample_id"], "origin": "fresh" if r["sample_id"] in fresh else "cached",
                "checkpoint_sha256": bank_sha if r["sample_id"] in fresh else spec["sha256"],
                "source": arm + "_correct_raw.json" if r["sample_id"] in fresh else str(live / "adapted_raw.json")} for r in raw]
    dump(out / "provenance.json", provenance)
    excluded = {"prediction_seal.json", "result.json", "pipeline_status.json", "exit_code.txt", "process_exit_code.txt"}
    dump(out / "prediction_seal.json", {"sealed_before_scoring": True,
        "registration_sha256": base.sha256_file(out / "registration.json"),
        "artifacts": {str(p.relative_to(out)): base.sha256_file(p) for p in out.rglob("*") if p.is_file() and p.name not in excluded}})
    dump(out / "scoring_started.json", {"joint_seal_sha256": base.sha256_file(out / "prediction_seal.json"), "dev_references_read": True})
    for key, rows in data.items():
        dump(out / (key + "_scored.json"), rows)
    result = {"status": "COMPLETE", "promote": False, "evaluation": audit.compute_evaluation(data, True),
              "parent_reproduced": True, "optimizer_updates": 128,
              "training_teacher_forced_sample_forwards": 2048, "train_diagnostic_teacher_forced_sample_forwards": 544,
              "train_diagnostic_generations": 240, "dev_fresh_generations": 396, "total_fresh_generations": 636,
              "cached_nonplant_predictions_per_composite": 213, "dev_references_read": True,
              "formal_test_used": False, "native_references_read": False, "independent_confirmation": False, "sota_claim_supported": False}
    dump(out / "result.json", result)
    dump(out / "pipeline_status.json", {"phase": "COMPLETE", "optimizer_updates": 128})
    if mutation is not None:
        if mutation in ("reference", "task"):
            # Change every new cohort consistently, so internal pairing alone
            # cannot establish reference authenticity against the old Dev.
            for key, rows in data.items():
                rows[0]["reference" if mutation == "reference" else "task"] = "forged"
                dump(out / (key + "_scored.json"), rows)
        elif mutation == "seal_before_reference":
            (out / "dev_context_raw.json").write_text("{}")
            original_read = base.read_json
            def guarded_read(path):
                assert str(path) != str(live / "parent_scored.json"), "references opened before seal verification"
                return original_read(path)
            monkeypatch.setattr(base, "read_json", guarded_read)
        with pytest.raises(ValueError):
            audit.audit(config_path)
        assert not (out / "completion_audit.json").exists()
        return
    report = audit.audit(config_path)
    assert report["status"] == "AUDIT_PASS"
    assert report["evaluation"]["gate_passed"]
    assert report["arms"]["answer_margin"]["checkpoint"]["changed_active_tensors"] == {r: 1 for r in active}


@pytest.mark.parametrize("gradients,valid", [(1, True), (2, True), (0, False), (3, False)])
def test_unused_role_branches_need_not_have_gradients(pack, gradients, valid):
    steps = trace(pack, "plant_ce")
    active = {"bridge": ["used", "unused"]}
    for step in steps:
        step["micro_trace"] = [{"sample_ids": step["sample_ids"][i:i + 2],
            "positive_lm": [1., 1.], "negative_lm": [2., 2.], "margin_penalty": 0.,
            "moe_loss": .1, "mean_loss": 1.1, "negative_regularizer_weight": 0.} for i in range(0, 8, 2)]
        step["roles"] = {"bridge": {"registered_tensors": 2, "gradient_tensors": gradients,
            "changed_tensors": 1, "preclip_norm": 1., "update_norm": .1, "parameter_norm": 1.}}
    if valid:
        assert audit.validate_runtime_trace(steps, active)["microbatches"] == 256
    else:
        with pytest.raises(ValueError, match="tensor counts"):
            audit.validate_runtime_trace(steps, active)


def test_pack_metadata_must_equal_pinned_selection_audit(stopped_run, monkeypatch):
    from scripts import audit_agrimoe_connector_alignment_v1 as base
    config_path, out = stopped_run
    selection_path = base.read_json(config_path)["selection_audit"]["path"]
    original_read = base.read_json
    def different_selection(path):
        result = original_read(path)
        if str(path) == selection_path:
            result["negative_risk"] = "different preregistered selection"
        return result
    monkeypatch.setattr(base, "read_json", different_selection)
    with pytest.raises(ValueError, match="pinned selection_audit"):
        audit.audit(config_path)
    assert not (out / "completion_audit.json").exists()


def test_nan_wavelength_exact_storage_equal():
    a = torch.tensor([float("nan"), 420., float("inf")])
    assert audit._equal(a, a.clone())
    assert not torch.equal(a, a.clone())


def test_nan_wavelength_mutation_still_rejected():
    a = torch.tensor([float("nan"), 420.])
    b = a.clone(); b[1] = 421.
    assert not audit._equal(a, b)
    c = a.clone(); c[0] = 0.
    assert not audit._equal(a, c)


def test_nan_wavelength_shape_or_dtype_difference_rejected():
    a = torch.tensor([float("nan"), 420.])
    assert not audit._equal(a, a.double())
    assert not audit._equal(a, a.reshape(1, 2))
