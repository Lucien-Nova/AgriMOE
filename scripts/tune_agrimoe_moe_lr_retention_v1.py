"""Single-factor MoE learning-rate retention pilot on consumed Development only."""
from __future__ import annotations

import argparse
import gc
import json
import os
from dataclasses import replace
from pathlib import Path

import torch

from scripts import tune_agrimoe_connector_alignment_v1 as connector
from scripts import diagnose_agrimoe_joint_group_rollback_v1 as rollback
from scripts import evaluate_agrimoe_contract_repairs_v1 as contracts
from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.moe_lr_retention.v1"
ARMS = ("joint", "moe_lr_quarter")
TRAINING = dict(connector.TRAINING)
GROUP_LEARNING_RATES = {
    "joint": {"bridge": .0001, "lora": .0001, "moe": .0001},
    "moe_lr_quarter": {"bridge": .0001, "lora": .0001, "moe": .000025},
}
GATE = {**connector.GATE, "apply_to": ["joint_vs_moe_lr_quarter", "frozen_parent_vs_moe_lr_quarter"]}
SCOPE = {"development_only": True, "previously_consumed": True, "formal_test_used": False,
         "native_references_read": False, "candidate_only": True, "promote": False}
REQUIRED_CODE = ("scripts/tune_agrimoe_moe_lr_retention_v1.py",
                 "tests/test_tune_agrimoe_moe_lr_retention_v1.py")
acceptance = connector.acceptance
select_train = connector.select_train
data = connector.data
tensor_fingerprint = connector.tensor_fingerprint


def activate_roles(model, names, arm):
    if arm not in ARMS:
        raise ValueError("unknown training arm")
    return connector.activate_roles(model, names, "joint")


def actual_learning_rates(optimizer):
    return {group["name"]: group["lr"] for group in optimizer.param_groups}


def inference_samples(samples):
    return [replace(sample, answer="__INFERENCE_ONLY__") for sample in samples]


def validate(config):
    if (config.get("schema") != SCHEMA or config.get("training") != TRAINING
            or config.get("group_learning_rates") != GROUP_LEARNING_RATES
            or config.get("gate") != GATE or config.get("scope") != SCOPE):
        raise ValueError("fixed training/learning-rate/gate/scope contract required")
    registration = json.loads(contracts.checked(config["parent_registration"]).read_text())
    prior, paths, old = connector.validate(registration)
    result = json.loads(contracts.checked(config["rollback_result"]).read_text())
    audit = json.loads(contracts.checked(config["rollback_audit"]).read_text())
    if (result.get("schema") != "agrimoe.joint_group_rollback.result.v1"
            or result.get("status") != "COMPLETE" or result.get("promote") is not False
            or result.get("total_optimizer_updates") != 0
            or result.get("joint_predictions_reproduced") is not True
            or audit.get("status") != "AUDIT_PASS" or audit.get("promote") is not False
            or audit.get("optimizer_updates") != 0
            or audit.get("result_sha256") != config["rollback_result"]["sha256"]):
        raise ValueError("completed reproduced rollback and matching audit required")
    rollback_registration = json.loads((contracts.checked(config["rollback_result"]).parent / "registration.json").read_text())
    if rollback_registration["artifacts"]["connector_registration"] != config["parent_registration"]:
        raise ValueError("rollback parent registration differs")
    rollback.validate(rollback_registration)
    for name in REQUIRED_CODE:
        if name not in config["code"] or contracts.checked(config["code"][name]).resolve() != ROOT / name:
            raise ValueError("pilot code registration required")
    for spec in config["code"].values():
        contracts.checked(spec)
    resource = config["resource"]
    if (source.normalize_gpu_uuid(resource["gpu_uuid"]) != resource["gpu_uuid"]
            or resource["require_no_compute_apps"] is not True
            or resource["min_free_bytes"] < 30000 * 1024 * 1024):
        raise ValueError("UUID resource floor/no-compute contract required")
    if not Path(config["output_dir"]).is_absolute():
        raise ValueError("absolute output path required")
    return registration, prior, paths, old


def runtime_files():
    """Snapshot project code at prepare, after the independent auditor is stable."""
    return sorted(path.resolve() for directory in ("scripts", "agrimoe")
                  for path in (ROOT / directory).rglob("*.py"))


def frozen_inputs(config, registration, prior, old):
    files = {}
    visited = set()

    registration_keys = {"parent_registration", "visual_path_registration", "contract_registration",
                         "source_registration", "old_public_registration", "connector_registration"}
    manifest_keys = {"prior_evidence_manifest", "protected_assets_manifest"}

    def collect(value, key=None, expand=True):
        if isinstance(value, dict):
            if set(value) == {"path", "sha256"}:
                path = contracts.checked(value).resolve()
                files[str(path)] = value["sha256"]
                # Only known registration/metadata contracts are JSON-expanded.
                # Reference, prediction and tokenizer payloads remain hash-only.
                if expand and key in registration_keys | manifest_keys and path not in visited:
                    visited.add(path)
                    collect(json.loads(path.read_text()), expand=key in registration_keys)
            else:
                for child_key, item in value.items():
                    collect(item, child_key, expand)
        elif isinstance(value, list):
            for item in value:
                collect(item, key, expand)

    for value in (config, registration, prior, old):
        collect(value)
    rollback_registration = contracts.checked(config["rollback_result"]).parent / "registration.json"
    files[str(rollback_registration.resolve())] = source.sha256_file(rollback_registration)
    collect(json.loads(rollback_registration.read_text()))
    for name, digest in old["qwen"]["files"].items():
        collect({"path": str(Path(old["qwen"]["path"]) / name), "sha256": digest})
    for path in runtime_files():
        files[str(path)] = source.sha256_file(path)
    return files


def prepared_record(config, registration, prior, paths, old, train, calibration):
    if len(train) != 512 or len(calibration) != 256 or contracts.identity(calibration) != prior["cohort_id_sha256"]:
        raise ValueError("512 Train / registered 256 Development identity required")
    audit = json.loads(paths["optimizer_audit"].read_text())
    groups = rollback.validate_groups(audit["trainable_names"],
                                     [n for ns in audit["trainable_names"].values() for n in ns])
    return {"inputs_sha256": frozen_inputs(config, registration, prior, old),
            "train_ids": [source._sample_id(s) for s in train], "train_id_sha256": contracts.identity(train),
            "calibration_ids": [source._sample_id(s) for s in calibration],
            "calibration_id_sha256": contracts.identity(calibration),
            "unique_train_count": len(train), "calibration_count": len(calibration),
            "groups": groups, "protected_assets": source.protected_assets(old)}


def prepare(config):
    registration, prior, paths, old = validate(config)
    train, calibration = data(old)
    record = prepared_record(config, registration, prior, paths, old, train, calibration)
    out = Path(config["output_dir"])
    if any(Path(name).is_relative_to(out.resolve()) for name in record["inputs_sha256"]):
        raise ValueError("output directory contains registered input")
    out.mkdir(exist_ok=False)
    source._write_json(out / "registration.json", config)
    source._write_json(out / "prepare.json", record)
    print("PREPARE_PASS", len(train), "Train;", len(calibration), "Development", flush=True)


def train_arm(arm, paths, old, train, calibration, output):
    from scripts.run_agrimoe_track_b import build_model, seed_everything
    from scripts import tune_agrimoe_public_routes_dev as routes
    from scripts.evaluate_agrimoe_canonical_contract_dev import set_eval_capacity_factor
    from scripts.agrimoe_development_repair import install_generation_repair, sanitize_sample
    from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
    from agrimoe.models.language.qwen_bridge_regularizer_v1 import install_regularizer_lifecycle_fix
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss

    seed_everything(TRAINING["seed"])
    device = torch.device("cuda:0")
    vocabulary = ConceptVocabulary.load(contracts.checked(old["inputs"]["vocabulary"]))
    model = build_model(argparse.Namespace(qwen_model=Path(old["qwen"]["path"]),
                        query_config=contracts.checked(old["inputs"]["query_config"]),
                        moe_config=contracts.checked(old["inputs"]["moe_config"])), vocabulary, device)
    names, _ = routes._load_parent_and_restore(model, torch.load(contracts.checked(old["inputs"]["parent"]), map_location="cpu", weights_only=False))
    saved = torch.load(paths["checkpoint"], map_location="cpu", weights_only=False)["trainable_model"]
    contracts.validate_checkpoint_keys(saved, json.loads(paths["optimizer_audit"].read_text()))
    state = model.state_dict()
    if any(k not in state or state[k].shape != v.shape or state[k].dtype != v.dtype for k,v in saved.items()):
        raise ValueError("initial checkpoint schema differs")
    model.load_state_dict(saved, strict=False)
    if any(not torch.equal(model.state_dict()[k].cpu(),v) for k,v in saved.items()): raise ValueError("initial restore differs")
    save_names = sorted(saved)
    del state, saved
    routes._replace_route_config(model, public=False)
    install_generation_repair(model); install_mask_safe_projector(model.stage2_model.query_model.visual_projector)
    install_regularizer_lifecycle_fix(model); model.auxiliary_weight = 0.
    active = activate_roles(model, names, arm)
    params = dict(model.named_parameters())
    registered = json.loads(paths["optimizer_audit"].read_text())["trainable_names"]
    if {role: sorted(ns) for role, ns in active.items()} != {role: sorted(ns) for role, ns in registered.items()}:
        raise ValueError("initial role registration differs")
    frozen = [name for name, parameter in params.items() if not parameter.requires_grad]
    frozen_before = tensor_fingerprint(model.state_dict(), frozen)
    initial = tensor_fingerprint(model.state_dict(), model.state_dict())
    if arm != ARMS[0]:
        first = json.loads((output / ARMS[0] / "optimizer_start_audit.json").read_text())
        if first["initial_fingerprint"] != initial:
            raise ValueError("unequal initial weights before training")
    groups = [{"name": role, "params": [params[n] for n in ns], "lr": GROUP_LEARNING_RATES[arm][role]} for role,ns in active.items()]
    optimizer = torch.optim.AdamW(groups, betas=(.9,.999), eps=1e-8, weight_decay=.01)
    folder = output / arm; folder.mkdir()
    source._write_json(folder / "optimizer_start_audit.json", {"arm": arm, "active_names": active,
                       "trainable_parameter_count": sum(params[n].numel() for ns in active.values() for n in ns),
                       "frozen_names": frozen, "frozen_fingerprint": frozen_before, "initial_fingerprint": initial,
                       "fresh_optimizer_state_entries": len(optimizer.state), "group_learning_rates": actual_learning_rates(optimizer), "training_capacity_factor": [l.config.capacity_factor for l in model.moe_controller.layers]})
    collator = VisionLanguageCollator(vocabulary)
    inference_train = [sanitize_sample(s, format_question=True) for s in train]
    history = []; optimizer.zero_grad(set_to_none=True)
    for update in range(1,65):
        model.train(); losses = []; regularizers = []; sample_ids = []
        for micro in range(4):
            offset = (update-1)*8 + micro*2
            subset = inference_train[offset:offset+2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(collator(subset).to(device))
                loss, _ = objective_aligned_loss(prediction, objective="sample-balanced", auxiliary_weight=0.)
            if not bool(torch.isfinite(loss)): raise FloatingPointError("nonfinite loss; no automatic retraining")
            (loss / 4).backward()
            losses.append(float(loss.detach())); regularizers.append(float(prediction["moe_loss"].detach()))
            sample_ids.extend(source._sample_id(s) for s in subset)
        audit = routes.audited_step(model, optimizer, active)
        history.append({"update": update, "exposures": update*8, "sample_ids": sample_ids,
                        "group_learning_rates": actual_learning_rates(optimizer), "mean_loss": sum(losses)/4, "moe_loss": sum(regularizers)/4, **audit})
        source._write_json(folder / "updates.json", history)
        source._write_json(output / "pipeline_status.json", {"phase": "TRAIN", "arm": arm, "update": update,
                                                           "updates_per_arm": 64, "total_updates_completed": (64 if arm == "moe_lr_quarter" else 0)+update})
        print(arm, "update", update, "loss", sum(losses)/4, flush=True)
    frozen_after = tensor_fingerprint(model.state_dict(), frozen)
    if frozen_after != frozen_before: raise ValueError("frozen parameters changed")
    torch.save({"trainable_model": {n: model.state_dict()[n].detach().cpu() for n in save_names}, "arm": arm, "updates": 64}, folder / "checkpoint_final.pt")
    source._write_json(folder / "frozen_parameter_audit.json", {"unchanged": True, "before": frozen_before, "after": frozen_after})
    model.eval(); set_eval_capacity_factor(model, "token_moe")
    source._write_json(output / "pipeline_status.json", {"phase": "PREDICT", "arm": arm, "updates_completed": 64})
    source._generate_seal(model, inference_samples(calibration), collator, device, folder / "predictions.json")
    del optimizer, model, params, groups
    gc.collect(); torch.cuda.empty_cache()


def verify_prepared(config, registration, prior, paths, old, train, calibration, prepared):
    if prepared_record(config, registration, prior, paths, old, train, calibration) != prepared:
        raise ValueError("prepared identity/hash/protected assets changed")


def seal_predictions(out, calibration, paths):
    for arm in ARMS:
        rollback.prediction_rows(out / arm / "predictions.json", calibration)
    parent = paths["baseline_predictions"]
    rollback.prediction_rows(parent, calibration)
    source._write_json(out / "parent_reference.json", json.loads(parent.read_text()))
    files = [f"{arm}/{name}" for arm in ARMS for name in
             ("predictions.json", "checkpoint_final.pt", "updates.json",
              "optimizer_start_audit.json", "frozen_parameter_audit.json")]
    files += ["parent_reference.json", "prepare.json", "protected_assets_before.json"]
    seal = {"sealed_before_scoring": True, "schema": "agrimoe.moe_lr_retention.seal.v1",
            "registration_sha256": source.sha256_file(out / "registration.json"),
            "cohort_id_sha256": contracts.identity(calibration),
            "artifacts": {name: source.sha256_file(out / name) for name in files}}
    source._write_json(out / "prediction_seal.json", seal)
    return seal


def score_sealed(out, calibration):
    seal = json.loads((out / "prediction_seal.json").read_text())
    if (seal.get("sealed_before_scoring") is not True
            or seal["registration_sha256"] != source.sha256_file(out / "registration.json")
            or seal["cohort_id_sha256"] != contracts.identity(calibration)
            or any(source.sha256_file(out / name) != digest for name, digest in seal["artifacts"].items())):
        raise ValueError("common prediction seal changed")
    scored = {arm: source._score_seal(out / arm / "predictions.json", calibration) for arm in ARMS}
    parent = source._score_seal(out / "parent_reference.json", calibration)
    for arm, rows in scored.items():
        source._write_json(out / arm / "scored.json", rows)
    source._write_json(out / "parent_scored.json", parent)
    return {"joint_vs_moe_lr_quarter": contracts.compare(scored["joint"], scored["moe_lr_quarter"]),
            "frozen_parent_vs_moe_lr_quarter": contracts.compare(parent, scored["moe_lr_quarter"]),
            "joint_vs_parent": contracts.compare(parent, scored["joint"])}


def _run(config):
    registration, prior, paths, old = validate(config)
    out = Path(config["output_dir"])
    if json.loads((out / "registration.json").read_text()) != config:
        raise ValueError("registration changed")
    if (out / "run_started.lock").exists():
        raise ValueError("run already started; no append/retry")
    train, calibration = data(old)
    prepared = json.loads((out / "prepare.json").read_text())
    verify_prepared(config, registration, prior, paths, old, train, calibration, prepared)
    source.check_gpu_resource(config["resource"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["resource"]["gpu_uuid"]:
        raise ValueError("UUID isolation required")
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    if (torch.cuda.device_count() != 1
            or normalized_uuid(torch.cuda.get_device_properties(0).uuid) != config["resource"]["gpu_uuid"]):
        raise ValueError("actual CUDA UUID differs")
    source.check_gpu_resource(config["resource"])
    with (out / "run_started.lock").open("x") as lock:
        json.dump({"pid": os.getpid(), "arms": ARMS}, lock)
    assets = prepared["protected_assets"]
    source._write_json(out / "protected_assets_before.json", assets)
    torch.cuda.set_per_process_memory_fraction(.70, 0)
    for arm in ARMS:
        train_arm(arm, paths, old, train, calibration, out)
    starts = {arm: json.loads((out / arm / "optimizer_start_audit.json").read_text()) for arm in ARMS}
    if len({audit["initial_fingerprint"] for audit in starts.values()}) != 1:
        raise ValueError("unequal initial weights")
    for arm, audit in starts.items():
        if (audit["fresh_optimizer_state_entries"] != 0
                or audit["group_learning_rates"] != GROUP_LEARNING_RATES[arm]
                or {role: sorted(names) for role, names in audit["active_names"].items()} != prepared["groups"]):
            raise ValueError("optimizer/group registration differs")
        history = json.loads((out / arm / "updates.json").read_text())
        if (len(history) != 64 or [row["update"] for row in history] != list(range(1, 65))
                or [sid for row in history for sid in row["sample_ids"]] != prepared["train_ids"]
                or any(row["group_learning_rates"] != GROUP_LEARNING_RATES[arm] for row in history)):
            raise ValueError("update stream/learning rates differ")
    verify_prepared(config, registration, prior, paths, old, train, calibration, prepared)
    seal = seal_predictions(out, calibration, paths)
    comparisons = score_sealed(out, calibration)
    gate_results = {name: acceptance(comparisons[name]) for name in GATE["apply_to"]}
    passed = all(gate_results.values())
    verify_prepared(config, registration, prior, paths, old, train, calibration, prepared)
    source._write_json(out / "protected_assets_verified.json", assets)
    result = {"schema": "agrimoe.moe_lr_retention.result.v1", "status": "COMPLETE",
              "scope": SCOPE, "training": TRAINING, "arms": list(ARMS),
              "group_learning_rates": GROUP_LEARNING_RATES,
              "actual_group_learning_rates": {arm: audit["group_learning_rates"] for arm, audit in starts.items()},
              "parent_registration": config["parent_registration"],
              "rollback_result": config["rollback_result"], "rollback_audit": config["rollback_audit"],
              "comparisons": comparisons, "gate": GATE, "gate_results": gate_results,
              "continue_gate_passed": passed, "promote": False,
              "total_optimizer_updates": 128, "total_train_exposures": 1024,
              "unique_train_count_per_arm": 512, "calibration_count_per_arm": 256,
              "initial_weights_equal": True,
              "initial_fingerprint": starts["joint"]["initial_fingerprint"],
              "train_id_sha256": prepared["train_id_sha256"],
              "calibration_id_sha256": prepared["calibration_id_sha256"],
              "prediction_seal_sha256": source.sha256_file(out / "prediction_seal.json"),
              "artifacts": seal["artifacts"], "protected_assets_unchanged": True,
              "next_step": "REGISTER_SCALE_AND_THREE_SEEDS" if passed else "STOP_THIS_RECIPE_NO_SCALE_NO_CONFIRMATION"}
    source._write_json(out / "result.json", result)
    source._write_json(out / "pipeline_status.json", {"phase": "COMPLETE", "continue_gate_passed": passed,
                                                    "total_optimizer_updates": 128})
    print(json.dumps(result, indent=2), flush=True)


def run(config):
    out = Path(config["output_dir"])
    if (out / "run_started.lock").exists() or (out / "failure.json").exists():
        raise ValueError("run already started or failed; no append/retry")
    try:
        _run(config)
    except Exception as error:
        if out.is_dir():
            # Exclusive creation preserves the first failure and never retries training.
            with (out / "failure.json").open("x") as failure:
                json.dump({"schema": "agrimoe.moe_lr_retention.failure.v1", "phase": "FAILED",
                           "error_type": type(error).__name__, "message": str(error),
                           "automatic_retraining": False, "promote": False}, failure, indent=2)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    (prepare if args.mode == "prepare" else run)(config)


if __name__ == "__main__":
    main()
