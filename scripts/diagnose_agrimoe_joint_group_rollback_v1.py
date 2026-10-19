"""Frozen, zero-training Development group rollbacks; exploratory, never promotion."""
from __future__ import annotations

import argparse
import gc
import json
import os
from dataclasses import replace
from pathlib import Path

import torch

from scripts import tune_agrimoe_connector_alignment_v1 as connector
from scripts import evaluate_agrimoe_contract_repairs_v1 as contracts
from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.joint_group_rollback.v1"
ROLES = ("bridge", "lora", "moe")
ARMS = ("joint_replay", "rollback_bridge", "rollback_lora", "rollback_moe")
BUDGET = {"sample_count": 256, "arm_count": 4, "total_generations": 1024,
          "optimizer_updates": 0, "train_exposures": 0, "micro_batch_size": 2,
          "max_new_tokens": 96, "min_new_tokens": 2, "eval_capacity_factor": 2.0,
          "bootstrap_repeats": 2000, "bootstrap_seed": 20261013}
SCOPE = {"development_only": True, "previously_consumed": True, "formal_test_used": False,
         "native_references_read": False, "exploratory": True, "promote": False}
ARTIFACTS = {"connector_registration", "joint_checkpoint", "joint_optimizer_audit",
             "joint_predictions", "joint_prediction_seal", "joint_result"}
REQUIRED_CODE = ("scripts/diagnose_agrimoe_joint_group_rollback_v1.py",
                 "tests/test_diagnose_agrimoe_joint_group_rollback_v1.py")


def validate_groups(groups, keys):
    """Use exact training registrations, never infer a role from a tensor name."""
    if not isinstance(groups, dict) or set(groups) != set(ROLES):
        raise ValueError("exact bridge/lora/moe group registration required")
    flat = []
    for role in ROLES:
        names = groups[role]
        if not isinstance(names, list) or not names or any(not isinstance(n, str) for n in names):
            raise ValueError("empty/invalid group registration")
        flat.extend(names)
    if len(flat) != len(set(flat)):
        raise ValueError("overlapping/duplicate group registration")
    if set(flat) != set(keys):
        raise ValueError("unknown/missing checkpoint group key")
    return {role: sorted(groups[role]) for role in ROLES}


def restore_exact(model, saved):
    state = model.state_dict()
    if any(k not in state or not isinstance(v, torch.Tensor) or state[k].shape != v.shape
           or state[k].dtype != v.dtype for k, v in saved.items()):
        raise ValueError("checkpoint tensor schema differs")
    result = model.load_state_dict(saved, strict=False)
    if result.unexpected_keys or set(saved) & set(result.missing_keys):
        raise ValueError("inexact checkpoint restore")
    current = model.state_dict()
    if any(not torch.equal(current[k].detach().cpu(), v.detach().cpu()) for k, v in saved.items()):
        raise ValueError("checkpoint restore differs")


def rollback(model, fixed, joint, groups, arm):
    if arm not in ARMS:
        raise ValueError("unknown rollback arm")
    registered = validate_groups(groups, joint)
    if set(fixed) != set(joint):
        raise ValueError("fixed parent/joint topology differs")
    restore_exact(model, joint)
    target = [] if arm == "joint_replay" else registered[arm.removeprefix("rollback_")]
    state = model.state_dict()
    other = sorted(set(state) - set(target))
    before = connector.tensor_fingerprint(state, other)
    joint_target = connector.tensor_fingerprint(state, target)
    restore_exact(model, {k: fixed[k] for k in target})
    state = model.state_dict()
    after = connector.tensor_fingerprint(state, other)
    if before != after:
        raise ValueError("non-target joint state changed")
    fixed_target = connector.tensor_fingerprint(fixed, target)
    if connector.tensor_fingerprint(state, target) != fixed_target:
        raise ValueError("rollback target differs from fixed parent")
    return {"arm": arm, "replaced_keys": target, "joint_target_fingerprint": joint_target,
            "fixed_target_fingerprint": fixed_target, "replacement_fingerprint": fixed_target,
            "non_target_before": before, "non_target_after": after,
            "non_target_joint_unchanged": True, "optimizer_updates": 0}


def freeze_inference(model):
    model.eval().requires_grad_(False)
    if model.training or any(p.requires_grad for p in model.parameters()):
        raise ValueError("zero-training inference constraint violated")


def prediction_rows(path, samples):
    sealed = json.loads(path.read_text())
    rows = sealed["rows"]
    ids = [source._sample_id(s) for s in samples]
    if (sealed.get("status") != "SEALED" or len(rows) != 256
            or sealed.get("ordered_id_hash") != contracts.identity(samples)
            or [r["sample_id"] for r in rows] != ids
            or any(r["task"] != source._task_key(s) or not isinstance(r["prediction"], str)
                   or "reference" in r for r, s in zip(rows, samples))):
        raise ValueError("prediction identity/task/seal differs")
    return rows


def validate(config):
    if config.get("schema") != SCHEMA or config.get("budget") != BUDGET or config.get("scope") != SCOPE:
        raise ValueError("fixed zero-training exploratory contract required")
    if set(config["artifacts"]) != ARTIFACTS:
        raise ValueError("exact joint artifacts required")
    paths = {name: contracts.checked(spec) for name, spec in config["artifacts"].items()}
    registration = json.loads(paths["connector_registration"].read_text())
    prior, parent_paths, old = connector.validate(registration)
    if config["resource"] != registration["resource"]:
        # A new empty GPU is permitted, but the floor and UUID gates are not relaxed.
        source.normalize_gpu_uuid(config["resource"]["gpu_uuid"])
    resource = config["resource"]
    if (source.normalize_gpu_uuid(resource["gpu_uuid"]) != resource["gpu_uuid"]
            or resource["require_no_compute_apps"] is not True
            or resource["min_free_bytes"] < 30000 * 1024 * 1024):
        raise ValueError("UUID resource floor/no-compute contract required")
    if not Path(config["output_dir"]).is_absolute():
        raise ValueError("absolute output path required")
    for name in REQUIRED_CODE:
        if name not in config["code"] or contracts.checked(config["code"][name]).resolve() != ROOT / name:
            raise ValueError("diagnostic code registration required")
    for spec in config["code"].values():
        contracts.checked(spec)
    seal = json.loads(paths["joint_prediction_seal"].read_text())
    if (seal.get("sealed_before_scoring") is not True
            or seal["registration_sha256"] != config["artifacts"]["connector_registration"]["sha256"]):
        raise ValueError("joint registration seal differs")
    for name, relative in (("joint_checkpoint", "joint/checkpoint_final.pt"),
                           ("joint_optimizer_audit", "joint/optimizer_start_audit.json"),
                           ("joint_predictions", "joint/predictions.json")):
        if seal["artifacts"][relative] != config["artifacts"][name]["sha256"]:
            raise ValueError("joint artifact seal differs")
    result = json.loads(paths["joint_result"].read_text())
    if (result.get("status") != "COMPLETE" or result.get("training") != connector.TRAINING
            or result.get("total_optimizer_updates") != 128 or result.get("promote") is not False):
        raise ValueError("completed final joint pilot required")
    return registration, prior, parent_paths, old, paths


def frozen_inputs(config, registration, prior, old):
    """Include nested registrations, local runtime code, and registered Qwen shards."""
    files = {}

    def collect(value):
        if isinstance(value, dict):
            if set(value) == {"path", "sha256"}:
                path = contracts.checked(value).resolve()
                files[str(path)] = value["sha256"]
            else:
                for item in value.values():
                    collect(item)
        elif isinstance(value, list):
            for item in value:
                collect(item)

    visual = json.loads(contracts.checked(registration["visual_path_registration"]).read_text())
    for value in (config, registration, visual, prior, old):
        collect(value)
    for name, digest in old["qwen"]["files"].items():
        path = contracts.checked({"path": str(Path(old["qwen"]["path"]) / name), "sha256": digest})
        files[str(path.resolve())] = digest
    for directory in ("scripts", "agrimoe"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            files[str(path.resolve())] = source.sha256_file(path)
    return files


def selection(old, prior, paths, parent_paths):
    _, samples = source._load_selection(old)
    ids = [source._sample_id(s) for s in samples]
    if len(samples) != 256 or len(set(ids)) != 256 or contracts.identity(samples) != prior["cohort_id_sha256"]:
        raise ValueError("256 consumed Development identity differs")
    prediction_rows(paths["joint_predictions"], samples)
    prediction_rows(parent_paths["baseline_predictions"], samples)
    return samples


def prepared_record(config, registration, prior, old, paths, parent_paths, samples):
    groups = validate_groups(json.loads(paths["joint_optimizer_audit"].read_text())["active_names"],
                             [n for ns in json.loads(parent_paths["optimizer_audit"].read_text())["trainable_names"].values() for n in ns])
    return {"inputs_sha256": frozen_inputs(config, registration, prior, old),
            "cohort_id_sha256": contracts.identity(samples),
            "sample_ids": [source._sample_id(s) for s in samples], "sample_count": 256,
            "groups": groups, "budget": BUDGET, "protected_assets": source.protected_assets(old)}


def prepare(config):
    registration, prior, parent_paths, old, paths = validate(config)
    samples = selection(old, prior, paths, parent_paths)
    record = prepared_record(config, registration, prior, old, paths, parent_paths, samples)
    out = Path(config["output_dir"])
    # Never let outputs alias registered inputs or original assets.
    for name in record["inputs_sha256"]:
        if Path(name).is_relative_to(out.resolve()):
            raise ValueError("output directory contains registered input")
    out.mkdir(exist_ok=False)
    source._write_json(out / "registration.json", config)
    source._write_json(out / "prepare.json", record)
    print("PREPARE_PASS 256 Development; 1024 generations; 0 updates", flush=True)


def build_arm(arm, parent_paths, old, paths, registered):
    from scripts.run_agrimoe_track_b import build_model, seed_everything
    from scripts import tune_agrimoe_public_routes_dev as routes
    from scripts.evaluate_agrimoe_canonical_contract_dev import set_eval_capacity_factor
    from scripts.agrimoe_development_repair import install_generation_repair
    from agrimoe.models.fusion.projector_masked_v1 import install_mask_safe_projector
    from agrimoe.models.language.qwen_bridge_regularizer_v1 import install_regularizer_lifecycle_fix
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator

    seed_everything(connector.TRAINING["seed"])
    device = torch.device("cuda:0")
    vocabulary = ConceptVocabulary.load(contracts.checked(old["inputs"]["vocabulary"]))
    model = build_model(argparse.Namespace(qwen_model=Path(old["qwen"]["path"]),
                        query_config=contracts.checked(old["inputs"]["query_config"]),
                        moe_config=contracts.checked(old["inputs"]["moe_config"])), vocabulary, device)
    names, keys = routes._load_parent_and_restore(model, torch.load(contracts.checked(old["inputs"]["parent"]),
                                                                 map_location="cpu", weights_only=False))
    if validate_groups(names, keys) != registered:
        raise ValueError("actual training group topology differs")
    fixed = torch.load(parent_paths["checkpoint"], map_location="cpu", weights_only=False)["trainable_model"]
    contracts.validate_checkpoint_keys(fixed, json.loads(parent_paths["optimizer_audit"].read_text()))
    validate_groups(registered, fixed)
    restore_exact(model, fixed)
    fixed_fingerprint = connector.tensor_fingerprint(model.state_dict(), fixed)
    payload = torch.load(paths["joint_checkpoint"], map_location="cpu", weights_only=False)
    if payload.get("arm") != "joint" or payload.get("updates") != 64:
        raise ValueError("final joint 64-update checkpoint required")
    joint = payload["trainable_model"]
    audit = rollback(model, fixed, joint, registered, arm)
    audit["fixed_parent_fingerprint"] = fixed_fingerprint
    audit["joint_fingerprint"] = connector.tensor_fingerprint(joint, joint)
    routes._replace_route_config(model, public=False)
    install_generation_repair(model)
    install_mask_safe_projector(model.stage2_model.query_model.visual_projector)
    install_regularizer_lifecycle_fix(model)
    model.auxiliary_weight = 0.
    set_eval_capacity_factor(model, "token_moe")
    freeze_inference(model)
    return model, VisionLanguageCollator(vocabulary), device, audit


def seal_predictions(out, samples, paths, parent_paths):
    files = [f"{a}/{n}" for a in ARMS for n in ("predictions.json", "rollback_audit.json")]
    for arm in ARMS:
        prediction_rows(out / arm / "predictions.json", samples)
    # Existing references are included in the common seal, not scored beforehand.
    for name, path in (("joint_reference.json", paths["joint_predictions"]),
                       ("parent_reference.json", parent_paths["baseline_predictions"])):
        source._write_json(out / name, json.loads(path.read_text()))
        prediction_rows(out / name, samples)
        files.append(name)
    source._write_json(out / "prediction_seal.json", {
        "sealed_before_scoring": True, "registration_sha256": source.sha256_file(out / "registration.json"),
        "prepare_sha256": source.sha256_file(out / "prepare.json"), "budget": BUDGET,
        "artifacts": {n: source.sha256_file(out / n) for n in files}})


def score_sealed(out, samples):
    seal = json.loads((out / "prediction_seal.json").read_text())
    expected = {f"{a}/{n}" for a in ARMS for n in ("predictions.json", "rollback_audit.json")}
    expected.update(("joint_reference.json", "parent_reference.json"))
    if (seal.get("sealed_before_scoring") is not True or seal.get("budget") != BUDGET
            or set(seal["artifacts"]) != expected
            or seal["registration_sha256"] != source.sha256_file(out / "registration.json")
            or seal["prepare_sha256"] != source.sha256_file(out / "prepare.json")):
        raise ValueError("common prediction seal required before scoring")
    for name, digest in seal["artifacts"].items():
        if source.sha256_file(out / name) != digest:
            raise ValueError("sealed artifact hash differs")
    references = {name: prediction_rows(out / f"{name}_reference.json", samples) for name in ("joint", "parent")}
    for arm in ARMS:
        rows = prediction_rows(out / arm / "predictions.json", samples)
        if arm == "joint_replay" and rows != references["joint"]:
            raise ValueError("joint replay predictions differ")
    scored = {a: source._score_seal(out / a / "predictions.json", samples) for a in ARMS}
    joint = source._score_seal(out / "joint_reference.json", samples)
    parent = source._score_seal(out / "parent_reference.json", samples)
    for arm, rows in scored.items():
        source._write_json(out / arm / "scored.json", rows)
    return {a: {"vs_joint": contracts.compare(joint, rows),
                "vs_parent": contracts.compare(parent, rows)} for a, rows in scored.items()}


def run(config):
    registration, prior, parent_paths, old, paths = validate(config)
    out = Path(config["output_dir"])
    if json.loads((out / "registration.json").read_text()) != config:
        raise ValueError("registration changed")
    samples = selection(old, prior, paths, parent_paths)
    prepared = json.loads((out / "prepare.json").read_text())
    if prepared_record(config, registration, prior, old, paths, parent_paths, samples) != prepared:
        raise ValueError("prepared identity/hash/protected assets changed")
    source.check_gpu_resource(config["resource"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["resource"]["gpu_uuid"]:
        raise ValueError("UUID isolation required")
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    if (torch.cuda.device_count() != 1
            or normalized_uuid(torch.cuda.get_device_properties(0).uuid) != config["resource"]["gpu_uuid"]):
        raise ValueError("actual CUDA UUID differs")
    with (out / "run_started.lock").open("x") as lock:
        json.dump({"pid": os.getpid(), "arms": ARMS, "optimizer_updates": 0}, lock)
    source._write_json(out / "protected_assets_before.json", prepared["protected_assets"])
    torch.cuda.set_per_process_memory_fraction(.70, 0)
    inference = [replace(s, answer="__INFERENCE_ONLY__") for s in samples]
    starts = []
    for arm in ARMS:
        folder = out / arm
        folder.mkdir()
        model, collator, device, audit = build_arm(arm, parent_paths, old, paths, prepared["groups"])
        starts.append((audit["fixed_parent_fingerprint"], audit["joint_fingerprint"]))
        before = connector.tensor_fingerprint(model.state_dict(), model.state_dict())
        source._write_json(out / "pipeline_status.json", {"phase": "PREDICT", "arm": arm, "optimizer_updates": 0})
        source._generate_seal(model, inference, collator, device, folder / "predictions.json")
        freeze_inference(model)
        after = connector.tensor_fingerprint(model.state_dict(), model.state_dict())
        if before != after:
            raise ValueError("frozen inference model state changed")
        audit.update({"inference_state_before": before, "inference_state_after": after, "inference_state_unchanged": True})
        source._write_json(folder / "rollback_audit.json", audit)
        del model, collator
        gc.collect()
        torch.cuda.empty_cache()
    if len(set(starts)) != 1:
        raise ValueError("arm initial states differ")
    if prepared_record(config, registration, prior, old, paths, parent_paths, samples) != prepared:
        raise ValueError("registered inputs changed during generation")
    seal_predictions(out, samples, paths, parent_paths)
    comparisons = score_sealed(out, samples)
    if source.protected_assets(old) != prepared["protected_assets"]:
        raise ValueError("protected assets changed")
    source._write_json(out / "protected_assets_verified.json", prepared["protected_assets"])
    result = {"schema": "agrimoe.joint_group_rollback.result.v1", "status": "COMPLETE", "scope": SCOPE,
              "budget": BUDGET, "arms": list(ARMS), "comparisons": comparisons,
              "joint_predictions_reproduced": True, "total_optimizer_updates": 0,
              "total_train_exposures": 0, "total_generations": 1024, "promote": False,
              "exploratory": True, "next_step": "NO_AUTOMATIC_PROMOTION"}
    source._write_json(out / "result.json", result)
    source._write_json(out / "pipeline_status.json", {"phase": "COMPLETE", "optimizer_updates": 0})
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    try:
        (prepare if args.mode == "prepare" else run)(config)
    except Exception as error:
        out = Path(config["output_dir"])
        if args.mode == "run" and out.exists():
            source._write_json(out / "failure.json", {"phase": "FAILED", "error_type": type(error).__name__,
                                                     "message": str(error), "optimizer_updates": 0})
        raise


if __name__ == "__main__":
    main()
