"""Task-weight retention pilot on consumed Development only."""
from __future__ import annotations

import argparse
import gc
import json
import os
from dataclasses import replace
from numbers import Integral
from pathlib import Path

import torch

from scripts import tune_agrimoe_connector_alignment_v1 as connector
from scripts import diagnose_agrimoe_joint_group_rollback_v1 as rollback
from scripts import evaluate_agrimoe_contract_repairs_v1 as contracts
from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source
from scripts import tune_agrimoe_moe_lr_retention_v1 as previous

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.task_retention.v1"
SOURCE_TRAIN_ID_SHA256 = "1cd7f97322f49a9dabdf439f1b4f9cde93dc319ce89ebdb3db8d9eb27f9474d7"
ARMS = ("joint", "plant_weight2")
TRAINING = dict(connector.TRAINING)
GROUP_LEARNING_RATES = {
    "joint": {"bridge": .0001, "lora": .0001, "moe": .0001},
    "plant_weight2": {"bridge": .0001, "lora": .0001, "moe": .0001},
}
GATE = {**connector.GATE, "apply_to": ["joint_vs_plant_weight2", "frozen_parent_vs_plant_weight2"]}
SCOPE = {"development_only": True, "previously_consumed": True, "formal_test_used": False,
         "native_references_read": False, "candidate_only": True, "promote": False}
REQUIRED_CODE = ("scripts/tune_agrimoe_task_retention_v1.py",
                 "tests/test_tune_agrimoe_task_retention_v1.py")
SEALED_FILES = ("predictions.json", "checkpoint_final.pt", "updates.json",
                "optimizer_start_audit.json", "frozen_parameter_audit.json",
                "initial_small_checkpoint.pt")
COMMON_SEALED_FILES = ("parent_reference.json", "prepare.json", "protected_assets_before.json")

acceptance = connector.acceptance
select_train = connector.select_train
data = connector.data

tensor_fingerprint = connector.tensor_fingerprint
WEIGHT_CONTRACT = {
    "target_task_id": 1,
    "target_weight": 2.0,
    "other_weight": 1.0,
    "normalization": "fixed_train_mean_raw_weight",
    "moe_regularizer_weight": 1.0,
}


def sample_task_id(sample):
    """Read only the public task metadata; answers and dataset labels are excluded."""
    for owner in (getattr(sample, "stage2", None), sample):
        semantics = getattr(owner, "semantics", None)
        value = getattr(semantics, "task_id", None) if semantics is not None else None
        if value is None:
            value = getattr(owner, "task_id", None)
        if value is not None:
            if torch.is_tensor(value):
                if value.ndim != 0:
                    raise ValueError("task_id must be a scalar integer")
                value = value.item()
            if isinstance(value, bool) or not isinstance(value, Integral):
                raise ValueError("task_id must be an integer in [0, 5]")
            value = int(value)
            if not 0 <= value <= 5:
                raise ValueError("task_id must be an integer in [0, 5]")
            return value
    raise ValueError("public task_id metadata required")


def task_weight(task_id):
    if isinstance(task_id, bool) or not isinstance(task_id, Integral) or not 0 <= int(task_id) <= 5:
        raise ValueError("task_id must be an integer in [0, 5]")
    return WEIGHT_CONTRACT["target_weight"] if int(task_id) == WEIGHT_CONTRACT["target_task_id"] else WEIGHT_CONTRACT["other_weight"]


def train_weights(train, arm="plant_weight2"):
    if arm not in ARMS:
        raise ValueError("unknown training arm")
    task_ids = [sample_task_id(sample) for sample in train]
    if any(not isinstance(task_id, int) or isinstance(task_id, bool) or not 0 <= task_id <= 5
           for task_id in task_ids):
        raise ValueError("task_ids must be integers in [0, 5]")
    weights = ([1.0] * len(train) if arm == "joint"
               else [task_weight(task_id) for task_id in task_ids])
    if len(train) != 512:
        raise ValueError("fixed 512 Train rows required for task normalization")
    normalizer = sum(weights) / len(weights)
    _validate_weight_inputs(task_ids, weights, normalizer, len(train))
    return task_ids, weights, normalizer


def _validate_weight_inputs(task_ids, weights, normalizer, expected_length):
    if len(task_ids) != len(weights) or len(weights) != expected_length:
        raise ValueError("task_ids/weights length mismatch")
    if any(not isinstance(task_id, int) or isinstance(task_id, bool) or not 0 <= task_id <= 5
           for task_id in task_ids):
        raise ValueError("task_ids must be integers in [0, 5]")
    if any(isinstance(weight, bool) or not isinstance(weight, (int, float)) or not torch.isfinite(torch.tensor(float(weight)))
           or float(weight) <= 0 for weight in weights):
        raise ValueError("weights must be finite and positive")
    if (isinstance(normalizer, bool) or not isinstance(normalizer, (int, float))
            or not torch.isfinite(torch.tensor(float(normalizer)))
            or float(normalizer) <= 0):
        raise ValueError("normalizer must be finite and positive")



def initial_small_fingerprint(state):
    """CPU-only fingerprint for the registered small/trainable checkpoint tensors."""
    return tensor_fingerprint({name: value.detach().cpu() for name, value in state.items()},
                              sorted(state))


def weighted_objective(prediction, task_ids, weights, normalizer):
    """Compute weighted language loss plus unchanged MoE/stage2 terms."""
    if "per_sample_language_loss" not in prediction:
        raise ValueError("per-sample language losses required")
    per_sample = prediction["per_sample_language_loss"]
    if not torch.is_tensor(per_sample) or per_sample.ndim != 1 or per_sample.shape[0] != len(task_ids) or not per_sample.numel():
        raise ValueError("task_ids/weights shape mismatch")
    _validate_weight_inputs(task_ids, weights, normalizer, per_sample.shape[0])
    if not torch.isfinite(per_sample).all():
        raise ValueError("per-sample language losses must be finite")
    for name in ("stage2_loss", "moe_loss"):
        value = prediction.get(name)
        if not torch.is_tensor(value) or value.numel() != 1 or not torch.isfinite(value).all():
            raise ValueError(f"{name} must be finite")
    # Exact control path: this is deliberately the registered objective implementation.
    if all(float(weight) == 1.0 for weight in weights) and float(normalizer) == 1.0:
        from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
        return objective_aligned_loss(prediction, objective=TRAINING["objective"],
                                      auxiliary_weight=TRAINING["stage2_auxiliary_weight"])
    weighted = per_sample * per_sample.new_tensor(weights)
    language_loss = weighted.mean() / float(normalizer)
    total = (language_loss + TRAINING["stage2_auxiliary_weight"] * prediction["stage2_loss"]
             + WEIGHT_CONTRACT["moe_regularizer_weight"] * prediction["moe_loss"])
    if not torch.isfinite(total):
        raise ValueError("weighted loss must be finite")
    return total, language_loss


def activate_roles(model, names, arm):
    if arm not in ARMS:
        raise ValueError("unknown training arm")
    return connector.activate_roles(model, names, "joint")


def actual_learning_rates(optimizer):
    return {group["name"]: group["lr"] for group in optimizer.param_groups}


def inference_samples(samples):
    return [replace(sample, answer="__INFERENCE_ONLY__") for sample in samples]


def checked(spec):
    path = contracts.checked({"path": spec["path"], "sha256": spec["sha256"]})
    if "size" in spec and path.stat().st_size != spec["size"]:
        raise ValueError(f"size mismatch: {path}")
    return path


def validate(config):
    if (config.get("schema") != SCHEMA or config.get("training") != TRAINING
            or config.get("group_learning_rates") != GROUP_LEARNING_RATES
            or config.get("gate") != GATE or config.get("scope") != SCOPE
            or config.get("weight_contract") != WEIGHT_CONTRACT):
        raise ValueError("fixed training/learning-rate/gate/scope contract required")
    required_sources = ("source_registration", "source_result", "source_audit",
                       "paper_evidence_manifests")
    if any(key not in config for key in required_sources):
        raise ValueError("previous MoE-LR registration/result/audit and three paper manifests required")
    source_registration_path = checked(config["source_registration"])
    source_registration = json.loads(source_registration_path.read_text())
    registration, prior, paths, old = previous.validate(source_registration)
    source_result_path = checked(config["source_result"])
    source_result = json.loads(source_result_path.read_text())
    source_audit_path = checked(config["source_audit"])
    source_audit = json.loads(source_audit_path.read_text())
    if (source_result.get("status") != "COMPLETE"
            or source_result.get("promote") is not False
            or source_audit.get("status") != "AUDIT_PASS"
            or source_audit.get("promote") is not False
            or source_audit.get("result_sha256") != config["source_result"]["sha256"]):
        raise ValueError("previous result must pass and source audit hash must match")
    if (source_result.get("schema") != "agrimoe.moe_lr_retention.result.v1"
            or source_result.get("continue_gate_passed") is not False
            or source_result.get("gate_results") != dict.fromkeys(previous.GATE["apply_to"], False)
            or source_result.get("next_step") != "STOP_THIS_RECIPE_NO_SCALE_NO_CONFIRMATION"
            or source_audit.get("continue_gate_passed") is not False
            or source_audit.get("registration_sha256") != config["source_registration"]["sha256"]):
        raise ValueError("completed failed source recipe with matching registration required")
    if source_audit.get("schema") != "agrimoe.moe_lr_retention.completion_audit.v3":
        raise ValueError("completion audit v3 required")
    manifests = config["paper_evidence_manifests"]
    if not isinstance(manifests, list) or len(manifests) != 3:
        raise ValueError("old32/old56/new39 paper evidence manifests required")
    if manifests[:2] != source_registration.get("paper_evidence_manifests"):
        raise ValueError("old32/old56 manifests must be inherited unchanged")
    counts = []
    for manifest in manifests:
        artifacts = json.loads(checked(manifest).read_text())["artifacts"]
        counts.append(len(artifacts))
        for artifact in artifacts:
            checked(artifact)
    if sorted(counts) != [32, 39, 56]:
        raise ValueError("paper evidence manifest count differs")
    for name in REQUIRED_CODE:
        if name not in config["code"] or checked(config["code"][name]).resolve() != ROOT / name:
            raise ValueError("pilot code registration required")
    for spec in config["code"].values():
        checked(spec)
    resource = config["resource"]
    if (source.normalize_gpu_uuid(resource["gpu_uuid"]) != resource["gpu_uuid"]
            or resource["require_no_compute_apps"] is not True
            or resource["min_free_bytes"] < 30000 * 1024 * 1024):
        raise ValueError("UUID resource floor/no-compute contract required")
    if resource["gpu_uuid"] != source_registration["resource"]["gpu_uuid"]:
        raise ValueError("same source GPU UUID required")
    if not Path(config["output_dir"]).is_absolute():
        raise ValueError("absolute output path required")
    return registration, prior, paths, old


def runtime_files():
    """Snapshot project code at prepare, after the independent auditor is stable."""
    return sorted(path.resolve() for directory in ("scripts", "agrimoe", "tests")
                  for path in (ROOT / directory).rglob("*.py"))


def frozen_inputs(config, registration, prior, old):
    files = {}
    visited = set()

    registration_keys = {"parent_registration", "visual_path_registration", "contract_registration",
                         "source_registration", "old_public_registration", "connector_registration"}
    manifest_keys = {"prior_evidence_manifest", "protected_assets_manifest", "paper_evidence_manifests"}

    def collect(value, key=None, expand=True):
        if isinstance(value, dict):
            if {"path", "sha256"} <= set(value):
                path = checked(value).resolve()
                files[str(path)] = value["sha256"]
                if "size" in value and path.stat().st_size != value["size"]:
                    raise ValueError(f"size mismatch: {path}")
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
    _source_prepare(config)
    audit = json.loads(checked(config["source_audit"]).read_text())
    source_config = json.loads(checked(config["source_registration"]).read_text())
    collect({"path": str(Path(source_config["output_dir"]) / "prepare.json"),
             "sha256": audit["prepare_sha256"]})
    # Metadata contains historic hashes; freeze its bytes, not stale runtime assertions.
    for name, digest in old["qwen"]["files"].items():
        collect({"path": str(Path(old["qwen"]["path"]) / name), "sha256": digest})
    for path in runtime_files():
        files[str(path)] = source.sha256_file(path)
    return files


def _source_prepare(config):
    """Read only the previous run's sealed prepare metadata, never answer data."""
    registration = json.loads(checked(config["source_registration"]).read_text())
    path = Path(registration["output_dir"]) / "prepare.json"
    audit = json.loads(checked(config["source_audit"]).read_text())
    checked({"path": str(path), "sha256": audit["prepare_sha256"]})
    record = json.loads(path.read_text())
    if record.get("train_id_sha256") != SOURCE_TRAIN_ID_SHA256:
        raise ValueError("previous source Train identity hash differs")
    return record


def prepared_record(config, registration, prior, paths, old, train, calibration):
    if len(train) != 512 or len(calibration) != 256 or contracts.identity(calibration) != prior["cohort_id_sha256"]:
        raise ValueError("512 Train / registered 256 Development identity required")
    source_prepare = _source_prepare(config)
    train_ids = [source._sample_id(sample) for sample in train]
    if train_ids != source_prepare.get("train_ids") or contracts.identity(train) != SOURCE_TRAIN_ID_SHA256:
        raise ValueError("Train IDs differ from previous source prepare")
    audit = json.loads(paths["optimizer_audit"].read_text())
    groups = rollback.validate_groups(audit["trainable_names"],
                                     [n for ns in audit["trainable_names"].values() for n in ns])
    return {"inputs_sha256": frozen_inputs(config, registration, prior, old),
            "runtime_manifest": [{"path": str(path), "sha256": source.sha256_file(path),
                                  "size": path.stat().st_size} for path in runtime_files()],
            "train_ids": [source._sample_id(s) for s in train], "train_id_sha256": contracts.identity(train),
            "calibration_ids": [source._sample_id(s) for s in calibration],
            "calibration_id_sha256": contracts.identity(calibration),
            "unique_train_count": len(train), "calibration_count": len(calibration),
            "train_task_ids": [sample_task_id(sample) for sample in train],
            "train_weights": [task_weight(sample_task_id(sample)) for sample in train],
            "normalizer": train_weights(train)[2],
            "weight_contract": WEIGHT_CONTRACT,
            "counts": {str(task): sum(sample_task_id(sample) == task for sample in train)
                       for task in range(6)},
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

    seed_everything(TRAINING["seed"])
    device = torch.device("cuda:0")
    vocabulary = ConceptVocabulary.load(checked(old["inputs"]["vocabulary"]))
    model = build_model(argparse.Namespace(qwen_model=Path(old["qwen"]["path"]),
                        query_config=checked(old["inputs"]["query_config"]),
                        moe_config=checked(old["inputs"]["moe_config"])), vocabulary, device)
    names, _ = routes._load_parent_and_restore(model, torch.load(checked(old["inputs"]["parent"]), map_location="cpu", weights_only=False))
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
                       "initial_small_fingerprint": initial_small_fingerprint({n: model.state_dict()[n] for n in save_names}),
                       "frozen_fingerprint_scope": "full_runtime_frozen",
                       "initial_small_fingerprint_scope": "small_checkpoint_cpu",
                       "fresh_optimizer_state_entries": len(optimizer.state), "group_learning_rates": actual_learning_rates(optimizer), "training_capacity_factor": [l.config.capacity_factor for l in model.moe_controller.layers]})
    torch.save({"trainable_model": {n: model.state_dict()[n].detach().cpu() for n in save_names},
               "arm": arm, "updates": 0}, folder / "initial_small_checkpoint.pt")
    collator = VisionLanguageCollator(vocabulary)
    inference_train = [sanitize_sample(s, format_question=True) for s in train]
    task_ids, weights, normalizer = train_weights(train, arm)
    history = []; optimizer.zero_grad(set_to_none=True)
    for update in range(1, 65):
        model.train(); losses = []; regularizers = []; sample_ids = []; micro_trace = []
        for micro in range(4):
            offset = (update - 1) * 8 + micro * 2
            subset = inference_train[offset:offset + 2]
            batch_task_ids = task_ids[offset:offset + 2]
            batch_weights = weights[offset:offset + 2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                prediction = model(collator(subset).to(device))
                loss, language_loss = weighted_objective(prediction, batch_task_ids,
                                                         batch_weights, normalizer)
            if not bool(torch.isfinite(loss)):
                raise FloatingPointError("nonfinite loss; no automatic retraining")
            (loss / 4).backward()
            raw = prediction["per_sample_language_loss"].detach().float().cpu().tolist()
            weighted_raw = [value * weight for value, weight in zip(raw, batch_weights)]
            moe_loss = float(prediction["moe_loss"].detach().float().cpu())
            micro_trace.append({
                "micro": micro, "sample_ids": [source._sample_id(sample) for sample in subset],
                "task_ids": batch_task_ids, "weights": batch_weights,
                "normalizer": normalizer,
                "raw_per_sample_language_loss": raw,
                "weighted_per_sample_language_loss": weighted_raw,
                "weighted_language_loss": float(language_loss.detach().float().cpu()),
                "moe_loss": moe_loss,
            })
            losses.append(float(loss.detach().float().cpu())); regularizers.append(moe_loss)
            sample_ids.extend(source._sample_id(sample) for sample in subset)
        audit = routes.audited_step(model, optimizer, active)
        history.append({"update": update, "exposures": update * 8, "sample_ids": sample_ids,
                        "task_ids": task_ids[(update - 1) * 8:update * 8],
                        "weights": weights[(update - 1) * 8:update * 8], "normalizer": normalizer,
                        "counts": {str(task): task_ids[(update - 1) * 8:update * 8].count(task)
                                   for task in sorted(set(task_ids))},
                        "group_learning_rates": actual_learning_rates(optimizer),
                        "mean_loss": sum(losses) / 4, "moe_loss": sum(regularizers) / 4,
                        "micro_trace": micro_trace, **audit})
        source._write_json(folder / "updates.json", history)
        source._write_json(output / "pipeline_status.json", {"phase": "TRAIN", "arm": arm, "update": update,
                                                           "updates_per_arm": 64, "total_updates_completed":
                                                           (64 if arm == "plant_weight2" else 0) + update})
        print(arm, "update", update, "loss", sum(losses) / 4, flush=True)
    frozen_after = tensor_fingerprint(model.state_dict(), frozen)
    if frozen_after != frozen_before: raise ValueError("frozen parameters changed")
    torch.save({"trainable_model": {n: model.state_dict()[n].detach().cpu() for n in save_names},
               "arm": arm, "updates": 64}, folder / "checkpoint_final.pt")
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
    files = [f"{arm}/{name}" for arm in ARMS for name in SEALED_FILES]
    files += list(COMMON_SEALED_FILES)
    seal = {"sealed_before_scoring": True, "schema": "agrimoe.task_retention.seal.v1",
            "registration_sha256": source.sha256_file(out / "registration.json"),
            "cohort_id_sha256": contracts.identity(calibration),
            "artifacts": {name: source.sha256_file(out / name) for name in files}}
    source._write_json(out / "prediction_seal.json", seal)
    return seal


def score_sealed(out, calibration):
    seal = json.loads((out / "prediction_seal.json").read_text())
    expected = {f"{arm}/{name}" for arm in ARMS for name in SEALED_FILES} | set(COMMON_SEALED_FILES)
    if (seal.get("schema") != "agrimoe.task_retention.seal.v1"
            or not isinstance(seal.get("artifacts"), dict)
            or set(seal["artifacts"]) != expected
            or seal.get("sealed_before_scoring") is not True
            or seal["registration_sha256"] != source.sha256_file(out / "registration.json")
            or seal["cohort_id_sha256"] != contracts.identity(calibration)
            or any(source.sha256_file(out / name) != digest for name, digest in seal["artifacts"].items())):
        raise ValueError("common prediction seal changed")
    scored = {arm: source._score_seal(out / arm / "predictions.json", calibration) for arm in ARMS}
    parent = source._score_seal(out / "parent_reference.json", calibration)
    for arm, rows in scored.items():
        source._write_json(out / arm / "scored.json", rows)
    source._write_json(out / "parent_scored.json", parent)
    return {"joint_vs_plant_weight2": contracts.compare(scored["joint"], scored["plant_weight2"]),
            "frozen_parent_vs_plant_weight2": contracts.compare(parent, scored["plant_weight2"]),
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
    result = {"schema": "agrimoe.task_retention.result.v1", "status": "COMPLETE",
              "scope": SCOPE, "training": TRAINING, "arms": list(ARMS),
              "group_learning_rates": GROUP_LEARNING_RATES,
              "weight_contract": WEIGHT_CONTRACT,
              "actual_group_learning_rates": {arm: audit["group_learning_rates"] for arm, audit in starts.items()},
              "source_registration": config["source_registration"],
              "source_result": config["source_result"],
              "source_audit": config["source_audit"],
              "paper_evidence_manifests": config["paper_evidence_manifests"],
              "comparisons": comparisons, "gate": GATE, "gate_results": gate_results,
              "continue_gate_passed": passed, "promote": False,
              "total_optimizer_updates": 128, "total_train_exposures": 1024,
              "unique_train_count_per_arm": 512, "calibration_count_per_arm": 256,
              "initial_weights_equal": True,
              "initial_fingerprint": starts["joint"]["initial_fingerprint"],
              "initial_small_fingerprint": starts["joint"]["initial_small_fingerprint"],
              "train_id_sha256": prepared["train_id_sha256"],
              "calibration_id_sha256": prepared["calibration_id_sha256"],
              "prediction_seal_sha256": source.sha256_file(out / "prediction_seal.json"),
              "artifacts": seal["artifacts"], "protected_assets_unchanged": True,
              "next_step": "REGISTER_SCALE_AND_THREE_SEEDS" if passed else "STOP_THIS_RECIPE_NO_SCALE_NO_CONFIRMATION"}
    source._write_json(out / "result.json", result)
    source._write_json(out / "pipeline_status.json", {"phase": "COMPLETE", "continue_gate_passed": passed,
                                                    "total_optimizer_updates": 128})
    (out / "exit_code.txt").write_text("0\n")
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
                json.dump({"schema": "agrimoe.task_retention.failure.v1", "phase": "FAILED",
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
