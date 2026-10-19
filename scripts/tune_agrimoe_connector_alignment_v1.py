"""Single-factor connector-only versus joint-adaptation Development pilot."""
from __future__ import annotations

import argparse
import gc
import json
import os
from collections import Counter
from pathlib import Path

import torch

from scripts import diagnose_agrimoe_visual_path_v1 as path_probe
from scripts import evaluate_agrimoe_contract_repairs_v1 as contracts
from scripts import tune_agrimoe_regularizer_lifecycle_v1 as source

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("joint", "connector_only")
TRAINING = {"unique_train_count": 512, "updates_per_arm": 64, "micro_batch_size": 2,
            "gradient_accumulation": 4, "effective_batch_size": 8, "exposures_per_arm": 512,
            "learning_rate": 1e-4, "weight_decay": .01, "betas": [.9, .999], "eps": 1e-8,
            "max_grad_norm": 1., "seed": 20261013, "objective": "sample-balanced",
            "stage2_auxiliary_weight": 0., "regularizer_lifecycle_fixed": True,
            "router_noise": 0., "warmup_updates": 0, "checkpoint_rule": "final_64_only"}
GATE = {"macro_gain_ge": .02, "paired_ci_lower_gt": 0., "max_task_category_drop_ge": -.02,
        "micro_f1_gain_ge": 0., "apply_to": ["joint_vs_connector_only", "frozen_parent_vs_connector_only"]}


def activate_roles(model, names, arm):
    if arm not in ARMS: raise ValueError("unknown training arm")
    parameters = dict(model.named_parameters())
    selected = ("bridge", "lora", "moe") if arm == "joint" else ("bridge",)
    active = {role: list(names[role]) for role in selected}
    if any(not vals or len(vals) != len(set(vals)) for vals in active.values()):
        raise ValueError("empty/duplicate role parameters")
    flat = [name for vals in active.values() for name in vals]
    if len(flat) != len(set(flat)) or any(name not in parameters for name in flat):
        raise ValueError("role parameter topology differs")
    model.requires_grad_(False)
    for name in flat: parameters[name].requires_grad_(True)
    return active


def acceptance(comparison):
    paired = comparison["paired_macro_token_f1"]
    return bool(paired["gain"] >= .02 and paired["ci_lower"] > 0.
                and paired["max_task_drop"] >= -.02
                and comparison["after"]["micro_token_f1"] >= comparison["before"]["micro_token_f1"])


def select_train(samples):
    selected, groups, counts = [], set(), Counter()
    for sample in samples:
        sid = source._sample_id(sample)
        dataset = sid.split("::", 1)[0]
        group = (dataset, str(sample.stage2.pair_id or sid))
        if group in groups or counts[dataset] >= 256: continue
        groups.add(group); counts[dataset] += 1; selected.append(sample)
        if len(selected) == 512: break
    if len(selected) != 512 or sorted(counts.values()) != [256, 256]:
        raise ValueError("512 unique visual groups, 256 per registered dataset, required")
    return selected


def data(old):
    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from scripts.tune_agrimoe_adaptation_warmup_dev import select_data

    pool, calibration = select_data(load_private_mmap_cache(contracts.checked(old["inputs"]["cache"])))
    return select_train(pool), calibration


def validate(config):
    if config.get("schema") != "agrimoe.connector_alignment.v1" or config.get("training") != TRAINING or config.get("gate") != GATE:
        raise ValueError("fixed training/gate contract required")
    phase1_config = json.loads(contracts.checked(config["visual_path_registration"]).read_text())
    prior, paths, old = path_probe.validate(phase1_config)
    diagnosis = json.loads(contracts.checked(config["visual_path_result"]).read_text())
    if diagnosis["status"] != "COMPLETE" or not diagnosis["baseline_predictions_reproduced"]:
        raise ValueError("completed reproduced path diagnosis required")
    if diagnosis["sensitivity"]["wrong_visual"]["slot_distances"]["decoder_prefix"]["rel_l2"]["max"] <= 1e-6:
        raise ValueError("collapsed prefix requires defect localization, not this training pilot")
    audit = json.loads(contracts.checked(config["visual_path_audit"]).read_text())
    if audit["status"] != "AUDIT_PASS": raise ValueError("path completion audit required")
    if config.get("scope") != {"development_only": True, "previously_consumed": True, "formal_test_used": False,
                              "native_references_read": False, "candidate_only": True, "promote": False}:
        raise ValueError("development-only candidate scope required")
    for spec in config["code"].values(): contracts.checked(spec)
    resource = config["resource"]
    source.normalize_gpu_uuid(resource["gpu_uuid"])
    if resource["require_no_compute_apps"] is not True or resource["min_free_bytes"] < 30000 * 1024 * 1024:
        raise ValueError("resource floor/no-compute contract required")
    if not Path(config["output_dir"]).is_absolute(): raise ValueError("absolute output path required")
    return prior, paths, old


def prepare(config):
    prior, _, old = validate(config)
    train, calibration = data(old)
    if contracts.identity(calibration) != prior["cohort_id_sha256"]: raise ValueError("calibration differs")
    out = Path(config["output_dir"]); out.mkdir(exist_ok=False)
    source._write_json(out / "registration.json", config)
    source._write_json(out / "prepare.json", {"train_ids": [source._sample_id(s) for s in train],
                       "train_id_sha256": contracts.identity(train), "calibration_id_sha256": contracts.identity(calibration),
                       "unique_train_count": len(train), "calibration_count": len(calibration)})
    print("PREPARE_PASS", len(train), "Train unique visual groups;", len(calibration), "Development", flush=True)


def tensor_fingerprint(state, names):
    import hashlib
    h = hashlib.sha256()
    for name in sorted(names):
        value = state[name].detach().cpu().contiguous()
        h.update(name.encode()); h.update(str(value.dtype).encode()); h.update(str(tuple(value.shape)).encode())
        h.update(value.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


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
    frozen = [n for n in save_names if not params[n].requires_grad]
    frozen_before = tensor_fingerprint(model.state_dict(), frozen)
    initial = tensor_fingerprint(model.state_dict(), save_names)
    groups = [{"name": role, "params": [params[n] for n in ns], "lr": 1e-4} for role,ns in active.items()]
    optimizer = torch.optim.AdamW(groups, betas=(.9,.999), eps=1e-8, weight_decay=.01)
    folder = output / arm; folder.mkdir()
    source._write_json(folder / "optimizer_start_audit.json", {"arm": arm, "active_names": active,
                       "trainable_parameter_count": sum(params[n].numel() for ns in active.values() for n in ns),
                       "frozen_names": frozen, "frozen_fingerprint": frozen_before, "initial_fingerprint": initial,
                       "fresh_optimizer_state_entries": len(optimizer.state), "training_capacity_factor": [l.config.capacity_factor for l in model.moe_controller.layers]})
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
                        "mean_loss": sum(losses)/4, "moe_loss": sum(regularizers)/4, **audit})
        source._write_json(folder / "updates.json", history)
        source._write_json(output / "pipeline_status.json", {"phase": "TRAIN", "arm": arm, "update": update,
                                                           "updates_per_arm": 64, "total_updates_completed": (64 if arm == "connector_only" else 0)+update})
        print(arm, "update", update, "loss", sum(losses)/4, flush=True)
    frozen_after = tensor_fingerprint(model.state_dict(), frozen)
    if frozen_after != frozen_before: raise ValueError("frozen parameters changed")
    torch.save({"trainable_model": {n: model.state_dict()[n].detach().cpu() for n in save_names}, "arm": arm, "updates": 64}, folder / "checkpoint_final.pt")
    source._write_json(folder / "frozen_parameter_audit.json", {"unchanged": True, "before": frozen_before, "after": frozen_after})
    model.eval(); set_eval_capacity_factor(model, "token_moe")
    source._write_json(output / "pipeline_status.json", {"phase": "PREDICT", "arm": arm, "updates_completed": 64})
    source._generate_seal(model, calibration, collator, device, folder / "predictions.json")
    del optimizer, model, params, groups
    gc.collect(); torch.cuda.empty_cache()


def run(config):
    prior, paths, old = validate(config)
    out = Path(config["output_dir"])
    if json.loads((out / "registration.json").read_text()) != config: raise ValueError("registration changed")
    source.check_gpu_resource(config["resource"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["resource"]["gpu_uuid"]: raise ValueError("UUID isolation required")
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    if torch.cuda.device_count()!=1 or normalized_uuid(torch.cuda.get_device_properties(0).uuid)!=config["resource"]["gpu_uuid"]:
        raise ValueError("actual CUDA UUID differs")
    train, calibration = data(old)
    prepared = json.loads((out / "prepare.json").read_text())
    if [source._sample_id(s) for s in train] != prepared["train_ids"] or contracts.identity(calibration) != prepared["calibration_id_sha256"]:
        raise ValueError("data stream differs")
    assets = source.protected_assets(old)
    source._write_json(out / "protected_assets_before.json", assets)
    source.check_gpu_resource(config["resource"])
    with (out / "run_started.lock").open("x") as f: json.dump({"pid":os.getpid(),"arms":ARMS},f)
    torch.cuda.set_per_process_memory_fraction(.70,0)
    for arm in ARMS: train_arm(arm,paths,old,train,calibration,out)
    starts = [json.loads((out / a / "optimizer_start_audit.json").read_text()) for a in ARMS]
    if starts[0]["initial_fingerprint"] != starts[1]["initial_fingerprint"]: raise ValueError("unequal initial weights")
    files = [f"{a}/{n}" for a in ARMS for n in ("predictions.json","checkpoint_final.pt","updates.json","optimizer_start_audit.json","frozen_parameter_audit.json")]
    source._write_json(out / "prediction_seal.json", {"sealed_before_scoring":True,
                       "registration_sha256":source.sha256_file(out / "registration.json"),
                       "artifacts":{n:source.sha256_file(out/n) for n in files}})
    scored = {a:source._score_seal(out / a / "predictions.json",calibration) for a in ARMS}
    for a,rows in scored.items():source._write_json(out / a / "scored.json",rows)
    comparison = contracts.compare(scored["joint"],scored["connector_only"])
    parent_scored = source._score_seal(paths["baseline_predictions"],calibration)
    parent_comparison = contracts.compare(parent_scored,scored["connector_only"])
    passed = acceptance(comparison) and acceptance(parent_comparison)
    if source.protected_assets(old)!=assets:raise ValueError("protected assets changed")
    source._write_json(out / "protected_assets_verified.json",assets)
    result={"status":"COMPLETE","scope":config["scope"],"training":TRAINING,"comparison":comparison,
            "parent_comparison":parent_comparison,
            "continue_gate_passed":passed,"promote":False,"total_optimizer_updates":128,"total_train_exposures":1024,
            "unique_train_count_per_arm":512,"calibration_count_per_arm":256,
            "initial_weights_equal":True,"next_step":"REGISTER_SCALE_AND_THREE_SEEDS" if passed else "STOP_THIS_RECIPE_NO_SCALE_NO_CONFIRMATION"}
    source._write_json(out / "result.json",result)
    source._write_json(out / "pipeline_status.json",{"phase":"COMPLETE","continue_gate_passed":passed,"total_optimizer_updates":128})
    print(json.dumps(result,indent=2),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True);parser.add_argument("--mode",choices=("prepare","run"),required=True)
    args=parser.parse_args();config=json.loads(args.config.read_text())
    try:(prepare if args.mode=="prepare" else run)(config)
    except Exception as error:
        out=Path(config["output_dir"])
        if out.exists():source._write_json(out / "failure.json",{"phase":"FAILED","error_type":type(error).__name__,"message":str(error)})
        raise


if __name__=="__main__":main()
