#!/usr/bin/env python3
"""Development-only, paired lifecycle regularizer runner.

CPU prepare validates pinned inputs and selection before GPU execution. Run owns
the two fresh-optimizer arms and seals their predictions before paired scoring.
This is exploratory development evidence, never automatic model promotion.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Mapping, Sequence

import torch

ROOT = Path(__file__).resolve().parents[1]
SCHEMA = "agrimoe.regularizer_lifecycle.v1"
SEED = 20261013
ARMS = ("original", "fixed")
GPU_UUID_RE = re.compile(r"^GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}$")
INPUT_NAMES = ("cache", "parent", "run_config", "vocabulary", "query_config", "moe_config", "train_pack", "protected_assets_manifest", "old_public_registration")
QWEN_FILES = ("config.json", "generation_config.json", "tokenizer_config.json", "tokenizer.json", "vocab.json", "merges.txt", "model.safetensors.index.json", "model-00001-of-00002.safetensors", "model-00002-of-00002.safetensors")
TRAINING = {"updates": 64, "micro_batch": 2, "accumulation": 4, "lr": {"bridge": 1e-4, "lora": 1e-4, "moe": 1e-4}, "betas": [0.9, 0.999], "eps": 1e-8, "weight_decay": 0.01, "max_grad_norm": 1.0, "router_noise": 0.0, "auxiliary_weight": 0.0}
FINAL = {"train_examples": 32, "calibration_examples": 256, "micro_batch": 2, "max_new_tokens": 96, "eval_capacity_factor": 2.0, "prompt": "formal_fixed96"}
ACCEPTANCE = {"macro_dataset_task_f1_gain_min": .01, "paired_bootstrap_ci_lower_gt": 0., "max_task_drop_min": -.02, "train_micro_f1_drop_min": -.02, "bootstrap_repeats": 2000, "bootstrap_seed": SEED, "promote": False}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def _path(value: Any, name: str) -> tuple[Path, str]:
    if not isinstance(value, dict) or set(value) != {"path", "sha256"}:
        raise ValueError(f"{name} must be {{path, sha256}}")
    digest = value["sha256"]
    if not isinstance(digest, str) or not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{name}.sha256 must be lowercase SHA-256")
    p = Path(value["path"])
    if not p.is_absolute(): p = ROOT / p
    if not p.is_file(): raise FileNotFoundError(f"{name}: {p}")
    if sha256_file(p) != digest: raise ValueError(f"{name} SHA-256 mismatch")
    return p, digest


def _exact(actual: Mapping[str, Any], expected: set[str], label: str) -> None:
    if set(actual) != expected: raise ValueError(f"{label} must contain exactly {sorted(expected)}")


def normalize_gpu_uuid(value: Any) -> str:
    value = str(value).strip()
    if value.startswith("GPU-") and GPU_UUID_RE.fullmatch(value): return value
    if re.fullmatch(r"[0-9a-fA-F]{32}", value):
        return "GPU-" + "-".join((value[:8], value[8:12], value[12:16], value[16:20], value[20:]))
    raise ValueError(f"invalid GPU UUID: {value!r}")


def validate_config(config: Mapping[str, Any], *, mode: str = "prepare") -> dict[str, Any]:
    required = {"schema", "seed", "inputs", "qwen", "selection", "training", "final", "resource", "output_dir"}
    if not required.issubset(set(config)): raise ValueError(f"config missing {sorted(required - set(config))}")
    if config["schema"] != SCHEMA or config["seed"] != SEED: raise ValueError("schema/seed mismatch")
    if config.get("registration_status") != "FROZEN_PRE_FORWARD": raise ValueError("DRAFT_NOT_EXECUTABLE")
    inputs = config["inputs"]
    _exact(inputs, set(INPUT_NAMES), "inputs")
    for name in INPUT_NAMES: _path(inputs[name], f"inputs.{name}")
    qwen = config["qwen"]
    if not isinstance(qwen, dict) or set(qwen) != {"path", "files"}: raise ValueError("qwen requires path/files")
    qp = Path(qwen["path"])
    if not qp.is_absolute() or not qp.is_dir() or qp.is_symlink(): raise ValueError("qwen.path must be an absolute directory")
    _exact(qwen["files"], set(QWEN_FILES), "qwen.files")
    for name in QWEN_FILES: _path({"path": str(qp / name), "sha256": qwen["files"][name]}, f"qwen.files.{name}")
    selection = config["selection"]
    _exact(selection, {"calibration_id_sha256", "train_id_sha256", "calibration_source", "train_count", "calibration_count"}, "selection")
    if selection["calibration_source"] != "warmup.select_data(cache)": raise ValueError("calibration must use warmup.select_data(cache)")
    if selection["train_count"] != 32 or selection["calibration_count"] != 256: raise ValueError("fixed 32/256 selection required")
    for key in ("calibration_id_sha256", "train_id_sha256"):
        if not re.fullmatch(r"[0-9a-f]{64}", selection[key]): raise ValueError(f"bad {key}")
    code_specs = config.get("code_sha256")
    if not isinstance(code_specs, dict) or not code_specs: raise ValueError("code_sha256 must bind implementation files")
    for name, spec in code_specs.items(): _path(spec, f"code_sha256.{name}")
    if config["training"] != TRAINING: raise ValueError("training contract drift")
    if config["final"] != FINAL: raise ValueError("final evaluation contract drift")
    resource = config["resource"]
    _exact(resource, {"gpu_uuid", "min_free_bytes", "require_no_compute_apps"}, "resource")
    normalize_gpu_uuid(resource["gpu_uuid"])
    if resource["min_free_bytes"] < 30000 * 1024 * 1024 or resource["require_no_compute_apps"] is not True: raise ValueError("resource floor/no-compute contract violated")
    if config.get("acceptance") != ACCEPTANCE: raise ValueError("acceptance contract drift")
    if not isinstance(config.get("scope"), dict) or config["scope"].get("candidate_only") is not True: raise ValueError("candidate-only scope required")
    for name in ("formal_test_used", "native_references_read", "allow_extra_updates"):
        if config["scope"].get(name) is not False: raise ValueError(f"forbidden scope: {name}")
    if not isinstance(config["output_dir"], str) or not Path(config["output_dir"]).is_absolute(): raise ValueError("output_dir must be absolute string")
    if mode == "run" and os.environ.get("CUDA_VISIBLE_DEVICES") != resource["gpu_uuid"]: raise ValueError("CUDA_VISIBLE_DEVICES must be the registered UUID")
    return dict(config)


def check_gpu_resource(resource: Mapping[str, Any], *, query: Callable[[], Mapping[str, Any]] | None = None) -> None:
    """Hard gate; callers may inject ``query`` in CPU tests."""
    expected = normalize_gpu_uuid(resource["gpu_uuid"])
    info = query() if query else _nvidia_info(expected)
    if normalize_gpu_uuid(info.get("uuid")) != expected: raise RuntimeError("GPU UUID changed")
    if int(info.get("free_bytes", 0)) < int(resource["min_free_bytes"]): raise RuntimeError("GPU free memory below floor")
    if resource["require_no_compute_apps"] and info.get("compute_apps"): raise RuntimeError("GPU has compute applications")


def _nvidia_info(expected: str) -> dict[str, Any]:
    if shutil.which("nvidia-smi") is None: raise RuntimeError("nvidia-smi unavailable")
    out = subprocess.check_output(["nvidia-smi", "--query-gpu=uuid,memory.free", "--format=csv,noheader,nounits"], text=True)
    rows = [x.strip().split(",") for x in out.splitlines() if x.strip()]
    row = next((r for r in rows if normalize_gpu_uuid(r[0].strip()) == expected), None)
    if row is None: raise RuntimeError("registered GPU not found")
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=gpu_uuid,pid", "--format=csv,noheader"], text=True)
    occupied = [line.split(",", 1)[1].strip() for line in apps.splitlines() if line.strip() and line.split(",", 1)[0].strip() == expected]
    return {"uuid": row[0].strip(), "free_bytes": int(float(row[1]) * 1024 * 1024), "compute_apps": occupied}


def acquire_run_lock(output_dir: Path) -> Path:
    output_dir.mkdir(parents=True, exist_ok=True)
    lock = output_dir / "run_started.lock"
    try:
        fd = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError as exc:
        raise RuntimeError("run_started lock exists; rerun is forbidden") from exc
    with os.fdopen(fd, "w") as f: json.dump({"pid": os.getpid(), "started_unix": time.time(), "arms": list(ARMS)}, f)
    return lock


def ordered_id_hash(rows: Sequence[Any], id_fn: Callable[[Any], str] = lambda x: str(x["id"])) -> str:
    return hashlib.sha256("\n".join(id_fn(x) for x in rows).encode()).hexdigest()


def token_f1(prediction: str, reference: str) -> float:
    from agrimoe.trainers.vision_language_trainer import answer_token_f1
    return float(answer_token_f1(prediction, reference))


def paired_macro_token_f1(rows: Sequence[Mapping[str, Any]], repeats: int = 2000, seed: int = SEED) -> dict[str, Any]:
    """Paired bootstrap over task strata; rows must be original/fixed pairs."""
    import random
    groups: dict[str, list[tuple[float, float]]] = {}
    for row in rows:
        task = str(row["task"]); groups.setdefault(task, []).append((float(row["original_f1"]), float(row["fixed_f1"])))
    if not groups or any(not values for values in groups.values()): raise ValueError("empty task stratum")
    def macro(sampled: Mapping[str, Sequence[tuple[float, float]]]) -> float:
        return sum(sum(b - a for a, b in vals) / len(vals) for vals in sampled.values()) / len(sampled)
    observed = macro(groups)
    rng = random.Random(seed); boot = []
    for _ in range(repeats):
        sampled = {task: [values[rng.randrange(len(values))] for _ in values] for task, values in groups.items()}
        boot.append(macro(sampled))
    boot.sort(); lo = boot[max(0, int(0.025 * repeats) - 1)]; hi = boot[min(repeats - 1, int(0.975 * repeats))]
    task_drops = {task: sum(b - a for a, b in vals) / len(vals) for task, vals in groups.items()}
    task_categories: dict[str, list[tuple[float, float]]] = {}
    for key, values in groups.items(): task_categories.setdefault(key.rsplit("::", 1)[-1], []).extend(values)
    category_gains = {key: sum(b - a for a, b in values) / len(values) for key, values in task_categories.items()}
    return {"metric": "paired_macro_dataset_task_token_f1", "gain": observed, "ci_lower": lo, "ci_upper": hi, "max_task_drop": min(category_gains.values()), "task_gains": task_drops, "task_category_gains": category_gains, "repeats": repeats, "seed": seed}


def gate(metrics: Mapping[str, Any], final_train_f1_drop: float) -> bool:
    vals = (metrics["gain"] >= 0.01, metrics["ci_lower"] > 0, metrics["max_task_drop"] >= -0.02, final_train_f1_drop >= -0.02)
    return all(bool(x) for x in vals)


def prepare(config: Mapping[str, Any]) -> dict[str, Any]:
    validated = validate_config(config, mode="prepare")
    train, calibration = _load_selection(validated)
    canonical = json.dumps(validated, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    config_hash = hashlib.sha256(canonical).hexdigest()
    result = {"status": "PREPARED", "schema": SCHEMA, "seed": SEED, "arms": list(ARMS), "selection": validated["selection"], "training": TRAINING, "final": FINAL, "registration_owned_by": "main", "config_sha256": config_hash, "registration_status": validated.get("registration_status")}
    out = Path(validated["output_dir"]); out.mkdir(parents=True, exist_ok=False)
    _write_json(out / "selection.json", {"train_ids": list(map(_sample_id, train)), "calibration_ids": list(map(_sample_id, calibration))})
    (out / "prepare_manifest.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "registration.json").write_text(json.dumps(validated, indent=2) + "\n")
    return result


def _sample_id(sample: Any) -> str:
    return str(sample.stage2.sample_id)


def _load_selection(config: Mapping[str, Any]) -> tuple[list[Any], list[Any]]:
    """Use the audited warmup selector, then replace Train with the frozen 32 pack."""
    from agrimoe.data.mmap_cache import load_private_mmap_cache
    from scripts import tune_agrimoe_adaptation_warmup_dev as warmup
    cache_path, _ = _path(config["inputs"]["cache"], "inputs.cache")
    pack_path, _ = _path(config["inputs"]["train_pack"], "inputs.train_pack")
    old_path, _ = _path(config["inputs"]["old_public_registration"], "inputs.old_public_registration")
    cache = load_private_mmap_cache(cache_path)
    _, calibration = warmup.select_data(cache)
    payload = torch.load(pack_path, map_location="cpu", weights_only=False)
    frozen = payload.get("train", payload.get("samples", payload)) if isinstance(payload, dict) else payload
    if not isinstance(frozen, list) or len(frozen) != 32: raise ValueError("train_pack must contain exactly 32 samples")
    train_hash = ordered_id_hash(frozen, _sample_id)
    cal_hash = ordered_id_hash(calibration, _sample_id)
    sel = config["selection"]
    if train_hash != sel["train_id_sha256"] or cal_hash != sel["calibration_id_sha256"]: raise ValueError("selection identity hash mismatch")
    old = json.loads(old_path.read_text())
    old_ids = old.get("calibration_id_sha256")
    if not isinstance(old_ids, list) or [warmup.id_digest(x) for x in calibration] != old_ids:
        raise ValueError("calibration is not identical to old public registration")
    frozen_ids = {_sample_id(x) for x in frozen}
    cache_train_ids = {_sample_id(x) for x in cache["train"]}
    if len(frozen_ids) != 32 or not frozen_ids.issubset(cache_train_ids): raise ValueError("frozen Train pack is not contained in Train cache")
    if frozen_ids & set(map(_sample_id, calibration)): raise ValueError("Train/calibration overlap")
    return frozen, calibration


def _write_json(path: Path, value: Any) -> None:
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    os.replace(temporary, path)


def _generate_seal(model: Any, samples: list[Any], collator: Any, device: Any, path: Path) -> list[dict[str, Any]]:
    """Generate first, durably seal, and only then read references for scoring."""
    from scripts.agrimoe_development_repair import sanitize_sample
    inference_samples = [sanitize_sample(sample, format_question=True) for sample in samples]
    model.eval(); rows = []
    with torch.no_grad():
        for offset in range(0, len(inference_samples), 2):
            subset = inference_samples[offset:offset + 2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                generated = model.generate(collator(subset).to(device), max_new_tokens=96, min_new_tokens=2)
            if len(generated) != len(subset): raise ValueError("generation count drift")
            rows.extend({"sample_id": _sample_id(sample), "task": _task_key(sample), "prediction": str(prediction)} for sample, prediction in zip(subset, generated))
    _write_json(path, {"status": "SEALED", "ordered_id_hash": ordered_id_hash(rows, lambda x: x["sample_id"]), "rows": rows})
    return rows


def _task_key(sample: Any) -> str:
    sid = _sample_id(sample); dataset = sid.split("::", 1)[0]
    task = getattr(getattr(sample.stage2, "semantics", None), "task_id", None)
    return f"{dataset}::task{int(task)}"


def _score_seal(path: Path, samples: list[Any]) -> list[dict[str, Any]]:
    sealed = json.loads(path.read_text())
    rows = sealed["rows"]
    if sealed.get("status") != "SEALED" or [x["sample_id"] for x in rows] != [_sample_id(x) for x in samples]: raise ValueError("prediction seal/order mismatch")
    return [{**row, "reference": sample.answer, "token_f1": token_f1(row["prediction"], sample.answer)} for row, sample in zip(rows, samples)]


def protected_assets(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    manifest = json.loads(_path(config["inputs"]["protected_assets_manifest"], "protected assets")[0].read_text())
    records = []
    for asset in manifest["assets"]:
        path, digest = _path({"path": asset["path"], "sha256": asset["sha256"]}, "protected asset")
        records.append({"path": asset["path"], "sha256": digest, "size": path.stat().st_size})
    if len(records) != 9: raise ValueError("expected nine protected assets")
    return records


def _run_one_arm(arm: str, paths: Mapping[str, Path], parent: Mapping[str, Any], train: list[Any], calibration: list[Any], output: Path) -> dict[str, Any]:
    from scripts import tune_agrimoe_public_routes_dev as public
    from scripts.run_agrimoe_track_b import build_model, seed_everything
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
    seed_everything(SEED); device = torch.device("cuda:0")
    vocab = ConceptVocabulary.load(paths["vocabulary"])
    model = build_model(argparse.Namespace(qwen_model=paths["qwen"], query_config=paths["query_config"], moe_config=paths["moe_config"], concept_vocabulary=paths["vocabulary"]), vocab, device)
    names, checkpoint_names = public._load_parent_and_restore(model, dict(parent))
    from scripts.agrimoe_development_repair import install_generation_repair
    install_generation_repair(model)
    if arm == "fixed":
        from agrimoe.models.language.qwen_bridge_regularizer_v1 import install_regularizer_lifecycle_fix
        install_regularizer_lifecycle_fix(model)
    public._replace_route_config(model, public=False)
    model.auxiliary_weight = 0.0
    from scripts.evaluate_agrimoe_canonical_contract_dev import set_eval_capacity_factor
    groups, active = public.parameter_groups(model, names, "token_moe")
    for group in groups: group["lr"] = 1e-4
    optimizer = torch.optim.AdamW(groups, betas=(.9, .999), eps=1e-8, weight_decay=.01)
    collator = VisionLanguageCollator(vocab); folder = output / arm; folder.mkdir()
    _write_json(folder / "optimizer_start_audit.json", {"fresh_optimizer_state_entries": len(optimizer.state), "parent_sha256": paths["parent_sha256"], "trainable_names": active, "seed": SEED, "training_capacity_factor": [layer.config.capacity_factor for layer in model.moe_controller.layers]})
    history = []; optimizer.zero_grad(set_to_none=True)
    for update in range(1, 65):
        model.train(); loss_sum = 0.0; moe_loss_sum = 0.0; language_sum = 0.0; sample_ids = []
        for micro in range(4):
            subset = train[((update - 1) * 8 + micro * 2) % 32:((update - 1) * 8 + micro * 2) % 32 + 2]
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(collator(subset).to(device)); loss, _ = objective_aligned_loss(result, objective="sample-balanced", auxiliary_weight=0.0)
            moe_loss_sum += float(result["moe_loss"].detach())
            language_sum += float(result["per_sample_language_loss"].mean().detach())
            sample_ids.extend(map(_sample_id, subset))
            if not bool(torch.isfinite(loss)): raise FloatingPointError("nonfinite training loss; stopping without retraining")
            (loss / 4).backward(); loss_sum += float(loss.detach())
        audit = public.audited_step(model, optimizer, active)
        if arm == "original" and moe_loss_sum != 0: raise RuntimeError("original regularizer unexpectedly active")
        if arm == "fixed" and moe_loss_sum <= 0: raise RuntimeError("fixed regularizer unexpectedly inactive")
        history.append({"update": update, "exposures": update * 8, "sample_ids": sample_ids, "moe_loss": moe_loss_sum / 4, "language_loss": language_sum / 4, "mean_loss": loss_sum / 4, **audit})
        _write_json(folder / "updates.json", history)
        print(json.dumps({"arm": arm, "update": update, "exposures": update * 8, "moe_loss": moe_loss_sum / 4, "language_loss": language_sum / 4, "preclip_global_norm": audit["preclip_global_norm"]}), flush=True)
    torch.save({"trainable_model": {n: model.state_dict()[n].detach().cpu() for ns in active.values() for n in ns}, "arm": arm, "updates": 64}, folder / "checkpoint_final.pt")
    model.eval(); teacherforced_losses = []
    with torch.no_grad():
        for offset in range(0, len(train), 2):
            with torch.autocast("cuda", dtype=torch.bfloat16):
                evaluation = model(collator(train[offset:offset + 2]).to(device))
            teacherforced_losses.extend(evaluation["per_sample_language_loss"].float().cpu().tolist())
    set_eval_capacity_factor(model, "token_moe")
    _generate_seal(model, calibration, collator, device, folder / "predictions.json")
    # Both arms are sealed before any reference is read. Train prediction is also sealed.
    _generate_seal(model, train, collator, device, folder / "train_predictions.json")
    del optimizer, model; gc.collect(); torch.cuda.empty_cache()
    return {"arm": arm, "prediction_seal": "predictions.json", "updates": 64, "exposures": 512, "train_teacherforced_language_loss": sum(teacherforced_losses) / len(teacherforced_losses)}


def run(config: Mapping[str, Any]) -> dict[str, Any]:
    validate_config(config, mode="run")
    out = Path(config["output_dir"])
    manifest = out / "prepare_manifest.json"
    if not manifest.is_file(): raise RuntimeError("prepare_manifest.json is required before run")
    canonical_hash = hashlib.sha256(json.dumps(dict(config), sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if json.loads(manifest.read_text()).get("config_sha256") != canonical_hash: raise RuntimeError("prepare manifest/config SHA mismatch")
    check_gpu_resource(config["resource"])
    if os.environ.get("CUDA_VISIBLE_DEVICES") != config["resource"]["gpu_uuid"]: raise ValueError("CUDA_VISIBLE_DEVICES must be registered UUID")
    train, calibration = _load_selection(config)
    input_paths = {k: _path(config["inputs"][k], f"inputs.{k}")[0] for k in INPUT_NAMES}
    parent = torch.load(input_paths["parent"], map_location="cpu", weights_only=False)
    paths = {"qwen": Path(config["qwen"]["path"]), "vocabulary": input_paths["vocabulary"], "query_config": input_paths["query_config"], "moe_config": input_paths["moe_config"], "parent_sha256": config["inputs"]["parent"]["sha256"]}
    before = protected_assets(config)
    _write_json(out / "protected_assets_before.json", before)
    check_gpu_resource(config["resource"])
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1: raise RuntimeError("one isolated CUDA device required")
    from scripts.diagnose_agrimoe_supervision import normalized_uuid
    if normalized_uuid(torch.cuda.get_device_properties(0).uuid) != config["resource"]["gpu_uuid"]: raise RuntimeError("actual CUDA UUID mismatch")
    torch.cuda.set_per_process_memory_fraction(.70, device=0)
    acquire_run_lock(out)
    _write_json(out / "pipeline_status.json", {"phase": "RUNNING", "pid": os.getpid(), "config_sha256": canonical_hash, "gpu_uuid": config["resource"]["gpu_uuid"], "formal_test_forwards": 0})
    arms = {arm: _run_one_arm(arm, paths, parent, train, calibration, out) for arm in ARMS}
    seal = {f"{arm}/{name}": sha256_file(out / arm / name) for arm in ARMS for name in ("predictions.json", "train_predictions.json", "checkpoint_final.pt", "updates.json")}
    _write_json(out / "prediction_seal.json", {"sealed_before_scoring": True, "artifacts": seal, "config_sha256": canonical_hash, "created_unix": time.time()})
    # Seal barrier: only now consume references and calculate the paired metric.
    original = _score_seal(out / "original" / "predictions.json", calibration)
    fixed = _score_seal(out / "fixed" / "predictions.json", calibration)
    if [x["sample_id"] for x in original] != [x["sample_id"] for x in fixed]: raise ValueError("arm prediction order mismatch")
    paired = [{"task": a["task"], "original_f1": a["token_f1"], "fixed_f1": b["token_f1"], "sample_id": a["sample_id"]} for a, b in zip(original, fixed)]
    _write_json(out / "original" / "predictions_scored.json", original); _write_json(out / "fixed" / "predictions_scored.json", fixed)
    train_original = _score_seal(out / "original" / "train_predictions.json", train)
    train_fixed = _score_seal(out / "fixed" / "train_predictions.json", train)
    _write_json(out / "original" / "train_predictions_scored.json", train_original)
    _write_json(out / "fixed" / "train_predictions_scored.json", train_fixed)
    for arm, scored, train_scored in (("original", original, train_original), ("fixed", fixed, train_fixed)):
        group_values: dict[str, list[float]] = {}
        for row in scored: group_values.setdefault(row["task"], []).append(row["token_f1"])
        arms[arm]["calibration_macro_dataset_task_token_f1"] = sum(sum(v) / len(v) for v in group_values.values()) / len(group_values)
        arms[arm]["final_train_micro_token_f1"] = sum(row["token_f1"] for row in train_scored) / 32
    train_drop = sum(x["token_f1"] for x in train_fixed) / 32 - sum(x["token_f1"] for x in train_original) / 32
    metrics = paired_macro_token_f1(paired, repeats=int(config["acceptance"]["bootstrap_repeats"]), seed=int(config["acceptance"]["bootstrap_seed"]))
    passed = gate(metrics, train_drop)
    result = {"status": "COMPLETE", "arms": arms, "metrics": metrics, "final_train_f1_drop": train_drop, "continue_gate_passed": passed, "promote": False}
    after = protected_assets(config)
    if after != before: raise RuntimeError("protected assets changed")
    _write_json(out / "protected_assets_after.json", after)
    _write_json(out / "result.json", result); return result


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(); p.add_argument("--config", type=Path, required=True); p.add_argument("--mode", choices=("prepare", "run"), required=True)
    args = p.parse_args(argv); config = json.loads(args.config.read_text())
    try:
        result = (prepare if args.mode == "prepare" else run)(config)
    except BaseException as exc:
        out = Path(config["output_dir"])
        if out.is_dir(): _write_json(out / "pipeline_status.json", {"phase": "FAILED", "pid": os.getpid(), "error": f"{type(exc).__name__}: {exc}", "automatic_retry": False})
        raise
    if args.mode == "run": _write_json(Path(config["output_dir"]) / "pipeline_status.json", {"phase": "COMPLETE", "pid": os.getpid(), "continue_gate_passed": result["continue_gate_passed"], "promote": False})
    print(json.dumps(result, ensure_ascii=False), flush=True)
    return 0

if __name__ == "__main__": raise SystemExit(main())
