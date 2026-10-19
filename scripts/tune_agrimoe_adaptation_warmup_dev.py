#!/usr/bin/env python3
"""Isolated, preregistered Track B epoch1 adaptation pilot (never Test/Retained)."""

from __future__ import annotations

import argparse
import fcntl
import gc
import hashlib
import json
import math
import os
import re
import subprocess
from collections import defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import torch

ROOT = Path(__file__).resolve().parents[1]
FORMAL = Path("outputs/stage3_agrimoe_track_b_formal_v1")
SEED = 20260911
BUDGET = {
    "updates_per_arm": 32,
    "micro_batch": 4,
    "accumulation": 32,
    "train_exposures_per_arm": 4096,
    "calibration_per_arm": 256,
    "warmup_updates": 8,
    "extra_optimizer_updates": 0,
    "max_new_tokens": 96,
    "min_new_tokens": 2,
}
FILES = {
    "checkpoint": FORMAL / "seed_20260911/checkpoint_epoch_01.pt",
    "parent_run_config": FORMAL / "seed_20260911/run_config.json",
    "cache": FORMAL / "train_calibration_cache.pt",
    "cache_audit": FORMAL / "cache_audit.json",
    "concept_vocabulary": Path("configs/concepts/agri_vqa_unified_v1.json"),
    "query_config": Path("configs/stage2/concept_query.json"),
    "moe_config": Path("configs/formal_comparisons/stage3/agrimoe_track_b_formal_v1.json"),
    "runner": Path("scripts/tune_agrimoe_adaptation_warmup_dev.py"),
    "track_b_api": Path("scripts/run_agrimoe_track_b.py"),
    "objective_api": Path("agrimoe/trainers/objective_aligned_vlm_trainer.py"),
    "bridge_api": Path("agrimoe/models/language/qwen_bridge.py"),
    "router_api": Path("agrimoe/models/moe/qwen_revision2.py"),
    "semantic_api": Path("agrimoe/models/moe/semantic_revision2.py"),
    "cache_api": Path("agrimoe/data/mmap_cache.py"),
    "data_order_api": Path("agrimoe/data/track_b.py"),
    "calibration_api": Path("scripts/evaluate_agrimoe_track_b_calibration.py"),
    "metric_api": Path("agrimoe/trainers/vision_language_trainer.py"),
}
QWEN_FILES = frozenset(
    (
        "config.json",
        "generation_config.json",
        "tokenizer_config.json",
        "tokenizer.json",
        "vocab.json",
        "merges.txt",
        "model.safetensors.index.json",
        "model-00001-of-00002.safetensors",
        "model-00002-of-00002.safetensors",
    )
)
CACHE_SHA = "675806c5ba923e91d1fb2f17034a6ffaf31d6f9e61a942c8ac8cc20be51dd9ef"
CONTRACT_SHA = "496ff9f25eab8161501a2da51a64ca9ce85ed75bd221b838448e4d38808ff73a"
ROLES = ("bridge", "lora", "moe")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def id_digest(sample: Any) -> str:
    # This is an identity hash, NOT an answer/reference hash.
    return hashlib.sha256(sample.stage2.sample_id.encode("utf-8")).hexdigest()


def checked_sha(value: Any) -> str:
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        "expected lowercase SHA-256",
    )
    return value


def safe_registration_path(path: Path) -> Path:
    path = path.absolute()
    allowed = (ROOT / "configs/development").absolute()
    require(
        path.is_relative_to(allowed) and path.suffix == ".json",
        "registration must be a new configs/development JSON (not a reference file)",
    )
    require(path.resolve() == path, "registration symlinks are forbidden")
    require(
        not re.search(
            r"test|retained|confirm|reference|prediction|holdout|400",
            str(path.relative_to(allowed)),
            re.I,
        ),
        "forbidden registration path",
    )
    return path


def new_output(path: Path) -> Path:
    path = path.absolute()
    allowed = (ROOT / "outputs").absolute()
    require(
        path.is_relative_to(allowed) and path.parent == allowed,
        "output must be a new direct child of outputs",
    )
    require(
        path.name.startswith("agrimoe_warmup_dev_") and path.resolve() == path,
        "output name/symlink policy violated",
    )
    if path.exists() or path.is_symlink():
        raise FileExistsError("refusing output reuse")
    return path


def validate_registration(config: dict[str, Any], output: Path, gpu_uuid: str) -> None:
    expected_keys = {
        "schema_version",
        "experiment",
        "seed",
        "parent_policy",
        "optimizer_policy",
        "allowed_splits",
        "sealed_test_used",
        "retained_used",
        "budget",
        "input_sha256",
        "qwen_sha256",
        "train_id_sha256",
        "calibration_id_sha256",
        "output_dir",
        "resource",
        "acceptance",
    }
    require(set(config) == expected_keys, "registration fields differ from runner schema")
    require(
        config["schema_version"] == 1
        and config["experiment"] == "track_b_epoch1_adaptation_warmup",
        "wrong experiment/schema",
    )
    require(
        config["seed"] == SEED
        and config["parent_policy"] == "formal_seed20260911_epoch1_parameters",
        "only the registered epoch1 parent is supported; register a new fit plan otherwise",
    )
    require(
        config["optimizer_policy"] == "fresh_adamw_both_arms_no_moment_restore",
        "moments cannot be restored",
    )
    require(
        config["allowed_splits"] == ["train", "calibration"]
        and config["sealed_test_used"] is False
        and config["retained_used"] is False,
        "Test/Retained are forbidden",
    )
    require(config["budget"] == BUDGET, "budget differs from E2; no silent reduction")
    require(set(config["input_sha256"]) == set(FILES), "input identity set mismatch")
    require(set(config["qwen_sha256"]) == QWEN_FILES, "Qwen identity set mismatch")
    for value in (*config["input_sha256"].values(), *config["qwen_sha256"].values()):
        checked_sha(value)
    require(config["input_sha256"]["cache"] == CACHE_SHA, "unregistered cache")
    for key, count in (("train_id_sha256", 4096), ("calibration_id_sha256", 256)):
        values = config[key]
        require(
            isinstance(values, list) and len(values) == count and len(set(values)) == count,
            "registered identity count/uniqueness mismatch",
        )
        for value in values:
            checked_sha(value)
    require(
        not set(config["train_id_sha256"]) & set(config["calibration_id_sha256"]), "split overlap"
    )
    require(config["output_dir"] == str(output), "output not preregistered exactly")
    require(
        re.fullmatch(r"GPU-[0-9a-fA-F-]{36}", gpu_uuid) is not None,
        "full physical GPU UUID required",
    )
    require(
        config["resource"]
        == {
            "gpu_uuid": gpu_uuid,
            "exclusive_authorized": True,
            "owner_pid_policy": "this_process_only",
            "hardware_compute_mode": config["resource"].get("hardware_compute_mode"),
        },
        "exclusive resource authorization missing",
    )
    require(
        config["resource"]["hardware_compute_mode"] in {"Default", "Exclusive_Process"},
        "unsupported hardware compute mode",
    )
    require(
        config["acceptance"]
        == {
            "max_calibration_f1_drop": 0.01,
            "continue_f1_gain": 0.01,
            "gradient_window_updates": 8,
        },
        "acceptance thresholds must be preregistered",
    )


def checked_inputs(config: dict[str, Any]) -> tuple[dict[str, Path], dict[str, Any]]:
    paths = {key: (ROOT / value).absolute() for key, value in FILES.items()}
    # No caller-supplied input paths; do not follow paths in audit/manifests.
    for key, path in paths.items():
        require(path.resolve() == path, "input symlink forbidden")
        if not path.is_file():
            raise FileNotFoundError(f"registered {key} missing; no alternate parent is implemented")
        require(digest(path) == config["input_sha256"][key], f"{key} SHA mismatch")
    audit = json.loads(paths["cache_audit"].read_text())
    require(
        audit.get("status") == "PASS"
        and audit.get("sealed_test_used") is False
        and audit.get("cache_sha256") == CACHE_SHA
        and audit.get("train_count") == 23999
        and audit.get("calibration_count") == 2283,
        "Train/calibration audit mismatch",
    )
    provenance = audit.get("provenance", {})
    require(provenance.get("contract", {}).get("sha256") == CONTRACT_SHA, "data contract mismatch")
    from scripts.run_agrimoe_track_b import STAGE1_SHA256

    require(
        provenance.get("stage1_checkpoint", {}).get("sha256") == STAGE1_SHA256, "Stage1 mismatch"
    )
    parent = json.loads(paths["parent_run_config"].read_text())
    require(
        parent.get("seed") == SEED
        and parent.get("stage") == "fresh-parent AgriMoE Track B formal training",
        "parent identity mismatch",
    )
    require(
        parent.get("training", {}).get("batch_size") == 4
        and parent["training"].get("accumulation_steps") == 32
        and parent["training"].get("updates_per_epoch") == 188,
        "parent training contract mismatch",
    )
    for key in ("cache_path", "query_config", "moe_config"):
        mapped = "cache" if key == "cache_path" else key
        require(parent.get(key) == str(paths[mapped]), "parent path mismatch")
    qwen = ROOT.parent / "models/Qwen2.5-3B-Instruct"
    require(
        qwen.resolve() == qwen and parent.get("qwen_model") == str(qwen), "raw 3B parent mismatch"
    )
    require(
        provenance.get("concept_vocabulary", {}).get("sha256")
        == config["input_sha256"]["concept_vocabulary"],
        "vocabulary mismatch",
    )
    for name in sorted(QWEN_FILES):
        path = qwen / name
        require(
            path.resolve() == path and digest(path) == config["qwen_sha256"][name],
            "Qwen file mismatch",
        )
    index = json.loads((qwen / "model.safetensors.index.json").read_text())
    require(
        set(index.get("weight_map", {}).values())
        == {name for name in QWEN_FILES if name.endswith(".safetensors")},
        "Qwen index may only reference registered shards",
    )
    paths["qwen_model"] = qwen
    return paths, audit


def load_epoch1(path: Path) -> dict[str, Any]:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    require(
        set(payload) == {"trainable_model", "next_epoch", "trainer_state"},
        "checkpoint schema/optimizer mismatch",
    )
    state = payload["trainer_state"]
    history = state.get("history", [])
    require(
        payload["next_epoch"] == 1
        and state.get("global_optimizer_updates") == 188
        and state.get("sealed_test_forward_count") == 0
        and len(history) == 1,
        "checkpoint is not epoch1 (next_epoch uses zero-based index)",
    )
    record = history[0]
    require(
        record.get("epoch") == 1
        and record.get("phase") == "bridge_warmup"
        and record.get("sample_exposures") == 23999
        and record.get("optimizer_updates") == 188,
        "epoch1 trainer history mismatch",
    )
    tensors = payload["trainable_model"]
    require(isinstance(tensors, dict) and bool(tensors), "missing parent parameters")
    for tensor in tensors.values():
        require(
            isinstance(tensor, torch.Tensor)
            and tensor.is_floating_point()
            and bool(torch.isfinite(tensor).all()),
            "invalid/nonfinite parent tensor",
        )
    return payload


def stratum(sample: Any) -> tuple[str, int]:
    from agrimoe.data import VisionLanguageSample

    require(isinstance(sample, VisionLanguageSample), "cache sample must be VisionLanguageSample")
    require(
        not re.search(
            r"test|retained|confirm|reference|prediction|holdout", sample.stage2.sample_id, re.I
        ),
        "forbidden split/sample identity",
    )
    prefix = sample.stage2.sample_id.split("::", 1)[0]
    require(prefix in {"cddm", "plantexpertvqa"}, "unknown dataset identity")
    task = sample.stage2.semantics.task_id
    require(
        isinstance(task, int) and not isinstance(task, bool) and 0 <= task < 6,
        "missing/unknown task_id",
    )
    return prefix, task


def select_data(cache: dict[str, Any]) -> tuple[list[Any], list[Any]]:
    from agrimoe.data.track_b import balanced_interleave
    from scripts.run_agrimoe_track_b import _split_by_dataset

    require(
        set(cache) == {"format_version", "provenance", "train", "calibration"},
        "extra/forbidden cache split",
    )
    require(
        len(cache["train"]) == 23999 and len(cache["calibration"]) == 2283, "data count mismatch"
    )
    require(
        cache["provenance"].get("selection", {}).get("sealed_test_used") is False, "cache used Test"
    )
    all_ids: list[set[str]] = []
    for split in ("train", "calibration"):
        identities = []
        for sample in cache[split]:
            stratum(sample)
            identities.append(id_digest(sample))
        require(len(set(identities)) == len(identities), "duplicate cache sample identities")
        all_ids.append(set(identities))
    require(not all_ids[0] & all_ids[1], "Train/calibration identity overlap")
    train = balanced_interleave(_split_by_dataset(cache["train"]), seed=SEED, epoch=1)[:4096]
    buckets: dict[tuple[str, int], list[Any]] = defaultdict(list)
    for sample in cache["calibration"]:
        buckets[stratum(sample)].append(sample)
    for values in buckets.values():
        values.sort(key=lambda sample: sample.stage2.sample_id)
    # Equal-stratum round robin, exhausting short strata rather than duplicating records.
    selected = []
    position = 0
    while len(selected) < 256:
        added = False
        for key in sorted(buckets):
            if position < len(buckets[key]) and len(selected) < 256:
                selected.append(buckets[key][position])
                added = True
        require(added, "insufficient calibration data")
        position += 1
    selected.sort(key=lambda sample: (*stratum(sample), sample.stage2.sample_id))
    require({stratum(sample) for sample in selected} == set(buckets), "calibration lacks strata")
    return train, selected


def registered_data(
    config: dict[str, Any], paths: dict[str, Path], audit: dict[str, Any]
) -> tuple[list[Any], list[Any]]:
    from agrimoe.data.mmap_cache import load_private_mmap_cache

    cache = load_private_mmap_cache(paths["cache"])
    require(
        cache.get("provenance") == audit["provenance"], "cache provenance differs from pinned audit"
    )
    train, calibration = select_data(cache)
    require(
        [id_digest(s) for s in train] == config["train_id_sha256"], "Train order not preregistered"
    )
    require(
        [id_digest(s) for s in calibration] == config["calibration_id_sha256"],
        "calibration IDs not preregistered",
    )
    return train, calibration


def learning_rates(update: int, arm: str) -> dict[str, float]:
    require(1 <= update <= 32 and arm in {"control", "warmup8"}, "invalid arm/update")
    factor = min(update / 8, 1.0) if arm == "warmup8" else 1.0
    return {"bridge": 1e-5, "lora": 1e-5 * factor, "moe": 1e-4 * factor}


def restore_and_optimizer(model: torch.nn.Module, payload: dict[str, Any]) -> tuple[Any, Any, Any]:
    from scripts.run_agrimoe_track_b import _parameter_groups, _set_phase

    groups, names, checkpoint_names = _parameter_groups(model)
    tensors = payload["trainable_model"]
    require(set(tensors) == checkpoint_names, "parent trainable tensor topology mismatch")
    current = model.state_dict()
    for name, tensor in tensors.items():
        require(
            name in current
            and current[name].shape == tensor.shape
            and current[name].dtype == tensor.dtype,
            "parent tensor shape/dtype mismatch",
        )
    result = model.load_state_dict(tensors, strict=False)
    require(
        not result.unexpected_keys and not set(tensors) & set(result.missing_keys),
        "inexact parent restore",
    )
    for name, parameter in model.named_parameters():
        if name not in checkpoint_names:
            require(not parameter.requires_grad, "unregistered trainable parameter")
    _set_phase(model, names, train_adaptation=True)
    optimizer = torch.optim.AdamW(groups, lr=0.0, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    require(not optimizer.state, "fresh optimizer must have empty moments")
    require(
        tuple(group["name"] for group in optimizer.param_groups) == ROLES,
        "optimizer roles mismatch",
    )
    # Exact equality after loading, not just matching shapes.
    for name in checkpoint_names:
        require(
            torch.equal(model.state_dict()[name].detach().cpu(), tensors[name]),
            "parent values differ",
        )
    return optimizer, names, checkpoint_names


def finite(value: torch.Tensor, label: str) -> None:
    if not bool(torch.isfinite(value).all()):
        raise FloatingPointError(f"nonfinite {label}")


def role_gradient_audit(model: torch.nn.Module, names: dict[str, list[str]]) -> dict[str, Any]:
    parameters = dict(model.named_parameters())
    result = {}
    for role in ROLES:
        squared = 0.0
        count = 0
        active = 0
        for name in names[role]:
            p = parameters[name]
            active += int(p.requires_grad)
            if p.grad is not None:
                finite(p.grad, "gradient")
                squared += float(p.grad.detach().double().square().sum().item())
                count += 1
        norm = math.sqrt(squared)
        require(math.isfinite(norm) and norm > 0 and count > 0, f"{role} missing/zero gradient")
        result[role] = {
            "preclip_norm": norm,
            "gradient_tensors": count,
            "active_tensors": active,
            "registered_tensors": len(names[role]),
        }
    return result


def audited_step(
    model: torch.nn.Module, optimizer: Any, names: dict[str, list[str]]
) -> dict[str, Any]:
    parameters = dict(model.named_parameters())
    roles = role_gradient_audit(model, names)
    before = {
        name: parameters[name].detach().clone() for values in names.values() for name in values
    }
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad], 1.0, error_if_nonfinite=True
    )
    finite(norm, "clip norm")
    for values in names.values():
        for name in values:
            if parameters[name].grad is not None:
                finite(parameters[name].grad, "postclip gradient")
    optimizer.step()
    for role in ROLES:
        delta_sq = parameter_sq = 0.0
        changed = 0
        for name in names[role]:
            now = parameters[name].detach()
            finite(now, "updated parameter")
            delta = now.double() - before[name].double()
            delta_sq += float(delta.square().sum().item())
            parameter_sq += float(before[name].double().square().sum().item())
            changed += int(bool(torch.any(delta != 0)))
        require(delta_sq > 0 and math.isfinite(delta_sq), f"{role} zero/nonfinite update")
        roles[role].update(
            {
                "update_norm": math.sqrt(delta_sq),
                "parameter_norm": math.sqrt(parameter_sq),
                "update_parameter_ratio": math.sqrt(delta_sq) / max(math.sqrt(parameter_sq), 1e-30),
                "changed_tensors": changed,
            }
        )
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                finite(value, "optimizer state")
    optimizer.zero_grad(set_to_none=True)
    return {
        "preclip_global_norm": float(norm.item()),
        "clipped": bool(norm.item() > 1.0),
        "roles": roles,
    }


def validate_gpu_inventory(uuid: str, rows: list[str]) -> None:
    require(len(rows) == 1, "GPU UUID does not identify exactly one device")
    fields = [field.strip() for field in rows[0].split(",")]
    require(len(fields) == 5, "GPU inventory cannot be verified")
    index, observed, mode, memory, utilization = fields
    require(index.isdecimal(), "GPU index unavailable")
    require(
        observed == uuid and mode in {"Default", "Exclusive_Process"},
        "hardware GPU identity/mode unavailable",
    )
    require(memory.isdecimal() and utilization.isdecimal(), "GPU resource counters unavailable")
    # After acquiring CUDA, this process owns allocations; process ownership is checked separately.
    # Initial idle memory check is done before allocating the context.


def gpu_processes(uuid: str) -> set[int]:
    def query(fields: str, kind: str) -> list[str]:
        completed = subprocess.run(
            [
                "nvidia-smi",
                f"--id={uuid}",
                f"--query-{kind}={fields}",
                "--format=csv,noheader,nounits",
            ],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        )
        return [line.strip() for line in completed.stdout.splitlines() if line.strip()]

    rows = query("index,uuid,compute_mode,memory.used,utilization.gpu", "gpu")
    validate_gpu_inventory(uuid, rows)
    lines = query("pid", "compute-apps")
    if not lines:
        fields = [field.strip() for field in rows[0].split(",")]
        require(int(fields[3]) <= 64 and int(fields[4]) == 0, "GPU not initially idle")
    require(all(line.isdecimal() for line in lines), "cannot verify GPU process ownership")
    return {int(line) for line in lines}


def assert_exclusive(uuid: str, *, initial: bool = False) -> None:
    permitted = set() if initial else {os.getpid()}
    require(gpu_processes(uuid) <= permitted, "GPU is not exclusively available to this runner")


@contextmanager
def exclusive_gpu(uuid: str):
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == uuid,
        "CUDA_VISIBLE_DEVICES must equal the registered UUID",
    )
    # Cooperative lock plus live process ownership checks; do not require changing compute mode.
    # Never change compute mode or control existing processes.
    lock = Path("/tmp") / f"agrimoe-warmup-dev-{uuid}.lock"
    fd = os.open(lock, os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "w") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert_exclusive(uuid, initial=True)
        require(
            torch.cuda.is_available() and torch.cuda.device_count() == 1, "one CUDA GPU required"
        )
        require(
            torch.cuda.is_bf16_supported(), "registered BF16 training requires hardware support"
        )
        properties = torch.cuda.get_device_properties(0)
        observed = str(getattr(properties, "uuid", ""))
        require(observed == uuid, "PyTorch GPU UUID cannot be verified")
        yield


@torch.no_grad()
def calibration_metrics(
    model: Any, samples: list[Any], collator: Any, device: Any
) -> dict[str, Any]:
    from agrimoe.trainers.vision_language_trainer import answer_token_f1
    from scripts.evaluate_agrimoe_track_b_calibration import TaskBatchSampler

    require(len(samples) == 256, "fixed calibration budget required")
    model.eval()
    scores: dict[tuple[str, int], list[float]] = defaultdict(list)
    losses: dict[tuple[str, int], list[float]] = defaultdict(list)
    nonempty = 0
    for indices in TaskBatchSampler(samples, 4):
        subset = [samples[index] for index in indices]
        batch = collator(subset).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch)
            finite(output["loss"], "calibration loss")
            values = output["per_sample_language_loss"]
            require(values.shape == (len(subset),), "calibration loss shape mismatch")
            finite(values, "calibration language loss")
            generated = model.generate(batch, max_new_tokens=96, min_new_tokens=2)
        require(
            len(generated) == len(subset) and all(isinstance(p, str) for p in generated),
            "generation count/type mismatch",
        )
        for sample, prediction, loss in zip(subset, generated, values):
            key = stratum(sample)
            scores[key].append(answer_token_f1(prediction, sample.answer))
            losses[key].append(float(loss.item()))
            nonempty += int(bool(prediction.strip()))
    groups = {
        f"{dataset}::task_{task}": {
            "count": len(values),
            "token_f1": sum(values) / len(values),
            "language_loss": sum(losses[(dataset, task)]) / len(values),
        }
        for (dataset, task), values in sorted(scores.items())
    }
    # No trainer.evaluate(): it writes raw references and predictions.
    return {
        "diagnostic_only": True,
        "count": 256,
        "nonempty_fraction": nonempty / 256,
        "groups": groups,
        "macro_dataset_task_token_f1": sum(g["token_f1"] for g in groups.values()) / len(groups),
    }


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def run_arm(
    arm: str,
    paths: dict[str, Path],
    parent: dict[str, Any],
    train: list[Any],
    calibration: list[Any],
    output: Path,
    uuid: str,
) -> dict[str, Any]:
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss
    from scripts.run_agrimoe_track_b import TOTAL_UPDATES, build_model, seed_everything

    assert_exclusive(uuid)
    seed_everything(SEED)
    device = torch.device("cuda:0")
    vocabulary = ConceptVocabulary.load(paths["concept_vocabulary"])
    model_args = argparse.Namespace(
        **{
            key: paths[key]
            for key in ("qwen_model", "query_config", "moe_config", "concept_vocabulary")
        }
    )
    model = build_model(model_args, vocabulary, device)
    optimizer, names, checkpoint_names = restore_and_optimizer(model, parent)
    collator = VisionLanguageCollator(vocabulary)
    folder = output / arm
    folder.mkdir(exist_ok=False)
    write_json(
        folder / "optimizer_start_audit.json",
        {
            "policy": "fresh_adamw_both_arms_no_moment_restore",
            "moment_entries_at_start": len(optimizer.state),
            "betas": [0.9, 0.999],
            "eps": 1e-8,
            "weight_decay": 0.01,
            "restored_parameter_tensors": len(checkpoint_names),
            "role_names": names,
            "bridge_lr": 1e-5,
            "router_progress_policy": "(188 + local_update - 1) / 751",
            "formal_optimizer_moments_restored": False,
        },
    )
    model.train()
    optimizer.zero_grad(set_to_none=True)
    history = []
    for update in range(1, 33):
        assert_exclusive(uuid)
        model.moe_controller.set_training_progress((188 + update - 1) / (TOTAL_UPDATES - 1))
        rates = learning_rates(update, arm)
        for group in optimizer.param_groups:
            group["lr"] = rates[group["name"]]
        loss_sum = 0.0
        for micro in range(32):
            offset = (update - 1) * 128 + micro * 4
            batch = collator(train[offset : offset + 4]).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total, _ = objective_aligned_loss(
                    model(batch),
                    objective="sample-balanced",
                    auxiliary_weight=float(model.auxiliary_weight),
                )
            finite(total, "Train loss")
            require(total.ndim == 0, "scalar loss required")
            (total / 32).backward()
            loss_sum += float(total.detach().item())
        audit = audited_step(model, optimizer, names)
        history.append(
            {
                "update": update,
                "global_update": 188 + update,
                "exposures": update * 128,
                "mean_loss": loss_sum / 32,
                "learning_rates": rates,
                **audit,
            }
        )
        write_json(folder / "updates.json", history)
    assert_exclusive(uuid)
    metrics = calibration_metrics(model, calibration, collator, device)
    require(len(history) == 32 and history[-1]["exposures"] == 4096, "budget drift")
    # Local checkpoint only: never reuse Track B's writer/output directory.
    torch.save(
        {
            "trainable_model": {
                name: value.detach().cpu()
                for name, value in model.state_dict().items()
                if name in checkpoint_names
            },
            "pilot_updates": 32,
            "optimizer_policy": "fresh_no_restore",
            "arm": arm,
            "seed": SEED,
        },
        folder / "checkpoint_pilot.pt",
    )
    summary = {
        "arm": arm,
        "optimizer_updates": 32,
        "train_exposures": 4096,
        "extra_optimizer_updates": 0,
        "nonfinite_loss_or_grad": 0,
        "calibration": metrics,
        "max_preclip_norm_first8": max(row["preclip_global_norm"] for row in history[:8]),
        "clip_frequency_first8": sum(row["clipped"] for row in history[:8]) / 8,
        "clip_frequency_last24": sum(row["clipped"] for row in history[8:]) / 24,
        "clip_frequency_all32": sum(row["clipped"] for row in history) / 32,
        "sealed_test_used": False,
        "retained_used": False,
    }
    write_json(folder / "summary.json", summary)
    del optimizer, model
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def compare(control: dict[str, Any], warmup: dict[str, Any]) -> dict[str, Any]:
    gain = (
        warmup["calibration"]["macro_dataset_task_token_f1"]
        - control["calibration"]["macro_dataset_task_token_f1"]
    )
    gate = warmup["max_preclip_norm_first8"] <= control["max_preclip_norm_first8"] and gain >= -0.01
    return {
        "diagnostic_gate_pass": gate,
        "worth_continuing": gate and gain >= 0.01,
        "calibration_macro_token_f1_delta": gain,
        "formal_improvement_claim": False,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "run"), default="validate")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument(
        "--authorize-gpu-uuid", help="required for run; must equal the registered physical UUID"
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    checkpoint = (ROOT / FILES["checkpoint"]).absolute()
    require(checkpoint.resolve() == checkpoint, "epoch1 checkpoint symlink forbidden")
    if not checkpoint.is_file():
        raise FileNotFoundError(
            "formal seed20260911 epoch1 missing; fail closed; register a new fit plan"
        )
    if args.mode == "run":
        require(
            args.authorize_gpu_uuid == args.gpu_uuid, "run requires explicit GPU UUID authorization"
        )
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
    path = safe_registration_path(args.config)
    require(digest(path) == checked_sha(args.config_sha256), "registration SHA mismatch")
    config = json.loads(path.read_text())
    output = new_output(args.output_dir)
    validate_registration(config, output, args.gpu_uuid)
    paths, audit = checked_inputs(config)
    parent = load_epoch1(paths["checkpoint"])
    train, calibration = registered_data(config, paths, audit)
    if args.mode == "validate":
        print(
            json.dumps(
                {
                    "status": "VALIDATED_NO_MODEL_BUILD_OR_FORWARD",
                    "config_sha256": args.config_sha256,
                    "budget": BUDGET,
                    "parent_moments_restored": False,
                }
            )
        )
        return
    # Atomically reserve/seal budget and selected identities BEFORE CUDA initialization.
    output.mkdir(exist_ok=False)
    write_json(output / "registration.json", config)
    write_json(
        output / "lineage.json",
        {
            "config_sha256": args.config_sha256,
            "parent_next_epoch": parent["next_epoch"],
            "parent_updates": 188,
            "scope": "Train/calibration_only",
            "formal_optimizer_moments_restored": False,
            "sealed_before_gpu_initialization": True,
        },
    )
    try:
        with exclusive_gpu(args.gpu_uuid):
            # Recheck pinned files after CPU selection, before model initialization.
            require(digest(path) == args.config_sha256, "registration changed during validation")
            checked_inputs(config)
            control = run_arm("control", paths, parent, train, calibration, output, args.gpu_uuid)
            warmup = run_arm("warmup8", paths, parent, train, calibration, output, args.gpu_uuid)
            write_json(
                output / "comparison.json",
                {"status": "COMPLETED_DIAGNOSTIC", **compare(control, warmup)},
            )
    except Exception as error:
        # Do not serialize exception text: third-party errors can contain sample text.
        write_json(
            output / "failure.json",
            {
                "status": "FAILED_NO_RESULT_CLAIM",
                "error_type": type(error).__name__,
                "automatic_retry": False,
            },
        )
        raise RuntimeError("isolated pilot failed; output is not reusable") from None


if __name__ == "__main__":
    main()
