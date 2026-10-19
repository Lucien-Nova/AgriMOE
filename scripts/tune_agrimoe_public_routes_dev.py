#!/usr/bin/env python3
"""Prepare/run the three-arm public-route development pilot.

This is deliberately a thin continuation adapter.  Data selection, parent loading and
calibration are delegated to the audited warmup runner; this file only adds the
sanitization and route-arm contract.  ``validate`` never builds a model or runs a
forward.  The real ``run`` phase is intended to be launched under the main agent's
GPU2 shared-resource manifest, not under a second exclusive-GPU implementation.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import re
from dataclasses import replace
from pathlib import Path
from typing import Any, Iterable

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
SEED = 20260911
PARENT_GLOBAL_UPDATE = 188
PARENT_TOTAL_UPDATES = 752
ARMS = ("dense", "token_moe", "public_semantic_moe")
ROLES = ("bridge", "lora", "moe")
RGB_MODALITY_ID = 0
BUDGET = {
    "updates_per_arm": 32,
    "micro_batch": 4,
    "accumulation": 32,
    "train_exposures_per_arm": 4096,
    "calibration_per_arm": 256,
    "max_grad_norm": 1.0,
    "max_new_tokens": 96,
    "min_new_tokens": 2,
    "semantic_ramp_updates": 8,
    "extra_optimizer_updates": 0,
}
LEARNING_RATES = {"bridge": 1e-5, "lora": 1e-5, "moe": 1e-4}
CONCEPT_FIELDS = ("crop", "organ", "symptom", "disease", "growth", "spatial", "spectral")
GPU_UUID_RE = re.compile(
    r"GPU-[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
)

# Paths are identities for a later registration, not caller-controlled inputs.
FILES = {
    "checkpoint": Path(
        "outputs/stage3_agrimoe_track_b_formal_v1/seed_20260911/checkpoint_epoch_01.pt"
    ),
    "parent_run_config": Path(
        "outputs/stage3_agrimoe_track_b_formal_v1/seed_20260911/run_config.json"
    ),
    "cache": Path("outputs/stage3_agrimoe_track_b_formal_v1/train_calibration_cache.pt"),
    "cache_audit": Path("outputs/stage3_agrimoe_track_b_formal_v1/cache_audit.json"),
    "concept_vocabulary": Path("configs/concepts/agri_vqa_unified_v1.json"),
    "query_config": Path("configs/stage2/concept_query.json"),
    "moe_config": Path("configs/formal_comparisons/stage3/agrimoe_track_b_formal_v1.json"),
    "warmup_api": Path("scripts/tune_agrimoe_adaptation_warmup_dev.py"),
    "warmup_v2_api": Path("scripts/tune_agrimoe_adaptation_warmup_dev_v2.py"),
    "track_b_api": Path("scripts/run_agrimoe_track_b.py"),
    "objective_api": Path("agrimoe/trainers/objective_aligned_vlm_trainer.py"),
    "bridge_api": Path("agrimoe/models/language/qwen_bridge.py"),
    "router_api": Path("agrimoe/models/moe/qwen_revision2.py"),
    "controller_api": Path("agrimoe/models/moe/qwen.py"),
    "semantic_api": Path("agrimoe/models/moe/semantic_revision2.py"),
    "cache_api": Path("agrimoe/data/mmap_cache.py"),
    "data_order_api": Path("agrimoe/data/track_b.py"),
    "calibration_api": Path("scripts/evaluate_agrimoe_track_b_calibration.py"),
    "metric_api": Path("agrimoe/trainers/vision_language_trainer.py"),
    "repair_api": Path("scripts/agrimoe_development_repair.py"),
    "public_routes_runner": Path("scripts/tune_agrimoe_public_routes_dev.py"),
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


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(path: Path) -> str:
    sha = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            sha.update(chunk)
    return sha.hexdigest()


def checked_sha(value: Any) -> str:
    require(
        isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None,
        "expected SHA-256",
    )
    return value


def normalize_gpu_uuid(value: Any) -> str:
    """Use the audited v2 normalizer: PyTorch may return a bare UUID object/string."""

    from scripts.tune_agrimoe_adaptation_warmup_dev_v2 import normalized_gpu_uuid

    result = normalized_gpu_uuid(value)
    require(GPU_UUID_RE.fullmatch(result) is not None, "full physical GPU UUID required")
    return result


def global_progress(update: int) -> float:
    require(1 <= update <= BUDGET["updates_per_arm"], "update outside pilot budget")
    return (PARENT_GLOBAL_UPDATE + update - 1) / (PARENT_TOTAL_UPDATES - 1)


def semantic_progress(update: int, arm: str) -> float:
    require(arm in ARMS, "unknown arm")
    if arm != "public_semantic_moe":
        return 0.0
    # The first update is the exact zero endpoint; update 8 is the exact one endpoint.
    return min(1.0, max(0.0, (update - 1) / 7.0))


def learning_rates(arm: str) -> dict[str, float]:
    require(arm in ARMS, "unknown arm")
    return {
        role: value for role, value in LEARNING_RATES.items() if arm != "dense" or role != "moe"
    }


def safe_registration_path(path: Path) -> Path:
    path = path.absolute()
    allowed = (ROOT / "configs/development").absolute()
    require(
        path.is_relative_to(allowed) and path.suffix == ".json",
        "registration must be configs/development JSON",
    )
    require(path.resolve() == path, "registration symlinks are forbidden")
    require(
        not re.search(r"test|retained|confirm|reference|prediction|holdout|400", str(path), re.I),
        "forbidden registration name",
    )
    return path


def output_path(path: Path) -> Path:
    path = path.absolute()
    allowed = (ROOT / "outputs").absolute()
    require(
        path.is_relative_to(allowed) and path.parent == allowed,
        "output must be direct child of outputs",
    )
    require(
        path.name.startswith("agrimoe_public_routes_dev_") and path.resolve() == path,
        "output path policy violated",
    )
    return path


def validate_registration(config: dict[str, Any], output: Path, gpu_uuid: str) -> None:
    expected = {
        "schema_version",
        "experiment",
        "seed",
        "parent_policy",
        "optimizer_policy",
        "arms",
        "allowed_splits",
        "sealed_test_used",
        "retained_used",
        "noise",
        "modality_policy",
        "budget",
        "input_sha256",
        "qwen_sha256",
        "train_id_sha256",
        "calibration_id_sha256",
        "output_dir",
        "resource",
        "acceptance",
    }
    require(set(config) == expected, "registration fields differ from public-route schema")
    require(
        config["schema_version"] == 1 and config["experiment"] == "agrimoe_public_routes_dev",
        "wrong experiment",
    )
    require(config["seed"] == SEED, "seed is not fixed formal seed20260911")
    require(
        config["parent_policy"] == "common_formal_seed20260911_epoch1_moe_bridge_alignment_parent",
        "wrong parent policy",
    )
    require(
        config["optimizer_policy"] == "fresh_adamw_no_moment_restore",
        "optimizer moments cannot be restored",
    )
    require(config["arms"] == list(ARMS), "arm order is not preregistered")
    require(
        config["allowed_splits"] == ["train", "calibration"], "only Train/calibration are allowed"
    )
    require(
        config["sealed_test_used"] is False and config["retained_used"] is False,
        "Test/Retained are forbidden",
    )
    require(config["noise"] == 0.0, "all arms must use noise=0")
    require(
        config["modality_policy"] == {"name": "RGB_fixed", "id": RGB_MODALITY_ID},
        "RGB modality contract drift",
    )
    require(config["budget"] == BUDGET, "budget drift")
    require(set(config["input_sha256"]) == set(FILES), "input identity set mismatch")
    require(set(config["qwen_sha256"]) == set(QWEN_FILES), "Qwen identity set mismatch")
    for value in (*config["input_sha256"].values(), *config["qwen_sha256"].values()):
        checked_sha(value)
    for key, count in (("train_id_sha256", 4096), ("calibration_id_sha256", 256)):
        values = config[key]
        require(
            isinstance(values, list) and len(values) == count and len(set(values)) == count,
            f"bad ordered {key}",
        )
        for value in values:
            checked_sha(value)
    require(
        not set(config["train_id_sha256"]) & set(config["calibration_id_sha256"]),
        "Train/calibration overlap",
    )
    require(config["output_dir"] == str(output), "output is not preregistered exactly")
    require(GPU_UUID_RE.fullmatch(gpu_uuid) is not None, "GPU UUID must be normalized GPU-UUID")
    resource = config["resource"]
    require(
        resource
        == {
            "gpu_uuid": gpu_uuid,
            "uuid_api": "tune_agrimoe_adaptation_warmup_dev_v2.normalized_gpu_uuid",
            "shared_resource": "mainagent_gpu2_manifest_coowner",
        },
        "shared-resource UUID contract missing",
    )
    require(
        config["acceptance"]
        == {
            "public_macro_gain_vs_dense_and_token": 0.02,
            "max_taskwise_drop_vs_dense_and_token": -0.02,
            "promote": False,
        },
        "development gate drift",
    )


def checked_inputs(
    config: dict[str, Any], *, verify_data: bool = True
) -> tuple[dict[str, Path], dict[str, Any], dict[str, Any]]:
    paths = {key: (ROOT / value).absolute() for key, value in FILES.items()}
    for key, path in paths.items():
        require(path.resolve() == path and path.is_file(), f"registered {key} missing or symlink")
        require(digest(path) == config["input_sha256"][key], f"{key} SHA mismatch")
    qwen = ROOT.parent / "models/Qwen2.5-3B-Instruct"
    require(qwen.resolve() == qwen, "Qwen path is symlink")
    for name in QWEN_FILES:
        require(digest(qwen / name) == config["qwen_sha256"][name], f"Qwen {name} SHA mismatch")
    paths["qwen_model"] = qwen
    if not verify_data:
        return paths, {}, {}
    # Reuse the audited warmup selector/identity hash; do not duplicate its ordering logic.
    from scripts import tune_agrimoe_adaptation_warmup_dev as warmup
    from agrimoe.data.mmap_cache import load_private_mmap_cache

    identities = {
        key: config["input_sha256"][
            next(alias for alias, registered in FILES.items() if registered == relative)
        ]
        for key, relative in warmup.FILES.items()
    }
    _, audit = warmup.checked_inputs(
        {"input_sha256": identities, "qwen_sha256": config["qwen_sha256"]}
    )
    warmup.load_epoch1(paths["checkpoint"])
    cache = load_private_mmap_cache(paths["cache"])
    require(cache.get("provenance") == audit["provenance"], "cache provenance mismatch")
    train, calibration = warmup.select_data(cache)
    require(
        [warmup.id_digest(s) for s in train] == config["train_id_sha256"],
        "Train order/hash mismatch",
    )
    require(
        [warmup.id_digest(s) for s in calibration] == config["calibration_id_sha256"],
        "calibration order/hash mismatch",
    )
    # Exercise the actual sanitizer/RGB contract even in CPU --verify-data.
    sanitize_samples(train)
    sanitize_samples(calibration)
    return paths, audit, {"train": train, "calibration": calibration}


def sanitize_samples(samples: Iterable[Any]) -> list[Any]:
    """Call the real repair sanitizer and assert its narrow task-only contract."""

    from scripts.agrimoe_development_repair import sanitize_sample

    cleaned = []
    for sample in samples:
        result = sanitize_sample(sample, format_question=False)
        before = sample.stage2
        after = result.stage2
        require(
            result.question == sample.question and result.answer == sample.answer,
            "sanitizer changed question/answer",
        )
        for field in (
            "visual_tokens",
            "modality_ids",
            "text_embedding",
            "pair_id",
            "token_type_ids",
            "token_wavelengths",
        ):
            old, new = getattr(before, field), getattr(after, field)
            if old is new:
                continue
            if isinstance(old, torch.Tensor):
                require(
                    isinstance(new, torch.Tensor)
                    and old.shape == new.shape
                    and old.dtype == new.dtype,
                    f"sanitizer changed {field} schema",
                )
                # Unknown RGB wavelengths legitimately use NaN; compare preserved storage bits.
                require(
                    torch.equal(
                        old.contiguous().view(torch.uint8), new.contiguous().view(torch.uint8)
                    ),
                    f"sanitizer changed {field}",
                )
            else:
                require(old == new, f"sanitizer changed {field}")
        require(after.semantics.task_id == before.semantics.task_id, "task_id was removed")
        require(
            after.semantics.task_description == before.semantics.task_description,
            "task description was removed",
        )
        require(
            all(getattr(after.semantics, field) is None for field in CONCEPT_FIELDS),
            "concept input survived sanitization",
        )
        valid_modality = after.modality_ids
        require(
            valid_modality.numel() > 0 and bool((valid_modality == RGB_MODALITY_ID).all()),
            "non-RGB modality in fixed RGB cohort",
        )
        cleaned.append(result)
    return cleaned


def _load_parent_and_restore(
    model: nn.Module, payload: dict[str, Any]
) -> tuple[dict[str, list[str]], set[str]]:
    from scripts.run_agrimoe_track_b import _parameter_groups, _set_phase

    groups, names, checkpoint_names = _parameter_groups(model)
    tensors = payload["trainable_model"]
    require(set(tensors) == checkpoint_names, "common parent trainable topology mismatch")
    current = model.state_dict()
    for name, tensor in tensors.items():
        require(
            name in current
            and current[name].shape == tensor.shape
            and current[name].dtype == tensor.dtype,
            "parent tensor schema differs",
        )
    result = model.load_state_dict(tensors, strict=False)
    require(
        not result.unexpected_keys and not (set(tensors) & set(result.missing_keys)),
        "inexact common parent restore",
    )
    for name in checkpoint_names:
        require(
            torch.equal(model.state_dict()[name].detach().cpu(), tensors[name]),
            f"parent value mismatch: {name}",
        )
    _set_phase(model, names, train_adaptation=True)
    return names, checkpoint_names


def _decoder_layers(model: nn.Module) -> Any:
    language = getattr(model, "language_model", None)
    base = language.get_base_model() if hasattr(language, "get_base_model") else language
    decoder = getattr(base, "model", None)
    layers = getattr(decoder, "layers", None)
    require(layers is not None, "Qwen decoder layers are not exposed through model.layers")
    return layers


def unwrap_dense(model: nn.Module, checkpoint_names: set[str]) -> dict[str, Any]:
    """Make dense an actual shared FFN model, not a routed model with routes disabled."""

    controller = getattr(model, "moe_controller", None)
    require(
        controller is not None and controller.layers and controller.layer_indices,
        "dense unwrap requires installed MoE controller",
    )
    layers = _decoder_layers(model)
    shared_before = {}
    unwrapped = []
    for index, wrapped in zip(controller.layer_indices, controller.layers):
        require(
            index < len(layers) and layers[index].mlp is wrapped,
            "controller/decoder topology mismatch",
        )
        shared = getattr(wrapped, "shared_expert", None)
        require(isinstance(shared, nn.Module), "Revision2 layer has no shared_expert")
        shared_before[index] = {
            name: value.detach().cpu().clone() for name, value in shared.state_dict().items()
        }
        layers[index].mlp = shared
        unwrapped.append(index)
    model.moe_controller = None
    names = dict(model.named_parameters())
    for name in names:
        require(
            not any(
                token in name for token in (".router.", ".condition_encoder.", ".specialists.")
            ),
            "MoE parameter survived dense unwrap",
        )
    # The shared FFN must retain exact values while its module path changes.
    for index, expected in shared_before.items():
        actual = dict(layers[index].mlp.state_dict())
        require(set(actual) == set(expected), "shared_expert state topology changed")
        for name, value in expected.items():
            require(
                torch.equal(actual[name].detach().cpu(), value.cpu()), "shared FFN value changed"
            )
    return {"wrapped_layer_indices": list(unwrapped), "controller": None, "shared_ffn_only": True}


def _replace_route_config(model: nn.Module, *, public: bool) -> None:
    controller = getattr(model, "moe_controller", None)
    require(controller is not None and controller.layers, "semantic route requires controller")
    for layer in controller.layers:
        config = getattr(layer, "config", None)
        require(config is not None, "MoE layer config missing")
        if public:
            config = replace(
                config,
                use_task_condition=True,
                use_concept_condition=False,
                use_modality_condition=False,
                use_visual_condition=True,
                max_concept_scale=0.0,
                max_modality_scale=0.0,
                semantic_start_fraction=0.0,
                semantic_ramp_fraction=1.0,
            )
        else:
            config = replace(
                config,
                use_concept_condition=False,
                use_modality_condition=False,
                use_visual_condition=False,
                max_task_scale=0.0,
                max_concept_scale=0.0,
                max_modality_scale=0.0,
                max_visual_scale=0.0,
            )
        layer.config = config
        layer.router.config = config
        layer.condition_encoder.config = config
        layer.router.active_noise = 0.0
        layer.router.set_semantic_progress(0.0)


def configure_arm(model: nn.Module, arm: str, update: int) -> dict[str, Any]:
    require(arm in ARMS, "unknown arm")
    if arm == "dense":
        require(getattr(model, "moe_controller", None) is None, "dense arm still has controller")
    else:
        _replace_route_config(model, public=arm == "public_semantic_moe")
        controller = model.moe_controller
        controller.set_training_progress(global_progress(update))
        for layer in controller.layers:
            layer.router.active_noise = 0.0
            layer.router.set_semantic_progress(semantic_progress(update, arm))
    return {
        "global_progress": global_progress(update),
        "semantic_progress": semantic_progress(update, arm),
        "noise": 0.0,
        "modality": "RGB",
        "concept_condition": arm == "public_semantic_moe" and False,
    }


def parameter_groups(
    model: nn.Module, names: dict[str, list[str]], arm: str
) -> tuple[list[dict[str, Any]], dict[str, list[str]]]:
    parameters = dict(model.named_parameters())
    active = {role: [name for name in names.get(role, []) if name in parameters] for role in ROLES}
    if arm == "dense":
        require(not active["moe"], "dense optimizer still contains MoE parameters")
    else:
        require(active["moe"], "MoE arm has no MoE parameters")
    for role in ROLES:
        for name in active[role]:
            parameters[name].requires_grad_(True)
    optimizer_groups = [
        {
            "name": role,
            "params": [parameters[name] for name in active[role]],
            "lr": LEARNING_RATES[role],
        }
        for role in ROLES
        if active[role]
    ]
    require(optimizer_groups, "empty optimizer")
    return optimizer_groups, {role: values for role, values in active.items() if values}


def role_gradient_audit(model: nn.Module, names: dict[str, list[str]]) -> dict[str, Any]:
    parameters = dict(model.named_parameters())
    report = {}
    for role, role_names in names.items():
        squared = 0.0
        tensors = 0
        for name in role_names:
            parameter = parameters[name]
            if parameter.grad is not None:
                require(bool(torch.isfinite(parameter.grad).all()), f"nonfinite {role} gradient")
                squared += float(parameter.grad.detach().double().square().sum())
                tensors += 1
        norm = math.sqrt(squared)
        require(tensors and norm > 0 and math.isfinite(norm), f"{role} has no aggregate gradient")
        report[role] = {
            "preclip_norm": norm,
            "gradient_tensors": tensors,
            "registered_tensors": len(role_names),
        }
    return report


def audited_step(
    model: nn.Module, optimizer: torch.optim.Optimizer, names: dict[str, list[str]]
) -> dict[str, Any]:
    parameters = dict(model.named_parameters())
    roles = role_gradient_audit(model, names)
    before = {
        name: parameters[name].detach().clone() for values in names.values() for name in values
    }
    norm = torch.nn.utils.clip_grad_norm_(
        [p for p in model.parameters() if p.requires_grad],
        BUDGET["max_grad_norm"],
        error_if_nonfinite=True,
    )
    require(bool(torch.isfinite(norm)), "nonfinite clipped norm")
    optimizer.step()
    for role, role_names in names.items():
        delta = 0.0
        parameter_norm = 0.0
        changed = 0
        for name in role_names:
            now = parameters[name].detach()
            require(bool(torch.isfinite(now).all()), f"nonfinite {role} parameter")
            difference = now.double() - before[name].double()
            delta += float(difference.square().sum())
            parameter_norm += float(before[name].double().square().sum())
            changed += int(bool(torch.any(difference != 0)))
        require(delta > 0 and math.isfinite(delta), f"{role} did not update")
        roles[role].update(
            update_norm=math.sqrt(delta),
            parameter_norm=math.sqrt(parameter_norm),
            changed_tensors=changed,
        )
    for state in optimizer.state.values():
        for value in state.values():
            if isinstance(value, torch.Tensor):
                require(bool(torch.isfinite(value).all()), "nonfinite optimizer state")
    optimizer.zero_grad(set_to_none=True)
    return {"preclip_global_norm": float(norm), "clipped": bool(float(norm) > 1.0), "roles": roles}


def compare_arms(summaries: dict[str, dict[str, Any]]) -> dict[str, Any]:
    public = summaries["public_semantic_moe"]["calibration"]
    results = {}
    for base in ("dense", "token_moe"):
        control = summaries[base]["calibration"]
        gain = public["macro_dataset_task_token_f1"] - control["macro_dataset_task_token_f1"]
        require(
            set(control["groups"]) == set(public["groups"]) and bool(control["groups"]),
            "paired calibration task sets differ",
        )
        require(math.isfinite(gain), "nonfinite macro difference")
        task_deltas = {
            key: public["groups"][key]["token_f1"] - control["groups"][key]["token_f1"]
            for key in control["groups"]
            if key in public["groups"]
        }
        require(all(math.isfinite(v) for v in task_deltas.values()), "nonfinite task difference")
        results[base] = {
            "macro_dataset_task_token_f1_delta": gain,
            "minimum_taskwise_delta": min(task_deltas.values(), default=0.0),
            "screen_pass": gain >= 0.02 and min(task_deltas.values(), default=0.0) >= -0.02,
        }
    return {
        "development_screen": all(item["screen_pass"] for item in results.values()),
        "by_control": results,
        "promote": False,
        "formal_improvement_claim": False,
    }


def _calibration_metrics(
    model: Any, samples: list[Any], collator: Any, device: torch.device
) -> dict[str, Any]:
    from scripts.tune_agrimoe_adaptation_warmup_dev import calibration_metrics

    return calibration_metrics(model, samples, collator, device)


def _run_arm(
    arm: str,
    paths: dict[str, Path],
    parent: dict[str, Any],
    train: list[Any],
    calibration: list[Any],
    output: Path,
) -> dict[str, Any]:
    from scripts import tune_agrimoe_adaptation_warmup_dev as warmup
    from scripts.run_agrimoe_track_b import build_model, seed_everything
    from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
    from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss

    seed_everything(SEED)
    device = torch.device("cuda:0")
    vocabulary = ConceptVocabulary.load(paths["concept_vocabulary"])
    model = build_model(
        argparse.Namespace(
            qwen_model=paths["qwen_model"],
            query_config=paths["query_config"],
            moe_config=paths["moe_config"],
            concept_vocabulary=paths["concept_vocabulary"],
        ),
        vocabulary,
        device,
    )
    names, checkpoint_names = _load_parent_and_restore(model, parent)
    dense_audit = unwrap_dense(model, checkpoint_names) if arm == "dense" else None
    if arm != "dense":
        _replace_route_config(model, public=arm == "public_semantic_moe")
    groups, active_names = parameter_groups(model, names, arm)
    optimizer = torch.optim.AdamW(groups, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01)
    require(not optimizer.state, "fresh AdamW unexpectedly has moments")
    collator = VisionLanguageCollator(vocabulary)
    folder = output / arm
    folder.mkdir(exist_ok=False)
    from scripts.tune_agrimoe_adaptation_warmup_dev import write_json

    resource_check(initial=False)
    parameters = dict(model.named_parameters())
    write_json(
        folder / "optimizer_start_audit.json",
        {
            "moment_entries_at_start": len(optimizer.state),
            "optimizer_moments_restored": False,
            "trainable_parameter_counts": {
                role: sum(parameters[n].numel() for n in values)
                for role, values in active_names.items()
            },
            "parent_checkpoint_sha256": digest(paths["checkpoint"]),
            "coldstart": False,
            "dense_shared_ffn_only": arm == "dense",
        },
    )
    history = []
    model.train()
    optimizer.zero_grad(set_to_none=True)
    for update in range(1, 33):
        resource_check(initial=False)
        route = configure_arm(model, arm, update)
        loss_sum = 0.0
        micro_batch = BUDGET["micro_batch"]
        accumulation = BUDGET["accumulation"]
        effective_batch = micro_batch * accumulation
        require(effective_batch == 128, "effective batch drift")
        for micro in range(accumulation):
            batch = collator(
                train[
                    (update - 1) * effective_batch
                    + micro * micro_batch : (update - 1) * effective_batch
                    + (micro + 1) * micro_batch
                ]
            ).to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                result = model(batch)
                loss, _ = objective_aligned_loss(
                    result,
                    objective="sample-balanced",
                    auxiliary_weight=float(model.auxiliary_weight),
                )
            require(loss.ndim == 0 and bool(torch.isfinite(loss)), "nonfinite training loss")
            (loss / accumulation).backward()
            loss_sum += float(loss.detach())
        audit = audited_step(model, optimizer, active_names)
        history.append(
            {
                "update": update,
                "global_update": PARENT_GLOBAL_UPDATE + update,
                "exposures": update * effective_batch,
                "mean_loss": loss_sum / accumulation,
                "learning_rates": learning_rates(arm),
                **route,
                **audit,
            }
        )
        write_json(folder / "updates.json", history)
    require(history[-1]["exposures"] == 4096, "exposure budget drift")
    resource_check(initial=False)
    calibration = _calibration_metrics(model, calibration, collator, device)
    summary = {
        "arm": arm,
        "parent": "common_formal_seed20260911_epoch1_moe_bridge_alignment_parent",
        "coldstart": False,
        "optimizer_updates": 32,
        "train_exposures": 4096,
        "parameter_counts": {
            role: sum(parameters[n].numel() for n in values)
            for role, values in active_names.items()
        },
        "trainable_tensor_counts": {role: len(values) for role, values in active_names.items()},
        "dense_audit": dense_audit,
        "calibration": calibration,
        "sealed_test_used": False,
        "retained_used": False,
    }
    torch.save(
        {
            "trainable_model": {
                n: parameters[n].detach().cpu() for values in active_names.values() for n in values
            },
            "arm": arm,
            "pilot_updates": 32,
            "seed": SEED,
            "coldstart": False,
        },
        folder / "checkpoint_pilot.pt",
    )
    (folder / "updates.json").write_text(json.dumps(history, indent=2) + "\n")
    (folder / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    del optimizer, model, parameters, groups, result, loss, batch
    gc.collect()
    torch.cuda.empty_cache()
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("validate", "run"), default="validate")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--gpu-uuid", required=True)
    parser.add_argument("--authorize-gpu-uuid")
    parser.add_argument(
        "--verify-data",
        action="store_true",
        help="CPU-check audited Train/calibration selection; still no model/forward",
    )
    return parser.parse_args(argv)


def resource_check(*, initial=False):
    # Shared-resource launcher supplies the registered co-owner policy in this process.
    raise PermissionError("run requires a registered shared-resource launcher")


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    config_path = safe_registration_path(args.config)
    require(digest(config_path) == checked_sha(args.config_sha256), "registration SHA mismatch")
    config = json.loads(config_path.read_text())
    output = output_path(args.output_dir)
    validate_registration(config, output, args.gpu_uuid)
    paths, audit, data = checked_inputs(config, verify_data=args.verify_data or args.mode == "run")
    if args.mode == "validate":
        print(
            json.dumps(
                {
                    "status": "VALIDATED_NO_MODEL_BUILD_OR_FORWARD",
                    "data_verified": bool(data),
                    "arms": ARMS,
                    "budget": BUDGET,
                }
            )
        )
        return
    require(
        args.authorize_gpu_uuid == args.gpu_uuid,
        "run requires explicit normalized UUID authorization",
    )
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == args.gpu_uuid,
        "shared-resource launcher must set CUDA_VISIBLE_DEVICES to full UUID",
    )
    resource_check(initial=True)
    require(
        torch.cuda.is_available() and torch.cuda.device_count() == 1, "one CUDA device required"
    )
    require(
        normalize_gpu_uuid(torch.cuda.get_device_properties(0).uuid) == args.gpu_uuid,
        "actual CUDA device differs",
    )
    require(not output.exists() and not output.is_symlink(), "refusing output reuse")
    resource_check(initial=True)
    output.mkdir()
    (output / "registration.json").write_text(json.dumps(config, indent=2) + "\n")
    parent = __import__(
        "scripts.tune_agrimoe_adaptation_warmup_dev", fromlist=["load_epoch1"]
    ).load_epoch1(paths["checkpoint"])
    sanitized_train = sanitize_samples(data["train"])
    sanitized_calibration = sanitize_samples(data["calibration"])
    summaries = {
        arm: _run_arm(arm, paths, parent, sanitized_train, sanitized_calibration, output)
        for arm in ARMS
    }
    (output / "comparison.json").write_text(json.dumps(compare_arms(summaries), indent=2) + "\n")


if __name__ == "__main__":
    main()
