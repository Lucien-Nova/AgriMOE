#!/usr/bin/env python3
"""Train the W29 batch-one unified multi-task candidate on Train only."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
import re
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader

from agrimoe.data import (
    ConceptVocabulary,
    VisionLanguageBatch,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
from agrimoe.models.moe.semantic import modality_expert_mutual_information_loss
from agrimoe.models.moe.semantic_revision2 import (
    task_expert_mutual_information_loss,
)
from scripts import train_uft_r2s_w24_progressive_unfreeze as w24
from scripts import train_uft_r2s_w24_structured_calibration_v5 as w24_v5
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25

EXPECTED_STATUS = "W29_EXECUTABLE_PREREGISTERED"
RESULT_STATUS = {
    "smoke": "W29_BATCH1_SMOKE_PASSED",
    "primary": "W29_PRIMARY_TRAINING_COMPLETED_DEVELOPMENT_PENDING",
}
ANSWER_MODES = ("choice", "generation", "numeric", "numeric_range", "short")
CHOICE_PATTERN = re.compile(r"(?m)^([A-Z])\.\s+\S")
VIEW_SUFFIX = re.compile(r":(?:rgb|hsi)$", re.IGNORECASE)
EXPERT_PATTERN = re.compile(r"\.specialists\.(\d+)\.adapter\.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=tuple(RESULT_STATUS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-optimizer-steps", type=int, default=0)
    return parser.parse_args()


def verify_file(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = w24.resolve_workspace_path(specification["path"])
    if not path.is_file():
        raise FileNotFoundError(f"W29 {label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W29 {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        set(boundary.get("allowed_source_partitions", ()))
        != {"train", "development"}
        or boundary.get("parameter_updates_from") != ["train_fit"]
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or int(boundary.get("formal_consumption_markers", -1)) != 0
        or boundary.get("formal_evaluation_authorized") is not False
        or boundary.get("existing_consumed_formal_manifests_may_be_reused") is not False
    ):
        raise PermissionError("W29 protocol crossed its Train/Development-only boundary")


def validate_protocol_shape(protocol: dict[str, Any]) -> None:
    validate_boundary(protocol)
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize executable W29 training")
    if protocol["training"].get("gradient_checkpointing") is not False:
        raise ValueError("W29 MoE route context requires gradient checkpointing disabled")
    weights = protocol["sampling"]["answer_mode_weights"]
    if set(weights) != set(ANSWER_MODES) or not math.isclose(
        math.fsum(float(value) for value in weights.values()), 1.0, abs_tol=1e-9
    ):
        raise ValueError("W29 answer-mode weights are invalid")
    phases = protocol["training"]["phases"]
    if (
        sum(int(phase["sample_exposures"]) for phase in phases)
        != int(protocol["training"]["total_sample_exposures"])
        or sum(int(phase["optimizer_steps"]) for phase in phases)
        != int(protocol["training"]["total_optimizer_steps"])
    ):
        raise ValueError("W29 phase budget differs from the registered total")
    for phase in [protocol["training"]["smoke_phase"], *phases]:
        exposures = int(phase["sample_exposures"])
        accumulation = int(phase["accumulation_steps"])
        if (
            int(phase["micro_batch_size"]) != 1
            or accumulation != 16
            or math.ceil(exposures / accumulation) != int(phase["optimizer_steps"])
        ):
            raise ValueError("W29 requires exact batch-one phase budgets")


def merge_protocol(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    """Recursively apply a small preregistered retry override."""

    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_protocol(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_protocol(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    """Read one protocol and verify an optional frozen base before merging."""

    resolved = path.resolve()
    visited = set() if seen is None else set(seen)
    if resolved in visited:
        raise ValueError("W29 protocol extension cycle")
    visited.add(resolved)
    payload = json.loads(resolved.read_text())
    extension = payload.pop("extends_protocol", None)
    if extension is None:
        return payload
    base_path = w24.resolve_workspace_path(extension["path"])
    if sha256_file(base_path) != extension["sha256"]:
        raise ValueError("W29 extended protocol SHA-256 mismatch")
    return merge_protocol(read_protocol(base_path, visited), payload)


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed = sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("W29 protocol SHA-256 mismatch")
    protocol = read_protocol(protocol_path)
    validate_protocol_shape(protocol)
    mode_config = protocol["execution"]["modes"][args.mode]
    expected_output = w24.resolve_workspace_path(mode_config["output_dir"])
    if args.output_dir.resolve() != expected_output:
        raise ValueError("W29 output differs from the registered path")
    if args.stop_after_optimizer_steps < 0:
        raise ValueError("W29 stop boundary cannot be negative")
    if args.mode != "smoke" and args.stop_after_optimizer_steps:
        raise ValueError("W29 bounded stops are smoke-only")
    progress_path = args.output_dir / "progress.pt"
    if args.resume is None and args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W29 output: {args.output_dir}")
    if args.resume is not None and (
        not args.resume.is_file() or args.resume.resolve() != progress_path.resolve()
    ):
        raise ValueError("W29 resume must use its registered progress checkpoint")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed},
        "parents": {},
        "training_inputs": {},
        "implementation": {},
    }
    for name, specification in protocol["parents"].items():
        audit["parents"][name] = verify_file(specification, name)
    for name, specification in protocol["training_inputs"].items():
        audit["training_inputs"][name] = verify_file(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = w24.CODE_ROOT / relative
        observed_file = sha256_file(path)
        if observed_file != expected:
            raise ValueError(f"W29 implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed_file,
        }

    w24_protocol = json.loads(Path(audit["parents"]["w24_protocol"]["path"]).read_text())
    w25_protocol = json.loads(Path(audit["parents"]["w25_protocol"]["path"]).read_text())
    return protocol, audit, w24_protocol, w25_protocol


def group_identity(sample: VisionLanguageSample) -> str:
    pair_id = sample.stage2.pair_id
    if pair_id:
        return str(pair_id)
    return f"spectral-view-group:{VIEW_SUFFIX.sub('', sample.stage2.sample_id)}"


def split_train_indices(
    samples: Sequence[VisionLanguageSample], monitor_fraction: float, salt: str
) -> tuple[list[int], list[int], dict[str, Any]]:
    if not 0.0 < monitor_fraction < 1.0:
        raise ValueError("W29 monitor fraction must be between zero and one")
    assignments: dict[str, bool] = {}
    groups: dict[str, list[int]] = defaultdict(list)
    for index, sample in enumerate(samples):
        groups[group_identity(sample)].append(index)
    threshold = round(monitor_fraction * (2**64))
    for identity in groups:
        digest = hashlib.sha256(f"{salt}\n{identity}".encode()).digest()
        assignments[identity] = int.from_bytes(digest[:8], "big") < threshold
    fit = []
    monitor = []
    for identity, indices in groups.items():
        (monitor if assignments[identity] else fit).extend(indices)
    fit.sort()
    monitor.sort()
    if not fit or not monitor:
        raise ValueError("W29 grouped Train split produced an empty side")
    fit_groups = {group_identity(samples[index]) for index in fit}
    monitor_groups = {group_identity(samples[index]) for index in monitor}
    overlap = fit_groups.intersection(monitor_groups)
    if overlap:
        raise RuntimeError("W29 grouped Train split leaked a visual identity")
    return fit, monitor, {
        "sample_count": len(samples),
        "fit_sample_count": len(fit),
        "monitor_sample_count": len(monitor),
        "fit_group_count": len(fit_groups),
        "monitor_group_count": len(monitor_groups),
        "group_overlap_count": 0,
        "observed_monitor_fraction": len(monitor) / len(samples),
        "salt": salt,
    }


def candidate_key(item: dict[str, Any]) -> str:
    return f"{item['dataset']}::{int(item['task_id'])}::{item['answer_mode']}"


def load_candidate_groups(candidate_result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    if (
        candidate_result.get("status") != "W24_V7_TRAIN_ONLY_CANDIDATE_AUDIT_COMPLETED"
        or candidate_result.get("audit_passed") is not True
    ):
        raise ValueError("W29 candidate audit did not pass")
    groups = {}
    for row in candidate_result["candidate_audit"]["groups"]:
        if not row.get("eligible_for_candidate_decoding"):
            continue
        candidates = tuple(
            (str(item["answer"]), int(item["count"]))
            for item in row["train_candidates"]
        )
        if not 2 <= len(candidates) <= 13:
            raise ValueError("W29 eligible candidate count is outside 2-13")
        groups[str(row["key"])] = {**row, "candidates": candidates}
    if len(groups) != 8:
        raise ValueError("W29 requires exactly eight frozen candidate groups")
    return groups


def extract_choice_candidates(question: str) -> tuple[str, ...]:
    candidates = tuple(dict.fromkeys(CHOICE_PATTERN.findall(question)))
    if candidates and len(candidates) < 2:
        raise ValueError("W29 choice prompt exposed fewer than two options")
    return candidates


def training_candidates(
    sample: VisionLanguageSample,
    item: dict[str, Any],
    candidate_groups: dict[str, dict[str, Any]],
) -> tuple[str, ...]:
    if item["answer_mode"] == "choice":
        candidates = extract_choice_candidates(sample.question)
    else:
        group = candidate_groups.get(candidate_key(item))
        candidates = tuple(answer for answer, _ in group["candidates"]) if group else ()
    normalized_gold = normalize_vqa_answer(sample.answer)
    normalized = [normalize_vqa_answer(candidate) for candidate in candidates]
    if not candidates or normalized_gold not in normalized:
        return ()
    return candidates


def build_train_order(
    samples: Sequence[VisionLanguageSample],
    metadata: Sequence[dict[str, Any]],
    fit_indices: Sequence[int],
    *,
    exposures: int,
    seed: int,
    epoch: int,
    answer_mode_weights: dict[str, float],
    candidate_groups: dict[str, dict[str, Any]],
) -> tuple[list[int], dict[str, Any]]:
    local_metadata = [metadata[index] for index in fit_indices]
    local_order, audit = w24_v5.answer_mode_balanced_order(
        local_metadata,
        exposures,
        seed,
        epoch,
        answer_mode_weights,
        micro_batch_size=1,
        require_multitask_batches=False,
    )
    order = [fit_indices[index] for index in local_order]
    generator = random.Random(seed + 10_000 + epoch)
    records: dict[tuple[str, tuple[int, ...], str], list[int]] = defaultdict(list)
    fallback: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in fit_indices:
        key = candidate_key(metadata[index])
        if key not in candidate_groups:
            continue
        answer = normalize_vqa_answer(samples[index].answer)
        modality = tuple(int(value) for value in metadata[index]["modality_ids"])
        records[(key, modality, answer)].append(index)
        fallback[(key, answer)].append(index)
    replacements = 0
    for position, index in enumerate(order):
        item = metadata[index]
        key = candidate_key(item)
        group = candidate_groups.get(key)
        if group is None:
            continue
        available = [
            (answer, count)
            for answer, count in group["candidates"]
            if fallback.get((key, normalize_vqa_answer(answer)))
        ]
        if len(available) < 2:
            continue
        weights = [1.0 / math.sqrt(count) for _, count in available]
        selected_answer = generator.choices(available, weights=weights, k=1)[0][0]
        normalized = normalize_vqa_answer(selected_answer)
        modality = tuple(int(value) for value in item["modality_ids"])
        choices = records.get((key, modality, normalized)) or fallback[(key, normalized)]
        order[position] = choices[generator.randrange(len(choices))]
        replacements += 1
    audit = {
        **audit,
        "inverse_sqrt_candidate_replacements": replacements,
        "sample_order_sha256": hashlib.sha256(
            "\n".join(samples[index].stage2.sample_id for index in order).encode()
        ).hexdigest(),
    }
    return order, audit


def parameter_role(name: str, *, top_decoder_layers: set[int]) -> str | None:
    if name.startswith("decoder_visual_summary_adapter."):
        return "w25_summary_adapter"
    return w24.parameter_role(name, top_decoder_layers=top_decoder_layers)


def configure_phase(
    model: torch.nn.Module, phase: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    base = model.language_model.get_base_model()
    decoder_count = len(base.model.layers)
    top_count = int(phase["top_decoder_layer_count"])
    if not 0 <= top_count <= decoder_count:
        raise ValueError("W29 top decoder layer count is invalid")
    top_layers = set(range(decoder_count - top_count, decoder_count))
    roles = tuple(str(role) for role in phase["train_roles"])
    known = {
        "w25_summary_adapter",
        "bridge",
        "residual",
        "lora",
        "expert_adapter",
        "router",
        "top_decoder",
    }
    if set(roles).difference(known):
        raise ValueError("W29 phase has an unknown trainable role")
    if ("top_decoder" in roles) != bool(top_count):
        raise ValueError("W29 top decoder role and count differ")
    model.requires_grad_(False)
    grouped: dict[str, list[torch.nn.Parameter]] = {role: [] for role in roles}
    names: dict[str, list[str]] = {role: [] for role in roles}
    for name, value in model.named_parameters():
        role = parameter_role(name, top_decoder_layers=top_layers)
        if role in grouped:
            value.requires_grad_(True)
            grouped[role].append(value)
            names[role].append(name)
    empty = [role for role, values in grouped.items() if not values]
    if empty:
        raise RuntimeError(f"W29 phase exposed empty parameter roles: {empty}")
    controller = model.moe_controller
    controller.router_locked = "router" not in roles
    for layer in controller.layers:
        layer.router.active_noise = 0.0
    learning_rates = phase["learning_rates"]
    optimizer_groups = [
        {"params": grouped[role], "lr": float(learning_rates[role]), "name": role}
        for role in roles
    ]
    return optimizer_groups, {
        "phase": phase["name"],
        "roles": list(roles),
        "top_decoder_layers": sorted(top_layers),
        "trainable_tensors": {role: len(values) for role, values in grouped.items()},
        "trainable_parameters": {
            role: sum(value.numel() for value in values)
            for role, values in grouped.items()
        },
        "trainable_names_sha256": {
            role: hashlib.sha256("\n".join(names[role]).encode()).hexdigest()
            for role in roles
        },
        "router_locked": controller.router_locked,
    }


def trainable_state(
    model: torch.nn.Module, roles: set[str], top_decoder_layer_count: int
) -> dict[str, torch.Tensor]:
    base = model.language_model.get_base_model()
    decoder_count = len(base.model.layers)
    top_layers = set(range(decoder_count - top_decoder_layer_count, decoder_count))
    return {
        name: value.detach().cpu()
        for name, value in model.state_dict().items()
        if parameter_role(name, top_decoder_layers=top_layers) in roles
    }


def load_trainable_state(model: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    model_state = model.state_dict()
    invalid = [
        name
        for name, value in state.items()
        if name not in model_state or model_state[name].shape != value.shape
    ]
    if invalid:
        raise ValueError(f"W29 progress tensor mismatch: {invalid[:3]}")
    incompatible = model.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError("W29 progress has unexpected tensors")


def build_model(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    w24_protocol: dict[str, Any],
    w25_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    parent_audit = w25_parent_audit(audit)
    model, model_audit = w25.build_parent(
        protocol, parent_audit, w24_protocol, device
    )
    adapter = w25.install_adapter(model, w25_protocol["architecture"], device)
    checkpoint = torch.load(
        audit["parents"]["w25_checkpoint"]["path"],
        map_location="cpu",
        weights_only=False,
    )
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("protocol_sha256")
        != audit["parents"]["w25_protocol"]["sha256"]
        or checkpoint.get("parent_checkpoint_sha256")
        != audit["parents"]["w24_checkpoint"]["sha256"]
    ):
        raise ValueError("W29 W25 checkpoint lineage differs")
    w25.load_adapter_state(adapter, checkpoint["adapter_state"])
    model.requires_grad_(False).eval()
    del checkpoint
    return model, {
        **model_audit,
        "w25_checkpoint_sha256": audit["parents"]["w25_checkpoint"]["sha256"],
        "w25_adapter_tensor_count": len(adapter.state_dict()),
    }


def w25_parent_audit(audit: dict[str, Any]) -> dict[str, Any]:
    """Expose W29's frozen W24 lineage under the names required by W25."""

    return {
        "parents": {
            "v7_training_protocol": audit["parents"]["w24_protocol"],
            "v7_checkpoint": audit["parents"]["w24_checkpoint"],
        }
    }


def differentiable_router_sidecar(
    controller: Any,
    stage2_batch: Any,
    visual_summary: torch.Tensor,
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, Any]]:
    context = controller._context_from_batch(stage2_batch, visual_summary)
    layer_losses = []
    task_values = []
    modality_values = []
    marginals = []
    balance_values = []
    z_values = []
    for layer in controller.layers:
        branches = layer.condition_encoder(context)
        batch_size = stage2_batch.task_ids.shape[0]
        zero_hidden = layer.router.token_norm.weight.new_zeros(
            (batch_size, 1, layer.config.hidden_size)
        )
        layer.router(
            zero_hidden,
            branches,
            context.modality_ids,
            context.visual_mask,
        )
        probabilities = layer.router.last_probabilities
        if probabilities is None:
            raise RuntimeError("W29 condition-only Router did not expose probabilities")
        logits = probabilities.clamp_min(1e-9).log()
        task_loss, task_mi = task_expert_mutual_information_loss(
            probabilities,
            context.task_ids,
            context.task_mask,
            layer.config.num_tasks,
        )
        modality_loss, modality_mi = modality_expert_mutual_information_loss(
            probabilities,
            context.modality_ids,
            context.visual_mask,
            layer.config.num_modalities,
        )
        marginal = probabilities.mean(dim=(0, 1))
        balance = (
            marginal
            * (marginal.clamp_min(1e-9) * layer.config.num_specialists).log()
        ).sum()
        z_loss = torch.logsumexp(logits, dim=-1).square().mean()
        loss = (
            float(config["task_mi_weight_within_sidecar"]) * task_loss
            + float(config["balance_weight_within_sidecar"]) * balance
            + float(config["modality_mi_weight_within_sidecar"]) * modality_loss
            + float(config["z_loss_weight_within_sidecar"]) * z_loss
        )
        layer_losses.append(loss)
        task_values.append(task_mi)
        modality_values.append(modality_mi)
        marginals.append(marginal.detach())
        balance_values.append(balance.detach())
        z_values.append(z_loss.detach())
    total = torch.stack(layer_losses).mean()
    load = torch.stack(marginals).mean(dim=0)
    entropy = -(load * load.clamp_min(1e-9).log()).sum() / math.log(len(load))
    load_cv = load.std(unbiased=False) / load.mean().clamp_min(1e-9)
    return total, {
        "loss": float(total.detach().cpu()),
        "visual_summary_shape": list(visual_summary.shape),
        "expert_load": load.cpu().tolist(),
        "minimum_load": float(load.min().cpu()),
        "maximum_load": float(load.max().cpu()),
        "load_cv": float(load_cv.cpu()),
        "normalized_entropy": float(entropy.cpu()),
        "task_expert_mutual_information": float(torch.stack(task_values).mean().cpu()),
        "modality_expert_mutual_information": float(
            torch.stack(modality_values).mean().cpu()
        ),
        "balance_kl": float(torch.stack(balance_values).mean().cpu()),
        "z_loss": float(torch.stack(z_values).mean().cpu()),
    }


def response_loss(
    model: torch.nn.Module,
    batch: VisionLanguageBatch,
    candidates: tuple[str, ...],
    objective: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    output = model(batch)
    visual_summary = output["stage2_output"]["predictions"]["pooled_query"]
    if visual_summary.ndim != 2 or visual_summary.shape[0] != len(batch.answers):
        raise ValueError("W29 pooled Router visual summary must have shape [B, D]")
    cached_visual_summary = visual_summary.detach()
    gold_loss = output["per_sample_language_loss"].mean()
    auxiliary = output["loss"] - output["language_loss"]
    ranking = gold_loss * 0.0
    if candidates:
        scores = model.score_candidate_answers(batch, (candidates,))[0]
        normalized_gold = normalize_vqa_answer(batch.answers[0])
        negative_indices = [
            index
            for index, candidate in enumerate(candidates)
            if normalize_vqa_answer(candidate) != normalized_gold
        ]
        if not negative_indices:
            raise ValueError("W29 candidate ranking has no negative answer")
        negative_index = max(negative_indices, key=lambda index: scores[index])
        negative_batch = VisionLanguageBatch(
            batch.stage2, batch.questions, (candidates[negative_index],)
        )
        negative_output = model(negative_batch)
        negative_score = -negative_output["per_sample_language_loss"].mean()
        gold_score = -gold_loss
        ranking = functional.softplus(
            negative_score - gold_score + float(objective["ranking_margin"])
        )
        response = (
            float(objective["gold_ce_weight"]) * gold_loss
            + float(objective["ranking_weight"]) * ranking
        )
    else:
        response = gold_loss
    total = response + auxiliary
    return (
        total,
        {
            "total_loss": float(total.detach().float().cpu()),
            "gold_ce": float(gold_loss.detach().float().cpu()),
            "ranking_loss": float(ranking.detach().float().cpu()),
            "moe_loss": float(output["moe_loss"].detach().float().cpu()),
            "stage2_loss": float(output["stage2_loss"].detach().float().cpu()),
            "used_candidate_ranking": float(bool(candidates)),
        },
        cached_visual_summary,
    )


def gradient_audit(model: torch.nn.Module, phase_audit: dict[str, Any]) -> dict[str, Any]:
    top_layers = set(phase_audit["top_decoder_layers"])
    by_role: dict[str, float] = defaultdict(float)
    by_expert: dict[int, float] = defaultdict(float)
    for name, value in model.named_parameters():
        if value.grad is None:
            continue
        squared = float(value.grad.detach().float().square().sum().cpu())
        role = parameter_role(name, top_decoder_layers=top_layers)
        if role:
            by_role[role] += squared
        match = EXPERT_PATTERN.search(name)
        if match:
            by_expert[int(match.group(1))] += squared
    return {
        "role_norms": {name: value**0.5 for name, value in sorted(by_role.items())},
        "expert_adapter_norms": {
            str(name): value**0.5 for name, value in sorted(by_expert.items())
        },
    }


def update_maxima(target: dict[str, float], values: dict[str, float]) -> None:
    for name, value in values.items():
        target[name] = max(float(target.get(name, 0.0)), float(value))


def schedule_for_mode(protocol: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    return (
        [protocol["training"]["smoke_phase"]]
        if mode == "smoke"
        else list(protocol["training"]["phases"])
    )


def main() -> None:
    args = parse_args()
    protocol, audit, w24_protocol, w25_protocol = load_protocol(args)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W29 training requires CUDA")
    mode_config = protocol["execution"]["modes"][args.mode]
    seed = int(mode_config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    samples, metadata = w24_v5.load_structured_training_data(w24_protocol, "development")
    if w24.coverage(metadata["train"])["task_ids"] != list(range(13)):
        raise ValueError("W29 Train does not cover all thirteen tasks")
    fit_indices, monitor_indices, split_audit = split_train_indices(
        samples["train"],
        float(protocol["train_monitor_split"]["monitor_fraction"]),
        str(protocol["train_monitor_split"]["salt"]),
    )
    candidate_result = json.loads(
        Path(audit["parents"]["train_only_candidate_audit"]["path"]).read_text()
    )
    candidate_groups = load_candidate_groups(candidate_result)
    phases = schedule_for_mode(protocol, args.mode)
    phase_orders = []
    sampling_audits = []
    for phase_index, phase in enumerate(phases):
        order, sampling_audit = build_train_order(
            samples["train"],
            metadata["train"],
            fit_indices,
            exposures=int(phase["sample_exposures"]),
            seed=seed,
            epoch=phase_index,
            answer_mode_weights={
                name: float(value)
                for name, value in protocol["sampling"]["answer_mode_weights"].items()
            },
            candidate_groups=candidate_groups,
        )
        phase_orders.append(order)
        sampling_audits.append(sampling_audit)
    total_steps = sum(int(phase["optimizer_steps"]) for phase in phases)
    stop_after = args.stop_after_optimizer_steps or total_steps
    if not 0 < stop_after <= total_steps:
        raise ValueError("W29 stop boundary is outside the optimizer budget")
    identity = {
        "format_version": 1,
        "protocol_sha256": audit["protocol"]["sha256"],
        "parent_checkpoint_sha256": {
            "w24": audit["parents"]["w24_checkpoint"]["sha256"],
            "w25": audit["parents"]["w25_checkpoint"]["sha256"],
        },
        "mode": args.mode,
        "seed": seed,
        "sample_order_sha256": [item["sample_order_sha256"] for item in sampling_audits],
        "total_optimizer_steps": total_steps,
    }
    vocabulary = ConceptVocabulary.load(
        w24.resolve_workspace_path(
            w24_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    collator = VisionLanguageCollator(vocabulary)
    model, model_audit = build_model(
        protocol, audit, w24_protocol, w25_protocol, device
    )
    progress = None
    resume_count = 0
    if args.resume is not None:
        progress = torch.load(args.resume, map_location="cpu", weights_only=False)
        if progress.get("format_version") != 1 or progress.get("identity") != identity:
            raise ValueError("W29 resume identity differs")
        load_trainable_state(model, progress["model_state"])
        resume_count = int(progress.get("resume_count", 0)) + 1
        torch.set_rng_state(progress["torch_rng_state"])
        torch.cuda.set_rng_state_all(progress["cuda_rng_state"])

    global_step = int(progress.get("global_optimizer_step", 0)) if progress else 0
    reports = list(progress.get("reports", [])) if progress else []
    loss_sums: dict[str, float] = defaultdict(float)
    loss_count = 0
    role_gradient_max: dict[str, float] = defaultdict(float)
    expert_gradient_max: dict[str, float] = defaultdict(float)
    sidecar_reports: list[dict[str, Any]] = []
    activated_roles: set[str] = set(progress.get("activated_roles", [])) if progress else set()
    maximum_top_count = int(progress.get("maximum_top_count", 0)) if progress else 0
    starting_phase = int(progress.get("phase_index", 0)) if progress else 0
    checkpoint_interval = int(
        protocol["execution"]["smoke_checkpoint_interval"]
        if args.mode == "smoke"
        else protocol["training"]["checkpoint_interval_optimizer_steps"]
    )
    hard_collapse_count = 0

    for phase_index, (phase, order) in enumerate(zip(phases, phase_orders)):
        if phase_index < starting_phase:
            continue
        optimizer_groups, phase_audit = configure_phase(model, phase)
        activated_roles.update(phase_audit["roles"])
        maximum_top_count = max(
            maximum_top_count, int(phase["top_decoder_layer_count"])
        )
        optimizer = torch.optim.AdamW(
            optimizer_groups, weight_decay=float(protocol["training"]["weight_decay"])
        )
        phase_steps = int(phase["optimizer_steps"])
        scheduler = w24.cosine_schedule(
            optimizer, phase_steps, float(protocol["training"]["warmup_ratio_per_phase"])
        )
        start_batch = 0
        phase_step = 0
        if progress is not None and phase_index == starting_phase:
            optimizer.load_state_dict(progress["optimizer"])
            scheduler.load_state_dict(progress["scheduler"])
            start_batch = int(progress["next_batch_index"])
            phase_step = int(progress["phase_optimizer_step"])
            for name, value in progress.get("loss_sums", {}).items():
                loss_sums[name] = float(value)
            loss_count = int(progress.get("loss_count", 0))
            role_gradient_max.update(progress.get("role_gradient_max", {}))
            expert_gradient_max.update(progress.get("expert_gradient_max", {}))
            sidecar_reports = list(progress.get("sidecar_reports", []))
            reports = list(progress.get("reports", []))
        loader = DataLoader(
            w24.PromptedDataset(samples["train"], order),
            batch_size=1,
            shuffle=False,
            num_workers=0,
            collate_fn=collator,
        )
        optimizer.zero_grad(set_to_none=True)
        window_samples: list[VisionLanguageSample] = []
        window_visual_summaries: list[torch.Tensor] = []
        model.train()
        for batch_index, batch in enumerate(loader):
            if batch_index < start_batch:
                continue
            source_index = order[batch_index]
            source_sample = w24.PromptedDataset(samples["train"], [source_index])[0]
            batch = batch.to(device)
            candidates = training_candidates(
                source_sample, metadata["train"][source_index], candidate_groups
            )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total_loss, loss_audit, router_visual_summary = response_loss(
                    model, batch, candidates, protocol["response_objective"]
                )
                scaled_loss = total_loss / int(phase["accumulation_steps"])
            scaled_loss.backward()
            window_samples.append(source_sample)
            window_visual_summaries.append(router_visual_summary)
            for name, value in loss_audit.items():
                loss_sums[name] += float(value)
            loss_count += 1
            should_step = (
                (batch_index + 1) % int(phase["accumulation_steps"]) == 0
                or batch_index + 1 == len(loader)
            )
            if not should_step:
                continue
            sidecar_audit = None
            if "router" in phase_audit["roles"]:
                sidecar_batch = collator(window_samples).to(device)
                sidecar_visual_summary = torch.cat(window_visual_summaries, dim=0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sidecar, sidecar_audit = differentiable_router_sidecar(
                        model.moe_controller,
                        sidecar_batch.stage2,
                        sidecar_visual_summary,
                        protocol["router_objective"],
                    )
                    weighted_sidecar = (
                        float(protocol["router_objective"]["sidecar_total_weight"])
                        * sidecar
                    )
                weighted_sidecar.backward()
                sidecar_audit["global_optimizer_step"] = global_step + 1
                sidecar_reports.append(sidecar_audit)
                collapse = protocol["expert_collapse_gates"]
                hard_collapse_count = (
                    hard_collapse_count + 1
                    if sidecar_audit["minimum_load"]
                    < float(collapse["hard_minimum_expert_load"])
                    or sidecar_audit["normalized_entropy"]
                    < float(collapse["hard_minimum_normalized_entropy"])
                    else 0
                )
                if hard_collapse_count >= int(collapse["hard_collapse_steps"]):
                    raise RuntimeError("W29 Router reached the registered hard-collapse gate")
            gradient = gradient_audit(model, phase_audit)
            update_maxima(role_gradient_max, gradient["role_norms"])
            update_maxima(expert_gradient_max, gradient["expert_adapter_norms"])
            trainable = [value for value in model.parameters() if value.requires_grad]
            clipped = torch.nn.utils.clip_grad_norm_(
                trainable, float(protocol["training"]["max_grad_norm"])
            )
            if not torch.isfinite(clipped):
                raise RuntimeError("W29 produced a non-finite gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            window_samples.clear()
            window_visual_summaries.clear()
            global_step += 1
            phase_step += 1
            durable = (
                global_step % checkpoint_interval == 0
                or phase_step == phase_steps
                or global_step >= stop_after
            )
            if durable:
                progress_payload = {
                    "format_version": 1,
                    "identity": identity,
                    "model_state": trainable_state(
                        model, activated_roles, maximum_top_count
                    ),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "phase_index": phase_index,
                    "next_batch_index": batch_index + 1,
                    "phase_optimizer_step": phase_step,
                    "global_optimizer_step": global_step,
                    "reports": reports,
                    "loss_sums": dict(loss_sums),
                    "loss_count": loss_count,
                    "role_gradient_max": dict(role_gradient_max),
                    "expert_gradient_max": dict(expert_gradient_max),
                    "sidecar_reports": sidecar_reports,
                    "activated_roles": sorted(activated_roles),
                    "maximum_top_count": maximum_top_count,
                    "resume_count": resume_count,
                    "torch_rng_state": torch.get_rng_state(),
                    "cuda_rng_state": torch.cuda.get_rng_state_all(),
                }
                atomic_torch_save(args.output_dir / "progress.pt", progress_payload)
            print(
                f"W29 mode={args.mode} phase={phase['name']} "
                f"step={global_step}/{total_steps} loss={loss_sums['total_loss']/loss_count:.6f}",
                flush=True,
            )
            if global_step >= stop_after:
                break
        if global_step < sum(int(item["optimizer_steps"]) for item in phases[: phase_index + 1]):
            break
        reports.append(
            {
                "phase": phase["name"],
                "optimizer_steps": phase_step,
                "phase_audit": phase_audit,
                "mean_losses": {
                    name: value / loss_count for name, value in sorted(loss_sums.items())
                },
            }
        )
        progress = None
        del optimizer, scheduler, loader
        gc.collect()
        torch.cuda.empty_cache()
        if global_step >= stop_after:
            break

    if global_step < total_steps:
        print(
            json.dumps(
                {"status": "W29_EXACT_STOP", "optimizer_steps": global_step}
            ),
            flush=True,
        )
        return

    checkpoint_path = args.output_dir / f"checkpoint_{args.mode}_train_only.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": protocol["scope"],
            "protocol_sha256": audit["protocol"]["sha256"],
            "parent_checkpoint_sha256": identity["parent_checkpoint_sha256"],
            "model_state": trainable_state(model, activated_roles, maximum_top_count),
            "optimizer_steps": global_step,
            "seed": seed,
        },
    )
    sidecar_final = sidecar_reports[-1] if sidecar_reports else None
    checks = {
        "train_fit_only_updates": True,
        "micro_batch_one_all_phases": all(
            int(phase["micro_batch_size"]) == 1 for phase in phases
        ),
        "optimizer_budget_exact": global_step == total_steps,
        "pair_group_overlap_zero": split_audit["group_overlap_count"] == 0,
        "all_answer_modes_sampled": all(
            set(item["answer_mode_counts"]) == set(ANSWER_MODES)
            for item in sampling_audits
        ),
        "all_trainable_roles_received_gradient": all(
            role_gradient_max.get(role, 0.0) > 0 for role in activated_roles
        ),
        "all_four_expert_adapters_received_gradient": all(
            expert_gradient_max.get(str(index), 0.0) > 0 for index in range(4)
        ),
        "candidate_ranking_exercised": loss_sums["used_candidate_ranking"] > 0,
        "router_sidecar_exercised": (
            not any("router" in phase["train_roles"] for phase in phases)
            or bool(sidecar_reports)
        ),
        "minimum_expert_load": (
            sidecar_final is None
            or sidecar_final["minimum_load"]
            >= float(protocol["expert_collapse_gates"]["minimum_expert_load"])
        ),
        "maximum_expert_load": (
            sidecar_final is None
            or sidecar_final["maximum_load"]
            <= float(protocol["expert_collapse_gates"]["maximum_expert_load"])
        ),
        "normalized_entropy": (
            sidecar_final is None
            or sidecar_final["normalized_entropy"]
            >= float(protocol["expert_collapse_gates"]["minimum_normalized_entropy"])
        ),
        "retained_or_test_forwards_zero": True,
        "formal_test_forwards_zero": True,
        "formal_consumption_markers_zero": True,
    }
    passed = all(checks.values())
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS[args.mode] if passed else "W29_TRAINING_GATES_FAILED",
        "mode": args.mode,
        "artifact_audit": audit,
        "model_audit": model_audit,
        "train_monitor_split": split_audit,
        "sampling_audits": sampling_audits,
        "training": {
            "sample_exposures": sum(len(order) for order in phase_orders),
            "optimizer_steps": global_step,
            "micro_batch_size": 1,
            "accumulation_steps": 16,
            "mean_losses": {
                name: value / loss_count for name, value in sorted(loss_sums.items())
            },
            "role_gradient_max": dict(sorted(role_gradient_max.items())),
            "expert_gradient_max": dict(sorted(expert_gradient_max.items())),
            "resume_count": resume_count,
        },
        "reports": reports,
        "router_sidecar": {
            "window_count": len(sidecar_reports),
            "final": sidecar_final,
        },
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "checks": checks,
        "policy_audit": {
            "train_fit_parameter_updates_only": True,
            "train_monitor_parameter_updates": 0,
            "development_forwards": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "formal_evaluation_authorized": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
