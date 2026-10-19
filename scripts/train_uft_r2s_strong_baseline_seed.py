#!/usr/bin/env python3
"""Train one preregistered leakage-free UFT-R2-S strong-baseline seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader

from agrimoe.data import (
    ConceptVocabulary,
    VisionLanguageBatch,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.query_former import visual_anchor_alignment_loss
from scripts.evaluate_uft_r2s_c2_confirmation import semantic_scores, text_scores
from scripts.train_evaluate_uft_r2s_factor import (
    CONDITIONS,
    R2SCacheDataset,
    balanced_indices,
    load_u2_bridge,
    same_task_donors,
    shared_dense_only,
)
from scripts.train_uft_cached_seed import build_model


TASK_OUTPUT_INSTRUCTIONS = {
    "plant_identification": "Output only the English crop name. Do not add explanation or unrelated entities.",
    "disease_identification": "Start with 'Disease: <name>.' in English, then give one concise visual justification.",
    "health_assessment": "Start with exactly Healthy or Diseased in English, then give one concise visual reason.",
    "visual_description": "Answer in concise English and describe only visually supported agricultural evidence.",
    "visual_symptom_analysis": "Answer in concise English and name visible symptoms before interpretation.",
    "diagnostic_reasoning": "Answer in concise English and separate the diagnosis from its visual evidence.",
}


class StrongBaselineDataset(R2SCacheDataset):
    """Append an output contract without exposing crop or disease labels."""

    def __getitem__(self, position: int) -> VisionLanguageSample:
        sample = super().__getitem__(position)
        index = self.indices[position]
        task = self.payload["records"][index]["task"]
        return VisionLanguageSample(
            sample.stage2,
            f"{sample.question}\n{TASK_OUTPUT_INSTRUCTIONS[task]}",
            sample.answer,
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--max-optimizer-steps", type=int, default=0)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if min(args.batch_size, args.accumulation_steps, args.checkpoint_interval) <= 0:
        raise ValueError("batch, accumulation, and checkpoint interval must be positive")
    if args.max_optimizer_steps < 0:
        raise ValueError("maximum optimizer steps cannot be negative")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("strong-baseline protocol SHA-256 mismatch")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("strong-baseline cache SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if args.batch_size != int(protocol["training"]["micro_batch_size"]):
        raise ValueError("micro-batch size differs from the frozen protocol")
    if args.accumulation_steps != int(protocol["training"]["accumulation_steps"]):
        raise ValueError("gradient accumulation differs from the frozen protocol")
    if args.checkpoint_interval != int(protocol["training"]["checkpoint_interval"]):
        raise ValueError("checkpoint interval differs from the frozen protocol")
    status = protocol.get("status")
    if status not in {"SMOKE_ONLY", "FORMAL_CALIBRATION_TRAINING"}:
        raise ValueError("protocol does not authorize strong-baseline execution")
    if args.seed not in protocol["seeds"]:
        raise ValueError("seed is not preregistered")
    if status == "SMOKE_ONLY" and not args.max_optimizer_steps:
        raise ValueError("smoke protocol requires a bounded optimizer-step count")
    if status == "FORMAL_CALIBRATION_TRAINING" and args.max_optimizer_steps:
        raise ValueError("formal training cannot use a truncated optimizer-step budget")
    if args.cache_sha256 != protocol["inputs"]["cache"]["sha256"]:
        raise ValueError("cache differs from the preregistered input")
    seed_inputs = protocol["inputs"]["seed_parents"][str(args.seed)]
    locked = {
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "r6_checkpoint": args.r6_run_dir / "checkpoint_trainable.pt",
        "u2_checkpoint": args.u2_checkpoint,
    }
    for name, path in locked.items():
        observed = sha256_file(path)
        expected = seed_inputs[name]["sha256"]
        if observed != expected:
            raise ValueError(f"{name} SHA-256 mismatch: {observed} != {expected}")
    common = {
        "concept_vocabulary": args.concept_vocabulary,
        "query_config": args.query_config,
        "r5_model_config": args.r5_model_config,
    }
    for name, path in common.items():
        if sha256_file(path) != protocol["inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the preregistered input")
    for relative, expected in protocol["inputs"]["qwen_model_files"].items():
        path = args.qwen_model / relative
        if sha256_file(path) != expected:
            raise ValueError(f"Qwen model file differs from protocol: {relative}")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after protocol freeze: {relative}")
    return protocol


def epoch_plan(protocol: dict[str, Any]) -> list[dict[str, Any]]:
    plan = []
    for phase in protocol["training"]["phases"]:
        for phase_epoch in range(int(phase["epochs"])):
            plan.append({**phase, "phase_epoch": phase_epoch})
    if not plan:
        raise ValueError("training protocol contains no epochs")
    return plan


def build_strong_baseline(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    bridge, _, initialization = build_model(args, device)
    u2 = load_u2_bridge(bridge, args.u2_checkpoint)
    bridge.stage2_model.query_model.enable_r2s_repair(
        question_queries=int(protocol["architecture"]["dedicated_question_queries"]),
        visual_anchor=True,
    )
    query_model = bridge.stage2_model.query_model
    query_model.set_concept_conditioning(False)
    bridge.use_vision_boundaries = False
    bridge.to(device)
    bridge.requires_grad_(False)
    controller = bridge.moe_controller
    controller.router_locked = True
    for layer in controller.layers:
        layer.requires_grad_(False)
        layer.router.active_noise = 0.0
    return bridge, {
        "initialization": initialization,
        "u2": u2,
        "architecture": {
            "candidate": "C2",
            "vision_boundaries": False,
            "qformer_repair": True,
            "concept_conditioning": False,
            "concept_supervision": True,
            "moe_sparse_residuals_bypassed": True,
        },
    }


def potential_state(bridge: torch.nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in bridge.named_parameters()
        if name.startswith("stage2_model.")
        or name.startswith("visual_to_language.")
        or name.startswith("predicted_concept_residual.")
        or name.startswith("predicted_concept_prefix.")
        or ".lora_" in name
    }


def load_potential_state(bridge: torch.nn.Module, state: dict[str, torch.Tensor]) -> None:
    expected = set(potential_state(bridge))
    if set(state) != expected:
        raise ValueError(
            "strong-baseline state mismatch: "
            f"missing={sorted(expected - set(state))[:3]} "
            f"unexpected={sorted(set(state) - expected)[:3]}"
        )
    incompatible = bridge.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected strong-baseline tensors: {incompatible.unexpected_keys[:3]}")


def configure_trainable(
    bridge: torch.nn.Module, phase: dict[str, Any]
) -> dict[str, list[torch.nn.Parameter]]:
    bridge.requires_grad_(False)
    groups: dict[str, list[torch.nn.Parameter]] = {"bridge": [], "lora": []}
    for name, parameter in bridge.named_parameters():
        if (
            name.startswith("stage2_model.")
            or name.startswith("visual_to_language.")
            or name.startswith("predicted_concept_residual.")
            or name.startswith("predicted_concept_prefix.")
        ):
            parameter.requires_grad_(True)
            groups["bridge"].append(parameter)
        elif ".lora_" in name and bool(phase["train_lora"]):
            parameter.requires_grad_(True)
            groups["lora"].append(parameter)
    if not groups["bridge"] or (phase["train_lora"] and not groups["lora"]):
        raise RuntimeError("strong-baseline phase exposes an empty optimizer group")
    return groups


def ordered_train_indices(
    payload: dict[str, Any], protocol: dict[str, Any], seed: int, epoch: int
) -> list[int]:
    per_group = int(protocol["training"]["samples_per_dataset_task"])
    if protocol["status"] == "SMOKE_ONLY":
        per_group = int(protocol["training"]["smoke_samples_per_dataset_task"])
    indices = balanced_indices(payload, "train", per_group)
    generator = torch.Generator().manual_seed(seed + epoch * 10_003)
    order = torch.randperm(len(indices), generator=generator).tolist()
    return [indices[position] for position in order]


def entity_sample_weights(
    payload: dict[str, Any], indices: list[int], protocol: dict[str, Any]
) -> dict[str, float]:
    power = float(protocol["training"]["entity_balance_power"])
    maximum = float(protocol["training"]["maximum_entity_weight"])
    counts: dict[str, Counter[str]] = {
        "plant_identification": Counter(),
        "disease_identification": Counter(),
    }
    for index in indices:
        record = payload["records"][index]
        if record["task"] == "plant_identification" and record["crop"] not in {"", "unknown", "nan"}:
            counts["plant_identification"][record["crop"]] += 1
        if record["task"] == "disease_identification" and record["disease"] not in {"", "unknown", "nan"}:
            counts["disease_identification"][record["disease"]] += 1
    raw: dict[str, float] = {}
    for index in indices:
        record = payload["records"][index]
        label = None
        if record["task"] == "plant_identification":
            label = record["crop"]
        elif record["task"] == "disease_identification":
            label = record["disease"]
        weight = 1.0
        if label and label not in {"", "unknown", "nan"}:
            group = counts[record["task"]]
            weight = min((max(group.values()) / group[label]) ** power, maximum)
        raw[record["sample_id"]] = float(weight)
    mean_weight = float(np.mean(list(raw.values())))
    return {sample_id: weight / mean_weight for sample_id, weight in raw.items()}


def entity_generation_sample_weights(
    payload: dict[str, Any], indices: list[int], protocol: dict[str, Any]
) -> dict[str, float]:
    """Balance auxiliary entity generation across every task, not only ID rows."""

    power = float(protocol["training"]["entity_balance_power"])
    maximum = float(protocol["training"]["maximum_entity_weight"])
    counts = {
        "crop": Counter(
            payload["records"][index]["crop"]
            for index in indices
            if payload["records"][index]["crop"] not in {"", "unknown", "nan"}
        ),
        "disease": Counter(
            payload["records"][index]["disease"]
            for index in indices
            if payload["records"][index]["disease"] not in {"", "unknown", "nan"}
        ),
    }
    raw = {}
    for index in indices:
        record = payload["records"][index]
        category_weights = []
        for category in ("crop", "disease"):
            label = record[category]
            if label in {"", "unknown", "nan"}:
                continue
            category_counts = counts[category]
            category_weights.append(
                min(
                    (max(category_counts.values()) / category_counts[label]) ** power,
                    maximum,
                )
            )
        raw[record["sample_id"]] = float(np.mean(category_weights or [1.0]))
    mean_weight = float(np.mean(list(raw.values())))
    return {sample_id: weight / mean_weight for sample_id, weight in raw.items()}


def entity_generation_answer(record: dict[str, Any]) -> str:
    """Build an auxiliary target; labels remain decoder targets and never prompt inputs."""

    crop = record["crop"] if record["crop"] not in {"", "nan"} else "unknown"
    disease = (
        record["disease"] if record["disease"] not in {"", "nan"} else "unknown"
    )
    return (
        f"Crop: {crop.replace('_', ' ')}. "
        f"Disease: {disease.replace('_', ' ')}."
    )


def category_slices(vocabulary: ConceptVocabulary) -> dict[str, slice]:
    offsets: dict[str, slice] = {}
    start = 0
    for category, terms in vocabulary.categories.items():
        offsets[category] = slice(start, start + len(terms))
        start += len(terms)
    return offsets


def category_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    observed: torch.Tensor,
    category_slice: slice,
    sample_weights: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    category_targets = targets[:, category_slice]
    category_observed = observed[:, category_slice]
    valid = category_observed.any(dim=1) & category_targets.sum(dim=1).eq(1)
    if not valid.any():
        zero = logits.sum() * 0.0
        return zero, zero.detach()
    selected_logits = logits[valid, category_slice].float()
    selected_targets = category_targets[valid].argmax(dim=1)
    losses = functional.cross_entropy(
        selected_logits,
        selected_targets,
        reduction="none",
    )
    selected_weights = sample_weights[valid].float()
    loss = (losses * selected_weights).sum() / selected_weights.sum().clamp_min(1e-6)
    accuracy = (selected_logits.argmax(dim=1) == selected_targets).float().mean()
    return loss, accuracy.detach()


def save_resume(
    path: Path,
    bridge: torch.nn.Module,
    *,
    epoch: int,
    next_batch_index: int,
    optimizer_state: dict[str, Any] | None,
    scheduler_state: dict[str, Any] | None,
    optimizer_step_in_epoch: int,
    optimizer_phase: str,
    optimizer_step_in_phase: int,
    global_optimizer_step: int,
    losses: list[dict[str, float]],
    epoch_reports: list[dict[str, Any]],
    best: dict[str, Any] | None,
) -> None:
    atomic_torch_save(
        path,
        {
            "format_version": 1,
            "model_state": potential_state(bridge),
            "epoch": epoch,
            "next_batch_index": next_batch_index,
            "optimizer": optimizer_state,
            "scheduler": scheduler_state,
            "optimizer_step_in_epoch": optimizer_step_in_epoch,
            "optimizer_phase": optimizer_phase,
            "optimizer_step_in_phase": optimizer_step_in_phase,
            "global_optimizer_step": global_optimizer_step,
            "losses": losses,
            "epoch_reports": epoch_reports,
            "best": best,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
        },
    )


def evaluate_condition(
    bridge: torch.nn.Module,
    payload: dict[str, Any],
    indices: list[int],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    *,
    condition: str,
    batch_size: int,
    max_new_tokens: int,
    donors: dict[int, int] | None = None,
) -> dict[str, Any]:
    dataset = StrongBaselineDataset(
        payload,
        indices,
        visual_donors=donors if condition == "same_task_shuffled" else None,
        condition=condition,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    rows = []
    entity_counts = {
        name: {"sample_count": 0, "top1_correct": 0, "top5_correct": 0}
        for name in ("crop", "disease")
    }
    slices = category_slices(vocabulary)
    bridge.eval()
    with torch.no_grad():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
                output = bridge(batch)
            concept_logits = output["stage2_output"]["predictions"][
                "concept_logits"
            ].float()
            for name, category_slice in slices.items():
                if name not in entity_counts:
                    continue
                targets = batch.stage2.concept_targets[:, category_slice]
                observed = batch.stage2.concept_mask[:, category_slice]
                valid = observed.any(dim=1) & targets.sum(dim=1).eq(1)
                if not valid.any():
                    continue
                selected_logits = concept_logits[valid, category_slice]
                selected_targets = targets[valid].argmax(dim=1)
                top_k = min(5, selected_logits.shape[1])
                entity_counts[name]["sample_count"] += int(valid.sum())
                entity_counts[name]["top1_correct"] += int(
                    (selected_logits.argmax(dim=1) == selected_targets).sum()
                )
                entity_counts[name]["top5_correct"] += int(
                    (
                        selected_logits.topk(top_k, dim=1).indices
                        == selected_targets[:, None]
                    )
                    .any(dim=1)
                    .sum()
                )
            with shared_dense_only(bridge):
                generated = bridge.generate(batch, max_new_tokens=max_new_tokens)
            losses = output["per_sample_language_loss"].float().cpu().tolist()
            for index, prediction, reference, loss in zip(
                indices[batch_index * batch_size : batch_index * batch_size + len(generated)],
                generated,
                batch.answers,
                losses,
            ):
                record = payload["records"][index]
                rows.append(
                    {
                        "sample_id": record["sample_id"],
                        "dataset": record["dataset"],
                        "task": record["task"],
                        "crop": record["crop"],
                        "disease": record["disease"],
                        "prediction": prediction,
                        "reference": reference,
                        "language_loss": float(loss),
                    }
                )
            if (batch_index + 1) % 25 == 0:
                print(
                    f"evaluation condition={condition} batches={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
    per_task = {}
    for task in sorted({row["task"] for row in rows}):
        selected = [row for row in rows if row["task"] == task]
        per_task[task] = {
            "sample_count": len(selected),
            "mean_language_loss": float(np.mean([row["language_loss"] for row in selected])),
            **text_scores(
                [row["prediction"] for row in selected],
                [row["reference"] for row in selected],
            ),
        }
    aggregate = text_scores(
        [row["prediction"] for row in rows],
        [row["reference"] for row in rows],
    )
    entity_classification = {}
    for name, counts in entity_counts.items():
        sample_count = counts["sample_count"]
        entity_classification[name] = {
            "sample_count": sample_count,
            "top1_accuracy": counts["top1_correct"] / max(sample_count, 1),
            "top5_accuracy": counts["top5_correct"] / max(sample_count, 1),
        }
    return {
        "sample_count": len(rows),
        "mean_language_loss": float(np.mean([row["language_loss"] for row in rows])),
        **aggregate,
        "macro_task_token_f1": float(np.mean([item["token_f1"] for item in per_task.values()])),
        "macro_task_rouge_l": float(np.mean([item["rouge_l"] for item in per_task.values()])),
        "semantic_diagnostics": semantic_scores(rows),
        "entity_classification": entity_classification,
        "per_task": per_task,
        "predictions": rows,
    }


def save_epoch_checkpoint(
    bridge: torch.nn.Module,
    path: Path,
    seed: int,
    epoch: int,
    report: dict[str, Any],
) -> dict[str, Any]:
    atomic_torch_save(
        path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S leakage-free strong baseline",
            "seed": seed,
            "epoch": epoch,
            "model_state": potential_state(bridge),
            "report": report,
        },
    )
    return {
        "path": str(path.resolve()),
        "sha256": sha256_file(path),
        "tensor_count": len(potential_state(bridge)),
    }


def train_epoch(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    payload: dict[str, Any],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    *,
    epoch: int,
    phase: dict[str, Any],
    resume_state: dict[str, Any] | None,
    epoch_reports: list[dict[str, Any]],
    best: dict[str, Any] | None,
    global_optimizer_step: int,
    optimizer_state: dict[str, Any] | None,
    scheduler_state: dict[str, Any] | None,
    optimizer_step_in_phase: int,
) -> tuple[
    dict[str, Any],
    int,
    dict[str, Any],
    dict[str, Any],
    int,
]:
    indices = ordered_train_indices(payload, protocol, args.seed, epoch)
    weights = entity_sample_weights(payload, indices, protocol)
    entity_generation_enabled = bool(phase.get("entity_generation", False))
    entity_generation_weight = float(
        protocol["training"].get("entity_generation_weight", 0.0)
    )
    entity_weights = (
        entity_generation_sample_weights(payload, indices, protocol)
        if entity_generation_enabled
        else {}
    )
    records_by_id = {
        payload["records"][index]["sample_id"]: payload["records"][index]
        for index in indices
    }
    loader = DataLoader(
        StrongBaselineDataset(payload, indices),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
        # Isolate DataLoader iterator seeding from the global RNG used by dropout.
        generator=torch.Generator().manual_seed(args.seed + epoch * 10_003),
    )
    groups = configure_trainable(bridge, phase)
    optimizer_groups = [
        {
            "params": groups["bridge"],
            "lr": float(phase["bridge_learning_rate"]),
            "name": "bridge",
        }
    ]
    if groups["lora"]:
        optimizer_groups.append(
            {
                "params": groups["lora"],
                "lr": float(phase["lora_learning_rate"]),
                "name": "lora",
            }
        )
    optimizer = torch.optim.AdamW(
        optimizer_groups,
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    steps_per_epoch = math.ceil(len(loader) / args.accumulation_steps)
    total_phase_steps = (
        args.max_optimizer_steps
        if args.max_optimizer_steps
        else steps_per_epoch * int(phase["epochs"])
    )
    warmup = max(
        1,
        math.ceil(total_phase_steps * float(protocol["training"]["warmup_ratio"])),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup
        if step < warmup
        else 0.5
        * (
            1
            + math.cos(
                math.pi
                * min(
                    (step - warmup) / max(total_phase_steps - warmup, 1),
                    1,
                )
            )
        ),
    )
    start_batch = 0
    optimizer_step = 0
    losses: list[dict[str, float]] = []
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
        if scheduler_state is None:
            raise ValueError("optimizer state requires scheduler state")
        scheduler.load_state_dict(scheduler_state)
    if resume_state is not None and int(resume_state["epoch"]) == epoch:
        start_batch = int(resume_state["next_batch_index"])
        optimizer_step = int(resume_state["optimizer_step_in_epoch"])
        losses = list(resume_state["losses"])
    slices = category_slices(vocabulary)
    alignment_weight = float(protocol["training"]["alignment_loss_weight"])
    crop_weight = float(protocol["training"]["crop_classification_weight"])
    disease_weight = float(protocol["training"]["disease_classification_weight"])
    latest = args.output_dir / "checkpoint_resume_latest.pt"
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        if batch_index < start_batch:
            continue
        raw_sample_ids = [sample_id.removeprefix("matched:") for sample_id in batch.stage2.sample_ids]
        sample_weights = torch.tensor(
            [weights[sample_id] for sample_id in raw_sample_ids],
            dtype=torch.float32,
            device=device,
        )
        batch = batch.to(device)
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            output = bridge(batch)
            predictions = output["stage2_output"]["predictions"]
            language_loss = (
                output["per_sample_language_loss"] * sample_weights
            ).sum() / sample_weights.sum().clamp_min(1e-6)
            alignment_loss = visual_anchor_alignment_loss(
                predictions["pooled_query"],
                predictions["visual_anchor"],
                batch.stage2.pair_ids,
            )
            crop_loss, crop_accuracy = category_cross_entropy(
                predictions["concept_logits"],
                batch.stage2.concept_targets,
                batch.stage2.concept_mask,
                slices["crop"],
                sample_weights,
            )
            disease_loss, disease_accuracy = category_cross_entropy(
                predictions["concept_logits"],
                batch.stage2.concept_targets,
                batch.stage2.concept_mask,
                slices["disease"],
                sample_weights,
            )
            total_loss = (
                language_loss
                + bridge.auxiliary_weight * output["stage2_loss"]
                + alignment_weight * alignment_loss
                + crop_weight * crop_loss
                + disease_weight * disease_loss
            )
            (total_loss / args.accumulation_steps).backward()
        entity_language_loss = total_loss.detach() * 0.0
        if entity_generation_enabled:
            # A second decoder-only objective teaches exact entity emission while reusing
            # the same image and never placing crop/disease truth in the model prompt.
            auxiliary_answers = tuple(
                entity_generation_answer(records_by_id[sample_id])
                for sample_id in raw_sample_ids
            )
            auxiliary_batch = VisionLanguageBatch(
                batch.stage2,
                tuple(
                    "Identify the crop and disease from the visual evidence. "
                    "Use exactly: Crop: <name>. Disease: <name>."
                    for _ in raw_sample_ids
                ),
                auxiliary_answers,
            )
            auxiliary_weights = torch.tensor(
                [entity_weights[sample_id] for sample_id in raw_sample_ids],
                dtype=torch.float32,
                device=device,
            )
            with shared_dense_only(bridge), torch.autocast(
                "cuda", dtype=torch.bfloat16
            ):
                auxiliary_output = bridge(auxiliary_batch)
                entity_language_loss = (
                    auxiliary_output["per_sample_language_loss"] * auxiliary_weights
                ).sum() / auxiliary_weights.sum().clamp_min(1e-6)
                (
                    entity_generation_weight
                    * entity_language_loss
                    / args.accumulation_steps
                ).backward()
        losses.append(
            {
                "total": float(
                    (
                        total_loss.detach()
                        + entity_generation_weight * entity_language_loss.detach()
                    )
                    .float()
                    .cpu()
                ),
                "language": float(language_loss.detach().float().cpu()),
                "entity_language": float(
                    entity_language_loss.detach().float().cpu()
                ),
                "stage2": float(output["stage2_loss"].detach().float().cpu()),
                "alignment": float(alignment_loss.detach().float().cpu()),
                "crop_ce": float(crop_loss.detach().float().cpu()),
                "disease_ce": float(disease_loss.detach().float().cpu()),
                "crop_accuracy": float(crop_accuracy.float().cpu()),
                "disease_accuracy": float(disease_accuracy.float().cpu()),
            }
        )
        end_accumulation = (batch_index + 1) % args.accumulation_steps == 0
        end_loader = batch_index + 1 == len(loader)
        if end_accumulation or end_loader:
            trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
            torch.nn.utils.clip_grad_norm_(
                trainable, float(protocol["training"]["max_grad_norm"])
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1
            optimizer_step_in_phase += 1
            global_optimizer_step += 1
            if optimizer_step % args.checkpoint_interval == 0:
                save_resume(
                    latest,
                    bridge,
                    epoch=epoch,
                    next_batch_index=batch_index + 1,
                    optimizer_state=optimizer.state_dict(),
                    scheduler_state=scheduler.state_dict(),
                    optimizer_step_in_epoch=optimizer_step,
                    optimizer_phase=phase["name"],
                    optimizer_step_in_phase=optimizer_step_in_phase,
                    global_optimizer_step=global_optimizer_step,
                    losses=losses,
                    epoch_reports=epoch_reports,
                    best=best,
                )
                recent = losses[-min(len(losses), 100) :]
                print(
                    f"seed={args.seed} epoch={epoch} phase={phase['name']} "
                    f"step={optimizer_step}/{steps_per_epoch} "
                    f"phase_step={optimizer_step_in_phase}/{total_phase_steps} "
                    f"loss={np.mean([item['total'] for item in recent]):.6f} "
                    f"language={np.mean([item['language'] for item in recent]):.6f}",
                    flush=True,
                )
            if args.max_optimizer_steps and optimizer_step >= args.max_optimizer_steps:
                break
    return {
        "phase": phase["name"],
        "epoch": epoch,
        "samples": len(indices),
        "sample_order_sha256": hashlib.sha256(
            "\n".join(payload["records"][index]["sample_id"] for index in indices).encode()
        ).hexdigest(),
        "optimizer_steps": optimizer_step,
        "optimizer_step_in_phase": optimizer_step_in_phase,
        "total_optimizer_steps_in_phase": total_phase_steps,
        "global_optimizer_step": global_optimizer_step,
        "trainable_parameters": {
            name: sum(parameter.numel() for parameter in parameters)
            for name, parameters in groups.items()
        },
        "mean_losses": {
            name: float(np.mean([item[name] for item in losses]))
            for name in losses[0]
        },
        "finite": bool(
            np.isfinite([[item[name] for name in item] for item in losses]).all()
        ),
    }, global_optimizer_step, optimizer.state_dict(), scheduler.state_dict(), optimizer_step_in_phase


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite strong-baseline run: {args.output_dir}")
    protocol = load_protocol(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)
    payload = load_private_mmap_cache(args.cache)
    if payload.get("protocol_sha256") != protocol["inputs"]["cache_build_protocol_sha256"]:
        raise ValueError("cache provenance differs from the strong-baseline protocol")
    device = torch.device("cuda")
    bridge, model_audit = build_strong_baseline(args, protocol, device)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    resume_state = None
    epoch_reports: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    global_optimizer_step = 0
    optimizer_state = None
    scheduler_state = None
    optimizer_phase = None
    optimizer_step_in_phase = 0
    start_epoch = 0
    if args.resume is not None:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_potential_state(bridge, resume_state["model_state"])
        start_epoch = int(resume_state["epoch"])
        epoch_reports = list(resume_state["epoch_reports"])
        best = resume_state["best"]
        global_optimizer_step = int(resume_state["global_optimizer_step"])
        optimizer_phase = str(resume_state["optimizer_phase"])
        optimizer_step_in_phase = int(resume_state["optimizer_step_in_phase"])
        optimizer_state = resume_state["optimizer"]
        scheduler_state = resume_state["scheduler"]
        torch.set_rng_state(resume_state["torch_rng_state"])
        torch.cuda.set_rng_state_all(resume_state["cuda_rng_state"])
    calibration_indices = list(payload["partitions"]["calibration"])
    if protocol["status"] == "SMOKE_ONLY":
        grouped: dict[str, list[int]] = defaultdict(list)
        for index in calibration_indices:
            grouped[payload["records"][index]["task"]].append(index)
        calibration_indices = [
            index
            for task in sorted(grouped)
            for index in sorted(grouped[task], key=lambda item: payload["records"][item]["sample_id"])[
                : int(protocol["evaluation"]["smoke_samples_per_task"])
            ]
        ]
    plan = epoch_plan(protocol)
    for epoch in range(start_epoch, len(plan)):
        phase = plan[epoch]
        if optimizer_phase != phase["name"]:
            optimizer_state = None
            scheduler_state = None
            optimizer_step_in_phase = 0
            optimizer_phase = phase["name"]
        (
            train_report,
            global_optimizer_step,
            optimizer_state,
            scheduler_state,
            optimizer_step_in_phase,
        ) = train_epoch(
            args,
            protocol,
            payload,
            bridge,
            vocabulary,
            device,
            epoch=epoch,
            phase=phase,
            resume_state=resume_state,
            epoch_reports=epoch_reports,
            best=best,
            global_optimizer_step=global_optimizer_step,
            optimizer_state=optimizer_state,
            scheduler_state=scheduler_state,
            optimizer_step_in_phase=optimizer_step_in_phase,
        )
        resume_state = None
        calibration = evaluate_condition(
            bridge,
            payload,
            calibration_indices,
            vocabulary,
            device,
            condition="matched",
            batch_size=args.batch_size,
            max_new_tokens=int(protocol["evaluation"]["max_new_tokens"]),
        )
        report = {"training": train_report, "calibration": calibration}
        checkpoint = save_epoch_checkpoint(
            bridge,
            args.output_dir / f"checkpoint_epoch_{epoch:02d}.pt",
            args.seed,
            epoch,
            report,
        )
        report["checkpoint"] = checkpoint
        epoch_reports.append(report)
        candidate = {
            "epoch": epoch,
            "macro_task_token_f1": calibration["macro_task_token_f1"],
            "mean_language_loss": calibration["mean_language_loss"],
            "checkpoint": checkpoint,
        }
        if best is None or (
            -candidate["macro_task_token_f1"],
            candidate["mean_language_loss"],
            candidate["epoch"],
        ) < (
            -best["macro_task_token_f1"],
            best["mean_language_loss"],
            best["epoch"],
        ):
            best = candidate
        atomic_write_json(
            args.output_dir / "progress.json",
            {
                "seed": args.seed,
                "model": model_audit,
                "epochs": epoch_reports,
                "best": best,
                "formal_test_or_holdout_forwards": 0,
            },
        )
        save_resume(
            args.output_dir / "checkpoint_resume_latest.pt",
            bridge,
            epoch=epoch + 1,
            next_batch_index=0,
            optimizer_state=optimizer_state,
            scheduler_state=scheduler_state,
            optimizer_step_in_epoch=0,
            optimizer_phase=optimizer_phase,
            optimizer_step_in_phase=optimizer_step_in_phase,
            global_optimizer_step=global_optimizer_step,
            losses=[],
            epoch_reports=epoch_reports,
            best=best,
        )
        if args.max_optimizer_steps:
            break
    if best is None:
        raise RuntimeError("strong-baseline training produced no selectable checkpoint")
    selected_payload = torch.load(best["checkpoint"]["path"], map_location="cpu", weights_only=False)
    load_potential_state(bridge, selected_payload["model_state"])
    donors = same_task_donors(payload, calibration_indices)
    interventions = {}
    matched = next(
        report["calibration"] for report in epoch_reports if report["training"]["epoch"] == best["epoch"]
    )
    for condition in CONDITIONS[1:]:
        evaluated = evaluate_condition(
            bridge,
            payload,
            calibration_indices,
            vocabulary,
            device,
            condition=condition,
            batch_size=args.batch_size,
            max_new_tokens=int(protocol["evaluation"]["max_new_tokens"]),
            donors=donors,
        )
        evaluated["delta_vs_matched"] = {
            "language_loss_increase": evaluated["mean_language_loss"] - matched["mean_language_loss"],
            "token_f1_drop": matched["token_f1"] - evaluated["token_f1"],
            "rouge_l_drop": matched["rouge_l"] - evaluated["rouge_l"],
        }
        interventions[condition] = evaluated
    thresholds = protocol["acceptance"]
    shuffled = interventions["same_task_shuffled"]["delta_vs_matched"]
    question = interventions["question_only"]["delta_vs_matched"]
    checks = {
        "minimum_macro_task_token_f1": matched["macro_task_token_f1"]
        >= float(thresholds["minimum_macro_task_token_f1"]),
        "minimum_plant_label_mention": matched["semantic_diagnostics"]["plant_expected_label_mention_rate"]
        >= float(thresholds["minimum_plant_label_mention_rate"]),
        "minimum_disease_label_mention": matched["semantic_diagnostics"]["disease_expected_label_mention_rate"]
        >= float(thresholds["minimum_disease_label_mention_rate"]),
        "same_task_shuffled_visual_causality": shuffled["language_loss_increase"]
        >= float(thresholds["minimum_wrong_image_loss_increase"])
        or shuffled["token_f1_drop"] >= float(thresholds["minimum_wrong_image_token_f1_drop"]),
        "question_only_visual_causality": question["language_loss_increase"]
        >= float(thresholds["minimum_question_only_loss_increase"])
        or question["token_f1_drop"] >= float(thresholds["minimum_question_only_token_f1_drop"]),
    }
    summary = {
        "format_version": 1,
        "scope": "UFT-R2-S leakage-free strong baseline",
        "status": "CALIBRATION_ACCEPTED" if all(checks.values()) else "CALIBRATION_NOT_ACCEPTED",
        "seed": args.seed,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "cache": {"path": str(args.cache.resolve()), "sha256": args.cache_sha256},
        "model": model_audit,
        "epochs": epoch_reports,
        "selected": best,
        "selected_matched_calibration": matched,
        "selected_interventions": interventions,
        "acceptance": {"checks": checks, "passed": all(checks.values())},
        "policy": {
            "concept_labels_used_as_query_input": False,
            "concept_labels_used_as_auxiliary_targets": True,
            "dofa_parameter_updates": 0,
            "moe_parameter_updates": 0,
            "formal_test_or_holdout_forwards": 0,
            "zero_shot_evaluation_authorized": False,
        },
    }
    atomic_write_json(args.output_dir / "summary.json", summary)
    print(
        json.dumps(
            {
                "status": summary["status"],
                "seed": args.seed,
                "selected": best,
                "matched": {
                    key: value
                    for key, value in matched.items()
                    if key not in {"predictions", "per_task"}
                },
                "checks": checks,
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
