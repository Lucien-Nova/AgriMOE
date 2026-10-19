#!/usr/bin/env python3
"""Tune W21 on expanded safe Train with tail weights and two visual negatives."""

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

from agrimoe.data import ConceptVocabulary, VisionLanguageBatch, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.query_former import visual_anchor_alignment_loss
from scripts.diagnose_uft_r2s_w21l_domain_train_causality import (
    CONDITIONS,
    build_model,
    evaluate_condition,
    grouped_reports,
    joined_rows,
    metric_report,
)
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import same_task_donors, shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    category_cross_entropy,
    category_slices,
    configure_trainable,
    entity_generation_answer,
    load_potential_state,
    potential_state,
)


EXPECTED_STATUS = "W22E_RARE_ENTITY_DUAL_NEGATIVE_TRAINING_PREREGISTERED"
WEAK_TASKS = ("diagnostic_reasoning", "visual_symptom_analysis")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify all immutable inputs before the first Train-source forward."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22E protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22E")
    output_key = "smoke_output_dir" if args.mode == "smoke" else "formal_output_dir"
    expected_output = resolve_workspace_path(protocol["execution"][output_key])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22E output directory differs from the preregistration")
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite W22E output: {args.output_dir}")
    if args.resume is not None and not args.resume.is_file():
        raise FileNotFoundError(f"W22E resume checkpoint is missing: {args.resume}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"W22E parent status differs: {name}")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_inputs[name] = verify_file(
            resolve_workspace_path(specification["path"]),
            specification["sha256"],
            name,
        )
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    runtime_inputs["qwen_model"] = {
        relative: verify_file(qwen_root / relative, expected, f"Qwen {relative}")
        for relative, expected in qwen["files"].items()
    }

    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation[relative] = verify_file(path, expected, relative)
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def validate_cache(payload: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    """Prove the exact 8,400/600 Train-source boundary."""

    train_indices = list(payload["partitions"]["train"])
    validation_indices = list(payload["partitions"]["internal_validation"])
    train_records = [payload["records"][index] for index in train_indices]
    validation_records = [payload["records"][index] for index in validation_indices]
    train_dataset_counts = Counter(record["dataset"] for record in train_records)
    train_task_counts = Counter(record["task"] for record in train_records)
    validation_task_counts = Counter(record["task"] for record in validation_records)
    train_images = {record["image_sha256"] for record in train_records}
    validation_images = {record["image_sha256"] for record in validation_records}
    checks = {
        "training_record_count": len(train_indices) == int(protocol["data"]["training_records"]),
        "training_dataset_counts": train_dataset_counts
        == Counter(protocol["data"]["training_dataset_counts"]),
        "training_task_counts": len(train_task_counts) == 6
        and all(
            count == int(protocol["data"]["training_records_per_task"])
            for count in train_task_counts.values()
        ),
        "internal_validation_record_count": len(validation_indices)
        == int(protocol["data"]["internal_validation_records"]),
        "internal_validation_task_counts": len(validation_task_counts) == 6
        and all(
            count == int(protocol["data"]["internal_validation_records_per_task"])
            for count in validation_task_counts.values()
        ),
        "train_internal_content_disjoint": not (train_images & validation_images),
    }
    if not all(checks.values()):
        raise RuntimeError(f"W22E cache boundary failed: {checks}")
    return {
        "checks": checks,
        "training_dataset_counts": dict(sorted(train_dataset_counts.items())),
        "training_task_counts": dict(sorted(train_task_counts.items())),
        "internal_validation_task_counts": dict(sorted(validation_task_counts.items())),
    }


def balanced_smoke_indices(
    payload: dict[str, Any], indices: list[int], records_per_cell: int
) -> list[int]:
    """Select a deterministic dataset-task balanced Smoke subset."""

    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for index in indices:
        record = payload["records"][index]
        grouped[(record["dataset"], record["task"])].append(index)
    selected = []
    for cell in sorted(grouped):
        if len(grouped[cell]) < records_per_cell:
            raise ValueError(f"W22E Smoke lacks records for {cell}")
        selected.extend(grouped[cell][:records_per_cell])
    return selected


def ordered_training_indices(
    payload: dict[str, Any], protocol: dict[str, Any], epoch: int, mode: str
) -> list[int]:
    """Shuffle only the authorized Train partition with a reproducible epoch seed."""

    indices = list(payload["partitions"]["train"])
    if mode == "smoke":
        indices = balanced_smoke_indices(
            payload,
            indices,
            int(protocol["training"]["smoke_records_per_dataset_task"]),
        )
    seed = int(protocol["training"]["seed"])
    generator = torch.Generator().manual_seed(seed + epoch * 10_003)
    order = torch.randperm(len(indices), generator=generator).tolist()
    return [indices[position] for position in order]


def reference_entity_counts(payload: dict[str, Any]) -> Counter[tuple[str, str]]:
    """Recover W21's original 500-per-task Plant reference slice."""

    plant_train = [
        index
        for index in payload["partitions"]["train"]
        if payload["records"][index]["dataset"] == "PlantExpertVQA-R2"
    ]
    reference = [payload["records"][index] for index in plant_train[:3000]]
    if len(reference) != 3000:
        raise ValueError("W22E cannot recover the W21 Plant reference slice")
    return Counter((record["crop"], record["disease"]) for record in reference)


def sample_weight_map(
    payload: dict[str, Any], indices: list[int], protocol: dict[str, Any]
) -> tuple[dict[str, float], dict[str, Any]]:
    """Apply only the preregistered Train-metadata weighting rule."""

    entity_counts = reference_entity_counts(payload)
    cutoff = int(protocol["weighting"]["rare_entity_cutoff_inclusive"])
    rare_multiplier = float(protocol["weighting"]["rare_entity_multiplier"])
    weak_multiplier = float(protocol["weighting"]["weak_task_multiplier"])
    maximum = float(protocol["weighting"]["maximum_combined_sample_weight"])
    weights: dict[str, float] = {}
    rare_count = 0
    weak_count = 0
    combined_count = 0
    for index in indices:
        record = payload["records"][index]
        weight = 1.0
        rare = (
            record["dataset"] == "PlantExpertVQA-R2"
            and entity_counts[(record["crop"], record["disease"])] <= cutoff
        )
        weak = record["task"] in set(protocol["weighting"]["weak_tasks"])
        if rare:
            weight *= rare_multiplier
            rare_count += 1
        if weak:
            weight *= weak_multiplier
            weak_count += 1
        if rare and weak:
            combined_count += 1
        weights[record["sample_id"]] = min(weight, maximum)
    values = np.asarray(list(weights.values()), dtype=np.float64)
    return weights, {
        "record_count": len(weights),
        "rare_entity_records": rare_count,
        "weak_task_records": weak_count,
        "rare_and_weak_records": combined_count,
        "minimum_weight": float(values.min()),
        "mean_weight": float(values.mean()),
        "maximum_weight": float(values.max()),
    }


def weighted_margin_loss(
    matched: torch.Tensor,
    negative: torch.Tensor,
    weights: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Push matched evidence below a detached negative without degrading the control."""

    if matched.shape != negative.shape or matched.shape != weights.shape:
        raise ValueError("W22E paired losses and weights must have shape [B]")
    violations = functional.relu(matched.float() - negative.detach().float() + margin)
    return (violations * weights.float()).sum() / weights.sum().clamp_min(1e-6)


def save_resume(
    path: Path,
    bridge: torch.nn.Module,
    *,
    epoch: int,
    next_batch_index: int,
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    optimizer_step: int,
    global_optimizer_step: int,
    phase_name: str,
    phase_step: int,
    losses: list[dict[str, float]],
    epoch_reports: list[dict[str, Any]],
    validation_reports: list[dict[str, Any]],
    best: dict[str, Any] | None,
) -> None:
    """Persist enough state for exact batch-level continuation."""

    atomic_torch_save(
        path,
        {
            "format_version": 1,
            "model_state": potential_state(bridge),
            "epoch": epoch,
            "next_batch_index": next_batch_index,
            "optimizer": None if optimizer is None else optimizer.state_dict(),
            "scheduler": None if scheduler is None else scheduler.state_dict(),
            "optimizer_step": optimizer_step,
            "global_optimizer_step": global_optimizer_step,
            "phase_name": phase_name,
            "phase_step": phase_step,
            "losses": losses,
            "epoch_reports": epoch_reports,
            "validation_reports": validation_reports,
            "best": best,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
        },
    )


def build_loaders(
    payload: dict[str, Any],
    indices: list[int],
    vocabulary: ConceptVocabulary,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[int, int]]:
    """Create aligned matched, zero-image, and same-task wrong-image streams."""

    donors = same_task_donors(payload, indices)
    distinct = all(
        payload["records"][index]["image_sha256"]
        != payload["records"][donor]["image_sha256"]
        for index, donor in donors.items()
    )
    if not distinct:
        raise ValueError("W22E wrong-image donor retained matched image content")
    collator = VisionLanguageCollator(vocabulary)

    def loader(dataset: StrongBaselineDataset) -> DataLoader:
        return DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=collator,
        )

    matched = loader(StrongBaselineDataset(payload, indices, condition="matched"))
    question_only = loader(
        StrongBaselineDataset(payload, indices, condition="question_only")
    )
    wrong_image = loader(
        StrongBaselineDataset(
            payload,
            indices,
            visual_donors=donors,
            condition="same_task_shuffled",
        )
    )
    return matched, question_only, wrong_image, donors


def raw_ids(batch: VisionLanguageBatch) -> list[str]:
    """Remove only the intervention prefix from aligned cached identities."""

    return [sample_id.split(":", 1)[1] for sample_id in batch.stage2.sample_ids]


def train_epoch(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    output_dir: Path,
    *,
    epoch: int,
    phase: dict[str, Any],
    mode: str,
    resume_state: dict[str, Any] | None,
    epoch_reports: list[dict[str, Any]],
    validation_reports: list[dict[str, Any]],
    best: dict[str, Any] | None,
    global_optimizer_step: int,
    phase_step: int,
) -> tuple[dict[str, Any], int, int, bool]:
    """Run one dual-negative epoch and checkpoint every fixed optimizer interval."""

    indices = ordered_training_indices(payload, protocol, epoch, mode)
    batch_size = int(protocol["training"]["micro_batch_size"])
    accumulation = int(protocol["training"]["accumulation_steps"])
    matched_loader, question_loader, wrong_loader, _ = build_loaders(
        payload, indices, vocabulary, batch_size
    )
    weights, weight_audit = sample_weight_map(payload, indices, protocol)
    records_by_id = {record["sample_id"]: record for record in payload["records"]}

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
    steps_per_epoch = math.ceil(len(matched_loader) / accumulation)
    total_phase_steps = steps_per_epoch * int(phase["epochs"])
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
    if resume_state is not None and int(resume_state["epoch"]) == epoch:
        if resume_state["optimizer"] is None or resume_state["scheduler"] is None:
            raise ValueError("W22E in-epoch resume lacks optimizer state")
        optimizer.load_state_dict(resume_state["optimizer"])
        scheduler.load_state_dict(resume_state["scheduler"])
        start_batch = int(resume_state["next_batch_index"])
        optimizer_step = int(resume_state["optimizer_step"])
        phase_step = int(resume_state["phase_step"])
        losses = list(resume_state["losses"])

    training = protocol["training"]
    slices = category_slices(vocabulary)
    margin = float(training["visual_utility_margin"])
    maximum_smoke_steps = int(training["smoke_optimizer_steps"]) if mode == "smoke" else 0
    checkpoint_interval = int(training["checkpoint_interval"])
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    stop_early = False
    for batch_index, streams in enumerate(
        zip(matched_loader, question_loader, wrong_loader)
    ):
        if batch_index < start_batch:
            continue
        matched_batch, question_batch, wrong_batch = streams
        matched_ids = raw_ids(matched_batch)
        if matched_ids != raw_ids(question_batch) or matched_ids != raw_ids(wrong_batch):
            raise ValueError("W22E intervention streams lost identity alignment")
        matched_batch = matched_batch.to(device)
        question_batch = question_batch.to(device)
        wrong_batch = wrong_batch.to(device)
        sample_weights = torch.tensor(
            [weights[sample_id] for sample_id in matched_ids],
            dtype=torch.float32,
            device=device,
        )

        # Detached controls are evaluated first so their activations never consume
        # memory alongside the matched-image backward graph.
        with torch.no_grad(), shared_dense_only(bridge), torch.autocast(
            "cuda", dtype=torch.bfloat16
        ):
            question_losses = bridge(question_batch)["per_sample_language_loss"].float()
            wrong_losses = bridge(wrong_batch)["per_sample_language_loss"].float()

        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            output = bridge(matched_batch)
            predictions = output["stage2_output"]["predictions"]
            matched_losses = output["per_sample_language_loss"].float()
            language_loss = (
                matched_losses * sample_weights
            ).sum() / sample_weights.sum().clamp_min(1e-6)
            alignment_loss = visual_anchor_alignment_loss(
                predictions["pooled_query"],
                predictions["visual_anchor"],
                matched_batch.stage2.pair_ids,
            )
            crop_loss, crop_accuracy = category_cross_entropy(
                predictions["concept_logits"],
                matched_batch.stage2.concept_targets,
                matched_batch.stage2.concept_mask,
                slices["crop"],
                sample_weights,
            )
            disease_loss, disease_accuracy = category_cross_entropy(
                predictions["concept_logits"],
                matched_batch.stage2.concept_targets,
                matched_batch.stage2.concept_mask,
                slices["disease"],
                sample_weights,
            )
            question_utility = weighted_margin_loss(
                matched_losses, question_losses, sample_weights, margin
            )
            wrong_utility = weighted_margin_loss(
                matched_losses, wrong_losses, sample_weights, margin
            )
            main_loss = (
                language_loss
                + bridge.auxiliary_weight * output["stage2_loss"]
                + float(training["alignment_loss_weight"]) * alignment_loss
                + float(training["crop_classification_weight"]) * crop_loss
                + float(training["disease_classification_weight"]) * disease_loss
                + float(training["question_only_utility_weight"]) * question_utility
                + float(training["wrong_image_utility_weight"]) * wrong_utility
            )
        (main_loss / accumulation).backward()

        # This second decoder objective names the supervised entities only in the
        # answer target; the question never exposes crop or disease ground truth.
        entity_answers = tuple(
            entity_generation_answer(records_by_id[sample_id])
            for sample_id in matched_ids
        )
        entity_questions = tuple(
            "Identify the crop and disease from the visual evidence. "
            "Use exactly: Crop: <name>. Disease: <name>."
            for _ in matched_ids
        )
        entity_batch = VisionLanguageBatch(
            matched_batch.stage2,
            entity_questions,
            entity_answers,
        )
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            entity_losses = bridge(entity_batch)["per_sample_language_loss"].float()
            entity_language_loss = (
                entity_losses * sample_weights
            ).sum() / sample_weights.sum().clamp_min(1e-6)
            weighted_entity_loss = (
                float(training["entity_generation_weight"]) * entity_language_loss
            )
        (weighted_entity_loss / accumulation).backward()

        total_loss = main_loss.detach() + weighted_entity_loss.detach()
        losses.append(
            {
                "total": float(total_loss.float().cpu()),
                "language": float(language_loss.detach().float().cpu()),
                "entity_language": float(entity_language_loss.detach().float().cpu()),
                "question_only_language": float(question_losses.mean().cpu()),
                "wrong_image_language": float(wrong_losses.mean().cpu()),
                "question_utility": float(question_utility.detach().float().cpu()),
                "wrong_image_utility": float(wrong_utility.detach().float().cpu()),
                "stage2": float(output["stage2_loss"].detach().float().cpu()),
                "alignment": float(alignment_loss.detach().float().cpu()),
                "crop_ce": float(crop_loss.detach().float().cpu()),
                "disease_ce": float(disease_loss.detach().float().cpu()),
                "crop_accuracy": float(crop_accuracy.float().cpu()),
                "disease_accuracy": float(disease_accuracy.float().cpu()),
            }
        )
        end_accumulation = (batch_index + 1) % accumulation == 0
        end_loader = batch_index + 1 == len(matched_loader)
        if end_accumulation or end_loader:
            trainable = [
                parameter for parameter in bridge.parameters() if parameter.requires_grad
            ]
            torch.nn.utils.clip_grad_norm_(
                trainable, float(training["max_grad_norm"])
            )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1
            phase_step += 1
            global_optimizer_step += 1
            if optimizer_step % checkpoint_interval == 0:
                save_resume(
                    output_dir / "checkpoint_resume_latest.pt",
                    bridge,
                    epoch=epoch,
                    next_batch_index=batch_index + 1,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    optimizer_step=optimizer_step,
                    global_optimizer_step=global_optimizer_step,
                    phase_name=phase["name"],
                    phase_step=phase_step,
                    losses=losses,
                    epoch_reports=epoch_reports,
                    validation_reports=validation_reports,
                    best=best,
                )
                recent = losses[-min(100, len(losses)) :]
                print(
                    f"W22E epoch={epoch} step={optimizer_step}/{steps_per_epoch} "
                    f"loss={np.mean([item['total'] for item in recent]):.6f} "
                    f"q_utility={np.mean([item['question_utility'] for item in recent]):.6f} "
                    f"wrong_utility={np.mean([item['wrong_image_utility'] for item in recent]):.6f}",
                    flush=True,
                )
            if maximum_smoke_steps and global_optimizer_step >= maximum_smoke_steps:
                stop_early = True
                break

    if not losses or not np.isfinite(
        [[value for value in item.values()] for item in losses]
    ).all():
        raise RuntimeError("W22E produced empty or non-finite training losses")
    report = {
        "epoch": epoch,
        "phase": phase["name"],
        "samples": len(indices),
        "optimizer_steps": optimizer_step,
        "global_optimizer_steps": global_optimizer_step,
        "sample_order_sha256": hashlib.sha256(
            "\n".join(payload["records"][index]["sample_id"] for index in indices).encode()
        ).hexdigest(),
        "weight_audit": weight_audit,
        "mean_losses": {
            name: float(np.mean([item[name] for item in losses])) for name in losses[0]
        },
        "finite": True,
    }
    return report, global_optimizer_step, phase_step, stop_early


def internal_indices(
    payload: dict[str, Any], protocol: dict[str, Any], mode: str
) -> list[int]:
    indices = list(payload["partitions"]["internal_validation"])
    if mode == "smoke":
        grouped: dict[str, list[int]] = defaultdict(list)
        for index in indices:
            grouped[payload["records"][index]["task"]].append(index)
        indices = [index for task in sorted(grouped) for index in grouped[task][:2]]
    return indices


def evaluate_internal(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    mode: str,
    epoch: int,
) -> dict[str, Any]:
    """Evaluate only the safe internal-validation slice after each epoch."""

    indices = internal_indices(payload, protocol, mode)
    donors = same_task_donors(payload, indices)
    before_training = bridge.training
    bridge.eval()
    collator = VisionLanguageCollator(vocabulary)
    condition_rows = {
        condition: evaluate_condition(
            bridge,
            payload,
            indices,
            donors,
            condition,
            collator,
            int(protocol["training"]["micro_batch_size"]),
            device,
        )
        for condition in CONDITIONS
    }
    rows = joined_rows(condition_rows)
    if before_training:
        bridge.train()
    overall = metric_report(rows)
    by_task = grouped_reports(rows, lambda row: row["task"])

    counts = reference_entity_counts(payload)
    records_by_id = {record["sample_id"]: record for record in payload["records"]}
    cutoff = int(protocol["weighting"]["rare_entity_cutoff_inclusive"])
    rare_rows = [
        row
        for row in rows
        if counts[
            (
                records_by_id[row["sample_id"]]["crop"],
                records_by_id[row["sample_id"]]["disease"],
            )
        ]
        <= cutoff
    ]
    rare_metrics = metric_report(rare_rows) if rare_rows else {"sample_count": 0}
    selection = protocol["internal_selection"]
    gate_values = {
        "overall_question_only": float(overall["question_only_loss_increase"]),
        "overall_wrong_image": float(overall["same_task_shuffled_loss_increase"]),
        "diagnostic_reasoning_question_only": float(
            by_task["diagnostic_reasoning"]["question_only_loss_increase"]
        ),
        "diagnostic_reasoning_wrong_image": float(
            by_task["diagnostic_reasoning"]["same_task_shuffled_loss_increase"]
        ),
        "visual_symptom_analysis_question_only": float(
            by_task["visual_symptom_analysis"]["question_only_loss_increase"]
        ),
        "visual_symptom_analysis_wrong_image": float(
            by_task["visual_symptom_analysis"]["same_task_shuffled_loss_increase"]
        ),
    }
    checks = {
        "overall_question_only": gate_values["overall_question_only"]
        >= float(selection["minimum_overall_question_only_loss_increase"]),
        "overall_wrong_image": gate_values["overall_wrong_image"]
        >= float(selection["minimum_overall_wrong_image_loss_increase"]),
        "diagnostic_reasoning_question_only": gate_values[
            "diagnostic_reasoning_question_only"
        ]
        >= float(selection["minimum_weak_task_question_only_loss_increase"]),
        "diagnostic_reasoning_wrong_image": gate_values[
            "diagnostic_reasoning_wrong_image"
        ]
        >= float(selection["minimum_weak_task_wrong_image_loss_increase"]),
        "visual_symptom_analysis_question_only": gate_values[
            "visual_symptom_analysis_question_only"
        ]
        >= float(selection["minimum_weak_task_question_only_loss_increase"]),
        "visual_symptom_analysis_wrong_image": gate_values[
            "visual_symptom_analysis_wrong_image"
        ]
        >= float(selection["minimum_weak_task_wrong_image_loss_increase"]),
        "matched_loss_non_degraded": float(overall["mean_matched_loss"])
        <= float(selection["maximum_internal_matched_loss"]),
    }
    finite = all(np.isfinite(value) for value in gate_values.values()) and np.isfinite(
        float(overall["mean_matched_loss"])
    )
    checks["all_selection_values_finite"] = bool(finite)
    score = min(gate_values.values())
    return {
        "epoch": epoch,
        "record_count": len(rows),
        "overall": overall,
        "by_task": by_task,
        "rare_entity_advisory": rare_metrics,
        "gate_values": gate_values,
        "selection_score": score,
        "checks": checks,
        "passed": all(checks.values()),
        "rows": rows,
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)
    payload = load_private_mmap_cache(
        resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    )
    cache_audit = validate_cache(payload, protocol)
    device = torch.device("cuda")
    model_protocol = {**protocol, "execution": {"seed": seed}}
    bridge, model_audit = build_model(model_protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )

    epoch_reports: list[dict[str, Any]] = []
    validation_reports: list[dict[str, Any]] = []
    best: dict[str, Any] | None = None
    resume_state = None
    start_epoch = 0
    optimizer_phase = None
    global_optimizer_step = 0
    phase_step = 0
    if args.resume is not None:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_potential_state(bridge, resume_state["model_state"])
        epoch_reports = list(resume_state["epoch_reports"])
        validation_reports = list(resume_state["validation_reports"])
        best = resume_state["best"]
        start_epoch = int(resume_state["epoch"])
        optimizer_phase = resume_state["phase_name"]
        global_optimizer_step = int(resume_state["global_optimizer_step"])
        phase_step = int(resume_state["phase_step"])
        torch.set_rng_state(resume_state["torch_rng_state"])
        torch.cuda.set_rng_state_all(resume_state["cuda_rng_state"])

    # Epoch-boundary checkpoints need only the restored model and audit history;
    # batch-level checkpoints additionally retain the active optimizer state.
    if resume_state is not None and int(resume_state["next_batch_index"]) == 0:
        resume_state = None

    plan = [
        {**phase, "phase_epoch": phase_epoch}
        for phase in protocol["training"]["phases"]
        for phase_epoch in range(int(phase["epochs"]))
    ]
    stopped_early = False
    for epoch in range(start_epoch, len(plan)):
        phase = plan[epoch]
        if optimizer_phase != phase["name"]:
            phase_step = 0
            optimizer_phase = phase["name"]
        train_report, global_optimizer_step, phase_step, stopped_early = train_epoch(
            protocol,
            payload,
            bridge,
            vocabulary,
            device,
            args.output_dir,
            epoch=epoch,
            phase=phase,
            mode=args.mode,
            resume_state=resume_state,
            epoch_reports=epoch_reports,
            validation_reports=validation_reports,
            best=best,
            global_optimizer_step=global_optimizer_step,
            phase_step=phase_step,
        )
        epoch_reports.append(train_report)
        resume_state = None
        checkpoint = args.output_dir / f"checkpoint_epoch_{epoch:02d}.pt"
        atomic_torch_save(
            checkpoint,
            {
                "format_version": 1,
                "scope": protocol["scope"],
                "seed": seed,
                "epoch": epoch,
                "model_state": potential_state(bridge),
                "train_report": train_report,
            },
        )
        validation = evaluate_internal(
            protocol, payload, bridge, vocabulary, device, args.mode, epoch
        )
        validation["checkpoint"] = {
            "path": str(checkpoint.resolve()),
            "sha256": sha256_file(checkpoint),
        }
        validation_reports.append(validation)
        if validation["passed"] and (
            best is None
            or validation["selection_score"] > best["selection_score"]
            or (
                validation["selection_score"] == best["selection_score"]
                and validation["overall"]["mean_matched_loss"]
                < best["mean_matched_loss"]
            )
        ):
            best = {
                "epoch": epoch,
                "selection_score": validation["selection_score"],
                "mean_matched_loss": validation["overall"]["mean_matched_loss"],
                "checkpoint": validation["checkpoint"],
            }
        atomic_write_json(
            args.output_dir / "progress.json",
            {
                "status": "W22E_TUNING",
                "mode": args.mode,
                "seed": seed,
                "epoch_reports": epoch_reports,
                "validation_reports": validation_reports,
                "best": best,
                "policy": {
                    "new_confirmation_identity_access": 0,
                    "formal_test_forwards": 0,
                },
            },
        )
        # The next-epoch marker intentionally drops the completed phase optimizer.
        save_resume(
            args.output_dir / "checkpoint_resume_latest.pt",
            bridge,
            epoch=epoch + 1,
            next_batch_index=0,
            optimizer=None,
            scheduler=None,
            optimizer_step=0,
            global_optimizer_step=global_optimizer_step,
            phase_name=optimizer_phase,
            phase_step=phase_step,
            losses=[],
            epoch_reports=epoch_reports,
            validation_reports=validation_reports,
            best=best,
        )
        if stopped_early:
            break

    if not epoch_reports or not validation_reports:
        raise RuntimeError("W22E produced no completed training-validation cycle")

    selected_checkpoint = None
    if best is not None:
        selected = torch.load(
            best["checkpoint"]["path"], map_location="cpu", weights_only=False
        )
        selected_checkpoint = args.output_dir / "checkpoint_selected_train_only.pt"
        atomic_torch_save(
            selected_checkpoint,
            {
                "format_version": 1,
                "scope": protocol["scope"],
                "seed": seed,
                "selected_epoch": best["epoch"],
                "selection_score": best["selection_score"],
                "model_state": selected["model_state"],
                "source_checkpoint": best["checkpoint"],
            },
        )

    if args.mode == "smoke":
        status = "W22E_SMOKE_PASS"
    elif best is not None:
        status = "W22E_INTERNAL_SELECTION_PASSED"
    else:
        status = "W22E_INTERNAL_SELECTION_FAILED"
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "cache_audit": cache_audit,
        "model_audit": model_audit,
        "epoch_reports": epoch_reports,
        "validation_reports": validation_reports,
        "best": best,
        "selected_checkpoint": None
        if selected_checkpoint is None
        else {
            "path": str(selected_checkpoint.resolve()),
            "sha256": sha256_file(selected_checkpoint),
        },
        "policy_audit": {
            "safe_train_source_only": True,
            "single_seed_tuning_only": True,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
