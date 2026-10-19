#!/usr/bin/env python3
"""Repair complementary visual-negative failures with source-category-aware losses."""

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
import pyarrow.parquet as parquet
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
from scripts.train_evaluate_uft_r2s_factor import shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    category_cross_entropy,
    category_slices,
    configure_trainable,
    entity_generation_answer,
    load_potential_state,
    potential_state,
)


EXPECTED_STATUS = "W22F_CATEGORY_AWARE_DUAL_NEGATIVE_PREREGISTERED"
VISUAL_ATTRIBUTE = "Visual Attribute Grounding"
DETAILED_VERIFICATION = "Detailed Verification"
REPAIRED_CATEGORIES = (VISUAL_ATTRIBUTE, DETAILED_VERIFICATION)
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
    """Reject artifact drift before loading Train-source questions or model tensors."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22F protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22F")
    output_key = "smoke_output_dir" if args.mode == "smoke" else "formal_output_dir"
    expected_output = resolve_workspace_path(protocol["execution"][output_key])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22F output differs from the preregistration")
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite W22F output: {args.output_dir}")
    if args.resume is not None and not args.resume.is_file():
        raise FileNotFoundError(f"W22F resume checkpoint is missing: {args.resume}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        required_status = specification.get("required_status")
        if required_status is not None:
            payload = json.loads(path.read_text())
            if payload.get("status") != required_status:
                raise ValueError(f"W22F parent status differs: {name}")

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
    """Verify W22F reads exactly the expanded Train and internal-validation slices."""

    train = list(payload["partitions"]["train"])
    validation = list(payload["partitions"]["internal_validation"])
    train_images = {payload["records"][index]["image_sha256"] for index in train}
    validation_images = {
        payload["records"][index]["image_sha256"] for index in validation
    }
    checks = {
        "training_record_count": len(train) == int(protocol["training"]["training_records"]),
        "internal_validation_record_count": len(validation)
        == int(protocol["training"]["internal_validation_records"]),
        "train_internal_content_disjoint": not (train_images & validation_images),
        "all_validation_images_unique": len(validation_images) == len(validation),
    }
    if not all(checks.values()):
        raise RuntimeError(f"W22F cache validation failed: {checks}")
    return {
        "checks": checks,
        "training_unique_image_count": len(train_images),
        "training_record_count": len(train),
        "internal_validation_unique_image_count": len(validation_images),
    }


def source_categories(
    payload: dict[str, Any], parquet_path: Path
) -> tuple[dict[str, str], dict[str, Any]]:
    """Join source categories by immutable question ID without reading answer text."""

    plant_question_ids = {
        record["question_id"]
        for record in payload["records"]
        if record["dataset"] == "PlantExpertVQA-R2"
    }
    table = parquet.read_table(parquet_path, columns=["qa_id", "question_category"])
    by_question = {
        str(question_id): str(category)
        for question_id, category in zip(
            table["qa_id"].to_pylist(), table["question_category"].to_pylist()
        )
        if str(question_id) in plant_question_ids
    }
    if set(by_question) != plant_question_ids:
        raise ValueError("W22F could not map every Plant Train-source question category")
    by_sample = {
        record["sample_id"]: (
            by_question[record["question_id"]]
            if record["dataset"] == "PlantExpertVQA-R2"
            else f"CDDM:{record['task']}"
        )
        for record in payload["records"]
    }
    return by_sample, {
        "plant_question_count": len(plant_question_ids),
        "mapped_question_count": len(by_question),
        "category_counts": dict(sorted(Counter(by_question.values()).items())),
        "answer_columns_read": 0,
    }


def smoke_indices(
    payload: dict[str, Any], indices: list[int], categories: dict[str, str]
) -> list[int]:
    """Cover every CDDM task and every Plant source category in Smoke mode."""

    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        record = payload["records"][index]
        key = (
            f"CDDM:{record['task']}"
            if record["dataset"] == "CDDM"
            else f"Plant:{categories[record['sample_id']]}"
        )
        grouped[key].append(index)
    selected = []
    for key in sorted(grouped):
        if len(grouped[key]) < 2:
            raise ValueError(f"W22F Smoke lacks two records for {key}")
        selected.extend(grouped[key][:2])
    return selected


def ordered_indices(
    payload: dict[str, Any], protocol: dict[str, Any], categories: dict[str, str], mode: str
) -> list[int]:
    indices = list(payload["partitions"]["train"])
    if mode == "smoke":
        indices = smoke_indices(payload, indices, categories)
    generator = torch.Generator().manual_seed(int(protocol["training"]["seed"]))
    order = torch.randperm(len(indices), generator=generator).tolist()
    return [indices[position] for position in order]


def donor_groups(
    payload: dict[str, Any], indices: list[int], categories: dict[str, str]
) -> dict[int, int]:
    """Prefer a same-role wrong image with a different crop+disease identity."""

    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        record = payload["records"][index]
        category = categories[record["sample_id"]]
        key = category if category in REPAIRED_CATEGORIES else record["task"]
        grouped[key].append(index)
    donors: dict[int, int] = {}
    for key, members in grouped.items():
        ordered = sorted(members, key=lambda item: payload["records"][item]["sample_id"])
        if len(ordered) < 2:
            raise ValueError(f"W22F donor group lacks two records: {key}")
        for position, index in enumerate(ordered):
            source = payload["records"][index]
            fallback = None
            selected = None
            for offset in range(1, len(ordered)):
                candidate = ordered[(position + offset) % len(ordered)]
                donor = payload["records"][candidate]
                if donor["image_sha256"] == source["image_sha256"]:
                    continue
                fallback = candidate if fallback is None else fallback
                if (donor["crop"], donor["disease"]) != (
                    source["crop"],
                    source["disease"],
                ):
                    selected = candidate
                    break
            donors[index] = selected if selected is not None else fallback
            if donors[index] is None:
                raise ValueError(f"W22F could not find a distinct donor for {index}")
    return donors


def role_coefficients(
    sample_ids: list[str], categories: dict[str, str], protocol: dict[str, Any], device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return sample, zero-image, and wrong-image coefficients fixed by source role."""

    contract = protocol["category_contract"]
    question = []
    wrong = []
    weights = []
    for sample_id in sample_ids:
        category = categories[sample_id]
        if category == VISUAL_ATTRIBUTE:
            specification = contract["visual_attribute_grounding"]
            role_weight = float(contract["role_sample_multiplier"])
        elif category == DETAILED_VERIFICATION:
            specification = contract["detailed_verification"]
            role_weight = float(contract["role_sample_multiplier"])
        else:
            specification = contract["other_records"]
            role_weight = 1.0
        weights.append(
            min(role_weight, float(contract["maximum_combined_sample_weight"]))
        )
        question.append(float(specification["question_only_utility_weight"]))
        wrong.append(float(specification["wrong_image_utility_weight"]))
    return (
        torch.tensor(weights, dtype=torch.float32, device=device),
        torch.tensor(question, dtype=torch.float32, device=device),
        torch.tensor(wrong, dtype=torch.float32, device=device),
    )


def category_margin_loss(
    matched: torch.Tensor,
    negative: torch.Tensor,
    sample_weights: torch.Tensor,
    coefficients: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Apply the category-specific coefficient to a detached negative margin."""

    if not (
        matched.shape == negative.shape == sample_weights.shape == coefficients.shape
    ):
        raise ValueError("W22F paired tensors must all have shape [B]")
    violations = functional.relu(matched.float() - negative.detach().float() + margin)
    weighted = sample_weights.float() * coefficients.float()
    return (violations * weighted).sum() / sample_weights.sum().clamp_min(1e-6)


def raw_ids(batch: VisionLanguageBatch) -> list[str]:
    return [sample_id.split(":", 1)[1] for sample_id in batch.stage2.sample_ids]


def build_loader(
    dataset: StrongBaselineDataset,
    vocabulary: ConceptVocabulary,
    batch_size: int,
) -> DataLoader:
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )


def build_training_streams(
    payload: dict[str, Any],
    indices: list[int],
    categories: dict[str, str],
    vocabulary: ConceptVocabulary,
    batch_size: int,
) -> tuple[DataLoader, DataLoader, DataLoader, dict[int, int]]:
    donors = donor_groups(payload, indices, categories)
    matched = build_loader(
        StrongBaselineDataset(payload, indices, condition="matched"),
        vocabulary,
        batch_size,
    )
    question = build_loader(
        StrongBaselineDataset(payload, indices, condition="question_only"),
        vocabulary,
        batch_size,
    )
    wrong = build_loader(
        StrongBaselineDataset(
            payload,
            indices,
            visual_donors=donors,
            condition="same_task_shuffled",
        ),
        vocabulary,
        batch_size,
    )
    return matched, question, wrong, donors


def initialize_model(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild W21, then overlay the exact safe-Train W22E epoch-1 state."""

    model_protocol = {
        **protocol,
        "execution": {"seed": int(protocol["training"]["seed"])},
    }
    bridge, audit = build_model(model_protocol, device)
    parent_path = resolve_workspace_path(
        protocol["parents"]["w22e_epoch_1_checkpoint"]["path"]
    )
    parent = torch.load(parent_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, parent["model_state"])
    return bridge, {
        **audit,
        "w22e_epoch_1_parent": {
            "path": str(parent_path.resolve()),
            "sha256": sha256_file(parent_path),
            "tensor_count": len(parent["model_state"]),
        },
    }


def train(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    categories: dict[str, str],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    output_dir: Path,
    mode: str,
    resume_path: Path | None,
) -> tuple[dict[str, Any], Path]:
    """Run the one preregistered category-aware epoch with resumable optimizer state."""

    indices = ordered_indices(payload, protocol, categories, mode)
    batch_size = int(protocol["training"]["micro_batch_size"])
    accumulation = int(protocol["training"]["accumulation_steps"])
    matched_loader, question_loader, wrong_loader, donors = build_training_streams(
        payload, indices, categories, vocabulary, batch_size
    )
    donor_audit = {
        "content_distinct": all(
            payload["records"][index]["image_sha256"]
            != payload["records"][donor]["image_sha256"]
            for index, donor in donors.items()
        ),
        "different_entity_fraction": float(
            np.mean(
                [
                    (
                        payload["records"][index]["crop"],
                        payload["records"][index]["disease"],
                    )
                    != (
                        payload["records"][donor]["crop"],
                        payload["records"][donor]["disease"],
                    )
                    for index, donor in donors.items()
                ]
            )
        ),
    }
    if not donor_audit["content_distinct"]:
        raise RuntimeError("W22F retained matched content in the wrong-image stream")

    phase = protocol["training"]["phase"]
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
    steps = math.ceil(len(matched_loader) / accumulation)
    warmup = max(1, math.ceil(steps * float(protocol["training"]["warmup_ratio"])))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup
        if step < warmup
        else 0.5
        * (1 + math.cos(math.pi * min((step - warmup) / max(steps - warmup, 1), 1))),
    )
    start_batch = 0
    optimizer_step = 0
    losses: list[dict[str, float]] = []
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        load_potential_state(bridge, state["model_state"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_batch = int(state["next_batch_index"])
        optimizer_step = int(state["optimizer_step"])
        losses = list(state["losses"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])

    records = {record["sample_id"]: record for record in payload["records"]}
    slices = category_slices(vocabulary)
    training = protocol["training"]
    margin = float(training["visual_utility_margin"])
    smoke_steps = int(training["smoke_optimizer_steps"]) if mode == "smoke" else 0
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    for batch_index, streams in enumerate(
        zip(matched_loader, question_loader, wrong_loader)
    ):
        if batch_index < start_batch:
            continue
        matched_batch, question_batch, wrong_batch = streams
        sample_ids = raw_ids(matched_batch)
        if sample_ids != raw_ids(question_batch) or sample_ids != raw_ids(wrong_batch):
            raise ValueError("W22F intervention streams lost identity alignment")
        matched_batch = matched_batch.to(device)
        question_batch = question_batch.to(device)
        wrong_batch = wrong_batch.to(device)
        sample_weights, question_coefficients, wrong_coefficients = role_coefficients(
            sample_ids, categories, protocol, device
        )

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
            question_utility = category_margin_loss(
                matched_losses,
                question_losses,
                sample_weights,
                question_coefficients,
                margin,
            )
            wrong_utility = category_margin_loss(
                matched_losses,
                wrong_losses,
                sample_weights,
                wrong_coefficients,
                margin,
            )
            main_loss = (
                language_loss
                + bridge.auxiliary_weight * output["stage2_loss"]
                + float(training["alignment_loss_weight"]) * alignment_loss
                + float(training["crop_classification_weight"]) * crop_loss
                + float(training["disease_classification_weight"]) * disease_loss
                + question_utility
                + wrong_utility
            )
        (main_loss / accumulation).backward()

        entity_batch = VisionLanguageBatch(
            matched_batch.stage2,
            tuple(
                "Identify the crop and disease from the visual evidence. "
                "Use exactly: Crop: <name>. Disease: <name>."
                for _ in sample_ids
            ),
            tuple(entity_generation_answer(records[sample_id]) for sample_id in sample_ids),
        )
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            entity_losses = bridge(entity_batch)["per_sample_language_loss"].float()
            entity_loss = (
                entity_losses * sample_weights
            ).sum() / sample_weights.sum().clamp_min(1e-6)
            weighted_entity = float(training["entity_generation_weight"]) * entity_loss
        (weighted_entity / accumulation).backward()

        total = main_loss.detach() + weighted_entity.detach()
        losses.append(
            {
                "total": float(total.float().cpu()),
                "language": float(language_loss.detach().cpu()),
                "entity_language": float(entity_loss.detach().cpu()),
                "question_utility": float(question_utility.detach().cpu()),
                "wrong_utility": float(wrong_utility.detach().cpu()),
                "stage2": float(output["stage2_loss"].detach().float().cpu()),
                "alignment": float(alignment_loss.detach().float().cpu()),
                "crop_ce": float(crop_loss.detach().cpu()),
                "disease_ce": float(disease_loss.detach().cpu()),
                "crop_accuracy": float(crop_accuracy.cpu()),
                "disease_accuracy": float(disease_accuracy.cpu()),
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
            if optimizer_step % int(training["checkpoint_interval"]) == 0:
                atomic_torch_save(
                    output_dir / "checkpoint_resume_latest.pt",
                    {
                        "format_version": 1,
                        "model_state": potential_state(bridge),
                        "next_batch_index": batch_index + 1,
                        "optimizer_step": optimizer_step,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "losses": losses,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state_all(),
                    },
                )
                recent = losses[-min(100, len(losses)) :]
                print(
                    f"W22F step={optimizer_step}/{steps} "
                    f"loss={np.mean([row['total'] for row in recent]):.6f} "
                    f"q={np.mean([row['question_utility'] for row in recent]):.6f} "
                    f"wrong={np.mean([row['wrong_utility'] for row in recent]):.6f}",
                    flush=True,
                )
            if smoke_steps and optimizer_step >= smoke_steps:
                break

    if not losses or not np.isfinite(
        [[value for value in row.values()] for row in losses]
    ).all():
        raise RuntimeError("W22F produced empty or non-finite losses")
    checkpoint = output_dir / "checkpoint_train_only.pt"
    report = {
        "samples": len(indices),
        "optimizer_steps": optimizer_step,
        "sample_order_sha256": hashlib.sha256(
            "\n".join(payload["records"][index]["sample_id"] for index in indices).encode()
        ).hexdigest(),
        "donor_audit": donor_audit,
        "mean_losses": {
            key: float(np.mean([row[key] for row in losses])) for key in losses[0]
        },
        "finite": True,
    }
    atomic_torch_save(
        checkpoint,
        {
            "format_version": 1,
            "scope": protocol["scope"],
            "seed": int(training["seed"]),
            "model_state": potential_state(bridge),
            "train_report": report,
        },
    )
    return report, checkpoint


def validation_indices(
    payload: dict[str, Any], categories: dict[str, str], mode: str
) -> list[int]:
    indices = list(payload["partitions"]["internal_validation"])
    if mode != "smoke":
        return indices
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        record = payload["records"][index]
        grouped[categories[record["sample_id"]]].append(index)
    return [index for key in sorted(grouped) for index in grouped[key][:2]]


def evaluate(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    categories: dict[str, str],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    mode: str,
) -> dict[str, Any]:
    """Apply unchanged aggregate gates plus the two role-specific repair gates."""

    indices = validation_indices(payload, categories, mode)
    donors = donor_groups(payload, indices, categories)
    bridge.requires_grad_(False).eval()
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
    for row in rows:
        row["source_category"] = categories[row["sample_id"]]
    overall = metric_report(rows)
    by_task = grouped_reports(rows, lambda row: row["task"])
    by_category = grouped_reports(rows, lambda row: row["source_category"])
    selection = protocol["internal_selection"]
    values = {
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
        "visual_attribute_grounding_question_only": float(
            by_category[VISUAL_ATTRIBUTE]["question_only_loss_increase"]
        ),
        "detailed_verification_wrong_image": float(
            by_category[DETAILED_VERIFICATION]["same_task_shuffled_loss_increase"]
        ),
    }
    checks = {
        "overall_question_only": values["overall_question_only"]
        >= float(selection["minimum_overall_question_only_loss_increase"]),
        "overall_wrong_image": values["overall_wrong_image"]
        >= float(selection["minimum_overall_wrong_image_loss_increase"]),
        "diagnostic_reasoning_question_only": values[
            "diagnostic_reasoning_question_only"
        ]
        >= float(selection["minimum_weak_task_question_only_loss_increase"]),
        "diagnostic_reasoning_wrong_image": values[
            "diagnostic_reasoning_wrong_image"
        ]
        >= float(selection["minimum_weak_task_wrong_image_loss_increase"]),
        "visual_symptom_analysis_question_only": values[
            "visual_symptom_analysis_question_only"
        ]
        >= float(selection["minimum_weak_task_question_only_loss_increase"]),
        "visual_symptom_analysis_wrong_image": values[
            "visual_symptom_analysis_wrong_image"
        ]
        >= float(selection["minimum_weak_task_wrong_image_loss_increase"]),
        "visual_attribute_grounding_question_only": values[
            "visual_attribute_grounding_question_only"
        ]
        >= float(
            selection[
                "minimum_visual_attribute_grounding_question_only_loss_increase"
            ]
        ),
        "detailed_verification_wrong_image": values[
            "detailed_verification_wrong_image"
        ]
        >= float(selection["minimum_detailed_verification_wrong_image_loss_increase"]),
        "matched_loss_non_degraded": float(overall["mean_matched_loss"])
        <= float(selection["maximum_internal_matched_loss"]),
        "all_values_finite": all(np.isfinite(value) for value in values.values()),
    }
    return {
        "record_count": len(rows),
        "overall": overall,
        "by_task": by_task,
        "by_source_category": by_category,
        "gate_values": values,
        "selection_score": min(values.values()),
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
    categories, category_audit = source_categories(
        payload,
        resolve_workspace_path(protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    device = torch.device("cuda")
    bridge, model_audit = initialize_model(protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    train_report, checkpoint = train(
        protocol,
        payload,
        categories,
        bridge,
        vocabulary,
        device,
        args.output_dir,
        args.mode,
        args.resume,
    )
    validation = evaluate(
        protocol, payload, categories, bridge, vocabulary, device, args.mode
    )
    checkpoint_audit = {
        "path": str(checkpoint.resolve()),
        "sha256": sha256_file(checkpoint),
    }
    selected = None
    if args.mode == "formal" and validation["passed"]:
        selected_path = args.output_dir / "checkpoint_selected_train_only.pt"
        parent = torch.load(checkpoint, map_location="cpu", weights_only=False)
        atomic_torch_save(
            selected_path,
            {
                "format_version": 1,
                "scope": protocol["scope"],
                "seed": seed,
                "selection_score": validation["selection_score"],
                "model_state": parent["model_state"],
                "source_checkpoint": checkpoint_audit,
            },
        )
        selected = {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
        }
    status = (
        "W22F_SMOKE_PASS"
        if args.mode == "smoke"
        else (
            "W22F_INTERNAL_SELECTION_PASSED"
            if validation["passed"]
            else "W22F_INTERNAL_SELECTION_FAILED"
        )
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "cache_audit": cache_audit,
        "category_audit": category_audit,
        "model_audit": model_audit,
        "train_report": train_report,
        "checkpoint": checkpoint_audit,
        "validation": validation,
        "selected_checkpoint": selected,
        "policy_audit": {
            "safe_train_source_only": True,
            "plant_answer_columns_read_for_category_join": 0,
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
