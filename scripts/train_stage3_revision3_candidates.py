#!/usr/bin/env python3
"""Run one pre-registered Stage 3 Revision 3 Train-only fold."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageSample
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language import QwenVisionLanguageBridge
from agrimoe.models.language.retention_bridge import semantic_token_ids
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_bridge,
    load_revision3_checkpoint_state,
)
from agrimoe.models.moe.qwen_revision3 import QwenRevision3MoEController
from agrimoe.models.moe.semantic_revision3 import Revision3SemanticMoEConfig
from agrimoe.models.query_former import Stage2QueryModel, Stage2TrainingModel
from agrimoe.trainers import VisionLanguageTrainerConfig
from agrimoe.trainers.stage3_objective_aligned_trainer import (
    Stage3ObjectiveAlignedTrainer,
)
from agrimoe.trainers.stage3_revision3_nonregression_trainer import (
    Stage3Revision3NonRegressionTrainer,
    evaluate_calibration_nll,
)

try:
    from scripts.train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config
    from scripts.train_stage3_moe_acceptance import (
        audit_revision3_adapter_overlay,
        dataset_name,
    )
    from scripts.train_stage3_revision1_formal import data_order_sha256, optimizer_groups
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config
    from train_stage3_moe_acceptance import (
        audit_revision3_adapter_overlay,
        dataset_name,
    )
    from train_stage3_revision1_formal import data_order_sha256, optimizer_groups


REGISTERED_FOLDS = {20260841: 0, 20260842: 1, 20260843: 2}
DATASETS = ("CDDM", "PlantExpertVQA")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2-checkpoint-sha256", required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--expected-cache-sha256", required=True)
    parser.add_argument("--teacher-config", type=Path, required=True)
    parser.add_argument("--candidate-configs", type=Path, nargs=3, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-task", type=int, required=True)
    parser.add_argument("--calibration-per-task", type=int, required=True)
    parser.add_argument("--generation-per-task", type=int, required=True)
    parser.add_argument("--teacher-epochs", type=int, required=True)
    parser.add_argument("--continuation-epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--language-learning-rate", type=float, required=True)
    parser.add_argument("--moe-learning-rate", type=float, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, choices=tuple(REGISTERED_FOLDS), required=True)
    return parser.parse_args()


def stable_hash(namespace: str, value: str) -> str:
    """Hash split keys without depending on Python hash randomization."""

    return hashlib.sha256(f"{namespace}\0{value}".encode()).hexdigest()


def _manifest_sha(samples: list[VisionLanguageSample], partition: str) -> str:
    digest = hashlib.sha256(partition.encode())
    for sample in samples:
        digest.update(sample.stage2.sample_id.encode())
        digest.update(b"\0")
    return digest.hexdigest()


def train_only_three_fold_split(
    samples: list[VisionLanguageSample],
    *,
    fold_index: int,
    train_per_task: int,
    calibration_per_task: int,
    generation_per_task: int,
    batch_size: int,
) -> tuple[
    list[VisionLanguageSample],
    list[VisionLanguageSample],
    list[VisionLanguageSample],
    dict[str, Any],
]:
    """Create one pair-isolated, task-balanced fold from the original Train split."""

    if fold_index not in (0, 1, 2):
        raise ValueError("fold_index must be 0, 1, or 2")
    quotas = (train_per_task, calibration_per_task, generation_per_task)
    if min(quotas) <= 0 or generation_per_task > calibration_per_task:
        raise ValueError("split quotas must be positive and generation cannot exceed calibration")
    if calibration_per_task % batch_size or generation_per_task % batch_size:
        raise ValueError("calibration and generation quotas must be divisible by batch size")

    buckets: dict[tuple[str, str, int], list[VisionLanguageSample]] = defaultdict(list)
    pair_fold: dict[tuple[str, str], int] = {}
    for sample in samples:
        source = dataset_name(sample)
        if source not in DATASETS:
            continue
        pair_id = sample.stage2.pair_id
        if not pair_id:
            raise ValueError(f"R3 split requires pair_id: {sample.stage2.sample_id}")
        pair_key = (source, pair_id)
        assigned_fold = int(
            stable_hash("stage3-r3-fold-v1", "|".join(pair_key))[:16], 16
        ) % 3
        previous = pair_fold.setdefault(pair_key, assigned_fold)
        if previous != assigned_fold:
            raise RuntimeError("one pair received inconsistent fold assignments")
        partition = "calibration" if assigned_fold == fold_index else "train"
        buckets[(partition, source, sample.stage2.semantics.task_id)].append(sample)

    selected: dict[str, list[VisionLanguageSample]] = {"train": [], "calibration": []}
    counts: dict[str, dict[str, dict[str, int]]] = {
        "train": defaultdict(dict),
        "calibration": defaultdict(dict),
    }
    for partition, quota in (
        ("train", train_per_task),
        ("calibration", calibration_per_task),
    ):
        for source in DATASETS:
            for task_id in range(len(UNIFIED_TASKS)):
                candidates = sorted(
                    buckets[(partition, source, task_id)],
                    key=lambda sample: stable_hash(
                        f"stage3-r3-{partition}-sample-v1", sample.stage2.sample_id
                    ),
                )
                if len(candidates) < quota:
                    raise ValueError(
                        f"insufficient fold={fold_index} {partition} samples for "
                        f"{source} task={task_id}: required={quota} observed={len(candidates)}"
                    )
                chosen = candidates[:quota]
                selected[partition].extend(chosen)
                counts[partition][source][str(task_id)] = len(chosen)

    # Grouped ordering is required because formal evaluation batches cannot cross task buckets.
    selected["train"].sort(
        key=lambda sample: stable_hash("stage3-r3-train-order-v1", sample.stage2.sample_id)
    )
    selected["calibration"].sort(
        key=lambda sample: (
            dataset_name(sample),
            sample.stage2.semantics.task_id,
            stable_hash("stage3-r3-calibration-order-v1", sample.stage2.sample_id),
        )
    )
    generation: list[VisionLanguageSample] = []
    for source in DATASETS:
        for task_id in range(len(UNIFIED_TASKS)):
            bucket = [
                sample
                for sample in selected["calibration"]
                if dataset_name(sample) == source
                and sample.stage2.semantics.task_id == task_id
            ]
            generation.extend(bucket[:generation_per_task])

    train_pairs = {sample.stage2.pair_id for sample in selected["train"]}
    calibration_pairs = {sample.stage2.pair_id for sample in selected["calibration"]}
    overlap = train_pairs.intersection(calibration_pairs)
    if overlap:
        raise ValueError(f"R3 pair leakage detected: {sorted(overlap)[:4]}")
    audit = {
        "policy": "stage3-r3-train-only-pair-three-fold-v1",
        "fold_namespace": "stage3-r3-fold-v1",
        "fold_index": fold_index,
        "train_count": len(selected["train"]),
        "calibration_count": len(selected["calibration"]),
        "generation_count": len(generation),
        "train_pair_count": len(train_pairs),
        "calibration_pair_count": len(calibration_pairs),
        "pair_overlap_count": len(overlap),
        "counts": counts,
        "train_sha256": _manifest_sha(selected["train"], "train"),
        "calibration_sha256": _manifest_sha(selected["calibration"], "calibration"),
        "generation_sha256": _manifest_sha(generation, "generation"),
        "development_used": False,
        "sealed_test_used": False,
    }
    return selected["train"], selected["calibration"], generation, audit


def load_revision3_config(
    path: Path, vocabulary_size: int
) -> tuple[dict[str, Any], Revision3SemanticMoEConfig]:
    """Load one fixed-topology R3 candidate configuration."""

    payload = json.loads(path.read_text())
    required = {
        "candidate_id",
        "mode",
        "max_semantic_amplitude",
        "nonregression_weight",
        "router_kl_weight",
        "task_mi_weight",
    }
    if not required.issubset(payload):
        raise ValueError(f"R3 config lacks {sorted(required.difference(payload))}: {path}")
    amplitude = float(payload["max_semantic_amplitude"])
    values = {
        "hidden_size": 2048,
        "num_tasks": len(UNIFIED_TASKS),
        "num_concepts": vocabulary_size,
        "num_modalities": 3,
        "condition_dim": 128,
        "num_specialists": int(payload.get("num_specialists", 4)),
        "top_k": int(payload.get("top_k", 2)),
        "capacity_factor": float(payload.get("capacity_factor", 1.25)),
        "router_noise": float(payload.get("router_noise", 0.0)),
        "initialization_noise": 1e-4,
        "balance_weight": 0.01,
        "z_loss_weight": 0.001,
        "modality_mi_weight": 0.0,
        "specialist_adapter_rank": int(payload.get("specialist_adapter_rank", 16)),
        "use_task_condition": True,
        "use_concept_condition": True,
        "use_modality_condition": False,
        "use_visual_condition": True,
        "visual_feature_dim": 128,
        "router_warmup_fraction": 0.0,
        "router_noise_end_fraction": 0.85,
        "router_freeze_fraction": 1.0,
        "max_task_scale": amplitude,
        "max_concept_scale": amplitude,
        "max_modality_scale": 0.0,
        "max_visual_scale": amplitude,
        "semantic_start_fraction": 0.0,
        "semantic_ramp_fraction": 1.0,
        "freeze_token_router_after_semantic_start": False,
        "task_mi_weight": float(payload["task_mi_weight"]),
        "confidence_bias": float(payload.get("confidence_bias", -4.0)),
        "router_kl_weight": float(payload["router_kl_weight"]),
    }
    return payload, Revision3SemanticMoEConfig(**values)


def build_revision3_bridge(
    args: argparse.Namespace,
    vocabulary: ConceptVocabulary,
    config: Revision3SemanticMoEConfig,
    checkpoint: Any,
    device: torch.device,
) -> tuple[QwenVisionLanguageBridge, dict[str, Any]]:
    """Rebuild the accepted Stage 2 bridge before installing the fixed R3 topology."""

    _, query_config = load_query_config(args.query_config)
    query_model = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=128,
        output_dim=256,
        num_tasks=len(UNIFIED_TASKS),
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=2048,
        query_config=query_config,
        num_layers=2,
        num_heads=4,
    )
    bridge = QwenVisionLanguageBridge.from_pretrained(
        Stage2TrainingModel(query_model),
        args.qwen_model,
        query_output_dim=256,
        use_lora=True,
        lora_rank=8,
    )
    transfer_audit = load_revision3_bridge(bridge, checkpoint)
    bridge.alphanumeric_token_ids = semantic_token_ids(bridge.tokenizer)
    bridge.moe_controller = QwenRevision3MoEController.install(
        bridge.language_model, config, layer_fraction=1 / 3
    )
    return bridge.to(device), transfer_audit


def save_teacher_parent(
    bridge: QwenVisionLanguageBridge,
    teacher_checkpoint: Path,
    output_path: Path,
) -> dict[str, Any]:
    """Combine trained M2 tensors and untouched semantic initialization for exact forks."""

    payload = torch.load(teacher_checkpoint, map_location="cpu", weights_only=False)
    payload["semantic_model"] = bridge.moe_controller.semantic_state_dict()
    payload["teacher_checkpoint_sha256"] = sha256_file(teacher_checkpoint)
    torch.save(payload, output_path)
    return {
        "path": str(output_path.resolve()),
        "sha256": sha256_file(output_path),
        "teacher_checkpoint_sha256": payload["teacher_checkpoint_sha256"],
        "trainable_tensor_count": len(payload["trainable_model"]),
        "semantic_tensor_count": len(payload["semantic_model"]),
    }


def load_teacher_parent(
    bridge: QwenVisionLanguageBridge,
    parent_path: Path,
    expected_sha256: str,
) -> dict[str, Any]:
    """Load every trained Teacher tensor plus the exact common semantic initialization."""

    if sha256_file(parent_path) != expected_sha256:
        raise ValueError("R3 Teacher parent SHA mismatch")
    payload = torch.load(parent_path, map_location="cpu", weights_only=False)
    model_state = bridge.state_dict()
    trained_state = payload["trainable_model"]
    mismatches = [
        name
        for name, tensor in trained_state.items()
        if name not in model_state or model_state[name].shape != tensor.shape
    ]
    if mismatches:
        raise ValueError(f"R3 Teacher parent tensor mismatch: {mismatches[:8]}")
    incompatible = bridge.load_state_dict(trained_state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected R3 Teacher tensors: {incompatible.unexpected_keys[:8]}")
    missing_loaded = sorted(set(trained_state).intersection(incompatible.missing_keys))
    if missing_loaded:
        raise ValueError(f"R3 Teacher tensors were not loaded: {missing_loaded[:8]}")
    bridge.moe_controller.load_semantic_state_dict(payload["semantic_model"])
    return {
        "path": str(parent_path.resolve()),
        "sha256": expected_sha256,
        "loaded_trainable_tensor_count": len(trained_state),
        "loaded_semantic_tensor_count": len(payload["semantic_model"]),
        "exact_parent_load": True,
    }


def make_train_loader(
    samples: list[VisionLanguageSample],
    *,
    batch_size: int,
    collator: Revision3VisionLanguageCollator,
    order_seed: int,
) -> DataLoader:
    generator = torch.Generator().manual_seed(order_seed)
    return DataLoader(
        samples,
        batch_size=batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collator,
    )


def run_teacher(
    args: argparse.Namespace,
    train_samples: list[VisionLanguageSample],
    split_audit: dict[str, Any],
    vocabulary: ConceptVocabulary,
    collator: Revision3VisionLanguageCollator,
    checkpoint: Any,
    adapter_audit: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    document, config = load_revision3_config(args.teacher_config, vocabulary.size)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    bridge, transfer_audit = build_revision3_bridge(
        args, vocabulary, config, checkpoint, device
    )
    bridge.moe_controller.configure_teacher_training()
    parameter_groups, optimizer_audit = optimizer_groups(bridge, args)
    optimizer = torch.optim.AdamW(parameter_groups)
    order_seed = args.seed + 300_003
    train_loader = make_train_loader(
        train_samples,
        batch_size=args.batch_size,
        collator=collator,
        order_seed=order_seed,
    )
    order_sha = data_order_sha256(
        [sample.stage2.sample_id for sample in train_samples],
        seed=order_seed,
        epochs=args.teacher_epochs,
    )
    teacher_dir = args.output_dir / "teacher"
    trainer = Stage3ObjectiveAlignedTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(teacher_dir),
            epochs=args.teacher_epochs,
            amp=True,
            generation_samples=1,
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=False,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 3 common M2 Teacher",
            "candidate_id": document["candidate_id"],
            "model_config": str(args.teacher_config.resolve()),
            "model_config_sha256": sha256_file(args.teacher_config),
            "stage2_transfer": transfer_audit,
            "optimizer_groups": optimizer_audit,
            "split_audit": split_audit,
            "data_order_seed": order_seed,
            "data_order_sha256": order_sha,
            "development_used": False,
            "sealed_test_used": False,
        },
        language_objective="sample-balanced",
    )
    history = trainer.fit(train_loader, train_loader)
    parent_path = args.output_dir / "teacher_branch_parent.pt"
    parent_audit = save_teacher_parent(
        bridge, teacher_dir / "checkpoint_trainable.pt", parent_path
    )
    result = {
        "history": history,
        "stage2_transfer": transfer_audit,
        "optimizer_groups": optimizer_audit,
        "data_order_seed": order_seed,
        "data_order_sha256": order_sha,
        "parent": parent_audit,
        "moe_layer_indices": list(bridge.moe_controller.layer_indices),
    }
    del trainer, optimizer, bridge
    gc.collect()
    torch.cuda.empty_cache()
    return result


def run_candidate(
    args: argparse.Namespace,
    config_path: Path,
    train_samples: list[VisionLanguageSample],
    calibration_samples: list[VisionLanguageSample],
    generation_samples: list[VisionLanguageSample],
    split_audit: dict[str, Any],
    vocabulary: ConceptVocabulary,
    collator: Revision3VisionLanguageCollator,
    checkpoint: Any,
    adapter_audit: dict[str, Any],
    parent_audit: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    document, config = load_revision3_config(config_path, vocabulary.size)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    bridge, transfer_audit = build_revision3_bridge(
        args, vocabulary, config, checkpoint, device
    )
    parent_load = load_teacher_parent(
        bridge, Path(parent_audit["path"]), parent_audit["sha256"]
    )
    is_baseline = document["candidate_id"] == "B0"
    if is_baseline:
        bridge.moe_controller.configure_teacher_training()
    else:
        # Freezing the complete bridge first prevents accidental Query, expert, or LoRA updates.
        bridge.requires_grad_(False)
        bridge.moe_controller.configure_student_training()
    parameter_groups, optimizer_audit = optimizer_groups(bridge, args)
    if not parameter_groups:
        raise RuntimeError(f"R3 candidate has no trainable parameters: {document['candidate_id']}")
    optimizer = torch.optim.AdamW(parameter_groups)

    order_seed = args.seed + 400_003
    train_loader = make_train_loader(
        train_samples,
        batch_size=args.batch_size,
        collator=collator,
        order_seed=order_seed,
    )
    calibration_loader = DataLoader(
        calibration_samples,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    generation_loader = DataLoader(
        generation_samples,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    calibration_groups = [
        (dataset_name(sample), sample.stage2.semantics.task_id)
        for sample in calibration_samples
    ]
    generation_groups = [
        (dataset_name(sample), sample.stage2.semantics.task_id)
        for sample in generation_samples
    ]
    order_sha = data_order_sha256(
        [sample.stage2.sample_id for sample in train_samples],
        seed=order_seed,
        epochs=args.continuation_epochs,
    )
    output_dir = args.output_dir / document["mode"]
    trainer_class = (
        Stage3ObjectiveAlignedTrainer
        if is_baseline
        else Stage3Revision3NonRegressionTrainer
    )
    trainer_kwargs: dict[str, Any] = {}
    if not is_baseline:
        trainer_kwargs["nonregression_weight"] = float(
            document["nonregression_weight"]
        )
    trainer = trainer_class(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(output_dir),
            epochs=args.continuation_epochs,
            amp=True,
            generation_samples=len(generation_samples),
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=False,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 3 Train-only candidate screening",
            "candidate_id": document["candidate_id"],
            "mode": document["mode"],
            "model_config": str(config_path.resolve()),
            "model_config_sha256": sha256_file(config_path),
            "stage2_transfer": transfer_audit,
            "teacher_parent": parent_load,
            "optimizer_groups": optimizer_audit,
            "split_audit": split_audit,
            "data_order_seed": order_seed,
            "data_order_sha256": order_sha,
            "double_forward_training": not is_baseline,
            "development_used": False,
            "sealed_test_used": False,
        },
        evaluation_groups=generation_groups,
        language_objective="sample-balanced",
        **trainer_kwargs,
    )
    history = trainer.fit(train_loader, generation_loader)
    trainer.evaluation_epoch = args.continuation_epochs
    calibration_nll = evaluate_calibration_nll(
        bridge, calibration_loader, calibration_groups, device, amp=True
    )
    validation = trainer.evaluate(generation_loader)
    result = {
        "candidate_id": document["candidate_id"],
        "mode": document["mode"],
        "history": history,
        "validation": validation,
        "calibration_nll": calibration_nll,
        "stage2_transfer": transfer_audit,
        "teacher_parent": parent_load,
        "optimizer_groups": optimizer_audit,
        "initial_trainable_parameter_count": sum(
            item["parameter_count"] for item in optimizer_audit.values()
        ),
        "data_order_seed": order_seed,
        "data_order_sha256": order_sha,
        "double_forward_training": not is_baseline,
        "moe_layer_indices": list(bridge.moe_controller.layer_indices),
        "checkpoint": {
            "path": str((output_dir / "checkpoint_trainable.pt").resolve()),
            "sha256": sha256_file(output_dir / "checkpoint_trainable.pt"),
        },
    }
    del trainer, optimizer, bridge
    gc.collect()
    torch.cuda.empty_cache()
    return result


def main() -> None:
    args = parse_args()
    positive = (
        args.train_per_task,
        args.calibration_per_task,
        args.generation_per_task,
        args.teacher_epochs,
        args.continuation_epochs,
        args.batch_size,
        args.learning_rate,
        args.language_learning_rate,
        args.moe_learning_rate,
        args.max_new_tokens,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("R3 budgets and learning rates must be positive")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite R3 fold: {args.output_dir}")
    if sha256_file(args.cache_path) != args.expected_cache_sha256:
        raise ValueError("R3 Train-only cache SHA mismatch")
    candidate_ids = [json.loads(path.read_text())["candidate_id"] for path in args.candidate_configs]
    if candidate_ids != ["B0", "S1", "S2"]:
        raise ValueError("R3 candidates must be ordered exactly as B0, S1, S2")

    checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.expected_stage2_checkpoint_sha256,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Stage 3 Revision 3 screening requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    cache = load_private_mmap_cache(args.cache_path)
    train_samples, calibration_samples, generation_samples, split_audit = (
        train_only_three_fold_split(
            cache["train"],
            fold_index=REGISTERED_FOLDS[args.seed],
            train_per_task=args.train_per_task,
            calibration_per_task=args.calibration_per_task,
            generation_per_task=args.generation_per_task,
            batch_size=args.batch_size,
        )
    )
    adapter = build_frozen_revision3_rgb_adapter(checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    adapter_audit = audit_revision3_adapter_overlay(
        train_samples[0], vocabulary, collator
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = {
        "fold_index": REGISTERED_FOLDS[args.seed],
        "train_sample_ids": [sample.stage2.sample_id for sample in train_samples],
        "calibration_sample_ids": [
            sample.stage2.sample_id for sample in calibration_samples
        ],
        "generation_sample_ids": [sample.stage2.sample_id for sample in generation_samples],
        "audit": split_audit,
    }
    manifest_path = args.output_dir / "split_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    split_audit["manifest_path"] = str(manifest_path.resolve())
    split_audit["manifest_sha256"] = sha256_file(manifest_path)

    teacher = run_teacher(
        args,
        train_samples,
        split_audit,
        vocabulary,
        collator,
        checkpoint,
        adapter_audit,
        device,
    )
    results = [
        run_candidate(
            args,
            config_path,
            train_samples,
            calibration_samples,
            generation_samples,
            split_audit,
            vocabulary,
            collator,
            checkpoint,
            adapter_audit,
            teacher["parent"],
            device,
        )
        for config_path in args.candidate_configs
    ]
    checks = {
        "all_candidates_present": [result["candidate_id"] for result in results]
        == ["B0", "S1", "S2"],
        "identical_branch_data_order": len(
            {result["data_order_sha256"] for result in results}
        )
        == 1,
        "identical_teacher_parent": len(
            {result["teacher_parent"]["sha256"] for result in results}
        )
        == 1,
        "student_parameter_counts_match": results[1]["initial_trainable_parameter_count"]
        == results[2]["initial_trainable_parameter_count"],
        "baseline_and_students_have_registered_budget_policy": results[0][
            "initial_trainable_parameter_count"
        ]
        > results[1]["initial_trainable_parameter_count"],
        "pair_isolation": split_audit["pair_overlap_count"] == 0,
        "generation_budget": split_audit["generation_count"]
        == args.generation_per_task * len(DATASETS) * len(UNIFIED_TASKS),
        "development_not_used": split_audit["development_used"] is False,
        "sealed_test_not_used": split_audit["sealed_test_used"] is False,
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 3 Train-only fold screening",
        "seed": args.seed,
        "fold_index": REGISTERED_FOLDS[args.seed],
        "checks": checks,
        "passed": all(checks.values()),
        "cache_path": str(args.cache_path.resolve()),
        "cache_sha256": args.expected_cache_sha256,
        "split_audit": split_audit,
        "rgb_adapter_audit": adapter_audit,
        "teacher": teacher,
        "results": results,
        "development_used": False,
        "sealed_test_used": False,
    }
    (args.output_dir / "candidate_fold_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError(f"R3 fold engineering checks failed: {checks}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
