#!/usr/bin/env python3
"""Train one Stage 3 Revision 2 candidate-screening seed on Train-only splits."""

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
from agrimoe.models.moe.qwen_revision2 import QwenRevision2MoEController
from agrimoe.models.moe.semantic_revision2 import Revision2SemanticMoEConfig
from agrimoe.models.query_former import Stage2QueryModel, Stage2TrainingModel
from agrimoe.trainers import VisionLanguageTrainerConfig
from agrimoe.trainers.stage3_objective_aligned_trainer import (
    Stage3ObjectiveAlignedTrainer,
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


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2-checkpoint-sha256", required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--expected-cache-sha256", required=True)
    parser.add_argument("--model-configs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-dataset", type=int, required=True)
    parser.add_argument("--calibration-per-dataset", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--language-learning-rate", type=float, required=True)
    parser.add_argument("--moe-learning-rate", type=float, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def _stable_hash(namespace: str, value: str) -> str:
    return hashlib.sha256(f"{namespace}\0{value}".encode()).hexdigest()


def train_only_grouped_split(
    samples: list[VisionLanguageSample],
    *,
    train_per_dataset: int,
    calibration_per_dataset: int,
    batch_size: int,
) -> tuple[list[VisionLanguageSample], list[VisionLanguageSample], dict[str, Any]]:
    """Create pair-isolated, dataset-task-balanced subsets from the original Train split."""

    task_count = len(UNIFIED_TASKS)
    if train_per_dataset % task_count or calibration_per_dataset % task_count:
        raise ValueError("per-dataset budgets must be divisible by the unified task count")
    calibration_per_task = calibration_per_dataset // task_count
    if calibration_per_task % batch_size:
        raise ValueError("calibration samples per task must be divisible by batch size")
    train_per_task = train_per_dataset // task_count

    buckets: dict[tuple[str, str, int], list[VisionLanguageSample]] = defaultdict(list)
    for sample in samples:
        source = dataset_name(sample)
        pair_id = sample.stage2.pair_id
        if not pair_id:
            raise ValueError(f"candidate split requires pair_id: {sample.stage2.sample_id}")
        key = (source, pair_id)
        # A fixed 20% image-group holdout leaves ample task-balanced samples on both sides.
        pair_bucket = int(_stable_hash("r2-pair-v1", "|".join(key))[:8], 16) % 5
        partition = "calibration" if pair_bucket == 0 else "train"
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
        for source in ("CDDM", "PlantExpertVQA"):
            for task_id in range(task_count):
                candidates = sorted(
                    buckets[(partition, source, task_id)],
                    key=lambda sample: _stable_hash(
                        "r2-sample-v1", sample.stage2.sample_id
                    ),
                )
                if len(candidates) < quota:
                    raise ValueError(
                        f"insufficient {partition} samples for {source} task {task_id}: "
                        f"required={quota} observed={len(candidates)}"
                    )
                chosen = candidates[:quota]
                selected[partition].extend(chosen)
                counts[partition][source][str(task_id)] = len(chosen)

    train_pairs = {sample.stage2.pair_id for sample in selected["train"]}
    calibration_pairs = {sample.stage2.pair_id for sample in selected["calibration"]}
    overlap = train_pairs.intersection(calibration_pairs)
    if overlap:
        raise ValueError(f"pair leakage detected in candidate split: {sorted(overlap)[:4]}")
    selected["train"].sort(
        key=lambda sample: _stable_hash("r2-train-order-v1", sample.stage2.sample_id)
    )
    selected["calibration"].sort(
        key=lambda sample: (
            dataset_name(sample),
            sample.stage2.semantics.task_id,
            _stable_hash("r2-calibration-order-v1", sample.stage2.sample_id),
        )
    )
    fingerprint = hashlib.sha256()
    for partition in ("train", "calibration"):
        fingerprint.update(partition.encode())
        for sample in selected[partition]:
            fingerprint.update(sample.stage2.sample_id.encode())
            fingerprint.update(b"\0")
    audit = {
        "policy": "train-only-pair-isolated-task-balanced-v1",
        "train_count": len(selected["train"]),
        "calibration_count": len(selected["calibration"]),
        "train_pair_count": len(train_pairs),
        "calibration_pair_count": len(calibration_pairs),
        "pair_overlap_count": len(overlap),
        "counts": counts,
        "sha256": fingerprint.hexdigest(),
        "development_used": False,
        "sealed_test_used": False,
    }
    return selected["train"], selected["calibration"], audit


def load_revision2_config(
    path: Path, vocabulary_size: int
) -> tuple[dict[str, Any], Revision2SemanticMoEConfig]:
    payload = json.loads(path.read_text())
    required = {"candidate_id", "mode", "enabled"}
    if not required.issubset(payload):
        raise ValueError(f"Revision 2 config lacks {sorted(required.difference(payload))}: {path}")
    if not payload["enabled"]:
        raise ValueError("Revision 2 candidate configs must install the common MoE topology")
    values = {
        "hidden_size": 2048,
        "num_tasks": len(UNIFIED_TASKS),
        "num_concepts": vocabulary_size,
        "num_modalities": 3,
        "condition_dim": payload.get("condition_dim", 128),
        "num_specialists": payload.get("num_specialists", 4),
        "top_k": payload.get("top_k", 2),
        "capacity_factor": payload.get("capacity_factor", 1.25),
        "router_noise": payload.get("router_noise", 0.01),
        "initialization_noise": payload.get("initialization_noise", 1e-4),
        "balance_weight": payload.get("balance_weight", 0.01),
        "z_loss_weight": payload.get("z_loss_weight", 0.001),
        "modality_mi_weight": payload.get("modality_mi_weight", 0.0),
        "specialist_adapter_rank": payload.get("specialist_adapter_rank", 16),
        "use_task_condition": payload.get("use_task_condition", False),
        "use_concept_condition": payload.get("use_concept_condition", False),
        "use_modality_condition": payload.get("use_modality_condition", False),
        "use_visual_condition": payload.get("use_visual_condition", False),
        # Stage2QueryModel pools its 128-dimensional hidden query tokens before the
        # 256-dimensional output projector used by the language-prefix path.
        "visual_feature_dim": payload.get("visual_feature_dim", 128),
        "router_warmup_fraction": payload.get("router_warmup_fraction", 0.05),
        "router_noise_end_fraction": payload.get("router_noise_end_fraction", 0.85),
        "router_freeze_fraction": payload.get("router_freeze_fraction", 1.0),
        "max_task_scale": payload.get("max_task_scale", 0.0),
        "max_concept_scale": payload.get("max_concept_scale", 0.0),
        "max_modality_scale": payload.get("max_modality_scale", 0.0),
        "max_visual_scale": payload.get("max_visual_scale", 0.0),
        "semantic_start_fraction": payload.get("semantic_start_fraction", 0.6),
        "semantic_ramp_fraction": payload.get("semantic_ramp_fraction", 0.2),
        "freeze_token_router_after_semantic_start": payload.get(
            "freeze_token_router_after_semantic_start", True
        ),
        "task_mi_weight": payload.get("task_mi_weight", 0.0),
    }
    return payload, Revision2SemanticMoEConfig(**values)


def build_revision2_bridge(
    args: argparse.Namespace,
    vocabulary: ConceptVocabulary,
    config: Revision2SemanticMoEConfig,
    checkpoint: Any,
    device: torch.device,
) -> tuple[QwenVisionLanguageBridge, dict[str, Any]]:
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
    bridge.moe_controller = QwenRevision2MoEController.install(
        bridge.language_model, config, layer_fraction=1 / 3
    )
    return bridge.to(device), transfer_audit


def run_candidate(
    args: argparse.Namespace,
    config_path: Path,
    train_samples: list[VisionLanguageSample],
    calibration_samples: list[VisionLanguageSample],
    split_audit: dict[str, Any],
    vocabulary: ConceptVocabulary,
    collator: Revision3VisionLanguageCollator,
    checkpoint: Any,
    adapter_audit: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    document, config = load_revision2_config(config_path, vocabulary.size)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    bridge, transfer_audit = build_revision2_bridge(
        args, vocabulary, config, checkpoint, device
    )
    parameter_groups, optimizer_audit = optimizer_groups(bridge, args)
    optimizer = torch.optim.AdamW(parameter_groups)

    data_order_seed = args.seed + 200_003
    train_generator = torch.Generator().manual_seed(data_order_seed)
    train_loader = DataLoader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
        collate_fn=collator,
    )
    evaluation_groups = [
        (dataset_name(sample), sample.stage2.semantics.task_id)
        for sample in calibration_samples
    ]
    calibration_loader = DataLoader(
        calibration_samples,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    order_sha = data_order_sha256(
        [sample.stage2.sample_id for sample in train_samples],
        seed=data_order_seed,
        epochs=args.epochs,
    )
    output_dir = args.output_dir / document["mode"]
    trainer = Stage3ObjectiveAlignedTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(output_dir),
            epochs=args.epochs,
            amp=True,
            generation_samples=len(calibration_samples),
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 2 Train-only candidate screening",
            "candidate_id": document["candidate_id"],
            "mode": document["mode"],
            "model_config": str(config_path.resolve()),
            "model_config_sha256": sha256_file(config_path),
            "stage2_transfer": transfer_audit,
            "language_objective": "sample-balanced",
            "rgb_adapter_policy": "frozen-rgb-only-lazy-cache-overlay-v1",
            "rgb_adapter_audit": adapter_audit,
            "optimizer_groups": optimizer_audit,
            "split_audit": split_audit,
            "data_order_seed": data_order_seed,
            "data_order_sha256": order_sha,
            "development_used": False,
            "sealed_test_used": False,
        },
        evaluation_groups=evaluation_groups,
        language_objective="sample-balanced",
    )
    history = trainer.fit(train_loader, calibration_loader)
    result = {
        "candidate_id": document["candidate_id"],
        "mode": document["mode"],
        "validation": history[-1]["val"],
        "stage2_transfer": transfer_audit,
        "data_order_seed": data_order_seed,
        "data_order_sha256": order_sha,
        "initial_trainable_parameter_count": sum(
            item["parameter_count"] for item in optimizer_audit.values()
        ),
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
        args.train_per_dataset,
        args.calibration_per_dataset,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.language_learning_rate,
        args.moe_learning_rate,
        args.max_new_tokens,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("candidate budgets and learning rates must be positive")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite Revision 2 candidate seed: {args.output_dir}")
    if sha256_file(args.cache_path) != args.expected_cache_sha256:
        raise ValueError("Revision 2 candidate cache SHA mismatch")
    checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.expected_stage2_checkpoint_sha256,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Revision 2 candidate screening requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    cache = load_private_mmap_cache(args.cache_path)
    train_samples, calibration_samples, split_audit = train_only_grouped_split(
        cache["train"],
        train_per_dataset=args.train_per_dataset,
        calibration_per_dataset=args.calibration_per_dataset,
        batch_size=args.batch_size,
    )
    adapter = build_frozen_revision3_rgb_adapter(checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    adapter_audit = audit_revision3_adapter_overlay(
        train_samples[0], vocabulary, collator
    )

    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = [
        run_candidate(
            args,
            config_path,
            train_samples,
            calibration_samples,
            split_audit,
            vocabulary,
            collator,
            checkpoint,
            adapter_audit,
            device,
        )
        for config_path in args.model_configs
    ]
    order_hashes = {result["data_order_sha256"] for result in results}
    parameter_counts = {
        result["initial_trainable_parameter_count"] for result in results
    }
    checks = {
        "all_candidates_present": len(results) == len(args.model_configs),
        "identical_data_order": len(order_hashes) == 1,
        "identical_trainable_parameter_count": len(parameter_counts) == 1,
        "all_parent_transfers_exact": all(
            result["stage2_transfer"]["exact_trainable_tensor_set"] for result in results
        ),
        "pair_isolation": split_audit["pair_overlap_count"] == 0,
        "development_not_used": split_audit["development_used"] is False,
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 2 Train-only candidate screening",
        "seed": args.seed,
        "checks": checks,
        "passed": all(checks.values()),
        "cache_path": str(args.cache_path.resolve()),
        "cache_sha256": args.expected_cache_sha256,
        "split_audit": split_audit,
        "rgb_adapter_audit": adapter_audit,
        "results": results,
        "development_used": False,
        "sealed_test_used": False,
    }
    (args.output_dir / "candidate_seed_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError(f"Revision 2 candidate engineering checks failed: {checks}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
