#!/usr/bin/env python3
"""Evaluate the frozen Revision 2 M2 Teacher on R4 Independent-Calibration."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig

try:
    from scripts.train_stage2_vlm_acceptance import UNIFIED_TASKS
    from scripts.train_stage3_moe_acceptance import audit_revision3_adapter_overlay
    from scripts.train_stage3_revision4_seed import (
        TaskHomogeneousBatchSampler,
        build_bridge,
        load_config,
    )
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import UNIFIED_TASKS
    from train_stage3_moe_acceptance import audit_revision3_adapter_overlay
    from train_stage3_revision4_seed import (
        TaskHomogeneousBatchSampler,
        build_bridge,
        load_config,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint-sha256", required=True)
    parser.add_argument("--m2-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--m2-parent-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--manifest-lock", type=Path, required=True)
    parser.add_argument("--manifest-lock-sha256", required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--generation-samples", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--seed", type=int, default=20260861)
    return parser.parse_args()


def _finite_metrics(metrics: dict[str, Any]) -> bool:
    scalar_names = (
        "loss",
        "exact_match",
        "token_f1",
        "rouge_l",
        "macro_dataset_task_token_f1",
        "macro_dataset_task_loss",
    )
    scalars = [float(metrics[name]) for name in scalar_names]
    for task_metrics in metrics["dataset_task_metrics"].values():
        scalars.extend(
            (float(task_metrics["token_f1"]), float(task_metrics["loss"]))
        )
    return all(math.isfinite(value) for value in scalars)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite frozen B0 evaluation: {args.output_dir}")
    if args.batch_size <= 0 or args.generation_samples <= 0:
        raise ValueError("B0 evaluation budgets must be positive")
    checked = (
        (args.cache, args.cache_sha256, "R4 cache"),
        (args.manifest_lock, args.manifest_lock_sha256, "manifest lock"),
        (
            args.stage2_trainable_checkpoint,
            args.stage2_checkpoint_sha256,
            "Stage 2 parent",
        ),
        (args.m2_parent_checkpoint, args.m2_parent_sha256, "M2 parent"),
    )
    for path, expected, label in checked:
        if sha256_file(path) != expected:
            raise ValueError(f"{label} SHA-256 mismatch")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("full R4 B0 generation requires CUDA")

    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    document, model_config = load_config(args.model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    cache = load_private_mmap_cache(args.cache)
    calibration_samples = sorted(
        cache["calibration"],
        key=lambda sample: (
            sample.stage2.semantics.task_id,
            sample.stage2.sample_id,
        ),
    )
    if len(calibration_samples) != args.generation_samples:
        raise ValueError("B0 must generate the complete frozen Calibration partition")
    task_counts = {
        task_id: sum(
            sample.stage2.semantics.task_id == task_id
            for sample in calibration_samples
        )
        for task_id in range(len(UNIFIED_TASKS))
    }
    if len(set(task_counts.values())) != 1 or min(task_counts.values()) <= 0:
        raise ValueError("R4 Calibration is not balanced across all registered tasks")

    bridge, transfer_audit, parent_audit = build_bridge(
        args, vocabulary, model_config, stage2_checkpoint, device
    )
    adapter = build_frozen_revision3_rgb_adapter(stage2_checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    adapter_audit = audit_revision3_adapter_overlay(
        calibration_samples[0], vocabulary, collator
    )
    loader = DataLoader(
        calibration_samples,
        batch_sampler=TaskHomogeneousBatchSampler(
            calibration_samples, args.batch_size
        ),
        collate_fn=collator,
    )
    groups = [
        ("PlantExpertVQA", sample.stage2.semantics.task_id)
        for sample in calibration_samples
    ]

    # VisionLanguageTrainer owns the accepted generation and metric implementation. The
    # zero-LR optimizer is never stepped; it only satisfies the trainer's evaluation API.
    trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.0)
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=1,
            accumulation_steps=1,
            amp=True,
            generation_samples=args.generation_samples,
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 4 frozen M2 Calibration baseline",
            "baseline_id": "B0-M2-Teacher",
            "candidate_config": document,
            "model_config_sha256": sha256_file(args.model_config),
            "stage2_transfer": transfer_audit,
            "m2_parent": parent_audit,
            "manifest_lock": {
                "path": str(args.manifest_lock.resolve()),
                "sha256": args.manifest_lock_sha256,
            },
            "cache": {
                "path": str(args.cache.resolve()),
                "sha256": args.cache_sha256,
            },
            "rgb_adapter_audit": adapter_audit,
            "calibration_count": len(calibration_samples),
            "training_performed": False,
            "development_used": False,
            "retained_test_used": False,
            "sealed_test_used": False,
            "holdout_used": False,
        },
        evaluation_groups=groups,
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("B0 evaluation requires the loaded M2 Router")
    # teacher_routing disables every R4 semantic branch and makes M2 routing deterministic.
    with controller.teacher_routing():
        metrics = trainer.evaluate(loader)

    task_metrics = metrics.get("dataset_task_metrics", {})
    expected_task_keys = {
        f"PlantExpertVQA::task_{task_id}" for task_id in range(len(UNIFIED_TASKS))
    }
    engineering_checks = {
        "exact_m2_parent_load": parent_audit["exact_parent_load"],
        "no_training_performed": True,
        "calibration_count_matches": metrics["generation_sample_count"]
        == len(calibration_samples),
        "all_generations_nonempty": metrics["nonempty_rate"] == 1.0,
        "all_metrics_finite": _finite_metrics(metrics),
        "all_tasks_present": set(task_metrics) == expected_task_keys,
        "development_not_used": True,
        "retained_test_not_used": True,
        "sealed_test_not_used": True,
        "holdout_not_used": True,
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 frozen M2 Calibration baseline",
        "baseline_id": "B0-M2-Teacher",
        "seed_policy": "deterministic-single-forward-shared-by-three-paired-Seeds",
        "validation": metrics,
        "m2_parent": parent_audit,
        "manifest_lock_sha256": args.manifest_lock_sha256,
        "cache_sha256": args.cache_sha256,
        "model_config_sha256": sha256_file(args.model_config),
        "engineering_checks": engineering_checks,
        "passed": all(engineering_checks.values()),
    }
    summary_path = args.output_dir / "baseline_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["passed"]:
        raise RuntimeError("frozen M2 Calibration baseline failed engineering checks")


if __name__ == "__main__":
    main()
