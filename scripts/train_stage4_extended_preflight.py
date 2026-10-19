#!/usr/bin/env python3
"""Train one epoch on the four-dataset Stage-4 extended preflight cache."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.formal import file_sha256
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig
from scripts.evaluate_stage3_spectral_interventions import build_bridge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260727)
    return parser.parse_args()


def cache_coverage(samples: list[VisionLanguageSample]) -> dict[str, Any]:
    source_counts = Counter(
        str(sample.stage2.sample_id).split("-", 2)[1] for sample in samples
    )
    task_ids = sorted({sample.stage2.semantics.task_id for sample in samples})
    return {
        "source_counts": dict(source_counts),
        "task_ids": task_ids,
        "all_sources_present": len(source_counts) == 4,
        "rgb_and_remote_tasks_present": task_ids == list(range(10)),
    }


def parameter_groups(bridge: torch.nn.Module) -> list[dict[str, Any]]:
    language_parameters = []
    moe_parameters = []
    other_parameters = []
    for name, parameter in bridge.named_parameters():
        if not parameter.requires_grad:
            continue
        if ".mlp.router." in name or ".mlp.condition_encoder." in name or (
            ".mlp.specialists." in name and ".adapter." in name
        ):
            target = moe_parameters
        else:
            target = language_parameters if name.startswith("language_model") else other_parameters
        target.append(parameter)
    return [
        {"params": other_parameters, "lr": 2e-5},
        {"params": language_parameters, "lr": 5e-6},
        {"params": moe_parameters, "lr": 2e-5},
    ]


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Stage-4 extended preflight output already exists")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train_samples = payload["train"]
    development_samples = payload["development"]
    train_coverage = cache_coverage(train_samples)
    development_coverage = cache_coverage(development_samples)
    if not train_coverage["all_sources_present"] or not development_coverage["all_sources_present"]:
        raise ValueError("extended preflight cache does not cover all four datasets")
    if not train_coverage["rgb_and_remote_tasks_present"]:
        raise ValueError("extended preflight cache does not cover task IDs 0 through 9")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    args.modality_mi_weight = 0.04
    args.condition_only_router = True
    args.visual_condition_router = True
    args.router_warmup_fraction = 0.0
    args.router_noise_end_fraction = 0.95
    args.router_freeze_fraction = 1.0
    tasks = tuple(f"frozen_task_{task_id}" for task_id in range(13))
    bridge, load_report = build_bridge(args, vocabulary, device, tasks=tasks)
    optimizer = torch.optim.AdamW(parameter_groups(bridge))
    collator = VisionLanguageCollator(vocabulary)
    train_loader = DataLoader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    development_loader = DataLoader(
        development_samples,
        batch_size=args.batch_size,
        collate_fn=collator,
    )
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=1,
            generation_samples=len(development_samples),
            max_new_tokens=48,
        ),
        device,
        run_config={
            "stage": "stage4_extended_four_dataset_preflight",
            "cache": str(args.cache),
            "cache_sha256": file_sha256(args.cache),
            "checkpoint_load": load_report,
        },
    )
    history = trainer.fit(train_loader, development_loader)
    checkpoint = args.output_dir / "checkpoint_trainable.pt"
    final = history[-1]
    checks = {
        "all_train_sources_present": train_coverage["all_sources_present"],
        "all_development_sources_present": development_coverage["all_sources_present"],
        "tasks_zero_through_nine_present": train_coverage["rgb_and_remote_tasks_present"],
        "stage3_exact_load": load_report["stage3"]["exact_tensors"] == 523
        and load_report["stage3"]["other_skipped_tensors"] == 0,
        "finite_training_loss": math.isfinite(final["train"]["loss"]),
        "finite_development_loss": math.isfinite(final["val"]["loss"]),
        "nonempty_generation": final["val"]["nonempty_rate"] == 1.0,
        "routing_metrics_present": "routing" in final["val"],
        "checkpoint_exists": checkpoint.is_file(),
    }
    report = {
        "format_version": 1,
        "scope": "Stage-4 four-dataset one-epoch preflight; development only",
        "seed": args.seed,
        "cache": str(args.cache),
        "cache_sha256": file_sha256(args.cache),
        "train_coverage": train_coverage,
        "development_coverage": development_coverage,
        "checkpoint_load": load_report,
        "history": history,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint) if checkpoint.is_file() else None,
        "checks": checks,
        "passed": all(checks.values()),
    }
    report_path = args.output_dir / "extended_preflight_summary.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"checks": checks, "passed": report["passed"]}, indent=2))


if __name__ == "__main__":
    main()
