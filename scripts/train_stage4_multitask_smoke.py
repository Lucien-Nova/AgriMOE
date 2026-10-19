#!/usr/bin/env python3
"""Run the preregistered Stage-4 balanced multi-task engineering smoke test."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import (
    ConceptVocabulary,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig
from scripts.evaluate_stage3_spectral_interventions import build_bridge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--moe-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--samples-per-bucket", type=int, default=1)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--language-learning-rate", type=float, default=2e-5)
    parser.add_argument("--moe-learning-rate", type=float, default=1e-4)
    parser.add_argument("--generation-samples", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260726)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sample_source(sample: VisionLanguageSample) -> str:
    prefix = sample.stage2.sample_id.split("-", 1)[0]
    if prefix == "cddm":
        return "CDDM"
    if prefix == "plant":
        return "PlantExpertVQA"
    raise ValueError(f"unsupported Stage-4 smoke cache source: {sample.stage2.sample_id}")


def select_balanced_samples(
    samples: list[VisionLanguageSample], samples_per_bucket: int
) -> tuple[list[VisionLanguageSample], dict[str, int]]:
    if samples_per_bucket <= 0:
        raise ValueError("samples_per_bucket must be positive")
    buckets: dict[tuple[str, int], list[VisionLanguageSample]] = defaultdict(list)
    for sample in samples:
        buckets[(sample_source(sample), sample.stage2.semantics.task_id)].append(sample)
    expected = {(source, task) for source in ("CDDM", "PlantExpertVQA") for task in range(6)}
    missing = sorted(expected - set(buckets))
    if missing:
        raise ValueError(f"Stage-4 smoke cache misses dataset-task buckets: {missing}")
    selected = []
    counts = {}
    for key in sorted(expected):
        if len(buckets[key]) < samples_per_bucket:
            raise ValueError(f"insufficient samples for bucket={key}")
        selected.extend(buckets[key][:samples_per_bucket])
        counts[f"{key[0]}:task_{key[1]}"] = samples_per_bucket
    return selected, counts


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Stage-4 smoke output already exists; refusing to overwrite")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train_samples, train_counts = select_balanced_samples(
        payload["train"], args.samples_per_bucket
    )
    val_samples, val_counts = select_balanced_samples(payload["val"], args.samples_per_bucket)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    # The frozen HanChuan candidate contains the six RGB tasks, four remote-sensing tasks,
    # two SICKLE tasks, and one WHU task. Build that exact 13-task topology before loading it.
    args.stage2_checkpoint = args.stage2_trainable_checkpoint
    args.stage3_checkpoint = args.stage3_trainable_checkpoint
    args.modality_mi_weight = 0.04
    args.condition_only_router = True
    args.visual_condition_router = True
    args.router_warmup_fraction = 0.0
    args.router_noise_end_fraction = 0.95
    args.router_freeze_fraction = 1.0
    tasks = tuple(f"frozen_task_{task_id}" for task_id in range(13))
    bridge, load_report = build_bridge(args, vocabulary, device, tasks=tasks)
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
    optimizer = torch.optim.AdamW(
        [
            {"params": other_parameters, "lr": args.learning_rate},
            {"params": language_parameters, "lr": args.language_learning_rate},
            {"params": moe_parameters, "lr": args.moe_learning_rate},
        ]
    )
    collator = VisionLanguageCollator(vocabulary)
    train_loader = DataLoader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    val_loader = DataLoader(val_samples, batch_size=args.batch_size, collate_fn=collator)
    model_output = args.output_dir / "full_semantic_moe"
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(model_output),
            epochs=args.epochs,
            generation_samples=args.generation_samples,
            max_new_tokens=48,
        ),
        device,
        run_config={
            "stage": "stage4_multitask_smoke",
            "task_count": len(tasks),
            "checkpoint_load": load_report,
        },
    )
    history = trainer.fit(train_loader, val_loader)
    validation = history[-1]["val"]
    result = {
        "mode": "full_semantic_moe",
        "trainable_parameters": sum(
            parameter.numel() for parameter in bridge.parameters() if parameter.requires_grad
        ),
        "validation": validation,
        "checkpoint_load": load_report,
    }
    checkpoint = model_output / "checkpoint_trainable.pt"
    history_path = model_output / "history.jsonl"
    history = [json.loads(line) for line in history_path.read_text().splitlines()]
    training_loss = history[-1]["train"]["loss"]
    checks = {
        "all_train_buckets_present": len(train_counts) == 12,
        "all_validation_buckets_present": len(val_counts) == 12,
        "finite_training_loss": math.isfinite(training_loss),
        "finite_validation_loss": math.isfinite(validation["loss"]),
        "nonempty_generation": validation["nonempty_rate"] > 0.0,
        "routing_metrics_present": "routing" in validation,
        "checkpoint_exists": checkpoint.is_file(),
    }
    summary: dict[str, Any] = {
        "protocol": "Stage4_统一多任务冒烟测试协议.md",
        "development_only": True,
        "seed": args.seed,
        "device": str(device),
        "train_count": len(train_samples),
        "validation_count": len(val_samples),
        "train_bucket_counts": train_counts,
        "validation_bucket_counts": val_counts,
        "input_sha256": {
            "cache": file_sha256(args.cache),
            "stage2_checkpoint": file_sha256(args.stage2_trainable_checkpoint),
            "stage3_checkpoint": file_sha256(args.stage3_trainable_checkpoint),
            "moe_config": file_sha256(args.moe_config),
        },
        "result": result,
        "final_training_loss": training_loss,
        "checks": checks,
        "passed": all(checks.values()),
    }
    if checkpoint.is_file():
        summary["output_checkpoint_sha256"] = file_sha256(checkpoint)
    summary_path = args.output_dir / "stage4_smoke_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({"checks": checks, "passed": summary["passed"]}, indent=2))


if __name__ == "__main__":
    main()
