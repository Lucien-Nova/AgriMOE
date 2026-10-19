#!/usr/bin/env python3
"""Run the non-formal Stage-4 long-training preflight before three-seed training."""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig

try:
    from scripts.evaluate_stage3_spectral_interventions import build_bridge
except ModuleNotFoundError:
    from evaluate_stage3_spectral_interventions import build_bridge


def parameter_groups(bridge: torch.nn.Module) -> list[dict[str, object]]:
    """Apply the frozen Stage-4 learning-rate split used by the accepted preflight."""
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
            target = (
                language_parameters
                if name.startswith("language_model")
                else other_parameters
            )
        target.append(parameter)
    return [
        {"params": other_parameters, "lr": 2e-5},
        {"params": language_parameters, "lr": 5e-6},
        {"params": moe_parameters, "lr": 2e-5},
    ]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20260730)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Stage-4 single-seed preflight output already exists")
    audit = json.loads(args.cache_audit.read_text())
    if not audit["passed"]:
        raise ValueError("Stage-4 full cache audit has not passed")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    for partition in ("train", "development"):
        if payload[f"{partition}_coverage"]["task_ids"] != list(range(13)):
            raise ValueError(f"{partition} preflight cache lacks task coverage")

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
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        payload["train"],
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        collate_fn=collator,
    )
    development_loader = DataLoader(
        payload["development"],
        batch_size=args.batch_size,
        collate_fn=collator,
    )
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=1,
            accumulation_steps=args.accumulation_steps,
            generation_samples=len(payload["development"]),
            max_new_tokens=48,
        ),
        device,
        run_config={
            "stage": "stage4_nonformal_single_seed_long_preflight",
            "seed": args.seed,
            "cache": str(args.cache),
            "cache_sha256": sha256_file(args.cache),
            "cache_audit_sha256": sha256_file(args.cache_audit),
            "checkpoint_load": load_report,
        },
    )
    history = trainer.fit(train_loader, development_loader)
    final = history[-1]
    checkpoint = args.output_dir / "checkpoint_trainable.pt"
    routing = final["val"].get("routing", {})
    checks = {
        "cache_audit_passed": audit["passed"],
        "all_thirteen_tasks_in_train": payload["train_coverage"]["task_ids"]
        == list(range(13)),
        "all_thirteen_tasks_in_development": payload["development_coverage"][
            "task_ids"
        ]
        == list(range(13)),
        "stage3_exact_load": load_report["stage3"]["exact_tensors"] == 523
        and load_report["stage3"]["other_skipped_tensors"] == 0,
        "finite_training_loss": math.isfinite(final["train"]["loss"]),
        "finite_development_loss": math.isfinite(final["val"]["loss"]),
        "generation_nonempty_rate_one": final["val"]["nonempty_rate"] == 1.0,
        "routing_entropy_gate": routing.get("normalized_entropy", 0.0) >= 0.5,
        "checkpoint_exists": checkpoint.is_file(),
    }
    report = {
        "format_version": 1,
        "scope": "Stage-4 non-formal single-seed long-training preflight",
        "seed": args.seed,
        "cache": str(args.cache),
        "cache_sha256": sha256_file(args.cache),
        "cache_audit": str(args.cache_audit),
        "cache_audit_sha256": sha256_file(args.cache_audit),
        "checkpoint_load": load_report,
        "history": history,
        "checks": checks,
        "passed": all(checks.values()),
        "next_requirement": (
            "launch frozen three-seed Stage-4 training"
            if all(checks.values())
            else "resolve preflight failure without changing formal gates"
        ),
    }
    atomic_write_json(args.output_dir / "single_seed_long_preflight_summary.json", report)
    print(json.dumps({"checks": checks, "passed": report["passed"]}, indent=2))


if __name__ == "__main__":
    main()
