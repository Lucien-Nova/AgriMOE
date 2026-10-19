#!/usr/bin/env python3
"""Train one pre-registered formal Stage-4 seed and freeze its best epoch."""

from __future__ import annotations

import argparse
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.data.stage4_formal import (
    HierarchicalStage4Sampler,
    HomogeneousEvaluationBatchSampler,
)
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig

try:
    from scripts.evaluate_stage3_spectral_interventions import build_bridge
except ModuleNotFoundError:
    from evaluate_stage3_spectral_interventions import build_bridge


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--spectral-index", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--epoch-size", type=int, default=48_000)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    return parser.parse_args()


def parameter_groups(model: torch.nn.Module) -> list[dict[str, Any]]:
    groups: list[list[torch.nn.Parameter]] = [[], [], []]
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        is_moe = ".mlp.router." in name or ".mlp.condition_encoder." in name or (
            ".mlp.specialists." in name and ".adapter." in name
        )
        index = 2 if is_moe else (1 if name.startswith("language_model") else 0)
        groups[index].append(parameter)
    return [
        {"params": groups[0], "lr": 2e-5},
        {"params": groups[1], "lr": 5e-6},
        {"params": groups[2], "lr": 2e-5},
    ]


def sample_metadata(sample: Any, dataset: str, task_id: int) -> dict[str, object]:
    modalities = sorted(set(int(value) for value in sample.stage2.modality_ids.tolist()))
    return {"dataset": dataset, "task_id": task_id, "modality_ids": modalities}


def load_rgb_remote(audit: dict[str, Any]) -> dict[str, tuple[list[Any], list[dict[str, object]]]]:
    output = {"train": ([], []), "development": ([], [])}
    for name, expected_sha in sorted(audit["visual"]["shard_hashes"].items()):
        path = Path(audit["build_state"]).parent / "visual" / f"{name}.pt"
        if sha256_file(path) != expected_sha:
            raise ValueError(f"formal shard changed after audit: {name}")
        payload = torch.load(path, map_location="cpu", weights_only=False)
        samples, metadata = output[payload["partition"]]
        for sample, dataset, task_id in zip(
            payload["samples"], payload["datasets"], payload["task_ids"]
        ):
            samples.append(sample)
            metadata.append(sample_metadata(sample, dataset, int(task_id)))
    return output


def load_spectral(index: dict[str, Any]) -> dict[str, tuple[list[Any], list[dict[str, object]]]]:
    output = {"train": ([], []), "development": ([], [])}
    markers = {
        "BigEarthNet-S2": "bigearthnet_vlm_cache.pt",
        "SICKLE": "train_calibration_test_cache.pt",
        "WHU-Hi-HongHu": "honghu_development_cache.pt",
    }
    source_paths = [Path(path) for path in index["sources"]]
    for partition, datasets in index["partitions"].items():
        samples, metadata = output[partition]
        for dataset, references in datasets.items():
            matches = [path for path in source_paths if path.name == markers[dataset]]
            if len(matches) != 1:
                raise ValueError(f"cannot resolve formal spectral source: {dataset}")
            source = torch.load(matches[0], map_location="cpu", weights_only=False)
            for reference in references:
                sample = source[reference["source_key"]][reference["source_index"]]
                if sample.stage2.sample_id != reference["sample_id"]:
                    raise ValueError("formal spectral reference alignment changed")
                samples.append(sample)
                metadata.append(sample_metadata(sample, dataset, int(reference["task_id"])))
            del source
    return output


def choose_epoch(history: list[dict[str, Any]]) -> dict[str, Any]:
    eligible = [
        record
        for record in history
        if record["val"]["nonempty_rate"] == 1.0
        and record["val"]["routing"]["normalized_entropy"] >= 0.5
    ]
    if not eligible:
        raise ValueError("no formal Stage-4 epoch satisfies generation and routing gates")
    return min(
        eligible,
        key=lambda record: (
            -record["val"]["macro_dataset_task_token_f1"],
            record["val"]["macro_dataset_task_loss"],
            -record["val"]["routing"]["normalized_entropy"],
            record["epoch"],
        ),
    )


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("formal Stage-4 seed output already exists")
    audit = json.loads(args.cache_audit.read_text())
    spectral_index = json.loads(args.spectral_index.read_text())
    if not audit["passed"] or not spectral_index["passed"]:
        raise ValueError("formal Stage-4 inputs have not passed")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    rgb = load_rgb_remote(audit)
    spectral = load_spectral(spectral_index)
    partitions = {}
    for partition in ("train", "development"):
        partitions[partition] = (
            rgb[partition][0] + spectral[partition][0],
            rgb[partition][1] + spectral[partition][1],
        )
    train_samples, train_metadata = partitions["train"]
    development_samples, development_metadata = partitions["development"]
    sampler = HierarchicalStage4Sampler(train_metadata, args.epoch_size, args.seed)
    groups = tuple(
        (str(item["dataset"]), int(item["task_id"])) for item in development_metadata
    )
    batch_sampler = HomogeneousEvaluationBatchSampler(groups, args.batch_size)
    stream_groups = tuple(groups[index] for batch in batch_sampler for index in batch)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    args.modality_mi_weight = 0.04
    args.condition_only_router = True
    args.visual_condition_router = True
    args.router_warmup_fraction = 0.0
    args.router_noise_end_fraction = 0.95
    args.router_freeze_fraction = 1.0
    model, load_report = build_bridge(
        args, vocabulary, device, tasks=tuple(f"frozen_task_{i}" for i in range(13))
    )
    if load_report["stage3"]["exact_tensors"] != 523:
        raise ValueError("formal Stage-4 initialization did not exact-load Stage 3")
    collator = VisionLanguageCollator(vocabulary)
    train_loader = DataLoader(
        train_samples, batch_size=args.batch_size, sampler=sampler, collate_fn=collator
    )
    development_loader = DataLoader(
        development_samples, batch_sampler=batch_sampler, collate_fn=collator
    )
    trainer = VisionLanguageTrainer(
        model,
        torch.optim.AdamW(parameter_groups(model)),
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=args.epochs,
            accumulation_steps=args.accumulation_steps,
            generation_samples=len(development_samples),
            max_new_tokens=48,
        ),
        device,
        run_config={
            "stage": "stage4_formal_seed",
            "seed": args.seed,
            "cache_audit_sha256": sha256_file(args.cache_audit),
            "spectral_index_sha256": sha256_file(args.spectral_index),
            "epoch_size": args.epoch_size,
            "checkpoint_load": load_report,
        },
        evaluation_groups=stream_groups,
    )
    logging.basicConfig(level=logging.INFO)
    history = trainer.fit(train_loader, development_loader)
    selected = choose_epoch(history)
    checkpoint = args.output_dir / f"checkpoint_epoch_{selected['epoch'] + 1:03d}.pt"
    report = {
        "format_version": 1,
        "scope": "Stage-4 formal seed checkpoint selection",
        "seed": args.seed,
        "history": history,
        "selected_epoch": selected["epoch"] + 1,
        "selected_checkpoint": str(checkpoint),
        "selected_checkpoint_sha256": sha256_file(checkpoint),
        "selection_metric": "macro_dataset_task_token_f1",
        "tie_break": ["lower macro_dataset_task_loss", "higher routing entropy"],
        "observed_family_counts_last_epoch": sampler.last_observed,
        "passed": True,
    }
    atomic_write_json(args.output_dir / "formal_seed_summary.json", report)
    print(json.dumps({"selected_epoch": report["selected_epoch"], "passed": True}, indent=2))


if __name__ == "__main__":
    main()
