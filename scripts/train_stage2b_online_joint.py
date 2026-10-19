#!/usr/bin/env python3
"""Train one Stage 2B Joint or Frozen arm from a frozen Full Stage 2A checkpoint."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import random
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from agrimoe.data import (
    ConceptVocabulary,
    OnlineVisionLanguageCollator,
    Stage2BOnlineDataset,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation import evaluate_stage2
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer
from agrimoe.models.language import OnlineVisionLanguageBridge, QwenVisionLanguageBridge
from agrimoe.models.query_former import (
    DynamicQueryConfig,
    Stage2QueryModel,
    Stage2TrainingModel,
)
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig

UNIFIED_TASKS = (
    "visual_description",
    "plant_identification",
    "health_assessment",
    "disease_identification",
    "visual_symptom_analysis",
    "diagnostic_reasoning",
)
DATASETS = ("CDDM", "PlantExpertVQA")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("joint", "frozen"), required=True)
    parser.add_argument("--metadata-cache", type=Path, required=True)
    parser.add_argument("--expected-metadata-sha256", required=True)
    parser.add_argument("--stage2a-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2a-checkpoint-sha256", required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage1-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--train-per-dataset", type=int, default=12000)
    parser.add_argument("--development-per-dataset", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--visual-learning-rate", type=float, default=1e-5)
    parser.add_argument("--alignment-learning-rate", type=float, default=1e-5)
    parser.add_argument("--bridge-learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--verify-image-sha256", action="store_true")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def validate_args(args: argparse.Namespace) -> None:
    positive_values = (
        args.train_per_dataset,
        args.development_per_dataset,
        args.epochs,
        args.batch_size,
        args.accumulation_steps,
        args.visual_learning_rate,
        args.alignment_learning_rate,
        args.bridge_learning_rate,
        args.lora_learning_rate,
    )
    if any(value <= 0 for value in positive_values) or args.workers < 0:
        raise ValueError("Stage 2B budgets, learning rates, and workers are invalid")
    if args.train_per_dataset % 6 or args.development_per_dataset % 6:
        raise ValueError("per-dataset Stage 2B budgets must be divisible by six tasks")
    development_per_bucket = args.development_per_dataset // 6
    if development_per_bucket % args.batch_size:
        raise ValueError("Development bucket size must be divisible by batch size")
    if args.output_dir.exists():
        raise FileExistsError(f"Stage 2B output already exists: {args.output_dir}")


def require_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"{label} SHA mismatch: expected={expected}, actual={actual}")
    return actual


def qwen_provenance(model_root: Path) -> list[dict[str, Any]]:
    """Record local Qwen tokenizer metadata and all immutable weight shards."""

    names = ("config.json", "tokenizer_config.json", "tokenizer.json")
    paths = [model_root / name for name in names]
    paths.extend(sorted(model_root.glob("model-*.safetensors")))
    if len(paths) < len(names) + 1 or any(not path.is_file() for path in paths):
        raise FileNotFoundError(f"Qwen model directory is incomplete: {model_root}")
    return [
        {
            "path": str(path.resolve()),
            "size_bytes": path.stat().st_size,
            "sha256": sha256_file(path),
        }
        for path in paths
    ]


def load_query_config(path: Path) -> DynamicQueryConfig:
    payload = json.loads(path.read_text())
    if payload.get("query_mode") != "full":
        raise ValueError("Stage 2B formal training requires the frozen Full Query config")
    return DynamicQueryConfig(
        base_queries=payload.get("base_queries", 16),
        task_queries=payload.get("task_queries", 4),
        concept_queries=payload.get("concept_queries", 8),
        text_queries=payload.get("text_queries", 4),
        use_task=payload.get("use_task", True),
        use_concept=payload.get("use_concept", True),
        use_text=payload.get("use_text", True),
        fuse_text_into_base=payload.get("fuse_text_into_base", False),
    )


def select_balanced_records(
    records: list[dict[str, Any]], per_dataset: int
) -> list[dict[str, Any]]:
    """Take an equal deterministic prefix from every dataset-task bucket."""

    per_bucket = per_dataset // 6
    buckets: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        buckets[(record["dataset"], int(record["task_id"]))].append(record)
    expected = {(dataset, task_id) for dataset in DATASETS for task_id in range(6)}
    if set(buckets) != expected:
        raise ValueError("Stage 2B metadata does not contain all 12 dataset-task buckets")
    selected = []
    for dataset in DATASETS:
        for task_id in range(6):
            candidates = buckets[(dataset, task_id)]
            if len(candidates) < per_bucket:
                raise ValueError(f"insufficient Stage 2B samples for {dataset} task {task_id}")
            selected.extend(candidates[:per_bucket])
    return selected


def load_metadata(
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], dict[str, Any]]:
    metadata_sha = require_sha256(
        args.metadata_cache, args.expected_metadata_sha256, "Stage 2B metadata cache"
    )
    payload = torch.load(args.metadata_cache, map_location="cpu", weights_only=False)
    if payload.get("format_version") != 1:
        raise ValueError("unsupported Stage 2B metadata format")
    train = select_balanced_records(payload["train"], args.train_per_dataset)
    development = select_balanced_records(
        payload["development"], args.development_per_dataset
    )
    return train, development, {
        "metadata_cache_path": str(args.metadata_cache.resolve()),
        "metadata_cache_sha256": metadata_sha,
        "source_stage2a_cache_sha256": payload["source_stage2a_cache_sha256"],
        "train_sample_count": len(train),
        "development_sample_count": len(development),
    }


def build_visual_tokenizer(args: argparse.Namespace) -> DOFAStage1VisualTokenizer:
    visual_encoder = DOFABackboneAdapter(
        str(args.dofa_checkpoint),
        source_root=str(args.dofa_source_root),
        image_size=224,
        frozen=True,
    )
    tokenizer = DOFAStage1VisualTokenizer(
        visual_encoder,
        WavelengthAwareBandTokenizer(256),
        nn.Sequential(
            nn.LayerNorm(visual_encoder.feature_dim),
            nn.Linear(visual_encoder.feature_dim, 256),
        ),
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(args.stage1_checkpoint)
    if args.arm == "joint":
        # The formal Stage 2B arm updates exactly the final two DOFA blocks and final norm.
        tokenizer.visual_encoder.unfreeze_last_blocks(2)
        for parameter in tokenizer.alignment_projector.parameters():
            parameter.requires_grad_(True)
    return tokenizer


def build_language_bridge(
    args: argparse.Namespace, vocabulary: ConceptVocabulary
) -> tuple[QwenVisionLanguageBridge, dict[str, Any]]:
    query_model = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=128,
        output_dim=256,
        num_tasks=len(UNIFIED_TASKS),
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=2048,
        query_config=load_query_config(args.query_config),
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
    checkpoint_sha = require_sha256(
        args.stage2a_checkpoint,
        args.expected_stage2a_checkpoint_sha256,
        "Full Stage 2A checkpoint",
    )
    payload = torch.load(args.stage2a_checkpoint, map_location="cpu", weights_only=False)
    if int(payload.get("next_epoch", -1)) != 5:
        raise ValueError("Stage 2B must inherit a completed five-epoch Stage 2A checkpoint")
    incompatible = bridge.load_state_dict(payload["trainable_model"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected Stage 2A tensors: {incompatible.unexpected_keys[:8]}")
    model_names = set(bridge.state_dict())
    missing_in_model = set(payload["trainable_model"]).difference(model_names)
    if missing_in_model:
        raise ValueError(f"Stage 2A tensors were not loaded: {sorted(missing_in_model)[:8]}")
    return bridge, {
        "path": str(args.stage2a_checkpoint.resolve()),
        "sha256": checkpoint_sha,
        "next_epoch": int(payload["next_epoch"]),
        "loaded_tensor_count": len(payload["trainable_model"]),
    }


def optimizer_groups(
    model: OnlineVisionLanguageBridge, args: argparse.Namespace
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[nn.Parameter]] = {
        "dofa_last_two": [],
        "alignment_projector": [],
        "bridge": [],
        "qwen_lora": [],
    }
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("visual_tokenizer.visual_encoder"):
            groups["dofa_last_two"].append(parameter)
        elif name.startswith("visual_tokenizer.alignment_projector"):
            groups["alignment_projector"].append(parameter)
        elif name.startswith("bridge.language_model"):
            groups["qwen_lora"].append(parameter)
        else:
            groups["bridge"].append(parameter)
    learning_rates = {
        "dofa_last_two": args.visual_learning_rate,
        "alignment_projector": args.alignment_learning_rate,
        "bridge": args.bridge_learning_rate,
        "qwen_lora": args.lora_learning_rate,
    }
    optimizer_payload = [
        {
            "name": name,
            "params": parameters,
            "lr": learning_rates[name],
            "weight_decay": args.weight_decay,
        }
        for name, parameters in groups.items()
        if parameters
    ]
    audit = {
        name: {
            "tensor_count": len(parameters),
            "parameter_count": sum(parameter.numel() for parameter in parameters),
            "learning_rate": learning_rates[name],
        }
        for name, parameters in groups.items()
    }
    if args.arm == "joint" and not groups["dofa_last_two"]:
        raise RuntimeError("Joint arm has no trainable DOFA parameters")
    if args.arm == "frozen" and (groups["dofa_last_two"] or groups["alignment_projector"]):
        raise RuntimeError("Frozen control unexpectedly exposes visual parameters")
    return optimizer_payload, audit


def visual_audit_state(model: OnlineVisionLanguageBridge) -> dict[str, torch.Tensor]:
    """Snapshot only the registered visual modules for exact post-training drift checks."""

    selected = {}
    for name, tensor in model.visual_tokenizer.state_dict().items():
        is_last_block = name.startswith("visual_encoder.backbone.blocks.10.") or name.startswith(
            "visual_encoder.backbone.blocks.11."
        )
        if is_last_block or name.startswith("visual_encoder.backbone.norm.") or name.startswith(
            "alignment_projector."
        ):
            selected[name] = tensor.detach().cpu().clone()
    if not selected:
        raise RuntimeError("visual drift audit selected no tensors")
    return selected


def visual_drift_report(
    model: OnlineVisionLanguageBridge, reference: dict[str, torch.Tensor]
) -> dict[str, Any]:
    current = model.visual_tokenizer.state_dict()
    squared_delta = 0.0
    squared_reference = 0.0
    max_absolute_delta = 0.0
    finite = True
    for name, baseline in reference.items():
        value = current[name].detach().float().cpu()
        delta = value - baseline.float()
        finite = finite and bool(torch.isfinite(value).all())
        squared_delta += float(delta.square().sum())
        squared_reference += float(baseline.float().square().sum())
        max_absolute_delta = max(max_absolute_delta, float(delta.abs().max()))
    return {
        "tensor_count": len(reference),
        "relative_l2_delta": math.sqrt(squared_delta / max(squared_reference, 1e-30)),
        "max_absolute_delta": max_absolute_delta,
        "all_visual_tensors_finite": finite,
    }


def encoded_stage2_batches(
    model: OnlineVisionLanguageBridge,
    loader: Iterable[Any],
    device: torch.device,
) -> Iterable[Any]:
    model.eval()
    with torch.no_grad():
        for batch in loader:
            yield model.encode_batch(batch.to(device)).stage2


def dataset_groups(records: list[dict[str, Any]]) -> list[tuple[str, int]]:
    return [(record["dataset"], int(record["task_id"])) for record in records]


def main() -> None:
    args = parse_args()
    validate_args(args)
    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("formal Stage 2B training requires CUDA")

    stage1_sha = require_sha256(
        args.stage1_checkpoint,
        args.expected_stage1_checkpoint_sha256,
        "Stage 1 transfer checkpoint",
    )
    train_records, development_records, metadata_audit = load_metadata(args)
    development_records = sorted(
        development_records,
        key=lambda record: (record["dataset"], int(record["task_id"]), record["sample_id"]),
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    collator = OnlineVisionLanguageCollator(vocabulary)
    train_dataset = Stage2BOnlineDataset(
        train_records, verify_image_sha256=args.verify_image_sha256
    )
    development_dataset = Stage2BOnlineDataset(
        development_records, verify_image_sha256=args.verify_image_sha256
    )
    generator = torch.Generator().manual_seed(args.seed)
    loader_options = {
        "num_workers": args.workers,
        "pin_memory": True,
        "persistent_workers": args.workers > 0,
        "collate_fn": collator,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=generator,
        **loader_options,
    )
    development_loader = DataLoader(
        development_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        **loader_options,
    )

    bridge, inherited_audit = build_language_bridge(args, vocabulary)
    model = OnlineVisionLanguageBridge(
        build_visual_tokenizer(args),
        bridge,
        unfrozen_visual_blocks=2 if args.arm == "joint" else 0,
    ).to(device)
    reference_visual_state = visual_audit_state(model)
    parameter_groups, optimizer_audit = optimizer_groups(model, args)
    optimizer = torch.optim.AdamW(parameter_groups)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    run_config = {
        "stage": "Stage 2B visual-semantic joint fine-tuning",
        "arm": args.arm,
        "seed": args.seed,
        "data": metadata_audit,
        "stage1_checkpoint": {
            "path": str(args.stage1_checkpoint.resolve()),
            "sha256": stage1_sha,
        },
        "inherited_stage2a": inherited_audit,
        "dofa_checkpoint": {
            "path": str(args.dofa_checkpoint.resolve()),
            "sha256": sha256_file(args.dofa_checkpoint),
        },
        "qwen_model": {
            "path": str(args.qwen_model.resolve()),
            "files": qwen_provenance(args.qwen_model),
        },
        "query_config": {
            "path": str(args.query_config.resolve()),
            "sha256": sha256_file(args.query_config),
        },
        "optimizer_groups": optimizer_audit,
        "effective_batch_size": args.batch_size * args.accumulation_steps,
        "sealed_test_consumed": False,
    }
    trainer = VisionLanguageTrainer(
        model,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=args.epochs,
            accumulation_steps=args.accumulation_steps,
            max_grad_norm=1.0,
            amp=True,
            generation_samples=len(development_dataset),
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config=run_config,
        evaluation_groups=dataset_groups(development_records),
    )
    history = trainer.fit(train_loader, development_loader)

    stage2_metrics = evaluate_stage2(
        model.stage2_model,
        encoded_stage2_batches(model, development_loader, device),
        device,
    )
    atomic_write_json(args.output_dir / "stage2_evaluation.json", stage2_metrics)
    diagnostic_batch = next(iter(development_loader)).to(device)
    with torch.no_grad():
        encoded = model.encode_batch(diagnostic_batch)
        diagnostics = model.stage2_model(encoded.stage2)["diagnostics"]
    torch.save(
        {
            key: value.cpu() if isinstance(value, torch.Tensor) else value
            for key, value in diagnostics.items()
        },
        args.output_dir / "attention_validation.pt",
    )
    drift = visual_drift_report(model, reference_visual_state)
    atomic_write_json(args.output_dir / "visual_drift.json", drift)
    summary = {
        "format_version": 1,
        "arm": args.arm,
        "seed": args.seed,
        "vlm": history[-1]["val"],
        "stage2": stage2_metrics,
        "visual_drift": drift,
        "checkpoint": {
            "path": str((args.output_dir / "checkpoint_trainable.pt").resolve()),
            "sha256": sha256_file(args.output_dir / "checkpoint_trainable.pt"),
        },
        "sealed_test_consumed": False,
    }
    atomic_write_json(args.output_dir / "stage2b_summary.json", summary)
    logging.info("Stage 2B %s seed %d complete: %s", args.arm, args.seed, summary["vlm"])
    del trainer, optimizer, model, bridge
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
