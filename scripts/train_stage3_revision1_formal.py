#!/usr/bin/env python3
"""Train one formal M0-M4 Stage 3 seed from the accepted Revision 3 parent."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from agrimoe.trainers import VisionLanguageTrainerConfig
from agrimoe.trainers.stage3_objective_aligned_trainer import (
    Stage3ObjectiveAlignedTrainer,
)

try:
    from scripts.train_stage2_vlm_acceptance import prepare_cache
    from scripts.train_stage3_moe_acceptance import (
        audit_revision3_adapter_overlay,
        build_bridge,
        dataset_name,
        load_moe_config,
    )
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import prepare_cache
    from train_stage3_moe_acceptance import (
        audit_revision3_adapter_overlay,
        build_bridge,
        dataset_name,
        load_moe_config,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cddm-root", type=Path, required=True)
    parser.add_argument("--plant-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2-checkpoint-sha256", required=True)
    parser.add_argument("--model-configs", type=Path, nargs=5, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--expected-cache-sha256", required=True)
    parser.add_argument("--train-per-dataset", type=int, required=True)
    parser.add_argument("--val-per-dataset", type=int, required=True)
    parser.add_argument("--epochs", type=int, required=True)
    parser.add_argument("--batch-size", type=int, required=True)
    parser.add_argument("--learning-rate", type=float, required=True)
    parser.add_argument("--language-learning-rate", type=float, required=True)
    parser.add_argument("--moe-learning-rate", type=float, required=True)
    parser.add_argument("--max-new-tokens", type=int, required=True)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def data_order_sha256(sample_ids: list[str], *, seed: int, epochs: int) -> str:
    """Hash every epoch permutation produced by the dedicated DataLoader RNG."""

    if not sample_ids or epochs <= 0:
        raise ValueError("data-order audit requires samples and positive epochs")
    generator = torch.Generator().manual_seed(seed)
    digest = hashlib.sha256()
    for epoch in range(epochs):
        digest.update(f"epoch={epoch}".encode())
        for index in torch.randperm(len(sample_ids), generator=generator).tolist():
            digest.update(sample_ids[index].encode())
            digest.update(b"\0")
    return digest.hexdigest()


def optimizer_groups(
    bridge: torch.nn.Module,
    args: argparse.Namespace,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[torch.nn.Parameter]] = {
        "query_bridge": [],
        "qwen_lora": [],
        "moe": [],
    }
    for name, parameter in bridge.named_parameters():
        if not parameter.requires_grad:
            continue
        if ".mlp.router." in name or ".mlp.condition_encoder." in name or (
            ".mlp.specialists." in name and ".adapter." in name
        ):
            target = "moe"
        elif name.startswith("language_model"):
            target = "qwen_lora"
        else:
            target = "query_bridge"
        groups[target].append(parameter)
    learning_rates = {
        "query_bridge": args.learning_rate,
        "qwen_lora": args.language_learning_rate,
        "moe": args.moe_learning_rate,
    }
    parameter_groups = [
        {"name": name, "params": parameters, "lr": learning_rates[name]}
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
    return parameter_groups, audit


def run_variant(
    args: argparse.Namespace,
    config_path: Path,
    train_samples: list[Any],
    development_samples: list[Any],
    vocabulary: ConceptVocabulary,
    collator: Revision3VisionLanguageCollator,
    checkpoint: Any,
    adapter_audit: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    config_document = json.loads(config_path.read_text())
    mode, moe_payload = load_moe_config(config_path, vocabulary.size)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    bridge, transfer_audit = build_bridge(
        args,
        vocabulary,
        moe_payload,
        device,
        revision3_checkpoint=checkpoint,
    )
    parameter_groups, optimizer_audit = optimizer_groups(bridge, args)
    optimizer = torch.optim.AdamW(parameter_groups)

    # A dedicated generator decouples sample order from Dense/MoE construction RNG use.
    data_order_seed = args.seed + 100_003
    train_generator = torch.Generator().manual_seed(data_order_seed)
    train_loader = DataLoader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=True,
        generator=train_generator,
        collate_fn=collator,
    )
    ordered_development = sorted(
        development_samples,
        key=lambda sample: (
            dataset_name(sample),
            sample.stage2.semantics.task_id,
            sample.stage2.sample_id,
        ),
    )
    evaluation_groups = [
        (dataset_name(sample), sample.stage2.semantics.task_id)
        for sample in ordered_development
    ]
    development_loader = DataLoader(
        ordered_development,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    order_sha = data_order_sha256(
        [sample.stage2.sample_id for sample in train_samples],
        seed=data_order_seed,
        epochs=args.epochs,
    )
    output_dir = args.output_dir / mode
    trainer = Stage3ObjectiveAlignedTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(output_dir),
            epochs=args.epochs,
            amp=True,
            generation_samples=len(ordered_development),
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 1 formal M0-M4 comparison",
            "model_id": config_document["model_id"],
            "mode": mode,
            "model_config": str(config_path.resolve()),
            "model_config_sha256": sha256_file(config_path),
            "stage2_transfer": transfer_audit,
            "stage2_checkpoint_format": "revision3",
            "language_objective": "sample-balanced",
            "rgb_adapter_policy": "frozen-rgb-only-lazy-cache-overlay-v1",
            "rgb_adapter_audit": adapter_audit,
            "optimizer_groups": optimizer_audit,
            "data_order_seed": data_order_seed,
            "data_order_sha256": order_sha,
            "train_sample_count": len(train_samples),
            "development_sample_count": len(ordered_development),
            "sealed_test_consumed": False,
        },
        evaluation_groups=evaluation_groups,
        language_objective="sample-balanced",
    )
    history = trainer.fit(train_loader, development_loader)
    result = {
        "model_id": config_document["model_id"],
        "mode": mode,
        "validation": history[-1]["val"],
        "stage2_transfer": transfer_audit,
        "data_order_seed": data_order_seed,
        "data_order_sha256": order_sha,
        "initial_trainable_parameter_count": sum(
            item["parameter_count"] for item in optimizer_audit.values()
        ),
        "moe_layer_indices": (
            list(bridge.moe_controller.layer_indices)
            if bridge.moe_controller is not None
            else []
        ),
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
        args.val_per_dataset,
        args.epochs,
        args.batch_size,
        args.learning_rate,
        args.language_learning_rate,
        args.moe_learning_rate,
        args.max_new_tokens,
    )
    if any(value <= 0 for value in positive):
        raise ValueError("formal Stage 3 budgets and learning rates must be positive")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite formal seed: {args.output_dir}")
    if sha256_file(args.cache_path) != args.expected_cache_sha256:
        raise ValueError("formal Stage 3 cache SHA mismatch")
    args.stage2_checkpoint_format = "revision3"
    args.rebuild_cache = False
    checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.expected_stage2_checkpoint_sha256,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("formal Stage 3 training requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    adapter = build_frozen_revision3_rgb_adapter(checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    train_samples, development_samples, cache_provenance = prepare_cache(args, device)
    expected_train = 2 * args.train_per_dataset
    expected_development = 2 * args.val_per_dataset
    if len(train_samples) != expected_train or len(development_samples) != expected_development:
        raise ValueError("formal Stage 3 cache sample counts do not match the locked budget")
    adapter_audit = audit_revision3_adapter_overlay(
        train_samples[0], vocabulary, collator
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    results = [
        run_variant(
            args,
            config_path,
            train_samples,
            development_samples,
            vocabulary,
            collator,
            checkpoint,
            adapter_audit,
            device,
        )
        for config_path in args.model_configs
    ]
    order_hashes = {result["data_order_sha256"] for result in results}
    model_ids = {result["model_id"] for result in results}
    checks = {
        "all_models_present": model_ids == {"M0", "M1", "M2", "M3", "M4"},
        "identical_data_order_across_models": len(order_hashes) == 1,
        "all_parent_transfers_exact": all(
            result["stage2_transfer"]["exact_trainable_tensor_set"] for result in results
        ),
        "all_checkpoints_written": all(
            Path(result["checkpoint"]["path"]).is_file() for result in results
        ),
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 1 formal M0-M4 comparison",
        "seed": args.seed,
        "checks": checks,
        "passed": all(checks.values()),
        "cache_provenance": cache_provenance,
        "rgb_adapter_audit": adapter_audit,
        "results": results,
        "sealed_test_consumed": False,
    }
    (args.output_dir / "formal_seed_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError(f"formal Stage 3 seed failed engineering checks: {checks}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
