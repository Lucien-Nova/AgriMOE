#!/usr/bin/env python3
"""Train one locked Stage 3 Revision 2 M0-M4 Train/Development seed."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary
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
    from scripts.train_stage3_revision1_formal import (
        data_order_sha256,
        optimizer_groups,
    )
    from scripts.train_stage3_revision2_candidates import (
        build_revision2_bridge,
        load_revision2_config,
    )
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config
    from train_stage3_moe_acceptance import (
        audit_revision3_adapter_overlay,
        dataset_name,
    )
    from train_stage3_revision1_formal import data_order_sha256, optimizer_groups
    from train_stage3_revision2_candidates import (
        build_revision2_bridge,
        load_revision2_config,
    )


MODEL_IDS = ("M0", "M1", "M2", "M3", "M4")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2-checkpoint-sha256", required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--expected-cache-sha256", required=True)
    parser.add_argument("--model-configs", type=Path, nargs=5, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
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


def build_dense_bridge(
    args: argparse.Namespace,
    vocabulary: ConceptVocabulary,
    checkpoint: Any,
    device: torch.device,
) -> tuple[QwenVisionLanguageBridge, dict[str, Any]]:
    """Build M0 from the same Stage 2 parent without replacing Qwen FFNs."""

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
    return bridge.to(device), transfer_audit


def build_formal_bridge(
    args: argparse.Namespace,
    config_path: Path,
    vocabulary: ConceptVocabulary,
    checkpoint: Any,
    device: torch.device,
) -> tuple[dict[str, Any], QwenVisionLanguageBridge, dict[str, Any]]:
    """Build Dense M0 or a common-topology Revision 2 MoE comparator."""

    document = json.loads(config_path.read_text())
    required = {"model_id", "candidate_id", "mode", "enabled"}
    if not required.issubset(document):
        raise ValueError(
            f"formal Revision 2 config lacks {sorted(required.difference(document))}: "
            f"{config_path}"
        )
    if document["model_id"] == "M0":
        if document["enabled"]:
            raise ValueError("M0 must retain the Dense Qwen FFN")
        bridge, transfer_audit = build_dense_bridge(
            args, vocabulary, checkpoint, device
        )
        return document, bridge, transfer_audit
    if not document["enabled"]:
        raise ValueError("M1-M4 must instantiate the common Revision 2 MoE topology")
    loaded_document, config = load_revision2_config(config_path, vocabulary.size)
    bridge, transfer_audit = build_revision2_bridge(
        args, vocabulary, config, checkpoint, device
    )
    return loaded_document, bridge, transfer_audit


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
    """Train one comparator under an identical seed, order, and data budget."""

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    document, bridge, transfer_audit = build_formal_bridge(
        args, config_path, vocabulary, checkpoint, device
    )
    parameter_groups, optimizer_audit = optimizer_groups(bridge, args)
    optimizer = torch.optim.AdamW(parameter_groups)

    # This generator is reset for every comparator so model construction RNG cannot alter data.
    data_order_seed = args.seed + 300_003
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
    development_loader = DataLoader(
        ordered_development,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    evaluation_groups = [
        (dataset_name(sample), sample.stage2.semantics.task_id)
        for sample in ordered_development
    ]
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
            generation_samples=len(ordered_development),
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 2 formal M0-M4 comparison",
            "model_id": document["model_id"],
            "candidate_id": document["candidate_id"],
            "mode": document["mode"],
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
            "development_used": True,
            "sealed_test_consumed": False,
        },
        evaluation_groups=evaluation_groups,
        language_objective="sample-balanced",
    )
    history = trainer.fit(train_loader, development_loader)
    checkpoint_path = output_dir / "checkpoint_trainable.pt"
    result = {
        "model_id": document["model_id"],
        "candidate_id": document["candidate_id"],
        "mode": document["mode"],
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
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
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
        raise ValueError("formal Revision 2 budgets and learning rates must be positive")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite formal Revision 2 seed: {args.output_dir}")
    if sha256_file(args.cache_path) != args.expected_cache_sha256:
        raise ValueError("formal Revision 2 cache SHA mismatch")

    config_documents = [json.loads(path.read_text()) for path in args.model_configs]
    if tuple(document.get("model_id") for document in config_documents) != MODEL_IDS:
        raise ValueError("formal Revision 2 configs must be ordered M0, M1, M2, M3, M4")
    checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.expected_stage2_checkpoint_sha256,
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("formal Revision 2 training requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    cache = load_private_mmap_cache(args.cache_path)
    train_samples = cache["train"]
    development_samples = cache["val"]
    if len(train_samples) != 2 * args.train_per_dataset:
        raise ValueError("formal Revision 2 Train count does not match the locked budget")
    if len(development_samples) != 2 * args.val_per_dataset:
        raise ValueError("formal Revision 2 Development count does not match the locked budget")

    adapter = build_frozen_revision3_rgb_adapter(checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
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
    parameter_counts = {
        result["model_id"]: result["initial_trainable_parameter_count"]
        for result in results
    }
    moe_parameter_counts = {parameter_counts[model_id] for model_id in MODEL_IDS[1:]}
    checks = {
        "all_models_present": {result["model_id"] for result in results}
        == set(MODEL_IDS),
        "identical_data_order_across_models": len(order_hashes) == 1,
        "identical_m1_m4_trainable_parameter_count": len(moe_parameter_counts) == 1,
        "all_parent_transfers_exact": all(
            result["stage2_transfer"]["exact_trainable_tensor_set"]
            for result in results
        ),
        "all_checkpoints_written": all(
            Path(result["checkpoint"]["path"]).is_file() for result in results
        ),
        "development_used": True,
        "sealed_test_not_used": True,
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 2 formal M0-M4 comparison",
        "seed": args.seed,
        "checks": checks,
        "passed": all(checks.values()),
        "cache_path": str(args.cache_path.resolve()),
        "cache_sha256": args.expected_cache_sha256,
        "cache_provenance": cache.get("provenance"),
        "rgb_adapter_audit": adapter_audit,
        "initial_trainable_parameter_counts": parameter_counts,
        "results": results,
        "development_used": True,
        "sealed_test_consumed": False,
    }
    (args.output_dir / "formal_seed_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError(f"formal Revision 2 seed failed engineering checks: {checks}")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
