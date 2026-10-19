#!/usr/bin/env python3
"""Train one preregistered Stage 3 Revision 4 independent-data Seed."""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import math
import random
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Sampler

from agrimoe.data import ConceptVocabulary, VisionLanguageSample
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.qwen_revision4_bridge import (
    QwenRevision4VisionLanguageBridge,
)
from agrimoe.models.language.retention_bridge import semantic_token_ids
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_bridge,
    load_revision3_checkpoint_state,
)
from agrimoe.models.moe.qwen_revision4 import QwenRevision4MoEController
from agrimoe.models.moe.semantic_revision4 import Revision4SemanticMoEConfig
from agrimoe.models.query_former import Stage2QueryModel, Stage2TrainingModel
from agrimoe.trainers import VisionLanguageTrainerConfig
from agrimoe.trainers.stage3_revision4_safety_trainer import (
    Stage3Revision4SafetyTrainer,
)

try:
    from scripts.train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config
    from scripts.train_stage3_moe_acceptance import audit_revision3_adapter_overlay
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config
    from train_stage3_moe_acceptance import audit_revision3_adapter_overlay


REGISTERED_SEEDS = (20260861, 20260862, 20260863)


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
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.03)
    parser.add_argument("--generation-samples", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--checkpoint-interval-steps", type=int, default=500)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


class TaskBalancedEpochSampler(Sampler[int]):
    """Shuffle each task independently, then interleave tasks in protocol order."""

    def __init__(self, samples: list[VisionLanguageSample], seed: int) -> None:
        self.seed = seed
        self.epoch = 0
        self.indices = {
            task_id: [
                index
                for index, sample in enumerate(samples)
                if sample.stage2.semantics.task_id == task_id
            ]
            for task_id in range(len(UNIFIED_TASKS))
        }
        sizes = {len(indices) for indices in self.indices.values()}
        if len(sizes) != 1 or not sizes or next(iter(sizes)) == 0:
            raise ValueError("R4 Train cache must be exactly task balanced")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        shuffled = {
            task: [
                indices[position]
                for position in torch.randperm(len(indices), generator=generator)
            ]
            for task, indices in self.indices.items()
        }
        for offset in range(len(next(iter(shuffled.values())))):
            for task in range(len(UNIFIED_TASKS)):
                yield shuffled[task][offset]

    def __len__(self) -> int:
        return sum(len(indices) for indices in self.indices.values())


class TaskHomogeneousBatchSampler(Sampler[list[int]]):
    """Keep formal metric batches inside one task even for small smoke partitions."""

    def __init__(self, samples: list[VisionLanguageSample], batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("evaluation batch size must be positive")
        self.batch_size = batch_size
        self.groups = [
            [
                index
                for index, sample in enumerate(samples)
                if sample.stage2.semantics.task_id == task_id
            ]
            for task_id in range(len(UNIFIED_TASKS))
        ]
        if any(not group for group in self.groups):
            raise ValueError("R4 Calibration must contain every registered task")

    def __iter__(self) -> Iterator[list[int]]:
        for group in self.groups:
            for start in range(0, len(group), self.batch_size):
                yield group[start : start + self.batch_size]

    def __len__(self) -> int:
        return sum(math.ceil(len(group) / self.batch_size) for group in self.groups)


def load_config(
    path: Path, vocabulary_size: int
) -> tuple[dict[str, Any], Revision4SemanticMoEConfig]:
    document = json.loads(path.read_text())
    if document.get("candidate_id") != "R4-SafeSemanticTop2":
        raise ValueError("R4 runner accepts only the preregistered unique candidate")
    amplitude = float(document["max_semantic_amplitude"])
    config = Revision4SemanticMoEConfig(
        hidden_size=2048,
        num_tasks=len(UNIFIED_TASKS),
        num_concepts=vocabulary_size,
        num_modalities=3,
        condition_dim=int(document["condition_dim"]),
        num_specialists=int(document["num_specialists"]),
        top_k=int(document["top_k"]),
        capacity_factor=float(document["capacity_factor"]),
        router_noise=0.0,
        initialization_noise=1e-4,
        balance_weight=float(document["load_balance_weight"]),
        z_loss_weight=0.0,
        modality_mi_weight=0.0,
        specialist_adapter_rank=int(document["specialist_adapter_rank"]),
        use_task_condition=True,
        use_concept_condition=True,
        use_modality_condition=False,
        use_visual_condition=True,
        visual_feature_dim=128,
        router_warmup_fraction=0.0,
        router_noise_end_fraction=1.0,
        router_freeze_fraction=1.0,
        max_task_scale=amplitude,
        max_concept_scale=amplitude,
        max_modality_scale=0.0,
        max_visual_scale=amplitude,
        semantic_start_fraction=0.0,
        semantic_ramp_fraction=1.0,
        freeze_token_router_after_semantic_start=False,
        task_mi_weight=float(document["task_mi_weight"]),
        confidence_bias=float(document["confidence_bias"]),
        router_kl_weight=float(document["router_kl_weight"]),
        disagreement_coefficient=float(document["disagreement_coefficient"]),
    )
    return document, config


def load_m2_parent(
    bridge: QwenRevision4VisionLanguageBridge,
    path: Path,
    expected_sha256: str,
) -> dict[str, Any]:
    """Load every R2 M2 trainable tensor before enabling only R4 branches."""

    if sha256_file(path) != expected_sha256:
        raise ValueError("M2 parent checkpoint SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("next_epoch") != 5:
        raise ValueError("R4 requires the completed five-epoch M2 parent")
    parent_state = payload.get("trainable_model")
    if not isinstance(parent_state, dict) or not parent_state:
        raise ValueError("M2 parent contains no trainable state")
    own_state = bridge.state_dict()
    mismatches = [
        name
        for name, tensor in parent_state.items()
        if name not in own_state or own_state[name].shape != tensor.shape
    ]
    if mismatches:
        raise ValueError(f"M2 parent tensor mismatch: {mismatches[:8]}")
    incompatible = bridge.load_state_dict(parent_state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected M2 parent tensors: {incompatible.unexpected_keys[:8]}")
    missing_loaded = set(parent_state).intersection(incompatible.missing_keys)
    if missing_loaded:
        raise ValueError(f"M2 parent tensors were not loaded: {sorted(missing_loaded)[:8]}")
    return {
        "path": str(path.resolve()),
        "sha256": expected_sha256,
        "tensor_count": len(parent_state),
        "next_epoch": payload["next_epoch"],
        "exact_parent_load": True,
    }


def reset_inactive_semantic_initialization(
    controller: QwenRevision4MoEController, seed: int
) -> None:
    """Seed only branches that were inactive in M2 and keep all active M2 tensors exact."""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for layer in controller.layers:
            visual = layer.condition_encoder.visual_projection
            if visual is None:
                raise RuntimeError("R4 visual condition projection is missing")
            torch.nn.init.normal_(visual[1].weight, std=0.02)
            for projection in (
                layer.router.task_projection,
                layer.router.concept_projection,
                layer.router.visual_projection,
            ):
                torch.nn.init.zeros_(projection.weight)
                torch.nn.init.zeros_(projection.bias)
            gate = layer.condition_encoder.confidence_gate.projection
            gate[0].reset_parameters()
            torch.nn.init.zeros_(gate[2].weight)
            torch.nn.init.constant_(gate[2].bias, layer.config.confidence_bias)


def build_bridge(
    args: argparse.Namespace,
    vocabulary: ConceptVocabulary,
    config: Revision4SemanticMoEConfig,
    stage2_checkpoint: Any,
    device: torch.device,
) -> tuple[QwenRevision4VisionLanguageBridge, dict[str, Any], dict[str, Any]]:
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
    bridge = QwenRevision4VisionLanguageBridge.from_pretrained(
        Stage2TrainingModel(query_model),
        args.qwen_model,
        query_output_dim=256,
        use_lora=True,
        lora_rank=8,
    )
    transfer_audit = load_revision3_bridge(bridge, stage2_checkpoint)
    bridge.alphanumeric_token_ids = semantic_token_ids(bridge.tokenizer)
    bridge.moe_controller = QwenRevision4MoEController.install(
        bridge.language_model, config, layer_fraction=1 / 3
    )
    parent_audit = load_m2_parent(
        bridge, args.m2_parent_checkpoint, args.m2_parent_sha256
    )
    reset_inactive_semantic_initialization(bridge.moe_controller, args.seed)
    bridge.requires_grad_(False)
    bridge.moe_controller.configure_student_training()
    return bridge.to(device), transfer_audit, parent_audit


def cosine_schedule(
    optimizer: torch.optim.Optimizer, total_steps: int, warmup_ratio: float
) -> torch.optim.lr_scheduler.LambdaLR:
    warmup_steps = max(1, math.ceil(total_steps * warmup_ratio))

    def factor(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        return 0.5 * (1.0 + math.cos(math.pi * min(progress, 1.0)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


def data_order_sha(samples: list[VisionLanguageSample], seed: int, epochs: int) -> str:
    digest = hashlib.sha256()
    sampler = TaskBalancedEpochSampler(samples, seed)
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for index in sampler:
            digest.update(samples[index].stage2.sample_id.encode())
            digest.update(b"\0")
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.seed not in REGISTERED_SEEDS and not str(args.output_dir).endswith("smoke"):
        raise ValueError("formal R4 runs require one of the three preregistered Seeds")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite R4 run: {args.output_dir}")
    if not 0 < args.warmup_ratio < 1:
        raise ValueError("warmup ratio must be in (0, 1)")
    checked = (
        (args.cache, args.cache_sha256, "R4 cache"),
        (args.manifest_lock, args.manifest_lock_sha256, "manifest lock"),
        (args.stage2_trainable_checkpoint, args.stage2_checkpoint_sha256, "Stage2 parent"),
    )
    for path, expected, label in checked:
        if sha256_file(path) != expected:
            raise ValueError(f"{label} SHA-256 mismatch")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R4 training requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    document, config = load_config(args.model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    cache = load_private_mmap_cache(args.cache)
    train_samples = cache["train"]
    calibration_samples = sorted(
        cache["calibration"],
        key=lambda sample: (
            sample.stage2.semantics.task_id,
            sample.stage2.sample_id,
        ),
    )
    if not train_samples or not calibration_samples:
        raise ValueError("R4 cache contains an empty partition")
    bridge, transfer_audit, parent_audit = build_bridge(
        args, vocabulary, config, stage2_checkpoint, device
    )
    adapter = build_frozen_revision3_rgb_adapter(stage2_checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    adapter_audit = audit_revision3_adapter_overlay(
        train_samples[0], vocabulary, collator
    )
    sampler_seed = args.seed + 500_003
    sampler = TaskBalancedEpochSampler(train_samples, sampler_seed)
    train_loader = DataLoader(
        train_samples,
        batch_size=args.batch_size,
        sampler=sampler,
        collate_fn=collator,
    )
    calibration_loader = DataLoader(
        calibration_samples,
        batch_sampler=TaskHomogeneousBatchSampler(
            calibration_samples, args.batch_size
        ),
        collate_fn=collator,
    )
    evaluation_groups = [
        ("PlantExpertVQA", sample.stage2.semantics.task_id)
        for sample in calibration_samples
    ]
    trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("R4 bridge has no trainable semantic parameters")
    optimizer = torch.optim.AdamW(
        trainable,
        lr=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    optimizer_steps_per_epoch = math.ceil(
        len(train_loader) / args.accumulation_steps
    )
    scheduler = cosine_schedule(
        optimizer, optimizer_steps_per_epoch * args.epochs, args.warmup_ratio
    )
    args.output_dir.mkdir(parents=True, exist_ok=False)
    order_sha = data_order_sha(train_samples, sampler_seed, args.epochs)
    trainer = Stage3Revision4SafetyTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=args.epochs,
            accumulation_steps=args.accumulation_steps,
            max_grad_norm=1.0,
            amp=True,
            generation_samples=args.generation_samples,
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 4 independent safety routing",
            "seed": args.seed,
            "candidate": document,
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
            "sampler_seed": sampler_seed,
            "data_order_sha256": order_sha,
            "train_count": len(train_samples),
            "calibration_count": len(calibration_samples),
            "development_used": False,
            "sealed_test_used": False,
            "holdout_used": False,
        },
        evaluation_groups=evaluation_groups,
        language_objective="sample-balanced",
        scheduler=scheduler,
        token_distillation_weight=float(document["token_distillation_weight"]),
        group_cvar_weight=float(document["group_cvar_weight"]),
        distillation_top_k=int(document["token_distillation_top_k"]),
        checkpoint_interval_steps=args.checkpoint_interval_steps,
    )
    history = trainer.fit(train_loader, calibration_loader)
    checkpoint_path = args.output_dir / "checkpoint_trainable.pt"
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 independent Seed",
        "seed": args.seed,
        "candidate_id": document["candidate_id"],
        "history": history,
        "validation": history[-1]["val"],
        "data_order_sha256": order_sha,
        "trainable_parameter_count": sum(parameter.numel() for parameter in trainable),
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "group_dro_weights": trainer.group_dro.weights.tolist(),
        "engineering_checks": {
            "exact_m2_parent_load": parent_audit["exact_parent_load"],
            "finite_training": all(
                math.isfinite(record["train"]["loss"]) for record in history
            ),
            "calibration_count": len(calibration_samples),
            "development_not_used": True,
            "sealed_test_not_used": True,
            "holdout_not_used": True,
        },
    }
    summary["passed"] = all(summary["engineering_checks"].values())
    (args.output_dir / "seed_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError("R4 Seed failed engineering checks")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
