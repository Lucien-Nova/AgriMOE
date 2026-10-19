#!/usr/bin/env python3
"""Train one pre-registered Stage 3 Revision 5 spectral-aware Seed."""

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
from agrimoe.models.language.qwen_revision5_bridge import (
    QwenRevision5VisionLanguageBridge,
)
from agrimoe.models.language.retention_bridge import semantic_token_ids
from agrimoe.models.language.revision3_transfer import (
    Revision3CheckpointState,
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from agrimoe.models.moe.qwen_revision5 import QwenRevision5MoEController
from agrimoe.models.moe.semantic_revision5 import Revision5SemanticMoEConfig
from agrimoe.models.query_former import Stage2QueryModel, Stage2TrainingModel
from agrimoe.trainers import VisionLanguageTrainerConfig
from agrimoe.trainers.stage3_revision5_spectral_trainer import (
    Stage3Revision5SpectralTrainer,
)

try:
    from scripts.train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config


REGISTERED_SEEDS = (20260861, 20260862, 20260863)
R5_TASK_COUNT = 13
SPECTRAL_DATASETS = ("BigEarthNet-S2", "WHU-Hi-HongHu", "SICKLE")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint-sha256", required=True)
    parser.add_argument("--m2-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--m2-parent-sha256", required=True)
    parser.add_argument("--r4-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--r4-parent-sha256", required=True)
    parser.add_argument("--r4-cache", type=Path, required=True)
    parser.add_argument("--r4-cache-sha256", required=True)
    parser.add_argument("--r5-cache", type=Path, required=True)
    parser.add_argument("--r5-cache-sha256", required=True)
    parser.add_argument("--r5-cache-report", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--groups-per-dataset", type=int, default=144)
    parser.add_argument("--accumulation-steps", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-4)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--warmup-ratio", type=float, default=0.05)
    parser.add_argument("--generation-samples", type=int, default=64)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--checkpoint-interval-steps", type=int, default=100)
    parser.add_argument("--max-train-batches", type=int, default=0)
    parser.add_argument("--seed", type=int, required=True)
    return parser.parse_args()


def load_config(
    path: Path, vocabulary_size: int
) -> tuple[dict[str, Any], Revision5SemanticMoEConfig]:
    document = json.loads(path.read_text())
    if document.get("candidate_id") != "R5-ExplicitSpectralAnchorTop2":
        raise ValueError("R5 runner accepts only the pre-registered candidate")
    semantic_amplitude = float(document["max_semantic_amplitude"])
    config = Revision5SemanticMoEConfig(
        hidden_size=2048,
        num_tasks=R5_TASK_COUNT,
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
        modality_mi_weight=float(document["modality_mi_weight"]),
        specialist_adapter_rank=int(document["specialist_adapter_rank"]),
        use_task_condition=True,
        use_concept_condition=True,
        use_modality_condition=True,
        use_visual_condition=True,
        visual_feature_dim=128,
        router_warmup_fraction=0.0,
        router_noise_end_fraction=1.0,
        router_freeze_fraction=1.0,
        max_task_scale=semantic_amplitude,
        max_concept_scale=semantic_amplitude,
        max_modality_scale=float(document["max_modality_amplitude"]),
        max_visual_scale=semantic_amplitude,
        semantic_start_fraction=0.0,
        semantic_ramp_fraction=1.0,
        freeze_token_router_after_semantic_start=False,
        task_mi_weight=float(document["task_mi_weight"]),
        confidence_bias=float(document["confidence_bias"]),
        router_kl_weight=float(document["router_kl_weight"]),
        disagreement_coefficient=float(document["disagreement_coefficient"]),
        spectral_expert_index=int(document["spectral_expert_index"]),
    )
    return document, config


def _expanded_tensor(source: torch.Tensor, destination: torch.Tensor) -> torch.Tensor:
    """Copy parent task rows and initialize every new row with their stable mean."""

    if (
        source.ndim < 1
        or source.ndim != destination.ndim
        or source.shape[1:] != destination.shape[1:]
        or source.shape[0] >= destination.shape[0]
    ):
        raise ValueError("tensor is not a supported task-prefix expansion")
    expanded = destination.clone()
    expanded[: source.shape[0]] = source.to(expanded.dtype)
    parent_mean = source.float().mean(dim=0).to(expanded.dtype)
    expanded[source.shape[0] :] = parent_mean
    return expanded


def load_resized_state(
    module: torch.nn.Module,
    state: dict[str, torch.Tensor],
    *,
    label: str,
    require_exact_key_set: bool = False,
) -> dict[str, Any]:
    """Load exact tensors and only the pre-registered six-to-thirteen task expansions."""

    target = module.state_dict()
    compatible: dict[str, torch.Tensor] = {}
    exact = 0
    expanded = 0
    missing = []
    for name, tensor in state.items():
        if name not in target:
            missing.append(name)
            continue
        destination = target[name]
        if tensor.shape == destination.shape:
            compatible[name] = tensor
            exact += 1
            continue
        if "task_embedding" not in name and "task_head" not in name:
            raise ValueError(f"{label} has a non-task shape mismatch: {name}")
        compatible[name] = _expanded_tensor(tensor, destination)
        expanded += 1
    if missing:
        raise ValueError(f"{label} tensors are absent from R5 topology: {missing[:8]}")
    if require_exact_key_set:
        trainable = {
            name
            for name, parameter in module.named_parameters()
            if parameter.requires_grad
        }
        if set(state) != trainable:
            absent = sorted(trainable.difference(state))
            extra = sorted(set(state).difference(trainable))
            raise ValueError(
                f"{label} trainable key mismatch: absent={absent[:4]} extra={extra[:4]}"
            )
    incompatible = module.load_state_dict(compatible, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"{label} produced unexpected keys")
    return {
        "tensor_count": len(state),
        "exact_tensors": exact,
        "expanded_task_tensors": expanded,
        "all_source_tensors_loaded": exact + expanded == len(state),
    }


def load_stage2_resized(
    bridge: QwenRevision5VisionLanguageBridge,
    checkpoint: Revision3CheckpointState,
) -> dict[str, Any]:
    audit = load_resized_state(
        bridge,
        checkpoint.bridge_state,
        label="Stage2 Revision3 parent",
        require_exact_key_set=True,
    )
    return {**checkpoint.audit, **audit, "mean_initialized_new_task_rows": True}


def load_checkpoint_overlay(
    bridge: QwenRevision5VisionLanguageBridge,
    path: Path,
    expected_sha256: str,
    *,
    label: str,
    expected_next_epoch: int,
) -> dict[str, Any]:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("next_epoch", -1)) != expected_next_epoch:
        raise ValueError(f"{label} has an unexpected next_epoch")
    state = payload.get("trainable_model")
    if not isinstance(state, dict) or not state:
        raise ValueError(f"{label} contains no trainable model state")
    audit = load_resized_state(bridge, state, label=label)
    return {
        "path": str(path.resolve()),
        "sha256": expected_sha256,
        "next_epoch": expected_next_epoch,
        **audit,
    }


def initialize_modality_branch(controller: QwenRevision5MoEController, seed: int) -> None:
    """Start at the exact R4 route while giving MSI and HSI distinct metadata vectors."""

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed + 90_001)
        for layer in controller.layers:
            embedding = layer.condition_encoder.modality_embedding
            norm = layer.condition_encoder.modality_norm
            projection = layer.router.modality_projection
            with torch.no_grad():
                embedding.weight[0].zero_()
                torch.nn.init.normal_(embedding.weight[1:], std=0.02)
                norm.weight.fill_(1.0)
                norm.bias.zero_()
                projection.weight.zero_()
                projection.bias.zero_()


def build_bridge(
    args: argparse.Namespace,
    vocabulary: ConceptVocabulary,
    config: Revision5SemanticMoEConfig,
    stage2_checkpoint: Revision3CheckpointState,
    device: torch.device,
) -> tuple[QwenRevision5VisionLanguageBridge, dict[str, Any]]:
    _, query_config = load_query_config(args.query_config)
    query_model = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=128,
        output_dim=256,
        num_tasks=R5_TASK_COUNT,
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=2048,
        query_config=query_config,
        num_layers=2,
        num_heads=4,
    )
    bridge = QwenRevision5VisionLanguageBridge.from_pretrained(
        Stage2TrainingModel(query_model),
        args.qwen_model,
        query_output_dim=256,
        use_lora=True,
        lora_rank=8,
    )
    stage2_audit = load_stage2_resized(bridge, stage2_checkpoint)
    bridge.alphanumeric_token_ids = semantic_token_ids(bridge.tokenizer)
    bridge.moe_controller = QwenRevision5MoEController.install(
        bridge.language_model, config, layer_fraction=1 / 3
    )
    m2_audit = load_checkpoint_overlay(
        bridge,
        args.m2_parent_checkpoint,
        args.m2_parent_sha256,
        label="M2 parent",
        expected_next_epoch=5,
    )
    r4_audit = load_checkpoint_overlay(
        bridge,
        args.r4_parent_checkpoint,
        args.r4_parent_sha256,
        label="R4 parent",
        expected_next_epoch=2,
    )
    initialize_modality_branch(bridge.moe_controller, args.seed)
    bridge.requires_grad_(False)
    bridge.moe_controller.configure_spectral_training()
    bridge.SYSTEM_PROMPT = (
        "You are an agricultural and Earth-observation expert. Answer concisely from the "
        "provided visual and spectral evidence."
    )
    return bridge.to(device), {
        "stage2": stage2_audit,
        "m2_parent": m2_audit,
        "r4_parent": r4_audit,
    }


class SpectralTripletBatchSampler(Sampler[list[int]]):
    """Yield balanced RGB-rehearsal/RGB/spectral triplets for one fixed epoch."""

    def __init__(
        self,
        rehearsal: list[VisionLanguageSample],
        pair_records: list[dict[str, Any]],
        *,
        groups_per_dataset: int,
        seed: int,
        max_batches: int = 0,
    ) -> None:
        if groups_per_dataset <= 0 or max_batches < 0:
            raise ValueError("invalid R5 sampler quotas")
        self.rehearsal_count = len(rehearsal)
        self.groups_per_dataset = groups_per_dataset
        self.seed = seed
        self.epoch = 0
        self.max_batches = max_batches
        self.rehearsal_by_task = {
            task_id: [
                index
                for index, sample in enumerate(rehearsal)
                if int(sample.stage2.semantics.task_id) == task_id
            ]
            for task_id in range(len(UNIFIED_TASKS))
        }
        if any(not indices for indices in self.rehearsal_by_task.values()):
            raise ValueError("R5 rehearsal cache misses a parent RGB task")
        self.pairs_by_dataset = {dataset: [] for dataset in SPECTRAL_DATASETS}
        for pair_index, record in enumerate(pair_records):
            self.pairs_by_dataset[record["dataset"]].append(pair_index)
        if any(not indices for indices in self.pairs_by_dataset.values()):
            raise ValueError("R5 paired cache misses a spectral dataset")

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    @staticmethod
    def _cycled_permutation(
        indices: list[int], count: int, generator: torch.Generator
    ) -> list[int]:
        selected = []
        while len(selected) < count:
            order = torch.randperm(len(indices), generator=generator).tolist()
            selected.extend(indices[position] for position in order)
        return selected[:count]

    def __iter__(self) -> Iterator[list[int]]:
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        pair_sequences = {
            dataset: self._cycled_permutation(
                indices, self.groups_per_dataset, generator
            )
            for dataset, indices in self.pairs_by_dataset.items()
        }
        rehearsal_sequences = {
            task_id: self._cycled_permutation(
                indices,
                math.ceil(self.__len__() / len(UNIFIED_TASKS)),
                generator,
            )
            for task_id, indices in self.rehearsal_by_task.items()
        }
        task_offsets = {task_id: 0 for task_id in self.rehearsal_by_task}
        emitted = 0
        for round_index in range(self.groups_per_dataset):
            # This fixed family order makes a two-batch smoke cover both MSI and HSI.
            for dataset in SPECTRAL_DATASETS:
                if self.max_batches and emitted >= self.max_batches:
                    return
                task_id = emitted % len(UNIFIED_TASKS)
                offset = task_offsets[task_id]
                rehearsal_index = rehearsal_sequences[task_id][offset]
                task_offsets[task_id] += 1
                pair_index = pair_sequences[dataset][round_index]
                pair_base = self.rehearsal_count + 2 * pair_index
                yield [rehearsal_index, pair_base, pair_base + 1]
                emitted += 1

    def __len__(self) -> int:
        full = self.groups_per_dataset * len(SPECTRAL_DATASETS)
        return min(full, self.max_batches) if self.max_batches else full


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


def data_order_sha(sampler: SpectralTripletBatchSampler, epochs: int) -> str:
    digest = hashlib.sha256()
    for epoch in range(epochs):
        sampler.set_epoch(epoch)
        for batch in sampler:
            digest.update(",".join(str(index) for index in batch).encode())
            digest.update(b"\n")
    return digest.hexdigest()


def flatten_pair_samples(records: list[dict[str, Any]]) -> list[VisionLanguageSample]:
    return [sample for record in records for sample in (record["rgb"], record["spectral"])]


def main() -> None:
    args = parse_args()
    is_smoke = args.max_train_batches > 0 and "smoke" in args.output_dir.name
    if args.seed not in REGISTERED_SEEDS and not is_smoke:
        raise ValueError("formal R5 runs require one of the registered Seeds")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite R5 run: {args.output_dir}")
    if not 0 < args.warmup_ratio < 1:
        raise ValueError("warmup ratio must be in (0, 1)")
    checked = (
        (args.stage2_trainable_checkpoint, args.stage2_checkpoint_sha256, "Stage2"),
        (args.m2_parent_checkpoint, args.m2_parent_sha256, "M2 parent"),
        (args.r4_parent_checkpoint, args.r4_parent_sha256, "R4 parent"),
        (args.r4_cache, args.r4_cache_sha256, "R4 cache"),
        (args.r5_cache, args.r5_cache_sha256, "R5 cache"),
    )
    for path, expected, label in checked:
        if sha256_file(path) != expected:
            raise ValueError(f"{label} SHA-256 mismatch")
    cache_report = json.loads(args.r5_cache_report.read_text())
    if not cache_report.get("passed") or cache_report.get("cache_sha256") != args.r5_cache_sha256:
        raise ValueError("R5 cache report does not authorize training")
    if cache_report["protocol"]["sha256"] != sha256_file(args.protocol):
        raise ValueError("R5 protocol changed after cache freeze")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R5 training requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    document, config = load_config(args.model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    r4_cache = load_private_mmap_cache(args.r4_cache)
    r5_cache = load_private_mmap_cache(args.r5_cache)
    if not r5_cache.get("audit", {}).get("passed"):
        raise ValueError("R5 paired cache audit did not pass")
    rehearsal = r4_cache["train"]
    pair_records = r5_cache["train_pairs"]
    train_samples = rehearsal + flatten_pair_samples(pair_records)
    development_samples = flatten_pair_samples(r5_cache["development_pairs"])
    development_samples += [
        r4_cache["calibration"][index]
        for index in r5_cache["r4_development_indices"]
    ]
    if is_smoke:
        # The engineering smoke validates two optimizer batches and one tiny evaluation only.
        development_samples = development_samples[:4]

    bridge, load_audit = build_bridge(
        args, vocabulary, config, stage2_checkpoint, device
    )
    adapter = build_frozen_revision3_rgb_adapter(stage2_checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    sampler_seed = args.seed + 700_003
    batch_sampler = SpectralTripletBatchSampler(
        rehearsal,
        pair_records,
        groups_per_dataset=args.groups_per_dataset,
        seed=sampler_seed,
        max_batches=args.max_train_batches,
    )
    train_loader = DataLoader(
        train_samples,
        batch_sampler=batch_sampler,
        collate_fn=collator,
    )
    development_loader = DataLoader(
        development_samples,
        batch_size=2,
        shuffle=False,
        collate_fn=collator,
    )
    trainable_named = [
        (name, parameter)
        for name, parameter in bridge.named_parameters()
        if parameter.requires_grad
    ]
    allowed_fragments = (
        ".condition_encoder.modality_embedding.",
        ".condition_encoder.modality_norm.",
        ".router.modality_projection.",
    )
    unexpected_trainable = [
        name for name, _ in trainable_named if not any(part in name for part in allowed_fragments)
    ]
    if not trainable_named or unexpected_trainable:
        raise RuntimeError(f"R5 parameter whitelist failed: {unexpected_trainable[:8]}")
    optimizer = torch.optim.AdamW(
        [parameter for _, parameter in trainable_named],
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
    order_sha = data_order_sha(batch_sampler, args.epochs)
    trainer = Stage3Revision5SpectralTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=args.epochs,
            accumulation_steps=args.accumulation_steps,
            max_grad_norm=1.0,
            amp=True,
            generation_samples=min(args.generation_samples, len(development_samples)),
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 5 spectral-aware routing",
            "seed": args.seed,
            "candidate": document,
            "protocol_sha256": sha256_file(args.protocol),
            "model_config_sha256": sha256_file(args.model_config),
            "checkpoint_load": load_audit,
            "r4_cache_sha256": args.r4_cache_sha256,
            "r5_cache_sha256": args.r5_cache_sha256,
            "sampler_seed": sampler_seed,
            "data_order_sha256": order_sha,
            "groups_per_dataset": args.groups_per_dataset,
            "train_batch_count": len(train_loader),
            "development_count": len(development_samples),
            "bigearthnet_formal_forward_count": 0,
            "sickle_and_whu_formal_used_for_selection": False,
        },
        language_objective="sample-balanced",
        scheduler=scheduler,
        token_distillation_weight=float(document["token_distillation_weight"]),
        rgb_route_distillation_weight=float(
            document["rgb_route_distillation_weight"]
        ),
        spectral_anchor_weight=float(document["spectral_anchor_weight"]),
        distillation_top_k=int(document["token_distillation_top_k"]),
        checkpoint_interval_steps=args.checkpoint_interval_steps,
    )
    history = trainer.fit(train_loader, development_loader)
    checkpoint_path = args.output_dir / "checkpoint_trainable.pt"
    final_train = history[-1]["train"]
    anchor_probabilities_finite = all(
        math.isfinite(final_train[name])
        for name in (
            "rgb_anchor_probability",
            "msi_anchor_probability",
            "hsi_anchor_probability",
        )
    )
    anchor_exceeds_rgb = max(
        final_train["msi_anchor_probability"],
        final_train["hsi_anchor_probability"],
    ) > final_train["rgb_anchor_probability"]
    auxiliary_loss_applied = all(
        math.isfinite(record["train"]["moe_loss"])
        and record["train"]["moe_loss"] > 0.0
        for record in history
    )
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 5 spectral-aware Seed",
        "seed": args.seed,
        "smoke_only": is_smoke,
        "candidate_id": document["candidate_id"],
        "history": history,
        "validation": history[-1]["val"],
        "data_order_sha256": order_sha,
        "trainable_parameter_count": sum(
            parameter.numel() for _, parameter in trainable_named
        ),
        "trainable_parameter_names": [name for name, _ in trainable_named],
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "engineering_checks": {
            "only_modality_branch_trainable": not unexpected_trainable,
            "all_parent_tensors_loaded": all(
                report["all_source_tensors_loaded"]
                for report in load_audit.values()
            ),
            "finite_training": all(
                math.isfinite(record["train"]["loss"]) for record in history
            ),
            # A zero value means the R2+ context-dependent auxiliary objective was skipped.
            "auxiliary_loss_applied": auxiliary_loss_applied,
            "anchor_probabilities_finite": anchor_probabilities_finite,
            "spectral_anchor_exceeds_rgb_at_train_end": (
                anchor_exceeds_rgb if not is_smoke else True
            ),
            "bigearthnet_formal_not_used": True,
            "consumed_formal_not_used_for_selection": True,
        },
    }
    summary["passed"] = all(summary["engineering_checks"].values())
    (args.output_dir / "seed_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError("R5 Seed failed engineering checks")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
