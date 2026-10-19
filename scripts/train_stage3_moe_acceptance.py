#!/usr/bin/env python3
"""Run controlled Dense-to-semantic-MoE Contribution 3 development experiments."""

from __future__ import annotations

import argparse
import copy
import gc
import json
import logging
import random
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language import QwenVisionLanguageBridge
from agrimoe.models.language.retention_bridge import semantic_token_ids
from agrimoe.models.language.revision3_transfer import (
    Revision3CheckpointState,
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_bridge,
    load_revision3_checkpoint_state,
)
from agrimoe.models.moe import SemanticMoEConfig
from agrimoe.models.query_former import Stage2QueryModel, Stage2TrainingModel
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig
from agrimoe.trainers.objective_aligned_vlm_trainer import LANGUAGE_OBJECTIVES
from agrimoe.trainers.stage3_objective_aligned_trainer import (
    Stage3ObjectiveAlignedTrainer,
)

try:
    from scripts.train_stage2_vlm_acceptance import (
        UNIFIED_TASKS,
        load_query_config,
        prepare_cache,
    )
except ModuleNotFoundError:
    # Direct `python scripts/train_stage3_moe_acceptance.py` execution places `scripts/`
    # rather than the project root at sys.path[0], so use the sibling module in that mode.
    from train_stage2_vlm_acceptance import (
        UNIFIED_TASKS,
        load_query_config,
        prepare_cache,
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
    parser.add_argument(
        "--stage2-checkpoint-format",
        choices=("legacy", "revision3"),
        default="legacy",
    )
    parser.add_argument("--expected-stage2-checkpoint-sha256")
    parser.add_argument("--expected-cache-sha256")
    parser.add_argument("--rgb-adapter-bottleneck", type=int, default=128)
    parser.add_argument(
        "--language-objective",
        choices=LANGUAGE_OBJECTIVES,
        default="standard",
    )
    parser.add_argument("--moe-configs", type=Path, nargs="+", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--train-per-dataset", type=int, default=48)
    parser.add_argument("--val-per-dataset", type=int, default=24)
    parser.add_argument("--run-train-per-dataset", type=int)
    parser.add_argument("--run-val-per-dataset", type=int)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--language-learning-rate", type=float, default=2e-5)
    parser.add_argument("--moe-learning-rate", type=float, default=1e-4)
    parser.add_argument("--generation-samples", type=int, default=12)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--fair-protocol", action="store_true")
    parser.add_argument("--warmup-epochs", type=int, default=2)
    parser.add_argument("--comparison-epochs", type=int, default=3)
    parser.add_argument("--rebuild-cache", action="store_true")
    parser.add_argument("--full-development-generation", action="store_true")
    return parser.parse_args()


def load_moe_config(path: Path, vocabulary_size: int) -> tuple[str, dict[str, Any]]:
    payload = json.loads(path.read_text())
    if "mode" not in payload or "enabled" not in payload:
        raise ValueError(f"Stage 3 config lacks mode/enabled: {path}")
    values = {
        "hidden_size": 2048,
        "num_tasks": len(UNIFIED_TASKS),
        "num_concepts": vocabulary_size,
        "num_modalities": 3,
        "condition_dim": payload.get("condition_dim", 128),
        "num_specialists": payload.get("num_specialists", 4),
        "top_k": payload.get("top_k", 2),
        "capacity_factor": payload.get("capacity_factor", 1.25),
        "router_noise": payload.get("router_noise", 0.01),
        "initialization_noise": payload.get("initialization_noise", 1e-4),
        "balance_weight": payload.get("balance_weight", 0.01),
        "z_loss_weight": payload.get("z_loss_weight", 0.001),
        "train_specialists": payload.get("train_specialists", False),
        "specialist_adapter_rank": payload.get("specialist_adapter_rank", 16),
        "use_task_condition": payload.get("use_task_condition", True),
        "use_concept_condition": payload.get("use_concept_condition", True),
        "use_modality_condition": payload.get("use_modality_condition", True),
        "router_warmup_fraction": payload.get("router_warmup_fraction", 0.05),
        "router_noise_end_fraction": payload.get("router_noise_end_fraction", 0.85),
    }
    return str(payload["mode"]), {"enabled": bool(payload["enabled"]), **values}


def load_stage2_trainable_checkpoint(
    bridge: QwenVisionLanguageBridge,
    checkpoint_path: Path,
    *,
    checkpoint_format: str = "legacy",
    revision3_checkpoint: Revision3CheckpointState | None = None,
) -> dict[str, Any]:
    if checkpoint_format == "revision3":
        if revision3_checkpoint is None:
            raise ValueError("Revision 3 checkpoint state was not prepared")
        return load_revision3_bridge(bridge, revision3_checkpoint)
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    incompatible = bridge.load_state_dict(payload["trainable_model"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            f"unexpected Stage 2 checkpoint tensors: {incompatible.unexpected_keys[:8]}"
        )
    return {
        "path": str(checkpoint_path.resolve()),
        "sha256": sha256_file(checkpoint_path),
        "next_epoch": int(payload.get("next_epoch", -1)),
        "loaded_bridge_tensor_count": len(payload["trainable_model"]),
        "checkpoint_format": "legacy",
    }


def load_compatible_trainable_checkpoint(
    bridge: QwenVisionLanguageBridge,
    checkpoint_path: Path,
) -> None:
    """Load a trainable-only checkpoint after constructing the matching MoE topology."""

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    incompatible = bridge.load_state_dict(payload["trainable_model"], strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(
            f"unexpected inherited checkpoint tensors: {incompatible.unexpected_keys[:8]}"
        )


def build_bridge(
    args: argparse.Namespace,
    vocabulary: ConceptVocabulary,
    moe_payload: dict[str, Any],
    device: torch.device,
    inherited_checkpoint: Path | None = None,
    revision3_checkpoint: Revision3CheckpointState | None = None,
) -> tuple[QwenVisionLanguageBridge, dict[str, Any]]:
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
    # Load the accepted full Dynamic Query and LoRA state before cloning Dense FFNs into
    # specialists, so every Stage 3 ablation starts from the identical Contribution 2 model.
    transfer_audit = load_stage2_trainable_checkpoint(
        bridge,
        args.stage2_trainable_checkpoint,
        checkpoint_format=args.stage2_checkpoint_format,
        revision3_checkpoint=revision3_checkpoint,
    )
    if args.stage2_checkpoint_format == "revision3":
        # Stage 3 retains the accepted decoded-alphanumeric generation policy from R3.
        bridge.alphanumeric_token_ids = semantic_token_ids(bridge.tokenizer)
    if moe_payload["enabled"]:
        config_values = {key: value for key, value in moe_payload.items() if key != "enabled"}
        bridge.enable_semantic_moe(SemanticMoEConfig(**config_values), layer_fraction=1 / 3)
    if inherited_checkpoint is not None:
        load_compatible_trainable_checkpoint(bridge, inherited_checkpoint)
    return bridge.to(device), transfer_audit


def run_variant(
    args: argparse.Namespace,
    config_path: Path,
    train_samples: list[VisionLanguageSample],
    val_samples: list[VisionLanguageSample],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    *,
    inherited_checkpoint: Path | None = None,
    evaluate_each_epoch: bool = True,
    evaluate_final: bool = True,
    collator: Any | None = None,
    revision3_checkpoint: Revision3CheckpointState | None = None,
    adapter_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    mode, moe_payload = load_moe_config(config_path, vocabulary.size)
    torch.manual_seed(args.seed)
    bridge, transfer_audit = build_bridge(
        args,
        vocabulary,
        moe_payload,
        device,
        inherited_checkpoint=inherited_checkpoint,
        revision3_checkpoint=revision3_checkpoint,
    )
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
    parameter_groups = [
        {"params": other_parameters, "lr": args.learning_rate},
        {"params": language_parameters, "lr": args.language_learning_rate},
    ]
    if moe_parameters:
        parameter_groups.append({"params": moe_parameters, "lr": args.moe_learning_rate})
    optimizer = torch.optim.AdamW(parameter_groups)
    collator = collator or VisionLanguageCollator(vocabulary)
    train_loader = DataLoader(
        train_samples,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collator,
    )
    evaluation_samples = val_samples
    evaluation_groups = None
    generation_samples = args.generation_samples
    if args.full_development_generation:
        # Homogeneous dataset-task batches make the preregistered macro metric reproducible.
        evaluation_samples = sorted(
            val_samples,
            key=lambda sample: (
                dataset_name(sample),
                sample.stage2.semantics.task_id,
                sample.stage2.sample_id,
            ),
        )
        evaluation_groups = [
            (dataset_name(sample), sample.stage2.semantics.task_id)
            for sample in evaluation_samples
        ]
        generation_samples = len(evaluation_samples)
    val_loader = DataLoader(
        evaluation_samples,
        batch_size=args.batch_size,
        collate_fn=collator,
    )
    output_dir = args.output_dir / mode
    trainer_class = (
        Stage3ObjectiveAlignedTrainer
        if args.language_objective != "standard"
        else VisionLanguageTrainer
    )
    trainer_kwargs = (
        {"language_objective": args.language_objective}
        if trainer_class is Stage3ObjectiveAlignedTrainer
        else {}
    )
    trainer = trainer_class(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(output_dir),
            epochs=args.epochs,
            amp=True,
            generation_samples=generation_samples,
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=evaluate_each_epoch,
            evaluate_final=evaluate_final,
        ),
        device,
        run_config={
            "stage3_mode": mode,
            "moe_config": str(config_path),
            "stage2_transfer": transfer_audit,
            "stage2_checkpoint_format": args.stage2_checkpoint_format,
            "language_objective": args.language_objective,
            "rgb_adapter_policy": (
                "frozen-rgb-only-lazy-cache-overlay-v1"
                if args.stage2_checkpoint_format == "revision3"
                else "none"
            ),
            "rgb_adapter_audit": adapter_audit,
            "inherited_checkpoint": str(inherited_checkpoint)
            if inherited_checkpoint is not None
            else None,
        },
        evaluation_groups=evaluation_groups,
        **trainer_kwargs,
    )
    history = trainer.fit(train_loader, val_loader)
    trainable_parameters = sum(
        parameter.numel() for parameter in bridge.parameters() if parameter.requires_grad
    )
    result = {
        "mode": mode,
        "trainable_parameters": trainable_parameters,
        "validation": history[-1]["val"],
        "stage2_transfer": transfer_audit,
        "moe_layer_indices": (
            list(bridge.moe_controller.layer_indices)
            if bridge.moe_controller is not None
            else []
        ),
    }
    del trainer, optimizer, bridge
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


def bootstrap_mean_interval(
    values: list[float],
    *,
    seed: int = 0,
    resamples: int = 10_000,
) -> tuple[float, float]:
    if not values:
        raise ValueError("bootstrap requires at least one value")
    generator = np.random.default_rng(seed)
    array = np.asarray(values, dtype=np.float64)
    indices = generator.integers(0, len(array), size=(resamples, len(array)))
    means = array[indices].mean(axis=1)
    lower, upper = np.quantile(means, [0.025, 0.975])
    return float(lower), float(upper)


def aggregate_seed_results(seed_results: list[dict[str, Any]]) -> dict[str, Any]:
    modes = sorted({result["mode"] for run in seed_results for result in run["results"]})
    aggregate: dict[str, Any] = {}
    for mode in modes:
        variants = [
            next(result for result in run["results"] if result["mode"] == mode)
            for run in seed_results
        ]
        metrics: dict[str, Any] = {}
        for metric_name in ("loss", "token_f1", "rouge_l"):
            values = [float(variant["validation"][metric_name]) for variant in variants]
            interval = bootstrap_mean_interval(values)
            metrics[metric_name] = {
                "values": values,
                "mean": float(np.mean(values)),
                "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                "bootstrap_95_ci": list(interval),
            }
        routing_keys = (
            "normalized_entropy",
            "task_expert_mutual_information",
            "concept_expert_mutual_information",
        )
        routing = {}
        for key in routing_keys:
            values = [
                float(variant["validation"].get("routing", {}).get(key, 0.0))
                for variant in variants
            ]
            routing[key] = {"values": values, "mean": float(np.mean(values))}
        aggregate[mode] = {"metrics": metrics, "routing": routing}

    semantic_values = aggregate["full_semantic_moe"]["metrics"]["token_f1"]["values"]
    standard_values = aggregate["standard_moe"]["metrics"]["token_f1"]["values"]
    paired_differences = [
        semantic - standard
        for semantic, standard in zip(semantic_values, standard_values)
    ]
    aggregate["paired_semantic_minus_standard"] = {
        "values": paired_differences,
        "mean": float(np.mean(paired_differences)),
        "std": float(np.std(paired_differences, ddof=1))
        if len(paired_differences) > 1
        else 0.0,
        "bootstrap_95_ci": list(bootstrap_mean_interval(paired_differences)),
    }
    return aggregate


def assess_fair_gate(aggregate: dict[str, Any]) -> dict[str, Any]:
    semantic = aggregate["full_semantic_moe"]
    standard = aggregate["standard_moe"]
    dense = aggregate["dense"]
    paired = aggregate["paired_semantic_minus_standard"]
    checks = {
        "semantic_mean_beats_dense": semantic["metrics"]["token_f1"]["mean"]
        > dense["metrics"]["token_f1"]["mean"],
        "semantic_mean_beats_standard": paired["mean"] > 0,
        "semantic_wins_at_least_two_seeds": sum(value > 0 for value in paired["values"])
        >= 2,
        "experts_do_not_collapse": semantic["routing"]["normalized_entropy"]["mean"]
        >= 0.5,
        "task_relation_exceeds_standard": semantic["routing"]
        ["task_expert_mutual_information"]["mean"]
        > standard["routing"]["task_expert_mutual_information"]["mean"],
    }
    return {"passed": all(checks.values()), "checks": checks}


def combine_fair_summaries(summaries: list[dict[str, Any]]) -> dict[str, Any]:
    """Combine independently executed seed jobs into one paired fair-protocol report."""

    if not summaries:
        raise ValueError("at least one fair-protocol summary is required")
    seed_results = [result for summary in summaries for result in summary["seed_results"]]
    seeds = [int(result["seed"]) for result in seed_results]
    if len(seeds) != len(set(seeds)):
        raise ValueError("fair summaries contain duplicate seeds")
    aggregate = aggregate_seed_results(seed_results)
    protocol = dict(summaries[0]["protocol"])
    protocol["seeds"] = sorted(seeds)
    protocol["parallel_seed_jobs_combined"] = True
    return {
        "protocol": protocol,
        "seed_results": sorted(seed_results, key=lambda result: result["seed"]),
        "aggregate": aggregate,
        "gate": assess_fair_gate(aggregate),
    }


def run_fair_protocol(
    args: argparse.Namespace,
    train_samples: list[VisionLanguageSample],
    val_samples: list[VisionLanguageSample],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    *,
    collator: Any | None = None,
    revision3_checkpoint: Revision3CheckpointState | None = None,
    adapter_audit: dict[str, Any] | None = None,
) -> dict[str, Any]:
    configs_by_mode = {
        load_moe_config(path, vocabulary.size)[0]: path for path in args.moe_configs
    }
    required = {"dense", "standard_moe", "full_semantic_moe"}
    missing = sorted(required.difference(configs_by_mode))
    if missing:
        raise ValueError(f"fair protocol lacks required configs: {missing}")
    seeds = args.seeds or [args.seed]
    seed_results = []
    for seed in seeds:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        seed_root = args.output_dir / f"seed_{seed}"
        warmup_args = copy.copy(args)
        warmup_args.seed = seed
        warmup_args.epochs = args.warmup_epochs
        warmup_args.output_dir = seed_root / "standard_warmup"
        run_variant(
            warmup_args,
            configs_by_mode["standard_moe"],
            train_samples,
            val_samples,
            vocabulary,
            device,
            evaluate_each_epoch=False,
            evaluate_final=False,
            collator=collator,
            revision3_checkpoint=revision3_checkpoint,
            adapter_audit=adapter_audit,
        )
        shared_checkpoint = (
            warmup_args.output_dir / "standard_moe" / "checkpoint_trainable.pt"
        )

        comparison_results = []
        for mode, config_path in configs_by_mode.items():
            comparison_args = copy.copy(args)
            comparison_args.seed = seed
            comparison_args.output_dir = seed_root / "comparison"
            is_dense = mode == "dense"
            comparison_args.epochs = (
                args.warmup_epochs + args.comparison_epochs
                if is_dense
                else args.comparison_epochs
            )
            comparison_results.append(
                run_variant(
                    comparison_args,
                    config_path,
                    train_samples,
                    val_samples,
                    vocabulary,
                    device,
                    inherited_checkpoint=None if is_dense else shared_checkpoint,
                    evaluate_each_epoch=False,
                    collator=collator,
                    revision3_checkpoint=revision3_checkpoint,
                    adapter_audit=adapter_audit,
                )
            )
        seed_results.append(
            {
                "seed": seed,
                "shared_standard_checkpoint": str(shared_checkpoint),
                "results": comparison_results,
                "gate": assess_gate(comparison_results),
            }
        )
    aggregate = aggregate_seed_results(seed_results)
    return {
        "protocol": {
            "seeds": seeds,
            "warmup_epochs": args.warmup_epochs,
            "comparison_epochs": args.comparison_epochs,
            "train_per_dataset": args.train_per_dataset,
            "val_per_dataset": args.val_per_dataset,
            "shared_standard_initialization": True,
        },
        "seed_results": seed_results,
        "aggregate": aggregate,
        "gate": assess_fair_gate(aggregate),
    }


def assess_gate(results: list[dict[str, Any]]) -> dict[str, Any]:
    by_mode = {result["mode"]: result for result in results}
    required = {"dense", "standard_moe", "full_semantic_moe"}
    missing = sorted(required.difference(by_mode))
    if missing:
        return {"passed": False, "evaluated": False, "reason": f"missing variants: {missing}"}
    dense_score = by_mode["dense"]["validation"]["token_f1"]
    standard = by_mode["standard_moe"]["validation"]
    semantic = by_mode["full_semantic_moe"]["validation"]
    routing = semantic.get("routing", {})
    checks = {
        "semantic_beats_dense": semantic["token_f1"] > dense_score,
        "semantic_beats_standard_moe": semantic["token_f1"] > standard["token_f1"],
        "experts_do_not_collapse": routing.get("normalized_entropy", 0.0) >= 0.5,
        "task_expert_relation_detected": routing.get(
            "task_expert_mutual_information", 0.0
        )
        > standard.get("routing", {}).get("task_expert_mutual_information", 0.0),
    }
    return {"passed": all(checks.values()), "evaluated": True, "checks": checks}


def dataset_name(sample: VisionLanguageSample) -> str:
    """Recover the immutable source label from the reviewed Stage 2 sample ID."""

    sample_id = sample.stage2.sample_id
    if sample_id.startswith("cddm-"):
        return "CDDM"
    if sample_id.startswith("plant-expert-"):
        return "PlantExpertVQA"
    raise ValueError(f"unknown Stage 2 source for sample_id={sample_id}")


def audit_revision3_adapter_overlay(
    sample: VisionLanguageSample,
    vocabulary: ConceptVocabulary,
    collator: Revision3VisionLanguageCollator,
) -> dict[str, Any]:
    """Prove that the accepted adapter changes RGB and exactly bypasses spectral tokens."""

    base_collator = VisionLanguageCollator(vocabulary)
    base = base_collator([sample])
    adapted = collator([sample])
    rgb_delta = (
        adapted.stage2.visual_tokens - base.stage2.visual_tokens
    ).abs().max()

    spectral_stage2 = replace(
        sample.stage2,
        modality_ids=torch.ones_like(sample.stage2.modality_ids),
    )
    spectral_sample = replace(sample, stage2=spectral_stage2)
    spectral_base = base_collator([spectral_sample])
    spectral_adapted = collator([spectral_sample])
    spectral_identity = torch.equal(
        spectral_base.stage2.visual_tokens,
        spectral_adapted.stage2.visual_tokens,
    )
    audit = {
        "policy": "frozen-rgb-only-lazy-cache-overlay-v1",
        "sample_id": sample.stage2.sample_id,
        "rgb_max_absolute_delta": float(rgb_delta),
        "rgb_changed": bool(rgb_delta > 0),
        "synthetic_spectral_exact_identity": spectral_identity,
    }
    if not audit["rgb_changed"] or not spectral_identity:
        raise RuntimeError(f"Revision 3 adapter overlay audit failed: {audit}")
    return audit


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    positive_limits = (
        args.train_per_dataset,
        args.val_per_dataset,
        args.run_train_per_dataset or args.train_per_dataset,
        args.run_val_per_dataset or args.val_per_dataset,
        args.rgb_adapter_bottleneck,
        args.max_new_tokens,
    )
    if any(value <= 0 for value in positive_limits):
        raise ValueError("Stage 3 sample limits and adapter bottleneck must be positive")
    if args.expected_cache_sha256:
        observed_cache_sha = sha256_file(args.cache_path)
        if observed_cache_sha != args.expected_cache_sha256:
            raise ValueError(
                "Stage 3 cache SHA-256 mismatch: "
                f"expected={args.expected_cache_sha256} observed={observed_cache_sha}"
            )
    revision3_checkpoint = None
    collator: Any | None = None
    adapter_audit = None
    if args.stage2_checkpoint_format == "revision3":
        if not args.expected_stage2_checkpoint_sha256:
            raise ValueError("Revision 3 transfer requires the expected parent checkpoint SHA")
        revision3_checkpoint = load_revision3_checkpoint_state(
            args.stage2_trainable_checkpoint,
            expected_sha256=args.expected_stage2_checkpoint_sha256,
        )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    if revision3_checkpoint is not None:
        adapter = build_frozen_revision3_rgb_adapter(
            revision3_checkpoint,
            bottleneck_dim=args.rgb_adapter_bottleneck,
        )
        collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    train_samples, val_samples, cache_provenance = prepare_cache(args, device)
    # The reusable C2 cache may contain a larger protocol. C2 stores alternating CDDM and
    # PlantExpertVQA samples, so taking 2*N preserves equal dataset representation here.
    run_train_per_dataset = args.run_train_per_dataset or args.train_per_dataset
    run_val_per_dataset = args.run_val_per_dataset or args.val_per_dataset
    if run_train_per_dataset > args.train_per_dataset:
        raise ValueError("run train limit cannot exceed the validated cache selection")
    if run_val_per_dataset > args.val_per_dataset:
        raise ValueError("run validation limit cannot exceed the validated cache selection")
    train_samples = train_samples[: 2 * run_train_per_dataset]
    val_samples = val_samples[: 2 * run_val_per_dataset]
    if isinstance(collator, Revision3VisionLanguageCollator):
        adapter_audit = audit_revision3_adapter_overlay(
            train_samples[0], vocabulary, collator
        )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.fair_protocol:
        summary = run_fair_protocol(
            args,
            train_samples,
            val_samples,
            vocabulary,
            device,
            collator=collator,
            revision3_checkpoint=revision3_checkpoint,
            adapter_audit=adapter_audit,
        )
        output_path = args.output_dir / "fair_acceptance_summary.json"
    else:
        results = [
            run_variant(
                args,
                path,
                train_samples,
                val_samples,
                vocabulary,
                device,
                collator=collator,
                revision3_checkpoint=revision3_checkpoint,
                adapter_audit=adapter_audit,
            )
            for path in args.moe_configs
        ]
        summary = {
            "results": results,
            "gate": assess_gate(results),
            "cache_provenance": cache_provenance,
            "rgb_adapter_audit": adapter_audit,
        }
        output_path = args.output_dir / "acceptance_summary.json"
    output_path.write_text(json.dumps(summary, indent=2) + "\n")
    logging.info("Contribution 3 development gate: %s", summary["gate"])


if __name__ == "__main__":
    main()
