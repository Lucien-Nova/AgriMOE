#!/usr/bin/env python3
"""Train one Stage 2B Revision 3 modality-isolated candidate or control arm."""

from __future__ import annotations

import argparse
import gc
import hashlib
import logging
import math
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.utils.data import DataLoader
from agrimoe.training.modality import (
    build_language_bridge,
    build_visual_tokenizer,
    dataset_groups,
    encoded_stage2_batches,
    load_metadata,
    qwen_provenance,
    require_sha256,
    set_seed,
)

from agrimoe.data import (
    ConceptVocabulary,
    OnlineVisionLanguageCollator,
    Stage2BOnlineDataset,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation import evaluate_stage2
from agrimoe.models.language.modality_isolated_bridge import (
    ModalityIsolatedVisualTokenizer,
    RGBResidualTokenAdapter,
)
from agrimoe.models.language.online_bridge import OnlineVisionLanguageBridge
from agrimoe.models.language.retention_bridge import semantic_token_ids
from agrimoe.trainers.objective_aligned_vlm_trainer import (
    LANGUAGE_OBJECTIVES,
    ObjectiveAlignedVisionLanguageTrainer,
)
from agrimoe.trainers.vision_language_trainer import VisionLanguageTrainerConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("isolated", "frozen"), required=True)
    parser.add_argument("--candidate-id", required=True)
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
    parser.add_argument("--adapter-bottleneck", type=int, required=True)
    parser.add_argument("--adapter-learning-rate", type=float, required=True)
    parser.add_argument(
        "--language-objective", choices=LANGUAGE_OBJECTIVES, required=True
    )
    parser.add_argument("--train-per-dataset", type=int, default=12000)
    parser.add_argument("--development-per-dataset", type=int, default=1200)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=1)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--bridge-learning-rate", type=float, default=1e-4)
    parser.add_argument("--lora-learning-rate", type=float, default=2e-5)
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=48)
    parser.add_argument("--verify-image-sha256", action="store_true")
    from agrimoe.training.config import parse_config_arguments
    return parse_config_arguments(parser)


def validate_revision3_args(args: argparse.Namespace) -> None:
    positive = (
        args.adapter_bottleneck,
        args.adapter_learning_rate,
        args.train_per_dataset,
        args.development_per_dataset,
        args.epochs,
        args.batch_size,
        args.accumulation_steps,
        args.bridge_learning_rate,
        args.lora_learning_rate,
        args.max_new_tokens,
    )
    if any(value <= 0 for value in positive) or args.workers < 0:
        raise ValueError("Revision 3 budgets and learning rates must be positive")
    if args.train_per_dataset % 6 or args.development_per_dataset % 6:
        raise ValueError("per-dataset budgets must be divisible by six tasks")
    if (args.development_per_dataset // 6) % args.batch_size:
        raise ValueError("Development bucket size must be divisible by batch size")
    if not args.candidate_id.strip():
        raise ValueError("Revision 3 candidate ID must be non-empty")
    if args.output_dir.exists():
        raise FileExistsError(f"Revision 3 output already exists: {args.output_dir}")


def module_state_sha256(module: nn.Module) -> str:
    """Hash every shared tensor so frozen-module identity is checked exactly."""

    digest = hashlib.sha256()
    for name, tensor in sorted(module.state_dict().items()):
        value = tensor.detach().cpu().contiguous()
        digest.update(name.encode())
        digest.update(str(value.dtype).encode())
        digest.update(str(tuple(value.shape)).encode())
        digest.update(value.view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def snapshot_trainable_module(module: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: tensor.detach().cpu().clone()
        for name, tensor in module.state_dict().items()
    }


def module_drift_report(
    module: nn.Module, reference: dict[str, torch.Tensor]
) -> dict[str, Any]:
    current = module.state_dict()
    if set(current) != set(reference):
        raise ValueError("adapter state keys changed during training")
    squared_delta = 0.0
    squared_reference = 0.0
    maximum_delta = 0.0
    finite = True
    for name, baseline in reference.items():
        value = current[name].detach().float().cpu()
        delta = value - baseline.float()
        finite = finite and bool(torch.isfinite(value).all())
        squared_delta += float(delta.square().sum())
        squared_reference += float(baseline.float().square().sum())
        maximum_delta = max(maximum_delta, float(delta.abs().max()))
    return {
        "tensor_count": len(reference),
        "relative_l2_delta": math.sqrt(
            squared_delta / max(squared_reference, 1e-30)
        ),
        "absolute_l2_delta": math.sqrt(squared_delta),
        "max_absolute_delta": maximum_delta,
        "all_adapter_tensors_finite": finite,
    }


def optimizer_groups(
    model: OnlineVisionLanguageBridge, args: argparse.Namespace
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    groups: dict[str, list[nn.Parameter]] = {
        "rgb_adapter": [],
        "bridge": [],
        "qwen_lora": [],
    }
    shared_trainable = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith("visual_tokenizer.shared_tokenizer"):
            shared_trainable.append(name)
        elif name.startswith("visual_tokenizer.rgb_adapter"):
            groups["rgb_adapter"].append(parameter)
        elif name.startswith("bridge.language_model"):
            groups["qwen_lora"].append(parameter)
        else:
            groups["bridge"].append(parameter)
    if shared_trainable:
        raise RuntimeError(f"shared visual parameters became trainable: {shared_trainable[:4]}")
    if args.arm == "isolated" and not groups["rgb_adapter"]:
        raise RuntimeError("Isolated arm has no trainable RGB adapter")
    if args.arm == "frozen" and groups["rgb_adapter"]:
        raise RuntimeError("Frozen arm unexpectedly exposes RGB adapter parameters")

    learning_rates = {
        "rgb_adapter": args.adapter_learning_rate,
        "bridge": args.bridge_learning_rate,
        "qwen_lora": args.lora_learning_rate,
    }
    payload = [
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
    return payload, audit


def main() -> None:
    args = parse_args()
    validate_revision3_args(args)
    set_seed(args.seed)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Stage 2B Revision 3 training requires CUDA")

    stage1_sha = require_sha256(
        args.stage1_checkpoint,
        args.expected_stage1_checkpoint_sha256,
        "Stage 1 transfer checkpoint",
    )
    train_records, development_records, metadata_audit = load_metadata(args)
    development_records = sorted(
        development_records,
        key=lambda record: (
            record["dataset"],
            int(record["task_id"]),
            record["sample_id"],
        ),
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
    original_allowed_count = len(bridge.alphanumeric_token_ids)
    bridge.alphanumeric_token_ids = semantic_token_ids(bridge.tokenizer)
    decoding_audit = {
        "policy": "decoded-alphanumeric-non-special-first-token-v2",
        "v1_allowed_token_count": original_allowed_count,
        "v2_allowed_token_count": len(bridge.alphanumeric_token_ids),
        "special_token_intersection_count": len(
            set(bridge.alphanumeric_token_ids).intersection(
                bridge.tokenizer.all_special_ids
            )
        ),
    }

    shared_tokenizer = build_visual_tokenizer(args)
    shared_initial_sha = module_state_sha256(shared_tokenizer)
    rgb_adapter = RGBResidualTokenAdapter(256, args.adapter_bottleneck)
    adapter_reference = snapshot_trainable_module(rgb_adapter)
    isolated_tokenizer = ModalityIsolatedVisualTokenizer(
        shared_tokenizer,
        rgb_adapter,
        adapter_trainable=args.arm == "isolated",
    )
    model = OnlineVisionLanguageBridge(
        isolated_tokenizer,
        bridge,
        unfrozen_visual_blocks=0,
    ).to(device)
    parameter_groups, optimizer_audit = optimizer_groups(model, args)
    optimizer = torch.optim.AdamW(parameter_groups)

    args.output_dir.mkdir(parents=True, exist_ok=False)
    run_config = {
        "stage": "Stage 2B Revision 3 modality-isolated adaptation",
        "candidate_id": args.candidate_id,
        "arm": args.arm,
        "seed": args.seed,
        "data": metadata_audit,
        "adapter": {
            "feature_dim": 256,
            "bottleneck_dim": args.adapter_bottleneck,
            "residual_scale": 0.1,
            "learning_rate": args.adapter_learning_rate,
            "rgb_only": True,
        },
        "language_objective": args.language_objective,
        "decoding": decoding_audit,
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
        "shared_visual_initial_sha256": shared_initial_sha,
        "sealed_test_consumed": False,
    }
    trainer = ObjectiveAlignedVisionLanguageTrainer(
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
        language_objective=args.language_objective,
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

    shared_final_sha = module_state_sha256(model.visual_tokenizer.shared_tokenizer)
    shared_audit = {
        "initial_sha256": shared_initial_sha,
        "final_sha256": shared_final_sha,
        "exact_identity": shared_initial_sha == shared_final_sha,
        "trainable_parameter_count": sum(
            parameter.numel()
            for parameter in model.visual_tokenizer.shared_tokenizer.parameters()
            if parameter.requires_grad
        ),
    }
    adapter_drift = module_drift_report(
        model.visual_tokenizer.rgb_adapter, adapter_reference
    )
    atomic_write_json(args.output_dir / "shared_visual_identity.json", shared_audit)
    atomic_write_json(args.output_dir / "adapter_drift.json", adapter_drift)
    summary = {
        "format_version": 3,
        "candidate_id": args.candidate_id,
        "arm": args.arm,
        "seed": args.seed,
        "vlm": history[-1]["val"],
        "stage2": stage2_metrics,
        "adapter": run_config["adapter"],
        "adapter_drift": adapter_drift,
        "shared_visual_identity": shared_audit,
        "language_objective": args.language_objective,
        "decoding": decoding_audit,
        "checkpoint": {
            "path": str((args.output_dir / "checkpoint_trainable.pt").resolve()),
            "sha256": sha256_file(args.output_dir / "checkpoint_trainable.pt"),
        },
        "sealed_test_consumed": False,
    }
    atomic_write_json(args.output_dir / "stage2b_revision3_summary.json", summary)
    logging.info(
        "Stage 2B Revision 3 %s seed %d complete: %s",
        args.arm,
        args.seed,
        summary["vlm"],
    )
    del trainer, optimizer, model, isolated_tokenizer, rgb_adapter, shared_tokenizer, bridge
    gc.collect()
    torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
