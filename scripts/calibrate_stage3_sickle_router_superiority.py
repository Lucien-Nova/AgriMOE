#!/usr/bin/env python3
"""Calibrate a frozen residual-expert Router to outperform random train routing."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator

try:
    from scripts.evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
        build_checks,
        identify_experts,
        split_task_samples,
        validate_checkpoint_vocabulary,
    )
    from scripts.evaluate_stage3_spectral_interventions import (
        PairedBatchSampler,
        build_bridge,
        evaluate_domain,
        load_resized_trainable_state,
    )
except ModuleNotFoundError:
    from evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
        build_checks,
        identify_experts,
        split_task_samples,
        validate_checkpoint_vocabulary,
    )
    from evaluate_stage3_spectral_interventions import (
        PairedBatchSampler,
        build_bridge,
        evaluate_domain,
        load_resized_trainable_state,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sickle-cache", type=Path, required=True)
    parser.add_argument("--rgb-cache", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--task-aware-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--superiority-weight", type=float, default=0.5)
    parser.add_argument("--margin", type=float, default=0.02)
    parser.add_argument("--generation-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261121)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modality-mi-weight", type=float, default=0.04)
    parser.add_argument("--router-warmup-fraction", type=float, default=0.0)
    parser.add_argument("--router-noise-end-fraction", type=float, default=0.95)
    parser.add_argument("--router-freeze-fraction", type=float, default=1.0)
    parser.set_defaults(condition_only_router=True)
    return parser.parse_args()


def routing_superiority_loss(
    semantic_loss: torch.Tensor,
    random_loss: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Penalize train samples whose semantic route does not beat detached random routing."""

    if semantic_loss.ndim != 1 or random_loss.shape != semantic_loss.shape:
        raise ValueError("semantic_loss and random_loss must both have shape [B]")
    if margin < 0:
        raise ValueError("superiority margin must be non-negative")
    return torch.relu(margin + semantic_loss - random_loss.detach()).mean()


def set_router_only_trainable(model: torch.nn.Module) -> set[str]:
    """Freeze expert capability and update only semantic conditions and Router projection."""

    names = {
        name
        for name, _ in model.named_parameters()
        if ".mlp.router.projection." in name or ".mlp.condition_encoder." in name
    }
    if not names:
        raise ValueError("no condition-only Router parameters were found")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
    return names


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.epochs != 1 or args.batch_size != 3:
        raise ValueError("pre-registered superiority protocol requires 1 epoch and batch 3")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)

    sickle = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    rgb_cache = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)
    control_train = rgb_cache["train"][:48]
    control_val = rgb_cache["val"][:24]
    train_rgb, train_msi = sickle["train_rgb"], sickle["train_msi"]
    val_rgb, val_msi = sickle["val_rgb"], sickle["val_msi"]
    grouped_train = [
        sample for group in zip(control_train, train_rgb, train_msi) for sample in group
    ]
    train_loader = DataLoader(
        grouped_train,
        batch_sampler=PairedBatchSampler(len(train_rgb), args.seed, group_size=3),
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    rgb_tasks = split_task_samples(val_rgb)
    msi_tasks = split_task_samples(val_msi)
    domains = {"control_rgb": control_val}
    for task in TASK_DOMAINS:
        domains[f"{task}_rgb"] = rgb_tasks[task]
        domains[f"{task}_msi"] = msi_tasks[task]

    bridge, load_report = build_bridge(args, vocabulary, device, tasks=SICKLE_TASKS)
    load_report["task_aware"] = load_resized_trainable_state(
        bridge, args.task_aware_checkpoint
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")
    pre_training_control = evaluate_domain(
        bridge,
        control_val,
        vocabulary,
        device,
        args.batch_size,
        args.generation_samples,
        contextlib.nullcontext,
        args.seed,
    )
    router_names = set_router_only_trainable(bridge)
    controller.router_locked = False
    for layer in controller.layers:
        layer.router.active_noise = 0.0
    optimizer = torch.optim.AdamW(
        [parameter for parameter in bridge.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    bridge.eval()
    totals = {"loss": 0.0, "task_loss": 0.0, "superiority_loss": 0.0}
    for batch in train_loader:
        batch = batch.to(device)
        with torch.no_grad(), controller.random_routing(), torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            random_per_sample = bridge(batch)["per_sample_language_loss"]
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(
            device_type=device.type,
            dtype=torch.bfloat16,
            enabled=device.type == "cuda",
        ):
            output = bridge(batch)
            superiority = routing_superiority_loss(
                output["per_sample_language_loss"], random_per_sample, args.margin
            )
            loss = output["loss"] + args.superiority_weight * superiority
        loss.backward()
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in bridge.parameters() if parameter.requires_grad], 1.0
        )
        optimizer.step()
        totals["loss"] += float(loss.detach())
        totals["task_loss"] += float(output["loss"].detach())
        totals["superiority_loss"] += float(superiority.detach())
    training = {name: value / len(train_loader) for name, value in totals.items()}
    print(json.dumps(training), flush=True)

    source_names = set(
        torch.load(
            args.task_aware_checkpoint, map_location="cpu", weights_only=False
        )["trainable_model"]
    )
    checkpoint_names = source_names | router_names
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "checkpoint_trainable.pt"
    state = {
        name: parameter.detach().cpu()
        for name, parameter in bridge.named_parameters()
        if name in checkpoint_names
    }
    torch.save(
        {
            "trainable_model": state,
            "next_epoch": 1,
            "scope": "router-only train superiority calibration over frozen residual experts",
        },
        checkpoint,
    )

    controller.set_router_locked()
    baseline = {
        domain: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            contextlib.nullcontext,
            args.seed,
        )
        for domain, samples in domains.items()
    }
    zeroed = {
        expert_index: {
            domain: evaluate_domain(
                bridge,
                samples,
                vocabulary,
                device,
                args.batch_size,
                args.generation_samples,
                lambda index=expert_index: controller.zero_specialist_routes({index}),
                args.seed,
            )
            for domain, samples in domains.items()
        }
        for expert_index in range(4)
    }
    identity = identify_experts(baseline, zeroed)
    candidate = identity["router_preferred_msi_expert"]
    comparison = identity["comparison_expert"]
    random_routing = {
        domain: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            controller.random_routing,
            args.seed,
        )
        for domain, samples in domains.items()
    }
    swapped = {
        domain: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            lambda: controller.swap_specialists(candidate, comparison),
            args.seed,
        )
        for domain, samples in domains.items()
    }
    checks = build_checks(
        baseline,
        zeroed,
        random_routing,
        swapped,
        identity,
        pre_training_control,
    )
    report = {
        "format_version": 1,
        "scope": "single router-superiority calibration seed; not paper evidence",
        "seed": args.seed,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_load": load_report,
        "router_trainable_tensor_count": len(router_names),
        "training": training,
        "pre_training_control_rgb": pre_training_control,
        "baseline": baseline,
        "expert_identity": identity,
        "interventions": {
            **{f"zero_expert_{index}": result for index, result in zeroed.items()},
            "random_routing": random_routing,
            f"swap_{candidate}_{comparison}": swapped,
        },
        "checks": checks,
        "calibration_gate_passed": all(checks.values()),
    }
    (args.output_dir / "router_superiority_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
