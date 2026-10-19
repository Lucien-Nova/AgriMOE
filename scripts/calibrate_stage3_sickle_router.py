#!/usr/bin/env python3
"""Learn one deterministic SICKLE Router checkpoint shared by all later experiment seeds."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator

try:
    from scripts.evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
        build_bridge,
        evaluate_domain,
        split_task_samples,
        validate_checkpoint_vocabulary,
    )
except ModuleNotFoundError:
    from evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
        build_bridge,
        evaluate_domain,
        split_task_samples,
        validate_checkpoint_vocabulary,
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
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--calibration-seed", type=int, default=20260920)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modality-mi-weight", type=float, default=0.04)
    parser.add_argument("--router-warmup-fraction", type=float, default=0.0)
    parser.add_argument("--router-noise-end-fraction", type=float, default=0.95)
    parser.add_argument("--router-freeze-fraction", type=float, default=1.0)
    parser.add_argument("--generation-samples", type=int, default=1)
    parser.add_argument(
        "--condition-only-router",
        action="store_true",
        help="calibrate the exact condition-only Router later used during locked training",
    )
    return parser.parse_args()


def router_parameter_names(bridge: torch.nn.Module) -> set[str]:
    """Return exactly the Router projection and semantic-condition tensors to calibrate."""

    names = {
        name
        for name, _ in bridge.named_parameters()
        if ".mlp.router.projection." in name or ".mlp.condition_encoder." in name
    }
    if not names:
        raise ValueError("no semantic Router parameters were found")
    return names


def set_router_only_trainable(bridge: torch.nn.Module) -> set[str]:
    names = router_parameter_names(bridge)
    for name, parameter in bridge.named_parameters():
        parameter.requires_grad_(name in names)
    return names


def routing_calibration_checks(
    pre_control_loss: float,
    post_control_loss: float,
    domains: dict[str, dict[str, Any]],
) -> tuple[dict[str, Any], dict[str, bool]]:
    """Require one non-collapsed expert to lead positive MSI shifts on both tasks."""

    per_task_shift = {
        task: (
            np.asarray(domains[f"{task}_msi"]["routing"]["expert_load"])
            - np.asarray(domains[f"{task}_rgb"]["routing"]["expert_load"])
        )
        for task in TASK_DOMAINS
    }
    mean_shift = np.mean(list(per_task_shift.values()), axis=0)
    candidate = int(mean_shift.argmax())
    identity = {
        "candidate_expert": candidate,
        "mean_msi_minus_rgb_load_shift": mean_shift.tolist(),
        "per_task_msi_minus_rgb_load_shift": {
            task: values.tolist() for task, values in per_task_shift.items()
        },
    }
    checks = {
        "same_candidate_leads_both_tasks": all(
            int(per_task_shift[task].argmax()) == candidate for task in TASK_DOMAINS
        ),
        "candidate_shift_positive_on_both_tasks": all(
            per_task_shift[task][candidate] > 0 for task in TASK_DOMAINS
        ),
        "experts_do_not_collapse": all(
            domains[f"{task}_msi"]["routing"]["normalized_entropy"] >= 0.5
            for task in TASK_DOMAINS
        ),
        "control_rgb_retained": post_control_loss <= 1.10 * pre_control_loss,
    }
    return identity, checks


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.batch_size != 3:
        raise ValueError("Router calibration requires paired rehearsal batches of size 3")
    random.seed(args.calibration_seed)
    np.random.seed(args.calibration_seed)
    torch.manual_seed(args.calibration_seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)
    sickle = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    if not sickle.get("audit", {}).get("validation", {}).get("passed", False):
        raise ValueError("SICKLE temporal cache has no passing strict audit")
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
        batch_size=3,
        shuffle=False,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    rgb_tasks = split_task_samples(val_rgb)
    msi_tasks = split_task_samples(val_msi)
    evaluation_domains = {"control_rgb": control_val}
    for task in TASK_DOMAINS:
        evaluation_domains[f"{task}_rgb"] = rgb_tasks[task]
        evaluation_domains[f"{task}_msi"] = msi_tasks[task]

    bridge, load_report = build_bridge(args, vocabulary, device, tasks=SICKLE_TASKS)
    baseline_factory = contextlib.nullcontext
    pre_control = evaluate_domain(
        bridge,
        control_val,
        vocabulary,
        device,
        args.batch_size,
        args.generation_samples,
        baseline_factory,
        args.calibration_seed,
    )
    trainable_names = set_router_only_trainable(bridge)
    optimizer = torch.optim.AdamW(
        [parameter for parameter in bridge.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")
    history = []
    for epoch in range(args.epochs):
        epoch_totals = {"loss": 0.0, "modality_expert_mi": 0.0, "balance_kl": 0.0}
        for batch in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss, diagnostics = controller.router_calibration_loss(batch.stage2.to(device))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in bridge.parameters() if parameter.requires_grad],
                1.0,
            )
            optimizer.step()
            for name in epoch_totals:
                epoch_totals[name] += diagnostics[name]
        history.append(
            {
                "epoch": epoch,
                **{name: value / len(train_loader) for name, value in epoch_totals.items()},
            }
        )
        print(json.dumps(history[-1]), flush=True)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint = args.output_dir / "checkpoint_trainable.pt"
    state = {
        name: parameter.detach().cpu()
        for name, parameter in bridge.named_parameters()
        if name in trainable_names
    }
    torch.save(
        {
            "trainable_model": state,
            "next_epoch": args.epochs,
            "scope": "deterministic shared Router calibration",
        },
        checkpoint,
    )
    (args.output_dir / "run_config.json").write_text(
        json.dumps(
            {
                "arguments": {name: str(value) for name, value in vars(args).items()},
                "tasks": SICKLE_TASKS,
                "trainable_parameter_names": sorted(trainable_names),
                "checkpoint_load": load_report,
            },
            indent=2,
        )
        + "\n"
    )
    domains = {
        domain: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            baseline_factory,
            args.calibration_seed,
        )
        for domain, samples in evaluation_domains.items()
    }
    identity, checks = routing_calibration_checks(
        pre_control["loss"], domains["control_rgb"]["loss"], domains
    )
    report = {
        "format_version": 1,
        "scope": "shared deterministic Router calibration; not model acceptance evidence",
        "calibration_seed": args.calibration_seed,
        "epochs": args.epochs,
        "trainable_tensor_count": len(trainable_names),
        "checkpoint_load": load_report,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "pre_training_control_rgb": pre_control,
        "training_last": history[-1],
        "post_calibration_domains": domains,
        "identity": identity,
        "checks": checks,
        "calibration_gate_passed": all(checks.values()),
    }
    (args.output_dir / "router_calibration_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
