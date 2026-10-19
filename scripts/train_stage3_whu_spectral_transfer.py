#!/usr/bin/env python3
"""Develop cross-sensor HSI specialists on HongHu without touching sealed HanChuan."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator

try:
    from scripts.calibrate_stage3_sickle_task_aware import (
        contiguous_layer_groups,
        counterfactual_dual_utility_targets,
        grouped_routing_prior_from_output,
        intervention_superiority_loss,
        pair_utility_targets,
        paired_rehearsal_samples,
        set_router_trainable,
    )
    from scripts.evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        validate_checkpoint_vocabulary,
    )
    from scripts.evaluate_stage3_spectral_interventions import (
        PairedBatchSampler,
        build_bridge,
        evaluate_domain,
        load_resized_trainable_state,
    )
    from scripts.evaluate_stage3_whu_honghu_external_gate import build_checks, identify_experts
except ModuleNotFoundError:
    from calibrate_stage3_sickle_task_aware import (
        contiguous_layer_groups,
        counterfactual_dual_utility_targets,
        grouped_routing_prior_from_output,
        intervention_superiority_loss,
        pair_utility_targets,
        paired_rehearsal_samples,
        set_router_trainable,
    )
    from evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        validate_checkpoint_vocabulary,
    )
    from evaluate_stage3_spectral_interventions import (
        PairedBatchSampler,
        build_bridge,
        evaluate_domain,
        load_resized_trainable_state,
    )
    from evaluate_stage3_whu_honghu_external_gate import build_checks, identify_experts


TRANSFER_TASKS = (*SICKLE_TASKS, "whu_agricultural_crop_presence")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-cache", type=Path, required=True)
    parser.add_argument("--rgb-cache", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--modality-router-checkpoint", type=Path, required=True)
    parser.add_argument("--initial-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-initial-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--protocol-version", choices=("v1", "v2"), default="v1")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--utility-weight", type=float, default=0.2)
    parser.add_argument("--utility-temperature", type=float, default=0.25)
    parser.add_argument("--modality-anchor-weight", type=float, default=0.25)
    parser.add_argument("--intervention-weight", type=float, default=0.5)
    parser.add_argument("--intervention-margin", type=float, default=0.02)
    parser.add_argument("--seed", type=int, default=20261311)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--generation-samples", type=int, default=1)
    parser.add_argument("--modality-mi-weight", type=float, default=0.04)
    parser.add_argument("--router-warmup-fraction", type=float, default=0.0)
    parser.add_argument("--router-noise-end-fraction", type=float, default=0.95)
    parser.add_argument("--router-freeze-fraction", type=float, default=1.0)
    parser.set_defaults(condition_only_router=True, visual_condition_router=True)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_hsi_triplet(batch) -> None:
    """Require control RGB followed by same-source HongHu RGB and 270-band HSI."""

    if len(batch.answers) != 3 or batch.stage2.pair_ids[1] != batch.stage2.pair_ids[2]:
        raise ValueError("training batches must be control plus one paired HongHu observation")
    if batch.questions[1] != batch.questions[2] or batch.answers[1] != batch.answers[2]:
        raise ValueError("paired HongHu views must share question and answer")
    observed = []
    for sample_index in (1, 2):
        valid = batch.stage2.visual_mask[sample_index]
        observed.append(set(batch.stage2.modality_ids[sample_index][valid].unique().tolist()))
    if observed != [{0}, {2}]:
        raise ValueError(f"triplet order must be control, RGB, HSI; observed {observed}")


def evaluate_all(bridge, domains, vocabulary, device, args, intervention):
    return {
        name: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            intervention,
            args.seed,
        )
        for name, samples in domains.items()
    }


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("spectral-transfer development output already exists")
    locked_protocols = {
        "v1": {
            "epochs": 2,
            "warmup_epochs": 1,
            "batch_size": 3,
            "learning_rate": 5e-5,
            "utility_weight": 0.2,
            "intervention_weight": 0.5,
            "intervention_margin": 0.02,
        },
        "v2": {
            "epochs": 2,
            "warmup_epochs": 0,
            "batch_size": 3,
            "learning_rate": 2e-5,
            "utility_weight": 0.5,
            "intervention_weight": 1.0,
            "intervention_margin": 0.05,
        },
    }
    observed = {
        name: getattr(args, name) for name in locked_protocols[args.protocol_version]
    }
    if observed != locked_protocols[args.protocol_version]:
        raise ValueError(
            f"development-{args.protocol_version} arguments do not match locked protocol"
        )
    initial_sha = file_sha256(args.initial_checkpoint)
    if initial_sha != args.expected_initial_sha256:
        raise ValueError("initial frozen checkpoint SHA-256 mismatch")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)
    development = torch.load(args.development_cache, map_location="cpu", weights_only=False)
    if development.get("protocol") != "whu-honghu-spectral-transfer-development-v1":
        raise ValueError("training requires the locked HongHu development cache")
    train_rgb = development["train_rgb"]
    train_hsi = development["train_hsi"]
    calibration_rgb = development["calibration_rgb"]
    calibration_hsi = development["calibration_hsi"]
    control = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)
    control_train = control["train"][:96]
    control_val = control["val"][:24]
    grouped = paired_rehearsal_samples(control_train, train_rgb, train_hsi)
    loader = DataLoader(
        grouped,
        batch_sampler=PairedBatchSampler(len(train_rgb), args.seed, group_size=3),
        collate_fn=VisionLanguageCollator(vocabulary),
    )

    bridge, load_report = build_bridge(args, vocabulary, device, tasks=TRANSFER_TASKS)
    load_report["modality_router"] = load_resized_trainable_state(
        bridge, args.modality_router_checkpoint
    )
    load_report["initial_frozen"] = load_resized_trainable_state(
        bridge, args.initial_checkpoint
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")
    layer_groups = contiguous_layer_groups(len(controller.layers), 3)
    expert_pairs = tuple(itertools.combinations(range(4), 2))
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
    trainable_names = {
        name for name, parameter in bridge.named_parameters() if parameter.requires_grad
    }
    optimizer = torch.optim.AdamW(
        [parameter for name, parameter in bridge.named_parameters() if name in trainable_names],
        lr=args.learning_rate,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    for epoch in range(args.epochs):
        utility_phase = epoch >= args.warmup_epochs
        set_router_trainable(controller, utility_phase)
        totals = {"loss": 0.0, "task_loss": 0.0, "utility_loss": 0.0, "superiority_loss": 0.0}
        for batch in loader:
            batch = batch.to(device)
            validate_hsi_triplet(batch)
            targets = None
            alternative_losses = None
            if utility_phase:
                bridge.eval()
                with torch.no_grad(), torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    probe = bridge(batch)
                    baseline_losses = probe["per_sample_language_loss"]
                    prior = grouped_routing_prior_from_output(probe, layer_groups, device)
                    grouped_pair_losses = []
                    for group in layer_groups:
                        pair_losses = []
                        for first, second in expert_pairs:
                            with controller.force_specialist_pair_in_layers(
                                set(group), first, second
                            ):
                                pair_losses.append(bridge(batch)["per_sample_language_loss"])
                        grouped_pair_losses.append(torch.stack(pair_losses, dim=-1))
                    pair_targets = pair_utility_targets(
                        torch.stack(grouped_pair_losses),
                        expert_pairs,
                        prior,
                        temperature=args.utility_temperature,
                        modality_anchor_weight=0.0,
                    )
                    grouped_ablated = []
                    for group in layer_groups:
                        expert_ablated = []
                        for expert_index in range(4):
                            with controller.zero_specialist_routes_in_layers(
                                set(group), {expert_index}
                            ):
                                expert_ablated.append(bridge(batch)["per_sample_language_loss"])
                        grouped_ablated.append(torch.stack(expert_ablated, dim=-1))
                    group_targets, _ = counterfactual_dual_utility_targets(
                        pair_targets,
                        baseline_losses,
                        torch.stack(grouped_ablated),
                        prior,
                        temperature=args.utility_temperature,
                        modality_anchor_weight=args.modality_anchor_weight,
                    )
                    lookup = {
                        position: group_index
                        for group_index, group in enumerate(layer_groups)
                        for position in group
                    }
                    targets = torch.stack(
                        [
                            group_targets[lookup[position]]
                            for position in range(len(controller.layers))
                        ]
                    )
                    alternatives = []
                    with controller.random_routing():
                        alternatives.append(bridge(batch)["per_sample_language_loss"])
                    for first, second in expert_pairs:
                        with controller.swap_specialists(first, second):
                            alternatives.append(bridge(batch)["per_sample_language_loss"])
                    alternative_losses = torch.stack(alternatives)

            bridge.train()
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=device.type == "cuda",
            ):
                output = bridge(batch)
                utility_loss = (
                    controller.router_utility_distillation_loss(
                        batch.stage2,
                        targets,
                        output["stage2_output"]["predictions"]["pooled_query"],
                    )
                    if targets is not None
                    else output["loss"] * 0.0
                )
                superiority_loss = (
                    intervention_superiority_loss(
                        output["per_sample_language_loss"],
                        alternative_losses,
                        margin=args.intervention_margin,
                    )
                    if alternative_losses is not None
                    else output["loss"] * 0.0
                )
                loss = (
                    output["loss"]
                    + args.utility_weight * utility_loss
                    + args.intervention_weight * superiority_loss
                )
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(
                [parameter for parameter in bridge.parameters() if parameter.requires_grad], 1.0
            )
            scaler.step(optimizer)
            scaler.update()
            totals["loss"] += float(loss.detach())
            totals["task_loss"] += float(output["loss"].detach())
            totals["utility_loss"] += float(utility_loss.detach())
            totals["superiority_loss"] += float(superiority_loss.detach())
        record = {
            "epoch": epoch,
            "phase": "utility_joint" if utility_phase else "capability_warmup",
            **{name: value / len(loader) for name, value in totals.items()},
        }
        history.append(record)
        print(json.dumps(record), flush=True)

    args.output_dir.mkdir(parents=True)
    checkpoint = args.output_dir / "checkpoint_trainable.pt"
    torch.save(
        {
            "trainable_model": {
                name: parameter.detach().cpu()
                for name, parameter in bridge.named_parameters()
                if name in trainable_names
            },
            "next_epoch": args.epochs,
            "scope": "HongHu spectral-transfer development only",
        },
        checkpoint,
    )
    set_router_trainable(controller, False)
    domains = {
        "control_rgb": control_val,
        "honghu_rgb": calibration_rgb,
        "honghu_hsi": calibration_hsi,
    }
    baseline = evaluate_all(
        bridge, domains, vocabulary, device, args, contextlib.nullcontext
    )
    zeroed = {
        index: evaluate_all(
            bridge,
            domains,
            vocabulary,
            device,
            args,
            lambda index=index: controller.zero_specialist_routes({index}),
        )
        for index in range(4)
    }
    identity = identify_experts(baseline, zeroed)
    candidate = identity["router_candidate"]
    comparison = identity["comparison_expert"]
    random_routing = evaluate_all(
        bridge, domains, vocabulary, device, args, controller.random_routing
    )
    swapped = evaluate_all(
        bridge,
        domains,
        vocabulary,
        device,
        args,
        lambda: controller.swap_specialists(candidate, comparison),
    )
    checks = build_checks(
        baseline, zeroed, random_routing, swapped, identity, pre_training_control
    )
    summary = {
        "format_version": 1,
        "scope": "HongHu development calibration; not formal evidence",
        "protocol_version": args.protocol_version,
        "seed": args.seed,
        "initial_checkpoint_sha256": initial_sha,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": file_sha256(checkpoint),
        "checkpoint_load": load_report,
        "history": history,
        "pre_training_control_rgb": pre_training_control,
        "baseline": baseline,
        "expert_identity": identity,
        "interventions": {
            **{f"zero_expert_{index}": result for index, result in zeroed.items()},
            "random_routing": random_routing,
            f"swap_{candidate}_{comparison}": swapped,
        },
        "checks": checks,
        "development_gate_passed": all(checks.values()),
    }
    (args.output_dir / "development_calibration_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps({"checks": checks, "passed": all(checks.values())}, indent=2))


if __name__ == "__main__":
    main()
