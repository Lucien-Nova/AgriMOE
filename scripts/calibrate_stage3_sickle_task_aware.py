#!/usr/bin/env python3
"""Jointly calibrate residual specialists and a condition-only Router from train utility."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import itertools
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
    parser.add_argument("--modality-router-checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--sickle-train", type=int)
    parser.add_argument(
        "--evaluation-split",
        choices=("calibration", "internal_test"),
        default="calibration",
    )
    parser.add_argument("--control-train", type=int, default=48)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--warmup-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--utility-weight", type=float, default=0.2)
    parser.add_argument("--utility-temperature", type=float, default=0.25)
    parser.add_argument("--modality-anchor-weight", type=float, default=0.25)
    parser.add_argument("--utility-layer-groups", type=int, default=1)
    parser.add_argument("--pair-utility", action="store_true")
    parser.add_argument("--counterfactual-specificity", action="store_true")
    parser.add_argument("--visual-condition-router", action="store_true")
    parser.add_argument("--intervention-superiority-weight", type=float, default=0.0)
    parser.add_argument("--intervention-margin", type=float, default=0.02)
    parser.add_argument("--generation-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261101)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modality-mi-weight", type=float, default=0.04)
    parser.add_argument("--router-warmup-fraction", type=float, default=0.0)
    parser.add_argument("--router-noise-end-fraction", type=float, default=0.95)
    parser.add_argument("--router-freeze-fraction", type=float, default=1.0)
    parser.set_defaults(condition_only_router=True)
    return parser.parse_args()


def expert_utility_targets(
    baseline_loss: torch.Tensor,
    ablated_losses: torch.Tensor,
    routing_prior: torch.Tensor,
    *,
    temperature: float,
    modality_anchor_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Convert train-only route-zero damage into soft expert targets with a routing anchor."""

    if baseline_loss.ndim != 1 or ablated_losses.ndim not in {2, 3}:
        raise ValueError("losses must have shapes [B] and [B, E] or [G, B, E]")
    batch_dimension = 0 if ablated_losses.ndim == 2 else 1
    if ablated_losses.shape[batch_dimension] != baseline_loss.shape[0]:
        raise ValueError("ablated loss batch dimension must match baseline_loss")
    if routing_prior.shape != ablated_losses.shape:
        raise ValueError("routing_prior must match ablated_losses")
    if temperature <= 0 or not 0 <= modality_anchor_weight <= 1:
        raise ValueError("temperature must be positive and anchor weight must be in [0, 1]")
    baseline = baseline_loss[:, None] if ablated_losses.ndim == 2 else baseline_loss[None, :, None]
    damage = ablated_losses - baseline
    utility = (damage / temperature).softmax(dim=-1)
    prior = routing_prior / routing_prior.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    targets = (1.0 - modality_anchor_weight) * utility + modality_anchor_weight * prior
    return targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-9), damage


def pair_utility_targets(
    pair_losses: torch.Tensor,
    expert_pairs: tuple[tuple[int, int], ...],
    routing_prior: torch.Tensor,
    *,
    temperature: float,
    modality_anchor_weight: float,
) -> torch.Tensor:
    """Convert grouped pair NLL into expert marginals without ignoring expert interactions."""

    if pair_losses.ndim != 3:
        raise ValueError("pair_losses must have shape [G, B, P]")
    if pair_losses.shape[-1] != len(expert_pairs):
        raise ValueError("pair loss count must match expert_pairs")
    if routing_prior.ndim != 3 or routing_prior.shape[:2] != pair_losses.shape[:2]:
        raise ValueError("routing_prior must have shape [G, B, E]")
    if temperature <= 0 or not 0 <= modality_anchor_weight <= 1:
        raise ValueError("temperature must be positive and anchor weight must be in [0, 1]")
    specialist_count = routing_prior.shape[-1]
    incidence = pair_losses.new_zeros((len(expert_pairs), specialist_count))
    for pair_index, (first, second) in enumerate(expert_pairs):
        if first == second or min(first, second) < 0 or max(first, second) >= specialist_count:
            raise ValueError("expert_pairs contains invalid specialist indices")
        incidence[pair_index, first] = 0.5
        incidence[pair_index, second] = 0.5
    pair_probabilities = (-pair_losses / temperature).softmax(dim=-1)
    utility = pair_probabilities @ incidence
    prior = routing_prior / routing_prior.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    targets = (1.0 - modality_anchor_weight) * utility + modality_anchor_weight * prior
    return targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-9)


def counterfactual_dual_utility_targets(
    pair_targets: torch.Tensor,
    baseline_losses: torch.Tensor,
    ablated_losses: torch.Tensor,
    routing_prior: torch.Tensor,
    *,
    temperature: float,
    modality_anchor_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fuse pair performance with paired MSI-minus-RGB route-zero specificity."""

    if pair_targets.ndim != 3 or pair_targets.shape[1] != 3:
        raise ValueError("paired counterfactual targets require shape [G, 3, E]")
    if baseline_losses.shape != (3,):
        raise ValueError("baseline_losses must follow [control RGB, paired RGB, paired MSI]")
    if ablated_losses.shape != pair_targets.shape or routing_prior.shape != pair_targets.shape:
        raise ValueError("ablated losses, pair targets, and routing prior must share [G, 3, E]")
    if temperature <= 0 or not 0 <= modality_anchor_weight <= 1:
        raise ValueError("temperature must be positive and anchor weight must be in [0, 1]")
    damage = ablated_losses - baseline_losses[None, :, None]
    specificity = damage[:, 2] - damage[:, 1]
    msi_targets = (specificity / temperature).softmax(dim=-1)
    rgb_targets = (-specificity / temperature).softmax(dim=-1)
    combined = pair_targets.clone()
    combined[:, 1] = 0.5 * pair_targets[:, 1] + 0.5 * rgb_targets
    combined[:, 2] = 0.5 * pair_targets[:, 2] + 0.5 * msi_targets
    prior = routing_prior / routing_prior.sum(dim=-1, keepdim=True).clamp_min(1e-9)
    targets = (1.0 - modality_anchor_weight) * combined + modality_anchor_weight * prior
    return targets / targets.sum(dim=-1, keepdim=True).clamp_min(1e-9), specificity


def validate_counterfactual_triplet(batch: Any) -> None:
    """Fail closed unless one batch is control RGB plus a paired SICKLE RGB/MSI view."""

    if len(batch.answers) != 3 or len(batch.stage2.pair_ids) != 3:
        raise ValueError("counterfactual protocol requires exactly three samples per batch")
    rgb_pair, msi_pair = batch.stage2.pair_ids[1:]
    if rgb_pair is None or rgb_pair != msi_pair:
        raise ValueError("SICKLE RGB/MSI samples must share a non-empty pair_id")
    if batch.questions[1] != batch.questions[2] or batch.answers[1] != batch.answers[2]:
        raise ValueError("paired SICKLE views must share question and answer")
    observed_modalities = []
    for sample_index in (1, 2):
        valid = batch.stage2.visual_mask[sample_index]
        observed_modalities.append(
            set(batch.stage2.modality_ids[sample_index][valid].unique().tolist())
        )
    if observed_modalities[0] != {0} or 1 not in observed_modalities[1]:
        raise ValueError("triplet order must be control, SICKLE RGB, SICKLE MSI")


def intervention_superiority_loss(
    semantic_losses: torch.Tensor,
    alternative_losses: torch.Tensor,
    *,
    margin: float,
    msi_index: int = 2,
) -> torch.Tensor:
    """Require normal MSI routing to beat the strongest detached random/swap alternative."""

    if semantic_losses.ndim != 1 or alternative_losses.ndim != 2:
        raise ValueError("losses must have shapes [B] and [A, B]")
    if alternative_losses.shape[1] != semantic_losses.shape[0]:
        raise ValueError("alternative and semantic batch dimensions must match")
    if not 0 <= msi_index < semantic_losses.shape[0] or margin < 0:
        raise ValueError("msi_index must be valid and margin non-negative")
    hardest_alternative = alternative_losses[:, msi_index].min()
    return torch.relu(margin + semantic_losses[msi_index] - hardest_alternative)


def routing_prior_from_output(output: dict[str, Any], device: torch.device) -> torch.Tensor:
    """Average per-sample weighted routing mass across all replaced Qwen layers."""

    layers = output["moe_diagnostics"]["layers"]
    return torch.tensor(
        [layer["per_sample_weighted_load"] for layer in layers],
        dtype=torch.float32,
        device=device,
    ).mean(dim=0)


def contiguous_layer_groups(num_layers: int, group_count: int) -> tuple[tuple[int, ...], ...]:
    """Split MoE depth into deterministic contiguous groups without empty groups."""

    if num_layers <= 0 or group_count <= 0 or group_count > num_layers:
        raise ValueError("layer group count must be in [1, num_layers]")
    return tuple(
        tuple(chunk.tolist())
        for chunk in torch.tensor_split(torch.arange(num_layers), group_count)
    )


def grouped_routing_prior_from_output(
    output: dict[str, Any],
    groups: tuple[tuple[int, ...], ...],
    device: torch.device,
) -> torch.Tensor:
    """Average weighted route mass within each contiguous MoE depth group."""

    layers = output["moe_diagnostics"]["layers"]
    per_layer = torch.tensor(
        [layer["per_sample_weighted_load"] for layer in layers],
        dtype=torch.float32,
        device=device,
    )
    return torch.stack([per_layer[list(group)].mean(dim=0) for group in groups])


def set_router_trainable(controller: Any, trainable: bool) -> None:
    """Toggle only condition-only Router parameters; token normalization remains unused/frozen."""

    controller.router_locked = not trainable
    for layer in controller.layers:
        for parameter in layer.router.token_norm.parameters():
            parameter.requires_grad_(False)
        for parameter in layer.router.projection.parameters():
            parameter.requires_grad_(trainable)
        for parameter in layer.condition_encoder.parameters():
            parameter.requires_grad_(trainable)
        layer.router.active_noise = 0.0


def paired_rehearsal_samples(
    control_pool: list[Any], train_rgb: list[Any], train_msi: list[Any]
) -> list[Any]:
    """Cycle a finite RGB rehearsal pool across every paired SICKLE training example."""

    if not control_pool or len(train_rgb) != len(train_msi):
        raise ValueError("non-empty controls and equal paired SICKLE lists are required")
    return [
        sample
        for index, pair in enumerate(zip(train_rgb, train_msi))
        for sample in (control_pool[index % len(control_pool)], *pair)
    ]


def internal_protocol_samples(
    cache: dict[str, Any], evaluation_split: str, train_limit: int | None = None
) -> tuple[list[Any], list[Any], list[Any], list[Any]]:
    """Load only internal protocol fields and make official validation inaccessible by design."""

    audit = cache.get("audit", {})
    if audit.get("protocol") != "official-train-plot-disjoint-60-20-20-v1":
        raise ValueError("task-aware calibration requires the plot-disjoint internal protocol")
    if not audit.get("passed", False):
        raise ValueError("internal SICKLE protocol has no passing strict audit")
    if evaluation_split not in {"calibration", "internal_test"}:
        raise ValueError("evaluation_split must be calibration or internal_test")
    train_rgb = cache["train_rgb"]
    train_msi = cache["train_msi"]
    if train_limit is not None:
        train_rgb = train_rgb[:train_limit]
        train_msi = train_msi[:train_limit]
    evaluation_rgb = cache[f"{evaluation_split}_rgb"]
    evaluation_msi = cache[f"{evaluation_split}_msi"]
    if len(train_rgb) != len(train_msi) or len(evaluation_rgb) != len(evaluation_msi):
        raise ValueError("internal protocol RGB/MSI pair counts do not match")
    return train_rgb, train_msi, evaluation_rgb, evaluation_msi


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> None:
    args = parse_args()
    if args.batch_size != 3 or args.epochs != 2 or args.warmup_epochs != 1:
        raise ValueError("pre-registered task-aware protocol requires 2 epochs, 1 warmup, batch 3")
    if args.pair_utility and (
        not args.visual_condition_router or args.utility_layer_groups != 3
    ):
        raise ValueError("pair utility protocol requires visual conditioning and 3 layer groups")
    if args.counterfactual_specificity and not args.pair_utility:
        raise ValueError("counterfactual specificity requires pair utility")
    if args.intervention_superiority_weight > 0 and (
        not args.counterfactual_specificity
        or args.intervention_superiority_weight != 0.5
        or args.intervention_margin != 0.02
    ):
        raise ValueError("pre-registered intervention superiority requires weight 0.5, margin 0.02")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)

    sickle = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    rgb_cache = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)
    control_train = rgb_cache["train"][: args.control_train]
    control_val = rgb_cache["val"][:24]
    train_rgb, train_msi, evaluation_rgb, evaluation_msi = internal_protocol_samples(
        sickle, args.evaluation_split, args.sickle_train
    )
    if args.sickle_train is not None and len(train_rgb) != args.sickle_train:
        raise ValueError("requested SICKLE training sample count is unavailable")
    if len(control_train) != args.control_train:
        raise ValueError("requested SICKLE or control training sample count is unavailable")
    grouped_train = paired_rehearsal_samples(control_train, train_rgb, train_msi)
    train_loader = DataLoader(
        grouped_train,
        batch_sampler=PairedBatchSampler(len(train_rgb), args.seed, group_size=3),
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    rgb_tasks = split_task_samples(evaluation_rgb)
    msi_tasks = split_task_samples(evaluation_msi)
    domains = {"control_rgb": control_val}
    for task in TASK_DOMAINS:
        domains[f"{task}_rgb"] = rgb_tasks[task]
        domains[f"{task}_msi"] = msi_tasks[task]

    bridge, load_report = build_bridge(args, vocabulary, device, tasks=SICKLE_TASKS)
    load_report["modality_router"] = load_resized_trainable_state(
        bridge, args.modality_router_checkpoint
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")
    controller.reset_specialist_adapters()
    layer_groups = contiguous_layer_groups(
        len(controller.layers), args.utility_layer_groups
    )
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

    # The optimizer retains Router tensors during warmup so phase two can unfreeze them without
    # changing optimizer identity or silently dropping their state from the shared checkpoint.
    trainable_names = {
        name for name, parameter in bridge.named_parameters() if parameter.requires_grad
    }
    for layer in controller.layers:
        for parameter in layer.router.token_norm.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(
        [
            parameter
            for name, parameter in bridge.named_parameters()
            if name in trainable_names
        ],
        lr=args.learning_rate,
    )
    scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda")
    history = []
    expert_pairs = tuple(itertools.combinations(range(4), 2))
    for epoch in range(args.epochs):
        utility_phase = epoch >= args.warmup_epochs
        set_router_trainable(controller, utility_phase)
        specificity_sum = torch.zeros((len(layer_groups), 4), dtype=torch.float64)
        specificity_top_counts = torch.zeros((len(layer_groups), 4), dtype=torch.long)
        totals = {
            "loss": 0.0,
            "task_loss": 0.0,
            "utility_loss": 0.0,
            "intervention_superiority_loss": 0.0,
            "mean_candidate_damage": 0.0,
        }
        for batch in train_loader:
            batch = batch.to(device)
            if args.counterfactual_specificity:
                validate_counterfactual_triplet(batch)
            targets = None
            damage = None
            alternative_losses = None
            if utility_phase:
                bridge.eval()
                with torch.no_grad(), torch.autocast(
                    device_type=device.type,
                    dtype=torch.bfloat16,
                    enabled=device.type == "cuda",
                ):
                    probe = bridge(batch)
                    baseline_per_sample = probe["per_sample_language_loss"]
                    prior = grouped_routing_prior_from_output(probe, layer_groups, device)
                    if args.pair_utility:
                        grouped_pair_losses = []
                        for group in layer_groups:
                            pair_losses = []
                            for first, second in expert_pairs:
                                with controller.force_specialist_pair_in_layers(
                                    set(group), first, second
                                ):
                                    pair_losses.append(
                                        bridge(batch)["per_sample_language_loss"]
                                    )
                            grouped_pair_losses.append(torch.stack(pair_losses, dim=-1))
                        stacked_pair_losses = torch.stack(grouped_pair_losses)
                        group_targets = pair_utility_targets(
                            stacked_pair_losses,
                            expert_pairs,
                            prior,
                            temperature=args.utility_temperature,
                            modality_anchor_weight=(
                                0.0
                                if args.counterfactual_specificity
                                else args.modality_anchor_weight
                            ),
                        )
                        if args.counterfactual_specificity:
                            grouped_ablated = []
                            for group in layer_groups:
                                expert_ablated = []
                                for expert_index in range(4):
                                    with controller.zero_specialist_routes_in_layers(
                                        set(group), {expert_index}
                                    ):
                                        expert_ablated.append(
                                            bridge(batch)["per_sample_language_loss"]
                                        )
                                grouped_ablated.append(torch.stack(expert_ablated, dim=-1))
                            group_targets, damage = counterfactual_dual_utility_targets(
                                group_targets,
                                baseline_per_sample,
                                torch.stack(grouped_ablated),
                                prior,
                                temperature=args.utility_temperature,
                                modality_anchor_weight=args.modality_anchor_weight,
                            )
                            if args.intervention_superiority_weight > 0:
                                alternatives = []
                                with controller.random_routing():
                                    alternatives.append(
                                        bridge(batch)["per_sample_language_loss"]
                                    )
                                for first, second in expert_pairs:
                                    with controller.swap_specialists(first, second):
                                        alternatives.append(
                                            bridge(batch)["per_sample_language_loss"]
                                        )
                                alternative_losses = torch.stack(alternatives)
                        else:
                            # Positive means the best pair beats semantic routing.
                            damage = baseline_per_sample[None, :, None] - stacked_pair_losses
                    else:
                        grouped_ablated = []
                        for group in layer_groups:
                            expert_ablated = []
                            for expert_index in range(4):
                                with controller.zero_specialist_routes_in_layers(
                                    set(group), {expert_index}
                                ):
                                    expert_ablated.append(
                                        bridge(batch)["per_sample_language_loss"]
                                    )
                            grouped_ablated.append(torch.stack(expert_ablated, dim=-1))
                        group_targets, damage = expert_utility_targets(
                            baseline_per_sample,
                            torch.stack(grouped_ablated),
                            prior,
                            temperature=args.utility_temperature,
                            modality_anchor_weight=args.modality_anchor_weight,
                        )
                    layer_target_lookup = {
                        position: group_index
                        for group_index, group in enumerate(layer_groups)
                        for position in group
                    }
                    targets = torch.stack(
                        [
                            group_targets[layer_target_lookup[position]]
                            for position in range(len(controller.layers))
                        ]
                    )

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
                    + args.intervention_superiority_weight * superiority_loss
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
            totals["intervention_superiority_loss"] += float(
                superiority_loss.detach()
            )
            if damage is not None:
                totals["mean_candidate_damage"] += float(damage.max(dim=-1).values.mean())
                if args.counterfactual_specificity:
                    specificity_cpu = damage.detach().double().cpu()
                    specificity_sum += specificity_cpu
                    specificity_top_counts.scatter_add_(
                        1,
                        specificity_cpu.argmax(dim=-1, keepdim=True),
                        torch.ones((len(layer_groups), 1), dtype=torch.long),
                    )
        record = {
            "epoch": epoch,
            "phase": "utility_joint" if utility_phase else "capability_warmup",
            **{name: value / len(train_loader) for name, value in totals.items()},
        }
        if args.counterfactual_specificity and utility_phase:
            record["train_only_specificity_mean_by_group"] = (
                specificity_sum / len(train_loader)
            ).tolist()
            record["train_only_top_specific_expert_counts"] = (
                specificity_top_counts.tolist()
            )
        history.append(record)
        print(json.dumps(record), flush=True)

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
            "scope": "train-only task-aware residual expert and Router calibration",
        },
        checkpoint,
    )

    set_router_trainable(controller, False)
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
        "scope": "single internal-protocol seed; train-only utility targets; not paper evidence",
        "seed": args.seed,
        "evaluation_split": args.evaluation_split,
        "architecture": "always-on shared Dense FFN plus residual-only Top-2 specialists",
        "router_condition": (
            "task+concept+modality+detached_stage2_visual"
            if args.visual_condition_router
            else "task+concept+modality"
        ),
        "utility_target": (
            "grouped_pair_plus_paired_counterfactual_specificity"
            if args.counterfactual_specificity
            else "grouped_pair_marginal"
            if args.pair_utility
            else "route_zero"
        ),
        "intervention_superiority": {
            "weight": args.intervention_superiority_weight,
            "margin": args.intervention_margin,
            "alternatives": "random_plus_all_six_expert_swaps",
        },
        "sample_counts": {
            "sickle_train_pairs": len(train_rgb),
            "control_rehearsal_unique": len(control_train),
            "evaluation_pairs": len(evaluation_rgb),
        },
        "utility_layer_groups": [list(group) for group in layer_groups],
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
        "calibration_gate_passed": all(checks.values()),
    }
    (args.output_dir / "task_aware_calibration_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
