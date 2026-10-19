#!/usr/bin/env python3
"""Train and causally probe Stage 3 experts on spectral-dependent SICKLE tasks."""

from __future__ import annotations

import argparse
import contextlib
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig

try:
    from scripts.evaluate_stage3_spectral_interventions import (
        EXTENDED_TASKS,
        PairedBatchSampler,
        build_bridge,
        evaluate_domain,
        interleave,
        load_resized_trainable_state,
    )
except ModuleNotFoundError:
    from evaluate_stage3_spectral_interventions import (
        EXTENDED_TASKS,
        PairedBatchSampler,
        build_bridge,
        evaluate_domain,
        interleave,
        load_resized_trainable_state,
    )

SICKLE_TASKS = (
    *EXTENDED_TASKS,
    "sickle_crop_identification",
    "sickle_transplanting_day",
)
CROP_TASK_ID = len(EXTENDED_TASKS)
TRANSPLANT_TASK_ID = CROP_TASK_ID + 1
TASK_DOMAINS = ("crop", "transplant")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sickle-cache", type=Path, required=True)
    parser.add_argument("--rgb-cache", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--router-checkpoint", type=Path)
    parser.add_argument("--lock-router", action="store_true")
    parser.add_argument(
        "--condition-only-router",
        action="store_true",
        help=(
            "route only from task/concept/modality conditions, ignoring mutable token hidden "
            "states"
        ),
    )
    parser.add_argument("--reset-specialist-adapters", action="store_true")
    parser.add_argument(
        "--specialist-only-training",
        action="store_true",
        help="freeze all non-specialist parameters to prevent task-learning bypasses",
    )
    parser.add_argument("--route-preserving-ablation", action="store_true")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--control-train", type=int, default=48)
    parser.add_argument("--control-val", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--generation-samples", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=5e-5)
    parser.add_argument("--seed", type=int, default=20260901)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modality-mi-weight", type=float, default=0.04)
    parser.add_argument("--router-warmup-fraction", type=float, default=0.05)
    parser.add_argument("--router-noise-end-fraction", type=float, default=0.70)
    parser.add_argument("--router-freeze-fraction", type=float, default=0.75)
    return parser.parse_args()


def split_task_samples(
    samples: list[VisionLanguageSample],
) -> dict[str, list[VisionLanguageSample]]:
    """Split cached samples by independent task ID without inspecting answer text."""

    output = {task: [] for task in TASK_DOMAINS}
    task_lookup = {CROP_TASK_ID: "crop", TRANSPLANT_TASK_ID: "transplant"}
    for sample in samples:
        task_id = sample.stage2.semantics.task_id
        if task_id not in task_lookup:
            raise ValueError(f"unexpected SICKLE task ID in cache: {task_id}")
        output[task_lookup[task_id]].append(sample)
    if any(not task_samples for task_samples in output.values()):
        raise ValueError("both crop and transplanting tasks require non-empty samples")
    return output


def validate_checkpoint_vocabulary(path: Path, expected_size: int) -> None:
    """Fail before model allocation when a checkpoint and concept vocabulary disagree."""

    payload = torch.load(path, map_location="cpu", weights_only=False)
    state = payload.get("trainable_model", payload)
    suffix = "stage2_model.query_model.concept_bank.concept_embeddings"
    matches = [value for key, value in state.items() if key.endswith(suffix)]
    if len(matches) != 1:
        raise ValueError(f"cannot identify one concept embedding tensor in {path}")
    checkpoint_size = int(matches[0].shape[0])
    if checkpoint_size != expected_size:
        raise ValueError(
            f"concept vocabulary has {expected_size} terms but {path} expects "
            f"{checkpoint_size}"
        )


def set_specialist_adapters_only_trainable(model: torch.nn.Module) -> set[str]:
    """Freeze every bypass path and train only low-rank specialist residual adapters."""

    names = {
        name
        for name, _ in model.named_parameters()
        if ".specialists." in name and ".adapter." in name
    }
    if not names:
        raise ValueError("no specialist adapter parameters were found")
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(name in names)
    return names


def identify_experts(
    baseline: dict[str, dict[str, Any]],
    dropped: dict[int, dict[str, dict[str, Any]]],
) -> dict[str, Any]:
    """Choose the candidate from routing first, then independently identify causal damage."""

    rgb_load = np.mean(
        [baseline[f"{task}_rgb"]["routing"]["expert_load"] for task in TASK_DOMAINS],
        axis=0,
    )
    msi_load = np.mean(
        [baseline[f"{task}_msi"]["routing"]["expert_load"] for task in TASK_DOMAINS],
        axis=0,
    )
    specialization = np.asarray(msi_load) - np.asarray(rgb_load)
    router_candidate = int(specialization.argmax())
    per_expert_specificity: dict[int, dict[str, float]] = {}
    mean_specificity = []
    for expert_index in range(len(specialization)):
        task_specificity = {}
        for task in TASK_DOMAINS:
            msi_delta = (
                dropped[expert_index][f"{task}_msi"]["loss"]
                - baseline[f"{task}_msi"]["loss"]
            )
            rgb_delta = (
                dropped[expert_index][f"{task}_rgb"]["loss"]
                - baseline[f"{task}_rgb"]["loss"]
            )
            task_specificity[task] = msi_delta - rgb_delta
        per_expert_specificity[expert_index] = task_specificity
        mean_specificity.append(float(np.mean(list(task_specificity.values()))))
    causal_expert = int(np.argmax(mean_specificity))
    comparison_candidates = [
        index for index in range(len(mean_specificity)) if index != router_candidate
    ]
    comparison_expert = min(comparison_candidates, key=mean_specificity.__getitem__)
    return {
        "specialization_score_msi_minus_rgb": specialization.tolist(),
        "router_preferred_msi_expert": router_candidate,
        "causal_spectral_expert": causal_expert,
        "comparison_expert": comparison_expert,
        "per_expert_task_specificity": per_expert_specificity,
        "mean_causal_specificity": mean_specificity,
    }


def build_checks(
    baseline: dict[str, dict[str, Any]],
    dropped: dict[int, dict[str, dict[str, Any]]],
    random_routing: dict[str, dict[str, Any]],
    swapped: dict[str, dict[str, Any]],
    identity: dict[str, Any],
    pre_training_control: dict[str, Any],
) -> dict[str, bool]:
    """Apply the pre-registered strict gate to both spectral-dependent tasks."""

    candidate = identity["router_preferred_msi_expert"]
    candidate_drop = dropped[candidate]
    task_specificity = identity["per_expert_task_specificity"][candidate]
    return {
        "candidate_has_positive_msi_load_shift": bool(
            identity["specialization_score_msi_minus_rgb"][candidate] > 0
        ),
        "router_preferred_matches_causal_expert": bool(
            candidate == identity["causal_spectral_expert"]
        ),
        "candidate_drop_increases_both_msi_losses": all(
            candidate_drop[f"{task}_msi"]["loss"] > baseline[f"{task}_msi"]["loss"]
            for task in TASK_DOMAINS
        ),
        "candidate_is_specific_on_both_tasks": all(
            task_specificity[task] > 0 for task in TASK_DOMAINS
        ),
        "random_routing_increases_both_msi_losses": all(
            random_routing[f"{task}_msi"]["loss"] > baseline[f"{task}_msi"]["loss"]
            for task in TASK_DOMAINS
        ),
        "candidate_swap_increases_both_msi_losses": all(
            swapped[f"{task}_msi"]["loss"] > baseline[f"{task}_msi"]["loss"]
            for task in TASK_DOMAINS
        ),
        "experts_do_not_collapse": all(
            baseline[f"{task}_msi"]["routing"]["normalized_entropy"] >= 0.5
            for task in TASK_DOMAINS
        ),
        "control_rgb_retained": bool(
            baseline["control_rgb"]["loss"] <= 1.10 * pre_training_control["loss"]
        ),
    }


def main() -> None:
    args = parse_args()
    if args.batch_size != 3:
        raise ValueError("SICKLE paired rehearsal protocol requires --batch-size 3")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)

    sickle = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    if not sickle.get("audit", {}).get("validation", {}).get("passed", False):
        raise ValueError("SICKLE temporal cache has no passing strict audit")
    train_rgb = sickle["train_rgb"]
    train_msi = sickle["train_msi"]
    val_rgb = sickle["val_rgb"]
    val_msi = sickle["val_msi"]
    if not (len(train_rgb) == len(train_msi) == 48 and len(val_rgb) == len(val_msi) == 24):
        raise ValueError("development protocol requires 48 train and 24 validation SICKLE pairs")

    rgb_cache = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)
    control_train = rgb_cache["train"][: args.control_train]
    control_val = rgb_cache["val"][: args.control_val]
    if len(control_train) != len(train_rgb):
        raise ValueError("one disease RGB rehearsal sample is required per SICKLE pair")
    grouped_train = [
        sample
        for group in zip(control_train, train_rgb, train_msi)
        for sample in group
    ]
    train_loader = DataLoader(
        grouped_train,
        batch_sampler=PairedBatchSampler(len(train_rgb), args.seed, group_size=3),
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    val_loader = DataLoader(
        interleave(val_rgb, val_msi),
        batch_size=args.batch_size,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    rgb_tasks = split_task_samples(val_rgb)
    msi_tasks = split_task_samples(val_msi)
    evaluation_domains = {"control_rgb": control_val}
    for task in TASK_DOMAINS:
        evaluation_domains[f"{task}_rgb"] = rgb_tasks[task]
        evaluation_domains[f"{task}_msi"] = msi_tasks[task]

    # Cache preparation may consume RNG state. Reset immediately before model construction so
    # repeated runs with the same immutable cache retain identical initialization and ordering.
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
    bridge, load_report = build_bridge(args, vocabulary, device, tasks=SICKLE_TASKS)
    if args.router_checkpoint is not None:
        load_report["shared_router"] = load_resized_trainable_state(
            bridge, args.router_checkpoint
        )
    if args.lock_router and args.router_checkpoint is None:
        raise ValueError("--lock-router requires --router-checkpoint")
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")
    if args.reset_specialist_adapters:
        controller.reset_specialist_adapters()
    baseline_factory = contextlib.nullcontext
    pre_training_control = evaluate_domain(
        bridge,
        control_val,
        vocabulary,
        device,
        args.batch_size,
        args.generation_samples,
        baseline_factory,
        args.seed,
    )
    specialist_only_names = (
        set_specialist_adapters_only_trainable(bridge)
        if args.specialist_only_training
        else set()
    )
    optimizer = torch.optim.AdamW(
        [parameter for parameter in bridge.parameters() if parameter.requires_grad],
        lr=args.learning_rate,
    )
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir / "mixed_training"),
            epochs=args.epochs,
            amp=True,
            generation_samples=args.generation_samples,
            max_new_tokens=32,
            evaluate_each_epoch=False,
            evaluate_final=False,
        ),
        device,
        run_config={
            "scope": "single-seed SICKLE spectral development gate",
            "tasks": SICKLE_TASKS,
            "seed": args.seed,
            "control_train": len(control_train),
            "sickle_train_pairs": len(train_rgb),
            "modality_mi_weight": args.modality_mi_weight,
            "router_noise_end_fraction": args.router_noise_end_fraction,
            "router_freeze_fraction": args.router_freeze_fraction,
            "checkpoint_load": load_report,
            "specialist_only_training": args.specialist_only_training,
            "specialist_only_tensor_count": len(specialist_only_names),
        },
    )
    if args.lock_router:
        # Lock after Trainer initialization so learned Router tensors remain in final checkpoints.
        controller.set_router_locked()
    history = trainer.fit(train_loader, val_loader)

    baseline = {
        domain: evaluate_domain(
            bridge,
            samples,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            baseline_factory,
            args.seed,
        )
        for domain, samples in evaluation_domains.items()
    }
    ablation = (
        controller.zero_specialist_routes
        if args.route_preserving_ablation
        else controller.drop_specialists
    )
    dropped = {
        expert_index: {
            domain: evaluate_domain(
                bridge,
                samples,
                vocabulary,
                device,
                args.batch_size,
                args.generation_samples,
                lambda index=expert_index: ablation({index}),
                args.seed,
            )
            for domain, samples in evaluation_domains.items()
        }
        for expert_index in range(4)
    }
    identity = identify_experts(baseline, dropped)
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
        for domain, samples in evaluation_domains.items()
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
        for domain, samples in evaluation_domains.items()
    }
    checks = build_checks(
        baseline,
        dropped,
        random_routing,
        swapped,
        identity,
        pre_training_control,
    )
    report = {
        "format_version": 1,
        "scope": "single-seed development causal intervention; not paper-scale evidence",
        "protocol": "paired same-date SICKLE temporal RGB/MSI plus disease RGB rehearsal",
        "tasks": SICKLE_TASKS,
        "seed": args.seed,
        "sample_counts": {
            "control_train": len(control_train),
            "control_val": len(control_val),
            "sickle_train_pairs": len(train_rgb),
            "sickle_val_pairs": len(val_rgb),
            "crop_val_pairs": len(rgb_tasks["crop"]),
            "transplant_val_pairs": len(rgb_tasks["transplant"]),
        },
        "checkpoint_load": load_report,
        "router_locked_from_shared_checkpoint": args.lock_router,
        "specialist_adapters_reset_to_common_neutral_state": (
            args.reset_specialist_adapters
        ),
        "specialist_only_training": args.specialist_only_training,
        "specialist_only_tensor_count": len(specialist_only_names),
        "expert_ablation_mode": (
            "route-preserving zero without rerouting"
            if args.route_preserving_ablation
            else "disable expert and reroute"
        ),
        "pre_training_control_rgb": pre_training_control,
        "training_last": history[-1]["train"],
        "baseline": baseline,
        "expert_identity": identity,
        "interventions": {
            **{f"drop_expert_{index}": result for index, result in dropped.items()},
            "random_routing": random_routing,
            f"swap_{candidate}_{comparison}": swapped,
        },
        "checks": checks,
        "development_gate_passed": all(checks.values()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "sickle_spectral_intervention_summary.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
