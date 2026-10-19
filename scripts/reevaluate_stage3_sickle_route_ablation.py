#!/usr/bin/env python3
"""Re-evaluate one trained SICKLE model with route-preserving expert ablations."""

from __future__ import annotations

import argparse
import contextlib
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary

try:
    from scripts.evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
        build_bridge,
        build_checks,
        evaluate_domain,
        identify_experts,
        load_resized_trainable_state,
        split_task_samples,
        validate_checkpoint_vocabulary,
    )
except ModuleNotFoundError:
    from evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
        build_bridge,
        build_checks,
        evaluate_domain,
        identify_experts,
        load_resized_trainable_state,
        split_task_samples,
        validate_checkpoint_vocabulary,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sickle-cache", type=Path, required=True)
    parser.add_argument("--rgb-cache", type=Path, required=True)
    parser.add_argument("--reference-report", type=Path)
    parser.add_argument("--calibrated-router-checkpoint", type=Path, required=True)
    parser.add_argument("--trained-checkpoint", type=Path, required=True)
    parser.add_argument("--reset-specialist-adapters", action="store_true")
    parser.add_argument("--condition-only-router", action="store_true")
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--generation-samples", type=int, default=4)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modality-mi-weight", type=float, default=0.04)
    parser.add_argument("--router-warmup-fraction", type=float, default=0.05)
    parser.add_argument("--router-noise-end-fraction", type=float, default=0.70)
    parser.add_argument("--router-freeze-fraction", type=float, default=0.75)
    return parser.parse_args()


def verify_router_checkpoint_unchanged(
    calibrated_path: Path, trained_path: Path
) -> dict[str, Any]:
    """Verify every calibrated Router tensor remains bit-identical after main training."""

    calibrated = torch.load(calibrated_path, map_location="cpu", weights_only=False)[
        "trainable_model"
    ]
    trained = torch.load(trained_path, map_location="cpu", weights_only=False)[
        "trainable_model"
    ]
    missing = sorted(set(calibrated).difference(trained))
    changed = sorted(
        name
        for name, value in calibrated.items()
        if name in trained and not torch.equal(value, trained[name])
    )
    report = {
        "calibrated_tensor_count": len(calibrated),
        "missing_tensor_count": len(missing),
        "changed_tensor_count": len(changed),
        "bit_identical": not missing and not changed,
    }
    if not report["bit_identical"]:
        raise ValueError(
            f"locked Router changed during training: missing={missing[:2]} changed={changed[:2]}"
        )
    return report


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)
    lock_audit = verify_router_checkpoint_unchanged(
        args.calibrated_router_checkpoint, args.trained_checkpoint
    )
    reference = (
        json.loads(args.reference_report.read_text())
        if args.reference_report is not None
        else None
    )
    sickle = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    rgb_cache = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)
    control_val = rgb_cache["val"][:24]
    rgb_tasks = split_task_samples(sickle["val_rgb"])
    msi_tasks = split_task_samples(sickle["val_msi"])
    domains = {"control_rgb": control_val}
    for task in TASK_DOMAINS:
        domains[f"{task}_rgb"] = rgb_tasks[task]
        domains[f"{task}_msi"] = msi_tasks[task]

    bridge, load_report = build_bridge(args, vocabulary, device, tasks=SICKLE_TASKS)
    load_report["calibrated_router"] = load_resized_trainable_state(
        bridge, args.calibrated_router_checkpoint
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")
    if args.reset_specialist_adapters:
        controller.reset_specialist_adapters()
    baseline_factory = contextlib.nullcontext
    pre_training_control = (
        reference["pre_training_control_rgb"]
        if reference is not None
        else evaluate_domain(
            bridge,
            control_val,
            vocabulary,
            device,
            args.batch_size,
            args.generation_samples,
            baseline_factory,
            args.seed,
        )
    )
    load_report["trained_model"] = load_resized_trainable_state(
        bridge, args.trained_checkpoint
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
            baseline_factory,
            args.seed,
        )
        for domain, samples in domains.items()
    }
    baseline_max_loss_error = (
        max(
            abs(baseline[domain]["loss"] - reference["baseline"][domain]["loss"])
            for domain in domains
        )
        if reference is not None
        else None
    )
    if baseline_max_loss_error is not None and baseline_max_loss_error > 1e-5:
        raise ValueError(
            f"reconstructed baseline differs from training report by {baseline_max_loss_error}"
        )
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
    checks = {name.replace("drop", "route_zero"): value for name, value in checks.items()}
    report = {
        "format_version": 1,
        "scope": "same-checkpoint route-preserving causal re-evaluation",
        "seed": args.seed,
        "ablation_mode": "zero selected normalized Top-k route after selection; no rerouting",
        "reference_report": (
            str(args.reference_report) if args.reference_report is not None else None
        ),
        "router_lock_audit": lock_audit,
        "checkpoint_load": load_report,
        "baseline_reproduction_max_loss_error": baseline_max_loss_error,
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
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
