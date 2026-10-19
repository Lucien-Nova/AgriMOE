#!/usr/bin/env python3
"""Run the one-time SICKLE internal-test causal gate on a frozen checkpoint."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary

try:
    from scripts.calibrate_stage3_sickle_task_aware import internal_protocol_samples
    from scripts.evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
        build_checks,
        identify_experts,
        split_task_samples,
        validate_checkpoint_vocabulary,
    )
    from scripts.evaluate_stage3_spectral_interventions import (
        build_bridge,
        evaluate_domain,
        load_resized_trainable_state,
    )
except ModuleNotFoundError:
    from calibrate_stage3_sickle_task_aware import internal_protocol_samples
    from evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
        build_checks,
        identify_experts,
        split_task_samples,
        validate_checkpoint_vocabulary,
    )
    from evaluate_stage3_spectral_interventions import (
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
    parser.add_argument("--frozen-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--generation-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--device", default="cuda")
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


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("internal-test report already exists; one-time gate cannot be rerun")
    actual_sha256 = file_sha256(args.frozen_checkpoint)
    if actual_sha256 != args.expected_sha256:
        raise ValueError(
            f"frozen checkpoint SHA-256 mismatch: {actual_sha256} != {args.expected_sha256}"
        )
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)

    sickle = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    _, _, internal_rgb, internal_msi = internal_protocol_samples(sickle, "internal_test")
    rgb_tasks = split_task_samples(internal_rgb)
    msi_tasks = split_task_samples(internal_msi)
    control_rgb = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)["val"][:24]
    domains = {"control_rgb": control_rgb}
    for task in TASK_DOMAINS:
        domains[f"{task}_rgb"] = rgb_tasks[task]
        domains[f"{task}_msi"] = msi_tasks[task]

    bridge, load_report = build_bridge(args, vocabulary, device, tasks=SICKLE_TASKS)
    load_report["modality_router"] = load_resized_trainable_state(
        bridge, args.modality_router_checkpoint
    )
    pre_training_control = evaluate_domain(
        bridge,
        control_rgb,
        vocabulary,
        device,
        args.batch_size,
        args.generation_samples,
        contextlib.nullcontext,
        args.seed,
    )
    load_report["frozen_checkpoint"] = load_resized_trainable_state(
        bridge, args.frozen_checkpoint
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")

    def evaluate(intervention):
        return {
            domain: evaluate_domain(
                bridge,
                samples,
                vocabulary,
                device,
                args.batch_size,
                args.generation_samples,
                intervention,
                args.seed,
            )
            for domain, samples in domains.items()
        }

    baseline = evaluate(contextlib.nullcontext)
    zeroed = {
        expert_index: evaluate(
            lambda expert_index=expert_index: controller.zero_specialist_routes(
                {expert_index}
            )
        )
        for expert_index in range(4)
    }
    identity = identify_experts(baseline, zeroed)
    candidate = identity["router_preferred_msi_expert"]
    comparison = identity["comparison_expert"]
    random_routing = evaluate(controller.random_routing)
    swapped = evaluate(lambda: controller.swap_specialists(candidate, comparison))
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
        "scope": "one-time frozen internal-test; forbidden for mechanism tuning",
        "seed": args.seed,
        "checkpoint": str(args.frozen_checkpoint),
        "checkpoint_sha256": actual_sha256,
        "sample_counts": {
            "internal_test_pairs": len(internal_rgb),
            "control_rgb": len(control_rgb),
        },
        "checkpoint_load": load_report,
        "pre_training_control_rgb": pre_training_control,
        "baseline": baseline,
        "expert_identity": identity,
        "interventions": {
            **{f"zero_expert_{index}": result for index, result in zeroed.items()},
            "random_routing": random_routing,
            f"swap_{candidate}_{comparison}": swapped,
        },
        "checks": checks,
        "internal_gate_passed": all(checks.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
