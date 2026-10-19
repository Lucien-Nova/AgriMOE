#!/usr/bin/env python3
"""Diagnose every equal-weight Top-2 expert pair on SICKLE calibration only."""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary

try:
    from scripts.calibrate_stage3_sickle_task_aware import internal_protocol_samples
    from scripts.evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        TASK_DOMAINS,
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
    parser.add_argument("--trained-checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=3)
    parser.add_argument("--generation-samples", type=int, default=1)
    parser.add_argument("--seed", type=int, default=20261201)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--modality-mi-weight", type=float, default=0.04)
    parser.add_argument("--router-warmup-fraction", type=float, default=0.0)
    parser.add_argument("--router-noise-end-fraction", type=float, default=0.95)
    parser.add_argument("--router-freeze-fraction", type=float, default=1.0)
    parser.set_defaults(condition_only_router=True)
    return parser.parse_args()


def pair_loss_deltas(
    baseline: dict[str, Any], pair_results: dict[str, dict[str, Any]]
) -> dict[str, dict[str, float]]:
    """Subtract deterministic baseline loss so negative values denote better expert pairs."""

    return {
        pair: {
            domain: result[domain]["loss"] - baseline[domain]["loss"]
            for domain in result
        }
        for pair, result in pair_results.items()
    }


def main() -> None:
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)

    sickle = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    _, _, calibration_rgb, calibration_msi = internal_protocol_samples(
        sickle, "calibration"
    )
    rgb_tasks = split_task_samples(calibration_rgb)
    msi_tasks = split_task_samples(calibration_msi)
    control_rgb = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)["val"][:24]
    domains = {"control_rgb": control_rgb}
    for task in TASK_DOMAINS:
        domains[f"{task}_rgb"] = rgb_tasks[task]
        domains[f"{task}_msi"] = msi_tasks[task]

    bridge, load_report = build_bridge(args, vocabulary, device, tasks=SICKLE_TASKS)
    load_report["modality_router"] = load_resized_trainable_state(
        bridge, args.modality_router_checkpoint
    )
    load_report["trained"] = load_resized_trainable_state(bridge, args.trained_checkpoint)
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("semantic MoE controller was not installed")

    def evaluate(intervention: Any) -> dict[str, Any]:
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
    random_routing = evaluate(controller.random_routing)
    specialist_count = controller.layers[0].config.num_specialists
    pairs = tuple(itertools.combinations(range(specialist_count), 2))
    pair_results = {
        f"{first}+{second}": evaluate(
            lambda first=first, second=second: controller.force_specialist_pair(first, second)
        )
        for first, second in pairs
    }
    deltas = pair_loss_deltas(baseline, pair_results)
    best_pairs = {
        domain: min(pair_results, key=lambda pair: pair_results[pair][domain]["loss"])
        for domain in domains
    }
    report = {
        "format_version": 1,
        "scope": "calibration-only fixed-pair diagnosis; internal-test remains sealed",
        "seed": args.seed,
        "checkpoint": str(args.trained_checkpoint),
        "checkpoint_load": load_report,
        "sample_counts": {
            "calibration_pairs": len(calibration_rgb),
            "control_rgb": len(control_rgb),
        },
        "baseline": baseline,
        "random_routing": random_routing,
        "fixed_equal_weight_pairs": pair_results,
        "pair_loss_deltas_from_baseline": deltas,
        "best_fixed_pair_by_domain": best_pairs,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
