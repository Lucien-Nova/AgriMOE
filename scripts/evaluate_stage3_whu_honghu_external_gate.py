#!/usr/bin/env python3
"""Run the one-time frozen WHU-Hi HongHu external HSI causal gate."""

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

from agrimoe.data import ConceptVocabulary

try:
    from scripts.evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        validate_checkpoint_vocabulary,
    )
    from scripts.evaluate_stage3_spectral_interventions import (
        build_bridge,
        evaluate_domain,
        load_resized_trainable_state,
    )
except ModuleNotFoundError:
    from evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        validate_checkpoint_vocabulary,
    )
    from evaluate_stage3_spectral_interventions import (
        build_bridge,
        evaluate_domain,
        load_resized_trainable_state,
    )


LOCKED_PROTOCOL = "whu-hi-honghu-independent-hsi-rgb-causal-gate-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--honghu-cache", type=Path, required=True)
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
    parser.add_argument("--seed", type=int, default=20261301)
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


def identify_experts(
    baseline: dict[str, dict[str, Any]],
    zeroed: dict[int, dict[str, dict[str, Any]]],
    domain_prefix: str = "honghu",
) -> dict[str, Any]:
    """Identify routing and causal experts independently on paired HongHu observations."""

    rgb_domain = f"{domain_prefix}_rgb"
    hsi_domain = f"{domain_prefix}_hsi"
    rgb_load = np.asarray(baseline[rgb_domain]["routing"]["expert_load"])
    hsi_load = np.asarray(baseline[hsi_domain]["routing"]["expert_load"])
    load_shift = hsi_load - rgb_load
    candidate = int(load_shift.argmax())
    specificity = []
    hsi_damage = []
    rgb_damage = []
    for expert_index in range(len(load_shift)):
        expert_hsi_damage = (
            zeroed[expert_index][hsi_domain]["loss"] - baseline[hsi_domain]["loss"]
        )
        expert_rgb_damage = (
            zeroed[expert_index][rgb_domain]["loss"] - baseline[rgb_domain]["loss"]
        )
        hsi_damage.append(expert_hsi_damage)
        rgb_damage.append(expert_rgb_damage)
        specificity.append(expert_hsi_damage - expert_rgb_damage)
    causal = int(np.argmax(specificity))
    comparison = min(
        (index for index in range(len(specificity)) if index != candidate),
        key=specificity.__getitem__,
    )
    return {
        "hsi_minus_rgb_load_shift": load_shift.tolist(),
        "router_candidate": candidate,
        "causal_hsi_expert": causal,
        "comparison_expert": comparison,
        "hsi_route_zero_damage": hsi_damage,
        "rgb_route_zero_damage": rgb_damage,
        "hsi_minus_rgb_causal_specificity": specificity,
    }


def build_checks(
    baseline: dict[str, dict[str, Any]],
    zeroed: dict[int, dict[str, dict[str, Any]]],
    random_routing: dict[str, dict[str, Any]],
    swapped: dict[str, dict[str, Any]],
    identity: dict[str, Any],
    pre_training_control: dict[str, Any],
    domain_prefix: str = "honghu",
) -> dict[str, bool]:
    """Apply the eight criteria locked in the experiment plan before cache encoding."""

    candidate = identity["router_candidate"]
    hsi_domain = f"{domain_prefix}_hsi"
    return {
        "candidate_has_positive_hsi_load_shift": bool(
            identity["hsi_minus_rgb_load_shift"][candidate] > 0
        ),
        "router_candidate_matches_causal_hsi_expert": bool(
            candidate == identity["causal_hsi_expert"]
        ),
        "candidate_zero_increases_hsi_loss": bool(
            zeroed[candidate][hsi_domain]["loss"] > baseline[hsi_domain]["loss"]
        ),
        "candidate_has_positive_hsi_specificity": bool(
            identity["hsi_minus_rgb_causal_specificity"][candidate] > 0
        ),
        "random_routing_increases_hsi_loss": bool(
            random_routing[hsi_domain]["loss"] > baseline[hsi_domain]["loss"]
        ),
        "candidate_comparison_swap_increases_hsi_loss": bool(
            swapped[hsi_domain]["loss"] > baseline[hsi_domain]["loss"]
        ),
        "hsi_experts_do_not_collapse": bool(
            baseline[hsi_domain]["routing"]["normalized_entropy"] >= 0.5
        ),
        "control_rgb_retained": bool(
            baseline["control_rgb"]["loss"] <= 1.10 * pre_training_control["loss"]
        ),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("HongHu external gate report exists; the one-time gate cannot rerun")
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

    honghu = torch.load(args.honghu_cache, map_location="cpu", weights_only=False)
    if honghu.get("protocol") != LOCKED_PROTOCOL or not honghu.get("audit", {}).get("passed"):
        raise ValueError("one-time gate requires the passing locked HongHu external cache")
    if len(honghu["rgb"]) != 48 or len(honghu["hsi"]) != 48:
        raise ValueError("locked HongHu external gate requires exactly 48 RGB/HSI pairs")
    control_rgb = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)["val"][:24]
    domains = {
        "control_rgb": control_rgb,
        "honghu_rgb": honghu["rgb"],
        "honghu_hsi": honghu["hsi"],
    }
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
            lambda expert_index=expert_index: controller.zero_specialist_routes({expert_index})
        )
        for expert_index in range(4)
    }
    identity = identify_experts(baseline, zeroed)
    candidate = identity["router_candidate"]
    comparison = identity["comparison_expert"]
    random_routing = evaluate(controller.random_routing)
    swapped = evaluate(lambda: controller.swap_specialists(candidate, comparison))
    checks = build_checks(
        baseline, zeroed, random_routing, swapped, identity, pre_training_control
    )
    report = {
        "format_version": 1,
        "scope": "one-time frozen independent HongHu HSI gate; forbidden for tuning",
        "protocol": LOCKED_PROTOCOL,
        "seed": args.seed,
        "checkpoint": str(args.frozen_checkpoint),
        "checkpoint_sha256": actual_sha256,
        "honghu_cache": str(args.honghu_cache),
        "honghu_cache_sha256": file_sha256(args.honghu_cache),
        "sample_counts": {"honghu_pairs": 48, "control_rgb": len(control_rgb)},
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
        "external_hsi_gate_passed": all(checks.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
