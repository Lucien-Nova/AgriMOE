#!/usr/bin/env python3
"""Run the one-time HanChuan formal HSI gate after explicit authorization."""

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
    from scripts.evaluate_stage3_sickle_spectral_interventions import (
        SICKLE_TASKS,
        validate_checkpoint_vocabulary,
    )
    from scripts.evaluate_stage3_spectral_interventions import (
        build_bridge,
        evaluate_domain,
        load_resized_trainable_state,
    )
    from scripts.evaluate_stage3_whu_honghu_external_gate import build_checks, identify_experts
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
    from evaluate_stage3_whu_honghu_external_gate import build_checks, identify_experts


TRANSFER_TASKS = (*SICKLE_TASKS, "whu_agricultural_crop_presence")
LOCKED_PROTOCOL = "whu-hanchuan-sealed-formal-test-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--formal-cache", type=Path, required=True)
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
    parser.add_argument("--seed", type=int, default=20261311)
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
        raise FileExistsError("HanChuan formal report exists; one-time gate cannot rerun")
    checkpoint_sha = file_sha256(args.frozen_checkpoint)
    if checkpoint_sha != args.expected_sha256:
        raise ValueError("frozen spectral-transfer checkpoint SHA-256 mismatch")
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    validate_checkpoint_vocabulary(args.stage2_checkpoint, vocabulary.size)
    validate_checkpoint_vocabulary(args.stage3_checkpoint, vocabulary.size)
    formal = torch.load(args.formal_cache, map_location="cpu", weights_only=False)
    if formal.get("protocol") != LOCKED_PROTOCOL or not formal.get("audit", {}).get("passed"):
        raise ValueError("formal gate requires the passing sealed HanChuan cache")
    control_rgb = torch.load(args.rgb_cache, map_location="cpu", weights_only=False)["val"][:24]
    domains = {
        "control_rgb": control_rgb,
        "hanchuan_rgb": formal["formal_rgb"],
        "hanchuan_hsi": formal["formal_hsi"],
    }
    bridge, load_report = build_bridge(args, vocabulary, device, tasks=TRANSFER_TASKS)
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

    baseline = evaluate(contextlib.nullcontext)
    zeroed = {
        index: evaluate(lambda index=index: controller.zero_specialist_routes({index}))
        for index in range(4)
    }
    identity = identify_experts(baseline, zeroed, domain_prefix="hanchuan")
    candidate = identity["router_candidate"]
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
        domain_prefix="hanchuan",
    )
    report = {
        "format_version": 1,
        "scope": "one-time sealed HanChuan formal HSI gate",
        "protocol": LOCKED_PROTOCOL,
        "seed": args.seed,
        "checkpoint_sha256": checkpoint_sha,
        "formal_cache_sha256": file_sha256(args.formal_cache),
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
        "formal_gate_passed": all(checks.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
