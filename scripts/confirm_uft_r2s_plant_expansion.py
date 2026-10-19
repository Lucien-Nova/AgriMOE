#!/usr/bin/env python3
"""Run the single frozen W6 Calibration confirmation without parameter updates."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.train_select_uft_r2s_local_entity_probes import (
    calibration_result,
    deterministic_inner_split,
    make_model,
    pair_mapping,
)
from scripts.train_select_uft_r2s_plant_expansion import (
    MODEL_SETTINGS,
    candidate_support,
    concatenate_partitions,
    expansion_partition,
    old_plant_partition,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--w6-result", type=Path, required=True)
    parser.add_argument("--w6-checkpoint", type=Path, required=True)
    parser.add_argument("--w4-result", type=Path, required=True)
    parser.add_argument("--w1-result", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W6 confirmation: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W6 confirmation protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "PLANT_EXPANSION_CALIBRATION_CONFIRMATION":
        raise ValueError("protocol does not authorize W6 Calibration confirmation")
    for name, path in {
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "w6_result": args.w6_result,
        "w6_checkpoint": args.w6_checkpoint,
        "w4_result": args.w4_result,
        "w1_result": args.w1_result,
        "concept_vocabulary": args.concept_vocabulary,
    }.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W6 confirmation protocol")
    root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"implementation changed after W6 confirmation freeze: {relative}")
    return protocol


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    cache = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    expansion_cache = torch.load(args.expansion_cache, map_location="cpu", weights_only=False)
    checkpoint = torch.load(args.w6_checkpoint, map_location="cpu", weights_only=False)
    w6 = json.loads(args.w6_result.read_text())
    w4 = json.loads(args.w4_result.read_text())
    w1 = json.loads(args.w1_result.read_text())
    if w6["status"] != "PLANT_EXPANSION_SCREEN_PASSED":
        raise ValueError("W6 screening did not authorize confirmation")
    if checkpoint["winner"] != "w61_plant_6k_expanded":
        raise ValueError("W6 checkpoint is not the expanded winner")

    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    old = old_plant_partition(cache["partitions"]["train"])
    expansion, _ = expansion_partition(expansion_cache, vocabulary)
    combined = concatenate_partitions(old, expansion)
    fit_unfiltered, validation, _ = deterministic_inner_split(
        old, float(protocol["inner_split"]["validation_fraction"]), int(protocol["seed"])
    )
    valid = (old["crop_targets"] >= 0) & (old["disease_targets"] >= 0)
    fit = fit_unfiltered[valid[fit_unfiltered]]
    support = candidate_support(
        "w61_plant_6k_expanded", fit, old["count"], combined["count"]
    )
    pairs, _ = pair_mapping(
        combined["crop_targets"], combined["disease_targets"], support
    )
    if tuple(checkpoint["pairs"]) != pairs:
        raise ValueError("reconstructed W6 pair mapping differs from checkpoint")
    if len(support) != int(protocol["expected_expanded_support"]):
        raise ValueError("reconstructed W6 support count differs from protocol")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = make_model(MODEL_SETTINGS, combined, vocabulary, len(pairs), protocol, device)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.requires_grad_(False).eval()
    settings = {**MODEL_SETTINGS, "joint_strength": 1.0, "prior_strength": 0.0}
    confirmation = calibration_result(
        model,
        pairs,
        combined,
        cache["partitions"]["calibration"],
        vocabulary,
        w1,
        settings,
        protocol,
        device,
    )
    baseline = w4["calibration"]
    classification = confirmation["classification"]
    baseline_classification = baseline["classification"]
    comparison = {
        "crop_top1_gain": classification["crop_top1_all"] - baseline_classification["crop_top1_all"],
        "disease_top1_gain": classification["disease_top1_all"] - baseline_classification["disease_top1_all"],
        "macro_task_token_f1_gain": confirmation["end_to_end"]["macro_task_token_f1"] - baseline["end_to_end"]["macro_task_token_f1"],
        "identification_token_f1_gain": confirmation["end_to_end"]["identification_token_f1_mean"] - baseline["end_to_end"]["identification_token_f1_mean"],
    }
    checks = {
        "disease_top1_non_decreasing": comparison["disease_top1_gain"] >= 0,
        "crop_top1_drop_within_limit": comparison["crop_top1_gain"] >= -float(protocol["confirmation_gate"]["maximum_crop_top1_drop"]),
        "visual_identification_f1_drop_preserved": confirmation["visual_causal_deltas"]["identification_token_f1_mean"] >= float(protocol["confirmation_gate"]["minimum_visual_identification_f1_drop"]),
    }
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W6 single frozen Calibration confirmation",
        "status": "PLANT_EXPANSION_CALIBRATION_CONFIRMED" if all(checks.values()) else "PLANT_EXPANSION_CALIBRATION_NOT_CONFIRMED",
        "protocol_sha256": args.protocol_sha256,
        "winner": checkpoint["winner"],
        "support_count": len(support),
        "confirmation": confirmation,
        "w4_baseline": baseline,
        "comparison": comparison,
        "checks": checks,
        "policy": {
            "calibration_forwards": 1,
            "formal_test_or_holdout_forwards": 0,
            "parameter_updates": 0,
            "multi_seed_authorized": False,
        },
    }
    atomic_write_json(args.output, report)
    print(json.dumps({"status": report["status"], "comparison": comparison, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
