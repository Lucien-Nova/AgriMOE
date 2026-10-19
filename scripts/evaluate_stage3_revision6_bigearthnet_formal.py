#!/usr/bin/env python3
"""Run the single authorized Revision 6 BigEarthNet Formal evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from scripts.evaluate_stage3_revision5_development import evaluate_samples, finite_nested, stable_seed
from scripts.evaluate_stage3_revision6_development import load_r6_overlay
from scripts.train_stage3_revision5_seed import build_bridge, load_config
from scripts.evaluate_stage3_revision5_development import load_r5_overlay


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("stage2-checkpoint-sha256", "m2-parent-sha256", "r4-parent-sha256", "r5-parent-sha256", "r6-checkpoint-sha256", "formal-cache-sha256"):
        parser.add_argument(f"--{name}", required=True)
    parser.add_argument("--seed", type=int, required=True)
    for name in ("qwen-model", "concept-vocabulary", "query-config", "stage2-trainable-checkpoint", "m2-parent-checkpoint", "r4-parent-checkpoint", "r5-parent-checkpoint", "r6-checkpoint", "formal-cache", "r5-model-config", "development-summary", "development-aggregate", "protocol", "output-dir"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing repeated R6 Formal: {args.output_dir}")
    aggregate = json.loads(args.development_aggregate.read_text())
    development = json.loads(args.development_summary.read_text())
    if aggregate.get("formal_authorized") is not True or development.get("passed") is not True:
        raise ValueError("R6 Development does not authorize Formal")
    comparison = int(development["comparison_experts"]["BigEarthNet-S2"])
    if comparison != 2:
        raise ValueError("BigEarthNet Formal comparison expert must remain Development-fixed E2")
    checked = (
        (args.stage2_trainable_checkpoint, args.stage2_checkpoint_sha256),
        (args.m2_parent_checkpoint, args.m2_parent_sha256),
        (args.r4_parent_checkpoint, args.r4_parent_sha256),
        (args.r5_parent_checkpoint, args.r5_parent_sha256),
        (args.r6_checkpoint, args.r6_checkpoint_sha256),
        (args.formal_cache, args.formal_cache_sha256),
    )
    if any(sha256_file(path) != expected for path, expected in checked):
        raise ValueError("R6 Formal input SHA-256 mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    _, config = load_config(args.r5_model_config, vocabulary.size)
    stage2 = load_revision3_checkpoint_state(args.stage2_trainable_checkpoint, expected_sha256=args.stage2_checkpoint_sha256)
    bridge, parent_load = build_bridge(args, vocabulary, config, stage2, device)
    r5_load = load_r5_overlay(bridge, args.r5_parent_checkpoint, args.r5_parent_sha256)
    bridge.moe_controller.capture_revision5_parent_state()
    r6_load = load_r6_overlay(bridge, args.r6_checkpoint, args.r6_checkpoint_sha256)
    bridge.requires_grad_(False)
    collator = Revision3VisionLanguageCollator(vocabulary, build_frozen_revision3_rgb_adapter(stage2, bottleneck_dim=128))
    cache = load_private_mmap_cache(args.formal_cache)
    if not cache.get("audit", {}).get("passed") or len(cache["formal_rgb"]) != 48 or len(cache["formal_msi"]) != 48:
        raise ValueError("BigEarthNet Formal cache audit/count failed")
    views = {"rgb": cache["formal_rgb"], "msi": cache["formal_msi"]}
    evaluations = {}
    for intervention in ("r5_parent", "baseline", "zero_expert_3", "random_routing", "swap_anchor_comparison"):
        evaluations[intervention] = {
            view: evaluate_samples(
                bridge, collator, samples, device,
                intervention=intervention,
                comparison_expert=comparison if intervention == "swap_anchor_comparison" else None,
                batch_size=4,
                seed=stable_seed(args.seed, "R6", "BigEarthNet-Formal", intervention, view),
            )
            for view, samples in views.items()
        }
    checks = {
        "development_authorized": True,
        "comparison_expert_fixed": comparison == 2,
        "parent_load_complete": all(report["all_source_tensors_loaded"] for report in parent_load.values()),
        "r5_exact_load": r5_load["exact_load"],
        "r6_exact_load": r6_load["exact_load"],
        "all_parameters_frozen": not any(parameter.requires_grad for parameter in bridge.parameters()),
        "formal_counts_exact": len(views["rgb"]) == len(views["msi"]) == 48,
        "all_metrics_finite": finite_nested(evaluations),
        "no_training_or_backward": True,
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 6 BigEarthNet unique Formal",
        "seed": args.seed,
        "protocol_sha256": sha256_file(args.protocol),
        "formal_cache_sha256": args.formal_cache_sha256,
        "comparison_expert": comparison,
        "evaluations": evaluations,
        "engineering_checks": checks,
        "passed": all(checks.values()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "formal_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["passed"]:
        raise RuntimeError("R6 BigEarthNet Formal engineering checks failed")


if __name__ == "__main__":
    main()
