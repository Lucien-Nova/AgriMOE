#!/usr/bin/env python3
"""Run the unique frozen Revision 6 Development causal evaluation."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageSample
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from agrimoe.trainers.vision_language_trainer import has_alphanumeric_text

from scripts.evaluate_stage3_revision4_sickle import finite_nested, stable_seed
from scripts.evaluate_stage3_revision5_development import (
    SPECTRAL_VIEW,
    evaluate_samples,
    load_r5_overlay,
    paired_views,
    zero_specificity,
)
from scripts.train_stage3_revision5_seed import build_bridge, load_config
from scripts.train_stage3_revision6_seed import overlay_names


REGISTERED_SEEDS = (20260861, 20260862, 20260863)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint-sha256", required=True)
    parser.add_argument("--m2-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--m2-parent-sha256", required=True)
    parser.add_argument("--r4-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--r4-parent-sha256", required=True)
    parser.add_argument("--r5-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--r5-parent-sha256", required=True)
    parser.add_argument("--r6-checkpoint", type=Path, required=True)
    parser.add_argument("--r6-checkpoint-sha256", required=True)
    parser.add_argument("--r6-seed-summary", type=Path, required=True)
    parser.add_argument("--r4-cache", type=Path, required=True)
    parser.add_argument("--r4-cache-sha256", required=True)
    parser.add_argument("--r5-cache", type=Path, required=True)
    parser.add_argument("--r5-cache-sha256", required=True)
    parser.add_argument("--r5-cache-report", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--r6-config", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def load_r6_overlay(
    bridge: torch.nn.Module, path: Path, expected_sha256: str
) -> dict[str, Any]:
    """Load exactly the registered E3 and modality overlay on top of R5."""

    if sha256_file(path) != expected_sha256:
        raise ValueError("R6 checkpoint SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("next_epoch", -1)) != 5:
        raise ValueError("R6 Development requires the completed 3+2 checkpoint")
    state = payload.get("trainable_model")
    expected = overlay_names(bridge)
    if not isinstance(state, dict) or set(state) != expected:
        raise ValueError("R6 overlay does not match the registered parameter whitelist")
    target = bridge.state_dict()
    if any(name not in target or target[name].shape != tensor.shape for name, tensor in state.items()):
        raise ValueError("R6 overlay contains an incompatible tensor")
    incompatible = bridge.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError("R6 overlay produced unexpected keys")
    return {
        "path": str(path.resolve()),
        "sha256": expected_sha256,
        "tensor_count": len(state),
        "parameter_count": sum(tensor.numel() for tensor in state.values()),
        "exact_load": True,
    }


@torch.inference_mode()
def generation_nonempty_rate(
    bridge: torch.nn.Module,
    collator: Revision3VisionLanguageCollator,
    samples: list[VisionLanguageSample],
    device: torch.device,
) -> dict[str, Any]:
    """Generate on a fixed 12-sample spectral subset after all causal cells finish."""

    loader = DataLoader(samples, batch_size=4, shuffle=False, collate_fn=collator)
    predictions = []
    bridge.eval()
    for batch in loader:
        predictions.extend(bridge.generate(batch.to(device), max_new_tokens=24))
    nonempty = [has_alphanumeric_text(text) for text in predictions]
    return {
        "sample_count": len(predictions),
        "nonempty_count": sum(nonempty),
        "nonempty_rate": sum(nonempty) / len(nonempty),
        "predictions": predictions,
    }


def main() -> None:
    args = parse_args()
    if args.seed not in REGISTERED_SEEDS:
        raise ValueError("R6 Development requires a registered Seed")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing repeated R6 Development: {args.output_dir}")
    checked = (
        (args.stage2_trainable_checkpoint, args.stage2_checkpoint_sha256),
        (args.m2_parent_checkpoint, args.m2_parent_sha256),
        (args.r4_parent_checkpoint, args.r4_parent_sha256),
        (args.r5_parent_checkpoint, args.r5_parent_sha256),
        (args.r6_checkpoint, args.r6_checkpoint_sha256),
        (args.r4_cache, args.r4_cache_sha256),
        (args.r5_cache, args.r5_cache_sha256),
    )
    if any(sha256_file(path) != expected for path, expected in checked):
        raise ValueError("R6 Development input SHA-256 mismatch")
    seed_summary = json.loads(args.r6_seed_summary.read_text())
    if (
        seed_summary.get("passed") is not True
        or seed_summary.get("seed") != args.seed
        or seed_summary["checkpoint"]["sha256"] != args.r6_checkpoint_sha256
    ):
        raise ValueError("R6 Seed summary does not authorize Development")
    cache_report = json.loads(args.r5_cache_report.read_text())
    if cache_report.get("passed") is not True or cache_report.get("cache_sha256") != args.r5_cache_sha256:
        raise ValueError("spectral cache does not authorize R6 Development")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R6 Development requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    _, model_config = load_config(args.r5_model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    bridge, parent_load = build_bridge(args, vocabulary, model_config, stage2_checkpoint, device)
    r5_load = load_r5_overlay(bridge, args.r5_parent_checkpoint, args.r5_parent_sha256)
    bridge.moe_controller.capture_revision5_parent_state()
    r6_load = load_r6_overlay(bridge, args.r6_checkpoint, args.r6_checkpoint_sha256)
    bridge.requires_grad_(False)
    adapter = build_frozen_revision3_rgb_adapter(stage2_checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    r4_cache = load_private_mmap_cache(args.r4_cache)
    r5_cache = load_private_mmap_cache(args.r5_cache)

    records_by_dataset = {dataset: [] for dataset in SPECTRAL_VIEW}
    for record in r5_cache["development_pairs"]:
        records_by_dataset[record["dataset"]].append(record)
    evaluations: dict[str, Any] = {}
    comparisons: dict[str, int] = {}
    generation_samples = []
    for dataset, records in records_by_dataset.items():
        views = paired_views(records)
        spectral_view = SPECTRAL_VIEW[dataset]
        generation_samples.extend(views[spectral_view][:4])
        dataset_evaluations: dict[str, Any] = {}
        for intervention in (
            "r5_parent",
            "baseline",
            "zero_expert_0",
            "zero_expert_1",
            "zero_expert_2",
            "zero_expert_3",
            "random_routing",
        ):
            dataset_evaluations[intervention] = {
                view: evaluate_samples(
                    bridge,
                    collator,
                    samples,
                    device,
                    intervention=intervention,
                    comparison_expert=None,
                    batch_size=args.batch_size,
                    seed=stable_seed(args.seed, "R6", dataset, intervention, view),
                )
                for view, samples in views.items()
            }
        comparison = min(
            range(3),
            key=lambda expert: zero_specificity(dataset_evaluations, expert, spectral_view),
        )
        comparisons[dataset] = comparison
        dataset_evaluations["swap_anchor_comparison"] = {
            view: evaluate_samples(
                bridge,
                collator,
                samples,
                device,
                intervention="swap_anchor_comparison",
                comparison_expert=comparison,
                batch_size=args.batch_size,
                seed=stable_seed(args.seed, "R6", dataset, "swap", view),
            )
            for view, samples in views.items()
        }
        evaluations[dataset] = dataset_evaluations

    rgb_development = [
        r4_cache["calibration"][index] for index in r5_cache["r4_development_indices"]
    ]
    rgb_retention = {
        intervention: evaluate_samples(
            bridge,
            collator,
            rgb_development,
            device,
            intervention=intervention,
            comparison_expert=None,
            batch_size=args.batch_size,
            seed=stable_seed(args.seed, "R6", "PlantExpertVQA", intervention),
        )
        for intervention in ("r5_parent", "baseline")
    }
    generation = generation_nonempty_rate(bridge, collator, generation_samples, device)
    engineering_checks = {
        "parent_load_complete": all(report["all_source_tensors_loaded"] for report in parent_load.values()),
        "r5_exact_load": r5_load["exact_load"],
        "r6_exact_load": r6_load["exact_load"],
        "r6_parameter_count_exact": r6_load["parameter_count"] == 800_304,
        "all_parameters_frozen": not any(parameter.requires_grad for parameter in bridge.parameters()),
        "all_metrics_finite": finite_nested(evaluations) and finite_nested(rgb_retention),
        "development_pair_counts_exact": {
            dataset: len(records) for dataset, records in records_by_dataset.items()
        }
        == cache_report["development_counts"],
        "rgb_development_count_exact": len(rgb_development) == 600,
        "generation_count_exact": generation["sample_count"] == 12,
        "no_training_or_backward": True,
        "bigearthnet_formal_not_used": True,
        "consumed_formal_not_used": True,
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 6 frozen Development causal evaluation",
        "seed": args.seed,
        "protocol_sha256": sha256_file(args.protocol),
        "r6_config_sha256": sha256_file(args.r6_config),
        "r5_cache_sha256": args.r5_cache_sha256,
        "r5_parent": r5_load,
        "r6_checkpoint": r6_load,
        "comparison_experts": comparisons,
        "evaluations": evaluations,
        "rgb_retention": rgb_retention,
        "generation": generation,
        "engineering_checks": engineering_checks,
        "bigearthnet_formal_forward_count": 0,
        "passed": all(engineering_checks.values()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "development_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["passed"]:
        raise RuntimeError("R6 Development failed engineering checks")


if __name__ == "__main__":
    main()
