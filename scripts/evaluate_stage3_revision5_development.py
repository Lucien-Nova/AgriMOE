#!/usr/bin/env python3
"""Evaluate frozen R4-parent/R5 routes on the pre-registered Development data."""

from __future__ import annotations

import argparse
import json
import math
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageSample
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.evaluation import expert_load_statistics
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)

try:
    from scripts.evaluate_stage3_revision4_sickle import finite_nested, stable_seed
    from scripts.train_stage3_revision5_seed import build_bridge, load_config
except ModuleNotFoundError:
    from evaluate_stage3_revision4_sickle import finite_nested, stable_seed
    from train_stage3_revision5_seed import build_bridge, load_config


REGISTERED_SEEDS = (20260861, 20260862, 20260863)
SPECTRAL_VIEW = {
    "BigEarthNet-S2": "msi",
    "SICKLE": "msi",
    "WHU-Hi-HongHu": "hsi",
}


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
    parser.add_argument("--r5-checkpoint", type=Path, required=True)
    parser.add_argument("--r5-checkpoint-sha256", required=True)
    parser.add_argument("--seed-summary", type=Path, required=True)
    parser.add_argument("--r4-cache", type=Path, required=True)
    parser.add_argument("--r4-cache-sha256", required=True)
    parser.add_argument("--r5-cache", type=Path, required=True)
    parser.add_argument("--r5-cache-sha256", required=True)
    parser.add_argument("--r5-cache-report", type=Path, required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def load_r5_overlay(
    bridge: torch.nn.Module, path: Path, expected_sha256: str
) -> dict[str, Any]:
    """Load every and only pre-registered R5 modality-branch tensor."""

    if sha256_file(path) != expected_sha256:
        raise ValueError("R5 checkpoint SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if int(payload.get("next_epoch", -1)) != 5:
        raise ValueError("R5 Development requires a completed five-epoch checkpoint")
    state = payload.get("trainable_model")
    expected = {
        name for name, parameter in bridge.named_parameters() if parameter.requires_grad
    }
    if not isinstance(state, dict) or set(state) != expected:
        raise ValueError("R5 checkpoint does not match the modality parameter whitelist")
    target = bridge.state_dict()
    mismatches = [
        name
        for name, tensor in state.items()
        if name not in target or tensor.shape != target[name].shape
    ]
    if mismatches:
        raise ValueError(f"R5 checkpoint tensor mismatch: {mismatches[:8]}")
    incompatible = bridge.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError("R5 overlay produced unexpected keys")
    return {
        "path": str(path.resolve()),
        "sha256": expected_sha256,
        "tensor_count": len(state),
        "exact_load": True,
    }


@contextmanager
def route_intervention(
    controller: Any, intervention: str, comparison_expert: int | None = None
):
    """Apply one frozen parent or causal R5 route intervention."""

    with ExitStack() as stack:
        if intervention == "r4_parent":
            stack.enter_context(controller.parent_routing())
        elif intervention == "r5_parent":
            stack.enter_context(controller.revision5_parent_parameters())
        elif intervention.startswith("zero_expert_"):
            expert = int(intervention.rsplit("_", 1)[1])
            stack.enter_context(controller.zero_specialist_routes({expert}))
        elif intervention == "random_routing":
            stack.enter_context(controller.random_routing())
        elif intervention == "swap_anchor_comparison":
            if comparison_expert is None:
                raise ValueError("swap requires a frozen comparison expert")
            stack.enter_context(controller.swap_specialists(3, comparison_expert))
        elif intervention != "baseline":
            raise ValueError(f"unknown R5 intervention: {intervention}")
        yield


@torch.inference_mode()
def evaluate_samples(
    bridge: torch.nn.Module,
    collator: Revision3VisionLanguageCollator,
    samples: list[VisionLanguageSample],
    device: torch.device,
    *,
    intervention: str,
    comparison_expert: int | None,
    batch_size: int,
    seed: int,
) -> dict[str, Any]:
    """Return per-sample loss and Router probability without generation."""

    loader = DataLoader(
        samples,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("R5 Development requires an installed MoE controller")
    losses = []
    probabilities = []
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    bridge.eval()
    with route_intervention(controller, intervention, comparison_expert):
        for batch in loader:
            batch = batch.to(device)
            output = bridge(batch)
            losses.extend(
                float(value) for value in output["per_sample_language_loss"].cpu()
            )
            layer_probabilities = []
            for layer in controller.layers:
                route = layer.router.last_probabilities
                if route is None:
                    raise RuntimeError("R5 forward did not produce Router probabilities")
                layer_probabilities.append(route.float().mean(dim=1).cpu())
            probabilities.append(torch.stack(layer_probabilities).mean(dim=0))
    probability_tensor = torch.cat(probabilities)
    mean_probability = probability_tensor.mean(dim=0)
    checks = {
        "sample_count_matches": len(losses) == len(samples),
        "probability_rows_match": probability_tensor.shape == (len(samples), 4),
        "probabilities_sum_to_one": bool(
            torch.allclose(
                probability_tensor.sum(dim=1),
                torch.ones(len(samples)),
                atol=1e-5,
            )
        ),
        "finite": bool(torch.isfinite(probability_tensor).all())
        and all(math.isfinite(value) for value in losses),
    }
    if not all(checks.values()):
        raise RuntimeError(f"R5 evaluation cell failed: {checks}")
    return {
        "sample_count": len(samples),
        "mean_language_loss": float(np.mean(losses)),
        "per_sample_language_loss": losses,
        "mean_expert_probability": mean_probability.tolist(),
        "per_sample_expert_probability": probability_tensor.tolist(),
        "routing": expert_load_statistics(mean_probability),
        "checks": checks,
    }


def paired_views(records: list[dict[str, Any]]) -> dict[str, list[VisionLanguageSample]]:
    rgb = [record["rgb"] for record in records]
    spectral = [record["spectral"] for record in records]
    return {"rgb": rgb, SPECTRAL_VIEW[records[0]["dataset"]]: spectral}


def zero_specificity(
    evaluations: dict[str, Any], expert_index: int, spectral_view: str
) -> float:
    baseline = evaluations["baseline"]
    zero = evaluations[f"zero_expert_{expert_index}"]
    spectral_effect = (
        zero[spectral_view]["mean_language_loss"]
        - baseline[spectral_view]["mean_language_loss"]
    )
    rgb_effect = (
        zero["rgb"]["mean_language_loss"] - baseline["rgb"]["mean_language_loss"]
    )
    return spectral_effect - rgb_effect


def main() -> None:
    args = parse_args()
    if args.seed not in REGISTERED_SEEDS:
        raise ValueError("R5 Development requires a registered Seed")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing repeated R5 Development: {args.output_dir}")
    checked = (
        (args.stage2_trainable_checkpoint, args.stage2_checkpoint_sha256, "Stage2"),
        (args.m2_parent_checkpoint, args.m2_parent_sha256, "M2 parent"),
        (args.r4_parent_checkpoint, args.r4_parent_sha256, "R4 parent"),
        (args.r5_checkpoint, args.r5_checkpoint_sha256, "R5 checkpoint"),
        (args.r4_cache, args.r4_cache_sha256, "R4 cache"),
        (args.r5_cache, args.r5_cache_sha256, "R5 cache"),
    )
    for path, expected, label in checked:
        if sha256_file(path) != expected:
            raise ValueError(f"{label} SHA-256 mismatch")
    seed_summary = json.loads(args.seed_summary.read_text())
    if (
        seed_summary.get("passed") is not True
        or seed_summary.get("seed") != args.seed
        or seed_summary["checkpoint"]["sha256"] != args.r5_checkpoint_sha256
        or seed_summary.get("engineering_checks", {}).get(
            "auxiliary_loss_applied"
        )
        is not True
    ):
        raise ValueError("R5 Seed summary does not authorize Development")
    cache_report = json.loads(args.r5_cache_report.read_text())
    if (
        cache_report.get("passed") is not True
        or cache_report.get("cache_sha256") != args.r5_cache_sha256
        or cache_report["protocol"]["sha256"] != sha256_file(args.protocol)
    ):
        raise ValueError("R5 cache/protocol lock does not authorize Development")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R5 Development requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    _, model_config = load_config(args.model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    bridge, parent_load = build_bridge(
        args, vocabulary, model_config, stage2_checkpoint, device
    )
    r5_load = load_r5_overlay(
        bridge, args.r5_checkpoint, args.r5_checkpoint_sha256
    )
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
    for dataset, records in records_by_dataset.items():
        views = paired_views(records)
        spectral_view = SPECTRAL_VIEW[dataset]
        dataset_evaluations: dict[str, Any] = {}
        for intervention in (
            "r4_parent",
            "baseline",
            "zero_expert_0",
            "zero_expert_1",
            "zero_expert_2",
            "zero_expert_3",
            "random_routing",
        ):
            dataset_evaluations[intervention] = {}
            for view, samples in views.items():
                dataset_evaluations[intervention][view] = evaluate_samples(
                    bridge,
                    collator,
                    samples,
                    device,
                    intervention=intervention,
                    comparison_expert=None,
                    batch_size=args.batch_size,
                    seed=stable_seed(args.seed, dataset, intervention, view),
                )
        comparison = min(
            range(3),
            key=lambda expert: zero_specificity(
                dataset_evaluations, expert, spectral_view
            ),
        )
        comparisons[dataset] = comparison
        dataset_evaluations["swap_anchor_comparison"] = {}
        for view, samples in views.items():
            dataset_evaluations["swap_anchor_comparison"][view] = evaluate_samples(
                bridge,
                collator,
                samples,
                device,
                intervention="swap_anchor_comparison",
                comparison_expert=comparison,
                batch_size=args.batch_size,
                seed=stable_seed(args.seed, dataset, "swap", view),
            )
        evaluations[dataset] = dataset_evaluations

    rgb_development = [
        r4_cache["calibration"][index]
        for index in r5_cache["r4_development_indices"]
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
            seed=stable_seed(args.seed, "PlantExpertVQA", intervention),
        )
        for intervention in ("r4_parent", "baseline")
    }
    engineering_checks = {
        "parent_load_complete": all(
            report["all_source_tensors_loaded"] for report in parent_load.values()
        ),
        "r5_exact_load": r5_load["exact_load"],
        "all_parameters_frozen": not any(
            parameter.requires_grad for parameter in bridge.parameters()
        ),
        "all_metrics_finite": finite_nested(evaluations)
        and finite_nested(rgb_retention),
        "development_pair_counts_exact": {
            dataset: len(records) for dataset, records in records_by_dataset.items()
        }
        == cache_report["development_counts"],
        "rgb_development_count_exact": len(rgb_development) == 600,
        "no_training_or_backward": True,
        "bigearthnet_formal_not_used": True,
        "consumed_formal_not_used": True,
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 5 frozen Development causal evaluation",
        "seed": args.seed,
        "protocol_sha256": sha256_file(args.protocol),
        "r5_cache_sha256": args.r5_cache_sha256,
        "r4_parent_sha256": args.r4_parent_sha256,
        "r5_checkpoint": r5_load,
        "training_authorization": {
            "summary_path": str(args.seed_summary.resolve()),
            "passed": seed_summary["passed"],
            "auxiliary_loss_applied": seed_summary["engineering_checks"][
                "auxiliary_loss_applied"
            ],
            "generation_nonempty_rate": seed_summary["validation"][
                "nonempty_rate"
            ],
        },
        "comparison_experts": comparisons,
        "evaluations": evaluations,
        "rgb_retention": rgb_retention,
        "bigearthnet_formal_forward_count": 0,
        "engineering_checks": engineering_checks,
        "passed": all(engineering_checks.values()),
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "development_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError("R5 Development evaluation failed engineering checks")


if __name__ == "__main__":
    main()
