#!/usr/bin/env python3
"""Screen disease-only Logit-Adjusted CE on frozen Train-only features."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.entity_probe import logit_adjustment
from scripts.train_select_uft_r2s_local_entity_probes import (
    deterministic_inner_split,
    fused_logits,
    macro_recall,
    make_model,
    pair_mapping,
    predict,
    top1,
)
from scripts.train_select_uft_r2s_plant_expansion import (
    MODEL_SETTINGS,
    concatenate_partitions,
    expansion_partition,
    old_plant_partition,
)
from scripts.train_select_uft_r2s_prototype_w13 import replay_weights

CANDIDATES = ("w160_replay_ce", "w161_disease_logit_adjusted_tau025")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Verify the frozen protocol and all mutable inputs before training."""

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W16 output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W16 protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W16_TRAIN_ONLY_DISEASE_LOGIT_ADJUSTMENT_SCREEN":
        raise ValueError("protocol does not authorize W16 screening")
    if args.seed != int(protocol["seed"]):
        raise ValueError("W16 seed differs from protocol")
    if tuple(protocol["candidates"]) != CANDIDATES:
        raise ValueError("W16 candidate order differs from protocol")
    for name, path in {
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W16 protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after W16 freeze: {relative}")
    return protocol


def weighted_class_counts(
    targets: torch.Tensor, weights: torch.Tensor, classes: int
) -> torch.Tensor:
    """Measure class mass under the exact preregistered replay distribution."""

    if targets.ndim != 1 or weights.shape != targets.shape:
        raise ValueError("targets and replay weights must be aligned vectors")
    valid = (targets >= 0) & (weights > 0)
    counts = torch.zeros(classes, dtype=torch.float64)
    counts.scatter_add_(0, targets[valid], weights[valid])
    return counts


def disease_cross_entropy(
    logits: torch.Tensor,
    targets: torch.Tensor,
    class_mass: torch.Tensor,
    tau: float,
) -> torch.Tensor:
    """Apply Menon-style prior adjustment during training, not at inference."""

    adjustment = logit_adjustment(class_mass, tau=tau).to(
        device=logits.device, dtype=logits.dtype
    )
    return F.cross_entropy(logits + adjustment, targets)


def train_epoch(
    model: nn.Module,
    candidate: str,
    partition: dict[str, Any],
    pair_targets: torch.Tensor,
    weights: torch.Tensor,
    disease_class_mass: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    protocol: dict[str, Any],
    device: torch.device,
    epoch_seed: int,
    *,
    smoke: bool,
) -> list[float]:
    """Run identical sampled rows for control and adjusted-loss candidates."""

    model.train()
    batch_size = int(protocol["training"]["batch_size"])
    steps = 2 if smoke else int(protocol["training"]["steps_per_epoch"])
    generator = torch.Generator().manual_seed(epoch_seed)
    order = torch.multinomial(
        weights, batch_size * steps, replacement=True, generator=generator
    )
    losses = []
    for step in range(steps):
        selected = order[step * batch_size : (step + 1) * batch_size]
        output = model(
            partition["projected_visual"][selected].float().to(device),
            partition["visual_mask"][selected].to(device),
        )
        crop = partition["crop_targets"][selected].to(device)
        disease = partition["disease_targets"][selected].to(device)
        pair = pair_targets[selected].to(device)
        loss = F.cross_entropy(output["crop_logits"], crop)
        if candidate == CANDIDATES[0]:
            loss = loss + F.cross_entropy(output["disease_logits"], disease)
        else:
            loss = loss + disease_cross_entropy(
                output["disease_logits"],
                disease,
                disease_class_mass,
                float(protocol["logit_adjustment"]["tau"]),
            )
        loss = loss + float(protocol["training"]["joint_loss_weight"]) * F.cross_entropy(
            output["pair_logits"], pair
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), float(protocol["training"]["max_grad_norm"])
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def score_domain(
    model: nn.Module,
    partition: dict[str, Any],
    indices: torch.Tensor,
    pairs: tuple[tuple[int, int], ...],
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Evaluate raw logits so no validation-derived correction enters inference."""

    output = predict(
        model,
        partition,
        indices,
        int(protocol["evaluation"]["batch_size"]),
        device,
    )
    crop_logits, disease_logits = fused_logits(output, pairs, joint_strength=1.0)
    return {
        "crop_top1": top1(crop_logits, partition["crop_targets"][indices]),
        "crop_macro_recall": macro_recall(
            crop_logits, partition["crop_targets"][indices]
        ),
        "disease_top1": top1(disease_logits, partition["disease_targets"][indices]),
        "disease_macro_recall": macro_recall(
            disease_logits, partition["disease_targets"][indices]
        ),
    }


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    local = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    expansion_cache = torch.load(
        args.expansion_cache, map_location="cpu", weights_only=False
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    old = old_plant_partition(local["partitions"]["train"])
    expansion, expansion_audit = expansion_partition(expansion_cache, vocabulary)
    partition = concatenate_partitions(old, expansion)

    old_fit_unfiltered, old_validation, _ = deterministic_inner_split(
        old, float(protocol["split"]["validation_fraction"]), args.seed
    )
    valid_old = (old["crop_targets"] >= 0) & (old["disease_targets"] >= 0)
    old_fit = old_fit_unfiltered[valid_old[old_fit_unfiltered]]
    new_fit, new_validation, _ = deterministic_inner_split(
        expansion, float(protocol["split"]["validation_fraction"]), args.seed
    )
    new_fit = new_fit + old["count"]
    new_validation = new_validation + old["count"]
    observed_counts = {
        "old_fit": len(old_fit),
        "old_validation": len(old_validation),
        "new_fit": len(new_fit),
        "new_validation": len(new_validation),
    }
    if observed_counts != protocol["split"]["expected_counts"]:
        raise ValueError(f"W16 split counts differ: {observed_counts}")
    support = torch.cat((old_fit, new_fit))
    validation = set(old_validation.tolist()) | set(new_validation.tolist())
    if validation & set(support.tolist()):
        raise ValueError("W16 training support overlaps Train-only validation")

    pairs, pair_targets = pair_mapping(
        partition["crop_targets"], partition["disease_targets"], support
    )
    if (pair_targets[support] < 0).any():
        raise ValueError("W16 support contains an unmapped crop-disease pair")
    weights = replay_weights(partition["count"], old_fit, new_fit)
    disease_class_mass = weighted_class_counts(
        partition["disease_targets"],
        weights,
        len(vocabulary.categories["disease"]),
    )
    device = torch.device("cuda")
    epochs = 1 if args.smoke else int(protocol["training"]["epochs"])
    results: dict[str, Any] = {}
    states: dict[str, dict[str, torch.Tensor]] = {}

    for candidate in CANDIDATES:
        # Re-seeding makes initialization and sampled examples exactly paired.
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model = make_model(
            MODEL_SETTINGS, partition, vocabulary, len(pairs), protocol, device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(protocol["training"]["learning_rate"]),
            weight_decay=float(protocol["training"]["weight_decay"]),
        )
        best = None
        best_state = None
        losses = []
        for epoch in range(epochs):
            losses.extend(
                train_epoch(
                    model,
                    candidate,
                    partition,
                    pair_targets,
                    weights,
                    disease_class_mass,
                    optimizer,
                    protocol,
                    device,
                    args.seed + epoch * 10_003,
                    smoke=args.smoke,
                )
            )
            old_score = score_domain(
                model, partition, old_validation, pairs, protocol, device
            )
            new_score = score_domain(
                model, partition, new_validation, pairs, protocol, device
            )
            observed = {
                "epoch": epoch + 1,
                "old": old_score,
                "new": new_score,
                "worst_disease_top1": min(
                    old_score["disease_top1"], new_score["disease_top1"]
                ),
                "mean_disease_macro_recall": (
                    old_score["disease_macro_recall"]
                    + new_score["disease_macro_recall"]
                )
                / 2,
                "mean_crop_top1": (
                    old_score["crop_top1"] + new_score["crop_top1"]
                )
                / 2,
            }
            rank = (
                -observed["worst_disease_top1"],
                -observed["mean_disease_macro_recall"],
                observed["epoch"],
            )
            if best is None or rank < best[0]:
                best = (rank, observed)
                best_state = {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                }
            print(
                f"candidate={candidate} epoch={epoch + 1}/{epochs} "
                f"worst_top1={observed['worst_disease_top1']:.6f} "
                f"macro_recall={observed['mean_disease_macro_recall']:.6f}",
                flush=True,
            )
        if best is None or best_state is None:
            raise RuntimeError(f"candidate {candidate} produced no checkpoint")
        steps_per_epoch = 2 if args.smoke else int(protocol["training"]["steps_per_epoch"])
        results[candidate] = {
            "best": best[1],
            "optimizer_steps": epochs * steps_per_epoch,
            "mean_loss": float(np.mean(losses)),
            "finite": bool(np.isfinite(losses).all()),
        }
        states[candidate] = best_state

    control = results[CANDIDATES[0]]["best"]
    adjusted = results[CANDIDATES[1]]["best"]
    gate = protocol["selection"]
    checks = {
        "worst_disease_top1_non_decreasing": adjusted["worst_disease_top1"]
        >= control["worst_disease_top1"]
        - float(gate["maximum_worst_disease_top1_drop"]),
        "minimum_mean_disease_macro_recall_gain": adjusted[
            "mean_disease_macro_recall"
        ]
        - control["mean_disease_macro_recall"]
        >= float(gate["minimum_mean_disease_macro_recall_gain"]),
        "maximum_mean_crop_top1_drop": control["mean_crop_top1"]
        - adjusted["mean_crop_top1"]
        <= float(gate["maximum_mean_crop_top1_drop"]),
        "equal_optimizer_steps": results[CANDIDATES[0]]["optimizer_steps"]
        == results[CANDIDATES[1]]["optimizer_steps"],
        "finite": results[CANDIDATES[1]]["finite"],
    }
    passed = all(checks.values()) and not args.smoke
    winner = CANDIDATES[1] if passed else CANDIDATES[0]
    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "winner.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S W16 disease Logit-Adjusted CE Train-only winner",
            "protocol_sha256": args.protocol_sha256,
            "winner": winner,
            "pairs": pairs,
            "model_state": states[winner],
        },
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W16 Train-only disease Logit-Adjusted CE screen",
        "status": "W16_SMOKE_COMPLETED"
        if args.smoke
        else ("W16_TRAIN_SCREEN_PASSED" if passed else "W16_TRAIN_SCREEN_FAILED"),
        "protocol_sha256": args.protocol_sha256,
        "split": observed_counts,
        "expansion_audit": expansion_audit,
        "disease_class_mass": {
            "present_classes": int((disease_class_mass > 0).sum()),
            "minimum_present": float(disease_class_mass[disease_class_mass > 0].min()),
            "maximum": float(disease_class_mass.max()),
        },
        "candidate_results": results,
        "comparison": {
            "worst_disease_top1_gain": adjusted["worst_disease_top1"]
            - control["worst_disease_top1"],
            "mean_disease_macro_recall_gain": adjusted[
                "mean_disease_macro_recall"
            ]
            - control["mean_disease_macro_recall"],
            "mean_crop_top1_change": adjusted["mean_crop_top1"]
            - control["mean_crop_top1"],
            "checks": checks,
            "passed": passed,
        },
        "winner": winner,
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "policy": {
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "vision_or_llm_parameter_updates": 0,
            "multi_seed_authorized": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "winner": winner,
                "comparison": report["comparison"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
