#!/usr/bin/env python3
"""Screen one preregistered disease-prototype residual on Train-only domains."""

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
from agrimoe.models.language.prototype_entity_probe import (
    PrototypeResidualEntityProbe,
    add_prototype_residual,
)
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

CANDIDATES = ("w130_replay_ce", "w131_prototype_residual")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Verify every mutable runtime input before any optimizer step."""

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W13 output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W13 protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W13_TRAIN_ONLY_PROTOTYPE_SCREEN":
        raise ValueError("protocol does not authorize W13 screening")
    if args.seed != int(protocol["seed"]):
        raise ValueError("W13 seed differs from protocol")
    if tuple(protocol["candidates"]) != CANDIDATES:
        raise ValueError("W13 candidate order differs from protocol")
    for name, path in {
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W13 protocol")
    root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"implementation changed after W13 freeze: {relative}")
    return protocol


def replay_weights(
    count: int, old_fit: torch.Tensor, new_fit: torch.Tensor
) -> torch.Tensor:
    """Use the W7-effective 2:1 old-to-new replay for both candidates."""

    weights = torch.zeros(count, dtype=torch.float64)
    weights[old_fit] = 2.0
    weights[new_fit] = 1.0
    return weights / weights.sum()


def make_candidate(
    candidate: str,
    partition: dict[str, Any],
    vocabulary: ConceptVocabulary,
    pair_count: int,
    protocol: dict[str, Any],
    device: torch.device,
) -> nn.Module:
    """Initialize an identical W3 base before optionally attaching W13 prototypes."""

    base = make_model(
        MODEL_SETTINGS, partition, vocabulary, pair_count, protocol, device
    )
    if candidate == CANDIDATES[0]:
        return base
    if candidate != CANDIDATES[1]:
        raise ValueError(f"unknown W13 candidate: {candidate}")
    settings = protocol["prototype"]
    return PrototypeResidualEntityProbe(
        base,
        partition["token_dim"],
        len(vocabulary.categories["disease"]),
        hidden_dim=int(settings["hidden_dim"]),
        embedding_dim=int(settings["embedding_dim"]),
        temperature=float(settings["temperature"]),
    ).to(device)


def forward_candidate(
    model: nn.Module,
    candidate: str,
    tokens: torch.Tensor,
    token_mask: torch.Tensor,
) -> dict[str, torch.Tensor | None]:
    if candidate == CANDIDATES[0]:
        return model(tokens, token_mask)
    return model(tokens, token_mask, compute_prototypes=True)


def train_epoch(
    model: nn.Module,
    candidate: str,
    partition: dict[str, Any],
    pair_targets: torch.Tensor,
    weights: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    protocol: dict[str, Any],
    device: torch.device,
    epoch_seed: int,
) -> list[float]:
    """Run a fixed update budget with identical sampled rows across candidates."""

    model.train()
    batch_size = int(protocol["training"]["batch_size"])
    steps = int(protocol["training"]["steps_per_epoch"])
    generator = torch.Generator().manual_seed(epoch_seed)
    order = torch.multinomial(
        weights, batch_size * steps, replacement=True, generator=generator
    )
    losses = []
    for step in range(steps):
        selected = order[step * batch_size : (step + 1) * batch_size]
        tokens = partition["projected_visual"][selected].float().to(device)
        token_mask = partition["visual_mask"][selected].to(device)
        output = forward_candidate(model, candidate, tokens, token_mask)
        crop = partition["crop_targets"][selected].to(device)
        disease = partition["disease_targets"][selected].to(device)
        pair = pair_targets[selected].to(device)
        loss = F.cross_entropy(output["crop_logits"], crop)
        loss = loss + F.cross_entropy(output["disease_logits"], disease)
        loss = loss + float(protocol["training"]["joint_loss_weight"]) * F.cross_entropy(
            output["pair_logits"], pair
        )
        if candidate == CANDIDATES[1]:
            loss = loss + float(
                protocol["prototype"]["auxiliary_loss_weight"]
            ) * F.cross_entropy(output["prototype_logits"], disease)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), float(protocol["training"]["max_grad_norm"])
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def predict_prototype(
    model: PrototypeResidualEntityProbe,
    partition: dict[str, Any],
    indices: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> torch.Tensor:
    """Collect only the additional logits; base logits use the audited predictor."""

    collected = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            prototype_logits = model.prototype_branch(
                partition["projected_visual"][selected].float().to(device),
                partition["visual_mask"][selected].to(device),
            )
            collected.append(prototype_logits.float().cpu())
    return torch.cat(collected)


def score_domain(
    model: nn.Module,
    candidate: str,
    partition: dict[str, Any],
    indices: torch.Tensor,
    pairs: tuple[tuple[int, int], ...],
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, float]:
    """Score one frozen Train-only domain with the candidate's fixed decoder."""

    base_model = model if candidate == CANDIDATES[0] else model.base_probe
    output = predict(
        base_model,
        partition,
        indices,
        int(protocol["evaluation"]["batch_size"]),
        device,
    )
    crop_logits, disease_logits = fused_logits(output, pairs, joint_strength=1.0)
    if candidate == CANDIDATES[1]:
        prototype_logits = predict_prototype(
            model,
            partition,
            indices,
            int(protocol["evaluation"]["batch_size"]),
            device,
        )
        disease_logits = add_prototype_residual(
            disease_logits,
            prototype_logits,
            float(protocol["prototype"]["residual_strength"]),
        )
    return {
        "crop_top1": top1(crop_logits, partition["crop_targets"][indices]),
        "crop_macro_recall": macro_recall(
            crop_logits, partition["crop_targets"][indices]
        ),
        "disease_top1": top1(
            disease_logits, partition["disease_targets"][indices]
        ),
        "disease_macro_recall": macro_recall(
            disease_logits, partition["disease_targets"][indices]
        ),
    }


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    cache = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    expansion_cache = torch.load(
        args.expansion_cache, map_location="cpu", weights_only=False
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    old = old_plant_partition(cache["partitions"]["train"])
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
        raise ValueError(f"W13 split counts differ: {observed_counts}")
    validation_set = set(old_validation.tolist()) | set(new_validation.tolist())
    support_set = set(old_fit.tolist()) | set(new_fit.tolist())
    if validation_set & support_set:
        raise ValueError("W13 training support overlaps a validation identity")

    support = torch.cat((old_fit, new_fit))
    pairs, pair_targets = pair_mapping(
        partition["crop_targets"], partition["disease_targets"], support
    )
    if (pair_targets[support] < 0).any():
        raise ValueError("W13 support contains an unmapped crop-disease pair")
    weights = replay_weights(partition["count"], old_fit, new_fit)
    device = torch.device("cuda")
    results: dict[str, Any] = {}
    states: dict[str, dict[str, torch.Tensor]] = {}

    for candidate in CANDIDATES:
        # Re-seeding before base construction gives both candidates identical bases.
        torch.manual_seed(args.seed)
        torch.cuda.manual_seed_all(args.seed)
        model = make_candidate(
            candidate, partition, vocabulary, len(pairs), protocol, device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(protocol["training"]["learning_rate"]),
            weight_decay=float(protocol["training"]["weight_decay"]),
        )
        best = None
        best_state = None
        losses = []
        for epoch in range(int(protocol["training"]["epochs"])):
            losses.extend(
                train_epoch(
                    model,
                    candidate,
                    partition,
                    pair_targets,
                    weights,
                    optimizer,
                    protocol,
                    device,
                    args.seed + epoch * 10_003,
                )
            )
            old_score = score_domain(
                model,
                candidate,
                partition,
                old_validation,
                pairs,
                protocol,
                device,
            )
            new_score = score_domain(
                model,
                candidate,
                partition,
                new_validation,
                pairs,
                protocol,
                device,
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
        if best is None or best_state is None:
            raise RuntimeError(f"candidate {candidate} produced no checkpoint")
        results[candidate] = {
            "best": best[1],
            "optimizer_steps": int(protocol["training"]["epochs"])
            * int(protocol["training"]["steps_per_epoch"]),
            "mean_loss": float(np.mean(losses)),
            "finite": bool(np.isfinite(losses).all()),
        }
        states[candidate] = best_state
        print(f"candidate={candidate} best={best[1]}", flush=True)

    control = results[CANDIDATES[0]]["best"]
    prototype = results[CANDIDATES[1]]["best"]
    gate = protocol["selection"]
    checks = {
        "worst_disease_top1_non_decreasing": prototype["worst_disease_top1"]
        >= control["worst_disease_top1"]
        - float(gate["maximum_worst_disease_top1_drop"]),
        "minimum_mean_disease_macro_recall_gain": prototype[
            "mean_disease_macro_recall"
        ]
        - control["mean_disease_macro_recall"]
        >= float(gate["minimum_mean_disease_macro_recall_gain"]),
        "maximum_mean_crop_top1_drop": control["mean_crop_top1"]
        - prototype["mean_crop_top1"]
        <= float(gate["maximum_mean_crop_top1_drop"]),
        "equal_optimizer_steps": results[CANDIDATES[0]]["optimizer_steps"]
        == results[CANDIDATES[1]]["optimizer_steps"],
        "finite": results[CANDIDATES[1]]["finite"],
    }
    passed = all(checks.values())
    winner = CANDIDATES[1] if passed else CANDIDATES[0]
    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "winner.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S W13 prototype residual Train-only winner",
            "protocol_sha256": args.protocol_sha256,
            "winner": winner,
            "pairs": pairs,
            "model_state": states[winner],
        },
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W13 Train-only disease prototype screen",
        "status": "W13_TRAIN_SCREEN_PASSED" if passed else "W13_TRAIN_SCREEN_FAILED",
        "protocol_sha256": args.protocol_sha256,
        "split": observed_counts,
        "expansion_audit": expansion_audit,
        "candidate_results": results,
        "comparison": {
            "worst_disease_top1_gain": prototype["worst_disease_top1"]
            - control["worst_disease_top1"],
            "mean_disease_macro_recall_gain": prototype[
                "mean_disease_macro_recall"
            ]
            - control["mean_disease_macro_recall"],
            "mean_crop_top1_change": prototype["mean_crop_top1"]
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
