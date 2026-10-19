#!/usr/bin/env python3
"""Compare the frozen 3K Plant entity pool with its disjoint 6K expansion."""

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
from scripts.train_select_uft_r2s_domain_sampling import sampled_indices
from scripts.train_select_uft_r2s_local_entity_probes import (
    deterministic_inner_split,
    make_model,
    pair_mapping,
    predict,
    rank_metrics,
    score_configuration,
    train_pairs,
)

CANDIDATES = ("w60_plant_3k_control", "w61_plant_6k_expanded")
MODEL_SETTINGS = {"disease_pooling": "global", "joint_head": True}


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
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W6 output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W6 protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "PLANT_EXPANSION_SCREEN":
        raise ValueError("protocol does not authorize W6 screening")
    if args.seed != int(protocol["seed"]):
        raise ValueError("seed differs from W6 protocol")
    for name, path in {
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W6 protocol")
    root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"implementation changed after W6 freeze: {relative}")
    if tuple(protocol["candidates"]) != CANDIDATES:
        raise ValueError("W6 candidate order differs from protocol")
    return protocol


def old_plant_partition(train: dict[str, Any]) -> dict[str, Any]:
    """Select the original Plant-only rows without changing their order."""

    keep = torch.tensor(
        [sample_id.startswith("r2s-plant:") for sample_id in train["sample_ids"]],
        dtype=torch.bool,
    )
    indices = torch.nonzero(keep, as_tuple=False).flatten()
    tensor_keys = {
        "projected_visual",
        "visual_mask",
        "crop_targets",
        "disease_targets",
        "task_ids",
    }
    sequence_keys = {"sample_ids", "pair_ids", "image_sha256"}
    result: dict[str, Any] = {
        "count": len(indices),
        "token_count": int(train["token_count"]),
        "token_dim": int(train["token_dim"]),
    }
    for key in tensor_keys:
        result[key] = train[key][indices]
    for key in sequence_keys:
        result[key] = tuple(train[key][index] for index in indices.tolist())
    return result


def expansion_partition(
    expansion: dict[str, Any], vocabulary: ConceptVocabulary
) -> tuple[dict[str, Any], dict[str, int]]:
    """Map the disjoint expansion labels to the frozen concept vocabulary."""

    crop_lookup = {term: index for index, term in enumerate(vocabulary.categories["crop"])}
    disease_lookup = {
        term: index for index, term in enumerate(vocabulary.categories["disease"])
    }
    accepted = []
    rejected_unknown = 0
    rejected_out_of_vocabulary = 0
    for index, record in enumerate(expansion["records"]):
        crop = record["crop"]
        disease = record["disease"]
        if crop == "unknown" or disease == "unknown":
            rejected_unknown += 1
            continue
        if crop not in crop_lookup or disease not in disease_lookup:
            rejected_out_of_vocabulary += 1
            continue
        accepted.append(index)
    indices = torch.tensor(accepted, dtype=torch.long)
    records = [expansion["records"][index] for index in accepted]
    partition = {
        "projected_visual": expansion["projected_visual"][indices],
        "visual_mask": expansion["visual_mask"][indices],
        "crop_targets": torch.tensor(
            [crop_lookup[record["crop"]] for record in records], dtype=torch.long
        ),
        "disease_targets": torch.tensor(
            [disease_lookup[record["disease"]] for record in records], dtype=torch.long
        ),
        "task_ids": torch.tensor(
            [int(record["task_id"]) for record in records], dtype=torch.long
        ),
        "sample_ids": tuple(record["sample_id"] for record in records),
        "pair_ids": tuple(record["pair_id"] for record in records),
        "image_sha256": tuple(record["image_sha256"] for record in records),
        "count": len(records),
        "token_count": int(expansion["projected_visual"].shape[1]),
        "token_dim": int(expansion["projected_visual"].shape[2]),
    }
    audit = {
        "source_count": len(expansion["records"]),
        "accepted_count": len(records),
        "rejected_unknown": rejected_unknown,
        "rejected_out_of_vocabulary": rejected_out_of_vocabulary,
    }
    return partition, audit


def concatenate_partitions(
    old: dict[str, Any], expansion: dict[str, Any]
) -> dict[str, Any]:
    """Concatenate only compatible frozen features and metadata fields."""

    overlap_ids = set(old["sample_ids"]) & set(expansion["sample_ids"])
    overlap_images = set(old["image_sha256"]) & set(expansion["image_sha256"])
    if overlap_ids or overlap_images:
        raise ValueError("W6 expansion overlaps the original Plant pool")
    if (old["token_count"], old["token_dim"]) != (
        expansion["token_count"],
        expansion["token_dim"],
    ):
        raise ValueError("W6 frozen feature shapes are incompatible")
    result: dict[str, Any] = {
        "count": old["count"] + expansion["count"],
        "token_count": old["token_count"],
        "token_dim": old["token_dim"],
    }
    for key in (
        "projected_visual",
        "visual_mask",
        "crop_targets",
        "disease_targets",
        "task_ids",
    ):
        result[key] = torch.cat((old[key], expansion[key]))
    for key in ("sample_ids", "pair_ids", "image_sha256"):
        result[key] = tuple(old[key]) + tuple(expansion[key])
    return result


def candidate_support(
    candidate: str,
    old_fit: torch.Tensor,
    old_count: int,
    expanded_count: int,
) -> torch.Tensor:
    """Preserve the old validation identities for both equal-budget candidates."""

    if candidate == CANDIDATES[0]:
        return old_fit
    if candidate == CANDIDATES[1]:
        return torch.cat((old_fit, torch.arange(old_count, expanded_count)))
    raise ValueError(f"unknown W6 candidate: {candidate}")


def train_epoch(
    model: nn.Module,
    partition: dict[str, Any],
    pair_targets: torch.Tensor,
    support: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    protocol: dict[str, Any],
    device: torch.device,
    epoch_seed: int,
) -> list[float]:
    """Run the frozen number of sampled updates independent of pool size."""

    model.train()
    batch_size = int(protocol["training"]["batch_size"])
    steps = int(protocol["training"]["steps_per_epoch"])
    weights = torch.zeros(partition["count"], dtype=torch.float64)
    weights[support] = 1.0 / len(support)
    order = sampled_indices(weights, batch_size * steps, epoch_seed)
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
        valid_pair = pair >= 0
        loss = F.cross_entropy(output["crop_logits"], crop)
        loss = loss + F.cross_entropy(output["disease_logits"], disease)
        if valid_pair.any():
            loss = loss + float(protocol["training"]["joint_loss_weight"]) * F.cross_entropy(
                output["pair_logits"][valid_pair], pair[valid_pair]
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), float(protocol["training"]["max_grad_norm"]))
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def train_candidate(
    candidate: str,
    partition: dict[str, Any],
    support: torch.Tensor,
    validation: torch.Tensor,
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], tuple[tuple[int, int], ...]]:
    pairs, pair_targets = pair_mapping(
        partition["crop_targets"], partition["disease_targets"], support
    )
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_model(MODEL_SETTINGS, partition, vocabulary, len(pairs), protocol, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    prior_pairs = train_pairs(partition, support, vocabulary)
    best = None
    best_state = None
    losses = []
    for epoch in range(int(protocol["training"]["epochs"])):
        losses.extend(
            train_epoch(
                model,
                partition,
                pair_targets,
                support,
                optimizer,
                protocol,
                device,
                seed + epoch * 10_003,
            )
        )
        output = predict(
            model,
            partition,
            validation,
            int(protocol["evaluation"]["batch_size"]),
            device,
        )
        observed = score_configuration(
            output,
            pairs,
            partition,
            validation,
            prior_pairs,
            vocabulary,
            joint_strength=1.0,
            prior_strength=0.0,
            prior_smoothing=1.0,
        )
        observed = {"epoch": epoch + 1, **observed}
        if best is None or (rank_metrics(observed), observed["epoch"]) < (
            rank_metrics(best),
            best["epoch"],
        ):
            best = observed
            best_state = {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            }
    if best is None or best_state is None:
        raise RuntimeError(f"candidate {candidate} produced no result")
    steps = int(protocol["training"]["steps_per_epoch"])
    return (
        {
            "best_inner_validation": best,
            "support_count": len(support),
            "optimizer_steps": int(protocol["training"]["epochs"]) * steps,
            "mean_loss": float(np.mean(losses)),
            "final_epoch_mean_loss": float(np.mean(losses[-steps:])),
            "finite": bool(np.isfinite(losses).all()),
        },
        best_state,
        pairs,
    )


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    cache = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    expansion_cache = torch.load(args.expansion_cache, map_location="cpu", weights_only=False)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    old = old_plant_partition(cache["partitions"]["train"])
    expansion, expansion_audit = expansion_partition(expansion_cache, vocabulary)
    combined = concatenate_partitions(old, expansion)

    old_fit_unfiltered, old_validation, split_audit = deterministic_inner_split(
        old, float(protocol["inner_split"]["validation_fraction"]), args.seed
    )
    if len(old_fit_unfiltered) != int(protocol["inner_split"]["expected_plant_fit"]):
        raise ValueError("W6 Plant fit count differs from protocol")
    if len(old_validation) != int(protocol["inner_split"]["expected_plant_validation"]):
        raise ValueError("W6 Plant validation count differs from protocol")
    if set(combined["sample_ids"][old["count"] :]) & set(
        combined["sample_ids"][index] for index in old_validation.tolist()
    ):
        raise ValueError("expansion entered the frozen old validation identities")
    # Match W4 exactly: unknown old labels remain auditable but cannot be sampled.
    old_valid_entities = (old["crop_targets"] >= 0) & (old["disease_targets"] >= 0)
    old_fit = old_fit_unfiltered[old_valid_entities[old_fit_unfiltered]]
    if len(old_fit) != int(protocol["inner_split"]["expected_valid_control_support"]):
        raise ValueError("W6 valid control support differs from protocol")
    for key in (
        "accepted_count",
        "rejected_unknown",
        "rejected_out_of_vocabulary",
    ):
        if expansion_audit[key] != int(protocol["expansion"][f"expected_{key}"]):
            raise ValueError(f"W6 expansion {key} differs from protocol")
    if len(old_fit) + expansion["count"] != int(
        protocol["expansion"]["expected_expanded_support"]
    ):
        raise ValueError("W6 expanded support differs from protocol")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    states = {}
    pair_sets = {}
    for candidate in CANDIDATES:
        support = candidate_support(candidate, old_fit, old["count"], combined["count"])
        result, state, pairs = train_candidate(
            candidate,
            combined,
            support,
            old_validation,
            vocabulary,
            protocol,
            device,
            args.seed,
        )
        results[candidate] = result
        states[candidate] = state
        pair_sets[candidate] = pairs
        print(f"candidate={candidate} inner={result['best_inner_validation']}", flush=True)

    control = results[CANDIDATES[0]]["best_inner_validation"]
    expanded = results[CANDIDATES[1]]["best_inner_validation"]
    mean_control = (control["crop_top1"] + control["disease_top1"]) / 2
    mean_expanded = (expanded["crop_top1"] + expanded["disease_top1"]) / 2
    thresholds = protocol["selection"]
    checks = {
        "minimum_disease_top1_gain": expanded["disease_top1"] - control["disease_top1"]
        >= float(thresholds["minimum_disease_top1_gain"]),
        "minimum_mean_top1_gain": mean_expanded - mean_control
        >= float(thresholds["minimum_mean_top1_gain"]),
        "maximum_crop_top1_drop": control["crop_top1"] - expanded["crop_top1"]
        <= float(thresholds["maximum_crop_top1_drop"]),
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
            "scope": "UFT-R2-S W6 equal-budget Plant expansion probe",
            "protocol_sha256": args.protocol_sha256,
            "winner": winner,
            "settings": {**MODEL_SETTINGS, "joint_strength": 1.0, "prior_strength": 0.0},
            "pairs": pair_sets[winner],
            "model_state": states[winner],
        },
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W6 equal-budget Plant expansion screen",
        "status": "PLANT_EXPANSION_SCREEN_PASSED" if passed else "PLANT_EXPANSION_SCREEN_FAILED",
        "protocol_sha256": args.protocol_sha256,
        "inner_split": split_audit,
        "expansion_audit": expansion_audit,
        "pool_audit": {
            "old_count": old["count"],
            "old_fit_before_unknown_filter": len(old_fit_unfiltered),
            "old_fit_after_unknown_filter": len(old_fit),
            "combined_count": combined["count"],
            "sample_id_overlap": 0,
            "image_sha256_overlap": 0,
            "frozen_validation_count": len(old_validation),
        },
        "candidate_results": results,
        "comparison": {
            "control": CANDIDATES[0],
            "candidate": CANDIDATES[1],
            "disease_top1_gain": expanded["disease_top1"] - control["disease_top1"],
            "mean_top1_gain": mean_expanded - mean_control,
            "crop_top1_change": expanded["crop_top1"] - control["crop_top1"],
            "checks": checks,
            "passed": passed,
        },
        "winner": winner,
        "checkpoint": {"path": str(checkpoint_path.resolve()), "sha256": sha256_file(checkpoint_path)},
        "policy": {
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "qwen_parameter_updates": 0,
            "vision_encoder_parameter_updates": 0,
            "multi_seed_authorized": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(json.dumps({"status": report["status"], "winner": winner, "comparison": report["comparison"]}, indent=2))


if __name__ == "__main__":
    main()
