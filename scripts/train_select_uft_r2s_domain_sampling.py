#!/usr/bin/env python3
"""Select Train-only domain sampling for the frozen W3 hierarchical entity head."""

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
from scripts.train_select_uft_r2s_local_entity_probes import (
    calibration_result,
    deterministic_inner_split,
    make_model,
    pair_mapping,
    predict,
    rank_metrics,
    score_configuration,
    train_pairs,
)

CANDIDATES = (
    "w40_mixed_uniform",
    "w41_plant_only",
    "w42_plant_2to1",
    "w43_plant_pair_balanced",
)
MODEL_SETTINGS = {"disease_pooling": "global", "joint_head": True}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--w3-result", type=Path, required=True)
    parser.add_argument("--w1-result", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W4 output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W4 protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "DOMAIN_SAMPLING_SCREEN":
        raise ValueError("protocol does not authorize W4 screening")
    if args.seed != int(protocol["seed"]):
        raise ValueError("seed differs from W4 protocol")
    locked = {
        "local_cache": args.local_cache,
        "w3_result": args.w3_result,
        "w1_result": args.w1_result,
        "concept_vocabulary": args.concept_vocabulary,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W4 protocol")
    root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"implementation changed after W4 freeze: {relative}")
    if tuple(protocol["candidates"]) != CANDIDATES:
        raise ValueError("W4 candidate order differs from protocol")
    return protocol


def plant_mask(partition: dict[str, Any]) -> torch.Tensor:
    """Identify PlantExpert rows from their frozen namespace, not from labels."""

    return torch.tensor(
        [sample_id.startswith("r2s-plant:") for sample_id in partition["sample_ids"]],
        dtype=torch.bool,
    )


def sampling_weights(
    candidate: str,
    partition: dict[str, Any],
    eligible: torch.Tensor,
) -> torch.Tensor:
    """Return frozen candidate weights over eligible Train rows."""

    weights = torch.zeros(partition["count"], dtype=torch.float64)
    is_plant = plant_mask(partition)
    if candidate == "w40_mixed_uniform":
        weights[eligible] = 1.0
    elif candidate == "w41_plant_only":
        weights[eligible[is_plant[eligible]]] = 1.0
    elif candidate == "w42_plant_2to1":
        weights[eligible] = 1.0
        weights[eligible[is_plant[eligible]]] = 2.0
    elif candidate == "w43_plant_pair_balanced":
        plant_indices = eligible[is_plant[eligible]]
        pairs = [
            (
                int(partition["crop_targets"][index]),
                int(partition["disease_targets"][index]),
            )
            for index in plant_indices
        ]
        counts: dict[tuple[int, int], int] = {}
        for pair in pairs:
            counts[pair] = counts.get(pair, 0) + 1
        for index, pair in zip(plant_indices, pairs):
            weights[index] = 1.0 / counts[pair]
    else:
        raise ValueError(f"unknown W4 candidate: {candidate}")
    if weights.sum() <= 0:
        raise ValueError(f"candidate {candidate} has no eligible Train rows")
    return weights / weights.sum()


def sampled_indices(
    weights: torch.Tensor, draws: int, seed: int
) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.multinomial(weights, draws, replacement=True, generator=generator)


def train_sampled_epoch(
    model: nn.Module,
    partition: dict[str, Any],
    pair_targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    weights: torch.Tensor,
    protocol: dict[str, Any],
    device: torch.device,
    epoch_seed: int,
) -> list[float]:
    model.train()
    batch_size = int(protocol["training"]["batch_size"])
    steps = int(protocol["training"]["steps_per_epoch"])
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
        loss = loss + float(protocol["training"]["joint_loss_weight"]) * F.cross_entropy(
            output["pair_logits"][valid_pair], pair[valid_pair]
        )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), float(protocol["training"]["max_grad_norm"])
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def train_candidate(
    candidate: str,
    partition: dict[str, Any],
    eligible: torch.Tensor,
    validation: torch.Tensor,
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
    device: torch.device,
    seed: int,
) -> tuple[dict[str, Any], dict[str, torch.Tensor], tuple[tuple[int, int], ...]]:
    weights = sampling_weights(candidate, partition, eligible)
    support = torch.nonzero(weights > 0, as_tuple=False).flatten()
    pairs, pair_targets = pair_mapping(
        partition["crop_targets"], partition["disease_targets"], support
    )
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_model(
        MODEL_SETTINGS, partition, vocabulary, len(pairs), protocol, device
    )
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
            train_sampled_epoch(
                model,
                partition,
                pair_targets,
                optimizer,
                weights,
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
    audit = {
        "best_inner_validation": best,
        "support_count": int((weights > 0).sum()),
        "plant_sampling_probability": float(weights[plant_mask(partition)].sum()),
        "optimizer_steps": int(protocol["training"]["epochs"])
        * int(protocol["training"]["steps_per_epoch"]),
        "mean_loss": float(np.mean(losses)),
        "final_epoch_mean_loss": float(
            np.mean(losses[-int(protocol["training"]["steps_per_epoch"]) :])
        ),
        "finite": bool(np.isfinite(losses).all()),
    }
    return audit, best_state, pairs


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    cache = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    w3 = json.loads(args.w3_result.read_text())
    w1 = json.loads(args.w1_result.read_text())
    if w3.get("status") != "LOCAL_ENTITY_COMPLETE_GATE_FAILED":
        raise ValueError("W4 requires the audited W3 failed complete gate")
    train = cache["partitions"]["train"]
    calibration = cache["partitions"]["calibration"]
    is_plant = plant_mask(train)
    plant_partition = {
        **train,
        "count": int(is_plant.sum()),
        "crop_targets": train["crop_targets"][is_plant],
        "disease_targets": train["disease_targets"][is_plant],
        "pair_ids": tuple(
            pair_id for pair_id, keep in zip(train["pair_ids"], is_plant) if keep
        ),
    }
    plant_fit_local, plant_validation_local, split_audit = deterministic_inner_split(
        plant_partition, float(protocol["inner_split"]["validation_fraction"]), args.seed
    )
    plant_global = torch.nonzero(is_plant, as_tuple=False).flatten()
    validation = plant_global[plant_validation_local]
    validation_set = set(validation.tolist())
    valid_entities = (train["crop_targets"] >= 0) & (train["disease_targets"] >= 0)
    eligible = torch.tensor(
        [
            index
            for index in range(train["count"])
            if index not in validation_set and bool(valid_entities[index])
        ],
        dtype=torch.long,
    )
    if len(plant_fit_local) != int(protocol["inner_split"]["expected_plant_fit"]):
        raise ValueError("W4 Plant fit count differs from protocol")
    if len(validation) != int(protocol["inner_split"]["expected_plant_validation"]):
        raise ValueError("W4 Plant validation count differs from protocol")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    states = {}
    pair_sets = {}
    for candidate in CANDIDATES:
        result, state, pairs = train_candidate(
            candidate,
            train,
            eligible,
            validation,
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
    eligible_winners = []
    comparisons = {}
    for candidate in CANDIDATES[1:]:
        observed = results[candidate]["best_inner_validation"]
        checks = {
            "minimum_mean_top1_gain": 0.5
            * (
                observed["crop_top1"]
                + observed["disease_top1"]
                - control["crop_top1"]
                - control["disease_top1"]
            )
            >= float(protocol["selection"]["minimum_mean_top1_gain"]),
            "minimum_disease_top1_gain": observed["disease_top1"]
            - control["disease_top1"]
            >= float(protocol["selection"]["minimum_disease_top1_gain"]),
            "maximum_crop_top1_drop": observed["crop_top1"]
            >= control["crop_top1"]
            - float(protocol["selection"]["maximum_crop_top1_drop"]),
            "finite": results[candidate]["finite"],
        }
        comparisons[candidate] = {"checks": checks}
        if all(checks.values()):
            eligible_winners.append(candidate)
    winner = (
        min(
            eligible_winners,
            key=lambda name: rank_metrics(results[name]["best_inner_validation"]),
        )
        if eligible_winners
        else None
    )
    args.output_dir.mkdir(parents=True)
    if winner is None:
        report = {
            "format_version": 1,
            "scope": "UFT-R2-S W4 Train-only domain sampling screen",
            "status": "DOMAIN_SAMPLING_INNER_SCREEN_FAILED",
            "protocol_sha256": args.protocol_sha256,
            "inner_split": split_audit,
            "candidate_results": results,
            "comparisons": comparisons,
            "winner": None,
            "policy": {
                "calibration_forwards": 0,
                "formal_test_or_holdout_forwards": 0,
                "multi_seed_authorized": False,
            },
        }
        atomic_write_json(args.output_dir / "result.json", report)
        print(json.dumps({"status": report["status"], "winner": None}, indent=2))
        return
    # Reuse the internally selected checkpoint for one preregistered Calibration
    # confirmation; no Calibration metric influences candidate or epoch selection.
    pairs = pair_sets[winner]
    model = make_model(MODEL_SETTINGS, train, vocabulary, len(pairs), protocol, device)
    model.load_state_dict(states[winner])
    final_settings = {
        **MODEL_SETTINGS,
        "joint_strength": 1.0,
        "prior_strength": 0.0,
    }
    confirmation = calibration_result(
        model,
        pairs,
        train,
        calibration,
        vocabulary,
        w1,
        final_settings,
        protocol,
        device,
    )
    checkpoint_path = args.output_dir / "winner_probe.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S W4 domain-sampled entity probe",
            "protocol_sha256": args.protocol_sha256,
            "winner": winner,
            "settings": final_settings,
            "pairs": pairs,
            "model_state": states[winner],
        },
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W4 Train-only domain sampling screen",
        "status": "DOMAIN_SAMPLING_CONFIRMATION_COMPLETE",
        "protocol_sha256": args.protocol_sha256,
        "inner_split": split_audit,
        "candidate_results": results,
        "comparisons": comparisons,
        "winner": winner,
        "calibration": confirmation,
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "policy": {
            "calibration_forwards": 1,
            "formal_test_or_holdout_forwards": 0,
            "qwen_parameter_updates": 0,
            "vision_encoder_parameter_updates": 0,
            "multi_seed_authorized": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "winner": winner,
                "classification": confirmation["classification"],
                "macro_task_token_f1": confirmation["end_to_end"]["macro_task_token_f1"],
                "semantic_diagnostics": confirmation["end_to_end"]["semantic_diagnostics"],
                "visual_causal_deltas": confirmation["visual_causal_deltas"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
