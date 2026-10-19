#!/usr/bin/env python3
"""Screen confidence-gated W14 on the original Train-only W13 domains."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.prototype_entity_probe import (
    add_confidence_gated_prototype_residual,
)
from scripts.train_select_uft_r2s_local_entity_probes import (
    deterministic_inner_split,
    fused_logits,
    macro_recall,
    pair_mapping,
    predict,
    top1,
)
from scripts.train_select_uft_r2s_plant_expansion import (
    concatenate_partitions,
    expansion_partition,
    old_plant_partition,
)
from scripts.train_select_uft_r2s_prototype_w13 import (
    CANDIDATES,
    make_candidate,
    predict_prototype,
    replay_weights,
    train_epoch,
)


def score(
    model: torch.nn.Module,
    prototype: bool,
    partition: dict[str, Any],
    indices: torch.Tensor,
    pairs: tuple[tuple[int, int], ...],
    device: torch.device,
) -> dict[str, float]:
    base = model.base_probe if prototype else model
    output = predict(base, partition, indices, 256, device)
    crop_logits, disease_logits = fused_logits(output, pairs, joint_strength=1.0)
    mean_gate = 0.0
    if prototype:
        prototype_logits = predict_prototype(model, partition, indices, 256, device)
        disease_logits, gate = add_confidence_gated_prototype_residual(
            disease_logits, prototype_logits, 0.25
        )
        mean_gate = float(gate.mean())
    return {
        "crop_top1": top1(crop_logits, partition["crop_targets"][indices]),
        "disease_top1": top1(disease_logits, partition["disease_targets"][indices]),
        "disease_macro_recall": macro_recall(
            disease_logits, partition["disease_targets"][indices]
        ),
        "mean_gate": mean_gate,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--w13-protocol", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    protocol = json.loads(args.protocol.read_text())
    w13 = json.loads(args.w13_protocol.read_text())
    local = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    expansion_cache = torch.load(
        args.expansion_cache, map_location="cpu", weights_only=False
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    old = old_plant_partition(local["partitions"]["train"])
    expansion, _ = expansion_partition(expansion_cache, vocabulary)
    partition = concatenate_partitions(old, expansion)
    seed = int(protocol["seed"])
    old_fit, old_validation, _ = deterministic_inner_split(old, 0.15, seed)
    valid_old = (old["crop_targets"] >= 0) & (old["disease_targets"] >= 0)
    old_fit = old_fit[valid_old[old_fit]]
    new_fit, new_validation, _ = deterministic_inner_split(expansion, 0.15, seed)
    new_fit += old["count"]
    new_validation += old["count"]
    support = torch.cat((old_fit, new_fit))
    pairs, pair_targets = pair_mapping(
        partition["crop_targets"], partition["disease_targets"], support
    )
    weights = replay_weights(partition["count"], old_fit, new_fit)
    device = torch.device("cuda")
    results, states = {}, {}
    for report_name, internal_name in zip(protocol["candidates"], CANDIDATES):
        is_prototype = internal_name == CANDIDATES[1]
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = make_candidate(
            internal_name, partition, vocabulary, len(pairs), w13, device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(), lr=0.001, weight_decay=0.0001
        )
        best, best_state, losses = None, None, []
        for epoch in range(20):
            losses.extend(
                train_epoch(
                    model,
                    internal_name,
                    partition,
                    pair_targets,
                    weights,
                    optimizer,
                    w13,
                    device,
                    seed + epoch * 10_003,
                )
            )
            old_score = score(
                model, is_prototype, partition, old_validation, pairs, device
            )
            new_score = score(
                model, is_prototype, partition, new_validation, pairs, device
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
            if best is None or rank < best:
                best = rank
                best_state = {
                    name: value.detach().cpu()
                    for name, value in model.state_dict().items()
                }
                results[report_name] = observed
        states[report_name] = best_state
        results[report_name]["mean_loss"] = float(np.mean(losses))
        print(f"candidate={report_name} best={results[report_name]}", flush=True)
    control, gated = (results[name] for name in protocol["candidates"])
    checks = {
        "worst_disease_top1_non_decreasing": gated["worst_disease_top1"]
        >= control["worst_disease_top1"],
        "macro_recall_gain": gated["mean_disease_macro_recall"]
        - control["mean_disease_macro_recall"]
        >= 0.005,
        "crop_drop_bounded": control["mean_crop_top1"]
        - gated["mean_crop_top1"]
        <= 0.005,
    }
    passed = all(checks.values())
    args.output_dir.mkdir(parents=True)
    winner = protocol["candidates"][1] if passed else protocol["candidates"][0]
    atomic_torch_save(
        args.output_dir / "winner.pt",
        {"winner": winner, "model_state": states[winner], "pairs": pairs},
    )
    report = {
        "status": "W14_TRAIN_SCREEN_PASSED" if passed else "W14_TRAIN_SCREEN_FAILED",
        "protocol_sha256": sha256_file(args.protocol),
        "results": results,
        "checks": checks,
        "winner": winner,
        "policy": {
            "w13_confirmation_forwards": 0,
            "calibration_or_test_forwards": 0,
            "multi_seed_authorized": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
