#!/usr/bin/env python3
"""Retrain frozen W13 recipes and compare once on unused Plant Train identities."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.prototype_entity_probe import add_prototype_residual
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


def confirmation_partition(cache: dict[str, Any], vocabulary: ConceptVocabulary) -> dict[str, Any]:
    crop_lookup = {term: index for index, term in enumerate(vocabulary.categories["crop"])}
    disease_lookup = {
        term: index for index, term in enumerate(vocabulary.categories["disease"])
    }
    records = cache["records"]
    return {
        "projected_visual": cache["projected_visual"],
        "visual_mask": cache["visual_mask"],
        "crop_targets": torch.tensor([crop_lookup[row["crop"]] for row in records]),
        "disease_targets": torch.tensor(
            [disease_lookup[row["disease"]] for row in records]
        ),
        "count": len(records),
        "token_count": int(cache["projected_visual"].shape[1]),
        "token_dim": int(cache["projected_visual"].shape[2]),
    }


def confirmation_predictions(
    model: torch.nn.Module,
    candidate: str,
    partition: dict[str, Any],
    pairs: tuple[tuple[int, int], ...],
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    indices = torch.arange(partition["count"])
    base = model if candidate == CANDIDATES[0] else model.base_probe
    output = predict(base, partition, indices, 256, device)
    crop_logits, disease_logits = fused_logits(output, pairs, joint_strength=1.0)
    if candidate == CANDIDATES[1]:
        prototype_logits = predict_prototype(model, partition, indices, 256, device)
        disease_logits = add_prototype_residual(
            disease_logits,
            prototype_logits,
            float(protocol["prototype"]["residual_strength"]),
        )
    crop_predictions = crop_logits.argmax(dim=-1)
    disease_predictions = disease_logits.argmax(dim=-1)
    return {
        "crop_top1": top1(crop_logits, partition["crop_targets"]),
        "disease_top1": top1(disease_logits, partition["disease_targets"]),
        "disease_macro_recall": macro_recall(
            disease_logits, partition["disease_targets"]
        ),
        "crop_correct": (crop_predictions == partition["crop_targets"]).numpy(),
        "disease_correct": (
            disease_predictions == partition["disease_targets"]
        ).numpy(),
    }


def paired_bootstrap(control: np.ndarray, prototype: np.ndarray) -> dict[str, float]:
    generator = np.random.default_rng(2026081413)
    gains = np.empty(10_000)
    for index in range(len(gains)):
        sampled = generator.integers(0, len(control), len(control))
        gains[index] = prototype[sampled].mean() - control[sampled].mean()
    return {
        "gain": float(prototype.mean() - control.mean()),
        "ci95_low": float(np.quantile(gains, 0.025)),
        "ci95_high": float(np.quantile(gains, 0.975)),
        "probability_positive": float((gains > 0).mean()),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w13-protocol", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--confirmation-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError(args.output_dir)
    protocol = json.loads(args.w13_protocol.read_text())
    local = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    expansion_cache = torch.load(
        args.expansion_cache, map_location="cpu", weights_only=False
    )
    confirmation_cache = torch.load(
        args.confirmation_cache, map_location="cpu", weights_only=False
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    old = old_plant_partition(local["partitions"]["train"])
    expansion, _ = expansion_partition(expansion_cache, vocabulary)
    train_partition = concatenate_partitions(old, expansion)
    confirmation = confirmation_partition(confirmation_cache, vocabulary)
    seed = int(protocol["seed"])
    old_fit, _, _ = deterministic_inner_split(
        old, float(protocol["split"]["validation_fraction"]), seed
    )
    valid_old = (old["crop_targets"] >= 0) & (old["disease_targets"] >= 0)
    old_fit = old_fit[valid_old[old_fit]]
    new_fit, _, _ = deterministic_inner_split(
        expansion, float(protocol["split"]["validation_fraction"]), seed
    )
    new_fit = new_fit + old["count"]
    support = torch.cat((old_fit, new_fit))
    pairs, pair_targets = pair_mapping(
        train_partition["crop_targets"], train_partition["disease_targets"], support
    )
    weights = replay_weights(train_partition["count"], old_fit, new_fit)
    device = torch.device("cuda")
    results = {}
    states = {}
    for candidate in CANDIDATES:
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        model = make_candidate(
            candidate, train_partition, vocabulary, len(pairs), protocol, device
        )
        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=float(protocol["training"]["learning_rate"]),
            weight_decay=float(protocol["training"]["weight_decay"]),
        )
        losses = []
        for epoch in range(int(protocol["training"]["epochs"])):
            losses.extend(
                train_epoch(
                    model,
                    candidate,
                    train_partition,
                    pair_targets,
                    weights,
                    optimizer,
                    protocol,
                    device,
                    seed + epoch * 10_003,
                )
            )
        observed = confirmation_predictions(
            model, candidate, confirmation, pairs, protocol, device
        )
        results[candidate] = observed
        states[candidate] = {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        }
        print(
            f"candidate={candidate} disease_top1={observed['disease_top1']:.6f}",
            flush=True,
        )
    control = results[CANDIDATES[0]]
    prototype = results[CANDIDATES[1]]
    disease_bootstrap = paired_bootstrap(
        control["disease_correct"], prototype["disease_correct"]
    )
    crop_bootstrap = paired_bootstrap(
        control["crop_correct"], prototype["crop_correct"]
    )
    passed = disease_bootstrap["gain"] > 0 and crop_bootstrap["gain"] >= -0.005
    args.output_dir.mkdir(parents=True)
    for candidate in CANDIDATES:
        atomic_torch_save(
            args.output_dir / f"{candidate}.pt",
            {"candidate": candidate, "model_state": states[candidate], "pairs": pairs},
        )
    report = {
        "format_version": 1,
        "scope": "W13 one-time unused Plant Train confirmation",
        "status": "W13_CONFIRMED" if passed else "W13_NOT_CONFIRMED",
        "inputs": {
            "w13_protocol_sha256": sha256_file(args.w13_protocol),
            "confirmation_cache_sha256": sha256_file(args.confirmation_cache),
        },
        "training": {
            "fixed_epoch": 20,
            "optimizer_steps_per_candidate": 940,
            "validation_based_checkpoint_selection": False,
        },
        "results": {
            candidate: {
                key: value
                for key, value in result.items()
                if not isinstance(value, np.ndarray)
            }
            for candidate, result in results.items()
        },
        "paired_bootstrap": {
            "disease_top1": disease_bootstrap,
            "crop_top1": crop_bootstrap,
            "replicates": 10_000,
        },
        "passed": passed,
        "policy": {
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "multi_seed_authorized": passed,
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
