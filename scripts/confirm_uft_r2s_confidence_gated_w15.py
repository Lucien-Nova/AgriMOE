#!/usr/bin/env python3
"""Confirm frozen W15 gating once on a second unused Plant Train pool."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.prototype_entity_probe import (
    add_confidence_gated_prototype_residual,
)
from scripts.confirm_uft_r2s_prototype_w13 import confirmation_partition
from scripts.train_select_uft_r2s_local_entity_probes import (
    fused_logits,
    macro_recall,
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
)


def bootstrap(control: np.ndarray, candidate: np.ndarray) -> dict[str, float]:
    generator = np.random.default_rng(2026081515)
    gains = np.empty(10_000)
    for index in range(len(gains)):
        selected = generator.integers(0, len(control), len(control))
        gains[index] = candidate[selected].mean() - control[selected].mean()
    return {
        "gain": float(candidate.mean() - control.mean()),
        "ci95_low": float(np.quantile(gains, 0.025)),
        "ci95_high": float(np.quantile(gains, 0.975)),
        "probability_positive": float((gains > 0).mean()),
    }


def main() -> None:
    root = Path(".")
    cache_path = (
        root
        / "outputs/uft_r2s_confidence_gated_w15_confirmation_v1"
        / "confirmation_feature_cache.pt"
    )
    cache = torch.load(cache_path, map_location="cpu", weights_only=False)
    vocabulary = ConceptVocabulary.load(root / "configs/concepts/agri_vqa_unified_v1.json")
    local = torch.load(
        root / "outputs/uft_r2s_local_entity_w3_v1/local_feature_cache.pt",
        map_location="cpu",
        weights_only=False,
    )
    expansion_cache = torch.load(
        root / "outputs/uft_r2s_plant_expansion_w6_v1/feature_cache.pt",
        map_location="cpu",
        weights_only=False,
    )
    w13_protocol = json.loads(
        (
            root
            / "../实验方案/AgriMoE_UFT-R2-S_W13疾病原型残差筛选预注册协议.json"
        ).read_text()
    )
    checkpoint_root = (
        root
        / "outputs/uft_r2s_prototype_w13_confirmation_v1"
        / "confirmation_run"
    )
    control_checkpoint = torch.load(
        checkpoint_root / "w130_replay_ce.pt", map_location="cpu", weights_only=False
    )
    prototype_checkpoint = torch.load(
        checkpoint_root / "w131_prototype_residual.pt",
        map_location="cpu",
        weights_only=False,
    )
    old = old_plant_partition(local["partitions"]["train"])
    expansion, _ = expansion_partition(expansion_cache, vocabulary)
    train_partition = concatenate_partitions(old, expansion)
    confirmation = confirmation_partition(cache, vocabulary)
    indices = torch.arange(confirmation["count"])
    targets = confirmation["disease_targets"]
    device = torch.device("cuda")

    control = make_candidate(
        CANDIDATES[0],
        train_partition,
        vocabulary,
        len(control_checkpoint["pairs"]),
        w13_protocol,
        device,
    )
    control.load_state_dict(control_checkpoint["model_state"], strict=True)
    control_output = predict(control, confirmation, indices, 256, device)
    control_crop, control_disease = fused_logits(
        control_output, control_checkpoint["pairs"], joint_strength=1.0
    )

    candidate = make_candidate(
        CANDIDATES[1],
        train_partition,
        vocabulary,
        len(prototype_checkpoint["pairs"]),
        w13_protocol,
        device,
    )
    candidate.load_state_dict(prototype_checkpoint["model_state"], strict=True)
    candidate_output = predict(candidate.base_probe, confirmation, indices, 256, device)
    candidate_crop, candidate_disease = fused_logits(
        candidate_output, prototype_checkpoint["pairs"], joint_strength=1.0
    )
    prototype_logits = predict_prototype(candidate, confirmation, indices, 256, device)
    candidate_disease, gate = add_confidence_gated_prototype_residual(
        candidate_disease, prototype_logits, 0.5
    )
    control_correct = (control_disease.argmax(dim=-1) == targets).numpy()
    candidate_correct = (candidate_disease.argmax(dim=-1) == targets).numpy()
    paired = bootstrap(control_correct, candidate_correct)
    results = {
        "control": {
            "crop_top1": top1(control_crop, confirmation["crop_targets"]),
            "disease_top1": top1(control_disease, targets),
            "disease_macro_recall": macro_recall(control_disease, targets),
        },
        "w15": {
            "crop_top1": top1(candidate_crop, confirmation["crop_targets"]),
            "disease_top1": top1(candidate_disease, targets),
            "disease_macro_recall": macro_recall(candidate_disease, targets),
            "mean_gate": float(gate.mean()),
        },
    }
    crop_drop = results["control"]["crop_top1"] - results["w15"]["crop_top1"]
    passed = paired["gain"] > 0 and paired["ci95_low"] >= 0 and crop_drop <= 0.005
    report = {
        "format_version": 1,
        "scope": "W15 second unused Train-only confirmation",
        "status": "W15_CONFIRMED" if passed else "W15_NOT_CONFIRMED",
        "confirmation_cache_sha256": sha256_file(cache_path),
        "results": results,
        "paired_bootstrap_disease_top1": {**paired, "replicates": 10_000},
        "crop_top1_drop": crop_drop,
        "passed": passed,
        "policy": {
            "calibration_or_test_forwards": 0,
            "multi_seed_authorized": passed,
            "confirmation_set_consumed": True,
        },
    }
    output = (
        root
        / "outputs/uft_r2s_confidence_gated_w15_confirmation_v1"
        / "result.json"
    )
    atomic_write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
