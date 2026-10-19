#!/usr/bin/env python3
"""Evaluate the single preregistered W15 gate on Train-only validation domains."""

from __future__ import annotations

import json
from pathlib import Path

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


def score(model, partition, indices, pairs, strength, device):
    output = predict(model.base_probe, partition, indices, 256, device)
    crop_logits, disease_logits = fused_logits(output, pairs, joint_strength=1.0)
    prototype_logits = predict_prototype(model, partition, indices, 256, device)
    disease_logits, gate = add_confidence_gated_prototype_residual(
        disease_logits, prototype_logits, strength
    )
    return {
        "crop_top1": top1(crop_logits, partition["crop_targets"][indices]),
        "disease_top1": top1(disease_logits, partition["disease_targets"][indices]),
        "disease_macro_recall": macro_recall(disease_logits, partition["disease_targets"][indices]),
        "mean_gate": float(gate.mean()),
    }


def main() -> None:
    root = Path(".")
    protocol_path = root / "../实验方案/AgriMoE_UFT-R2-S_W15增强置信门控原型残差预注册协议.json"
    protocol = json.loads(protocol_path.read_text())
    w13 = json.loads(
        (root / "../实验方案/AgriMoE_UFT-R2-S_W13疾病原型残差筛选预注册协议.json").read_text()
    )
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
    checkpoint = torch.load(
        root
        / "outputs/uft_r2s_prototype_w13_confirmation_v1/confirmation_run"
        / "w131_prototype_residual.pt",
        map_location="cpu",
        weights_only=False,
    )
    w14 = json.loads(
        (root / "outputs/uft_r2s_confidence_gated_w14_v1/train_screen/result.json").read_text()
    )
    old = old_plant_partition(local["partitions"]["train"])
    expansion, _ = expansion_partition(expansion_cache, vocabulary)
    partition = concatenate_partitions(old, expansion)
    _, old_validation, _ = deterministic_inner_split(old, 0.15, int(protocol["seed"]))
    _, new_validation, _ = deterministic_inner_split(expansion, 0.15, int(protocol["seed"]))
    new_validation += old["count"]
    device = torch.device("cuda")
    model = make_candidate(
        CANDIDATES[1], partition, vocabulary, len(checkpoint["pairs"]), w13, device
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    old_score = score(model, partition, old_validation, checkpoint["pairs"], 0.5, device)
    new_score = score(model, partition, new_validation, checkpoint["pairs"], 0.5, device)
    observed = {
        "old": old_score,
        "new": new_score,
        "worst_disease_top1": min(old_score["disease_top1"], new_score["disease_top1"]),
        "mean_disease_macro_recall": (
            old_score["disease_macro_recall"] + new_score["disease_macro_recall"]
        )
        / 2,
        "mean_crop_top1": (old_score["crop_top1"] + new_score["crop_top1"]) / 2,
    }
    control = w14["results"]["w140_replay_ce"]
    checks = {
        "worst_disease_top1_non_decreasing": observed["worst_disease_top1"]
        >= control["worst_disease_top1"],
        "macro_recall_gain": observed["mean_disease_macro_recall"]
        - control["mean_disease_macro_recall"]
        >= 0.005,
        "crop_drop_bounded": control["mean_crop_top1"] - observed["mean_crop_top1"] <= 0.005,
    }
    passed = all(checks.values())
    out = root / "outputs/uft_r2s_confidence_gated_w15_v1"
    out.mkdir(parents=True, exist_ok=False)
    atomic_torch_save(out / "candidate.pt", checkpoint)
    report = {
        "status": "W15_TRAIN_SCREEN_PASSED" if passed else "W15_TRAIN_SCREEN_FAILED",
        "protocol_sha256": sha256_file(protocol_path),
        "result": observed,
        "control": control,
        "checks": checks,
        "passed": passed,
        "policy": {
            "w13_confirmation_forwards": 0,
            "calibration_or_test_forwards": 0,
            "multi_seed_authorized": False,
        },
    }
    atomic_write_json(out / "result.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
