#!/usr/bin/env python3
"""Audit W13 confirmation flips without selecting any later candidate."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json
from agrimoe.models.language.prototype_entity_probe import (
    add_prototype_residual,
    standardized_class_scores,
)
from scripts.confirm_uft_r2s_prototype_w13 import confirmation_partition
from scripts.train_select_uft_r2s_local_entity_probes import fused_logits, predict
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


def summarize(values: torch.Tensor, mask: torch.Tensor) -> dict[str, float]:
    selected = values[mask].float().numpy()
    return {
        "count": int(mask.sum()),
        "mean": float(selected.mean()) if len(selected) else 0.0,
        "median": float(np.median(selected)) if len(selected) else 0.0,
    }


def main() -> None:
    root = Path(".")
    protocol = json.loads(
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
    cache = torch.load(
        root / "outputs/uft_r2s_prototype_w13_confirmation_v1/confirmation_feature_cache.pt",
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
    old = old_plant_partition(local["partitions"]["train"])
    expansion, _ = expansion_partition(expansion_cache, vocabulary)
    train_partition = concatenate_partitions(old, expansion)
    confirmation = confirmation_partition(cache, vocabulary)
    device = torch.device("cuda")
    model = make_candidate(
        CANDIDATES[1],
        train_partition,
        vocabulary,
        len(checkpoint["pairs"]),
        protocol,
        device,
    )
    model.load_state_dict(checkpoint["model_state"], strict=True)
    indices = torch.arange(confirmation["count"])
    base_output = predict(model.base_probe, confirmation, indices, 256, device)
    _, base_logits = fused_logits(base_output, checkpoint["pairs"], joint_strength=1.0)
    prototype_logits = predict_prototype(model, confirmation, indices, 256, device)
    residual_logits = add_prototype_residual(base_logits, prototype_logits, 0.25)
    targets = confirmation["disease_targets"]
    base_correct = base_logits.argmax(dim=-1) == targets
    residual_correct = residual_logits.argmax(dim=-1) == targets
    harmful = base_correct & ~residual_correct
    helpful = ~base_correct & residual_correct
    unchanged_correct = base_correct & residual_correct
    unchanged_wrong = ~base_correct & ~residual_correct
    base_probability = base_logits.softmax(dim=-1).amax(dim=-1)
    prototype_probability = prototype_logits.softmax(dim=-1).amax(dim=-1)
    base_margin = standardized_class_scores(base_logits).topk(2, dim=-1).values
    prototype_margin = standardized_class_scores(prototype_logits).topk(2, dim=-1).values
    base_margin = base_margin[:, 0] - base_margin[:, 1]
    prototype_margin = prototype_margin[:, 0] - prototype_margin[:, 1]
    groups = {
        "harmful_base_correct_to_wrong": harmful,
        "helpful_base_wrong_to_correct": helpful,
        "unchanged_correct": unchanged_correct,
        "unchanged_wrong": unchanged_wrong,
    }
    report = {
        "format_version": 1,
        "scope": "W13 confirmation failure audit; diagnostic only",
        "sample_count": confirmation["count"],
        "groups": {
            name: {
                "count": int(mask.sum()),
                "base_max_probability": summarize(base_probability, mask),
                "prototype_max_probability": summarize(prototype_probability, mask),
                "base_standardized_margin": summarize(base_margin, mask),
                "prototype_standardized_margin": summarize(prototype_margin, mask),
            }
            for name, mask in groups.items()
        },
        "net_correct_flip": int(helpful.sum() - harmful.sum()),
        "policy": {
            "candidate_selection_allowed": False,
            "confirmation_set_consumed": True,
            "calibration_or_test_forwards": 0,
        },
    }
    output = root / "outputs/uft_r2s_prototype_w13_confirmation_v1/failure_audit.json"
    atomic_write_json(output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
