#!/usr/bin/env python3
"""Train and select preregistered W2 long-tail entity probes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.entity_decoding import (
    CropConditionedDiseaseDecoder,
    closed_set_identification_answer,
)
from agrimoe.models.language.entity_probe import (
    EntityProbe,
    effective_number_class_weights,
    focal_cross_entropy,
    logit_adjustment,
)
from scripts.evaluate_uft_r2s_c2_confirmation import semantic_scores, text_scores


CANDIDATES = {
    "p0_linear_ce": {"hidden_dim": None, "loss": "ce"},
    "p1_mlp_ce": {"hidden_dim": 256, "loss": "ce"},
    "p2_mlp_logit_adjusted": {"hidden_dim": 256, "loss": "logit_adjusted"},
    "p3_mlp_balanced_focal": {"hidden_dim": 256, "loss": "balanced_focal"},
}


class DualEntityProbe(nn.Module):
    def __init__(
        self,
        feature_dim: int,
        crop_classes: int,
        disease_classes: int,
        *,
        hidden_dim: int | None,
        dropout: float,
    ) -> None:
        super().__init__()
        self.crop = EntityProbe(
            feature_dim, crop_classes, hidden_dim=hidden_dim, dropout=dropout
        )
        self.disease = EntityProbe(
            feature_dim, disease_classes, hidden_dim=hidden_dim, dropout=dropout
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.crop(features), self.disease(features)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--feature-cache", type=Path, required=True)
    parser.add_argument("--w1-result", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W2 output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W2 protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "ENTITY_PROBE_SCREEN":
        raise ValueError("protocol does not authorize entity-probe training")
    if args.seed != int(protocol["seed"]):
        raise ValueError("seed differs from W2 protocol")
    locked = {
        "feature_cache": args.feature_cache,
        "w1_result": args.w1_result,
        "concept_vocabulary": args.concept_vocabulary,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W2 runtime input")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after W2 freeze: {relative}")
    return protocol


def class_counts(targets: torch.Tensor, classes: int) -> torch.Tensor:
    valid = targets >= 0
    return torch.bincount(targets[valid], minlength=classes)


def category_loss(
    logits: torch.Tensor,
    targets: torch.Tensor,
    counts: torch.Tensor,
    loss_name: str,
    protocol: dict[str, Any],
) -> torch.Tensor:
    valid = targets >= 0
    if not valid.any():
        return logits.sum() * 0.0
    selected_logits = logits[valid]
    selected_targets = targets[valid]
    if loss_name == "ce":
        return F.cross_entropy(selected_logits, selected_targets)
    if loss_name == "logit_adjusted":
        adjustment = logit_adjustment(
            counts, tau=float(protocol["training"]["logit_adjustment_tau"])
        ).to(logits.device)
        return F.cross_entropy(selected_logits + adjustment, selected_targets)
    if loss_name == "balanced_focal":
        weights = effective_number_class_weights(
            counts, beta=float(protocol["training"]["effective_number_beta"])
        ).to(logits.device)
        return focal_cross_entropy(
            selected_logits,
            selected_targets,
            class_weights=weights,
            gamma=float(protocol["training"]["focal_gamma"]),
        )
    raise ValueError(f"unknown entity-probe loss: {loss_name}")


def train_candidate(
    name: str,
    settings: dict[str, Any],
    cache: dict[str, Any],
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[DualEntityProbe, dict[str, Any]]:
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    train = cache["partitions"]["train"]
    features = train["features"].float()
    crop_targets = train["crop_targets"]
    disease_targets = train["disease_targets"]
    crop_classes = len(vocabulary.categories["crop"])
    disease_classes = len(vocabulary.categories["disease"])
    crop_counts = class_counts(crop_targets, crop_classes)
    disease_counts = class_counts(disease_targets, disease_classes)
    model = DualEntityProbe(
        features.shape[1],
        crop_classes,
        disease_classes,
        hidden_dim=settings["hidden_dim"],
        dropout=float(protocol["training"]["dropout"]),
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    epochs = int(protocol["training"]["epochs"])
    batch_size = int(protocol["training"]["batch_size"])
    steps_per_epoch = math.ceil(len(features) / batch_size)
    losses = []
    model.train()
    for epoch in range(epochs):
        order = torch.randperm(
            len(features), generator=torch.Generator().manual_seed(seed + epoch * 10_003)
        )
        for start in range(0, len(order), batch_size):
            selected = order[start : start + batch_size]
            batch_features = features[selected].to(device)
            batch_crop = crop_targets[selected].to(device)
            batch_disease = disease_targets[selected].to(device)
            crop_logits, disease_logits = model(batch_features)
            crop_loss = category_loss(
                crop_logits,
                batch_crop,
                crop_counts,
                settings["loss"],
                protocol,
            )
            disease_loss = category_loss(
                disease_logits,
                batch_disease,
                disease_counts,
                settings["loss"],
                protocol,
            )
            loss = crop_loss + disease_loss
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                model.parameters(), float(protocol["training"]["max_grad_norm"])
            )
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
    return model, {
        "candidate": name,
        "epochs": epochs,
        "optimizer_steps": epochs * steps_per_epoch,
        "mean_loss": float(np.mean(losses)),
        "final_epoch_mean_loss": float(np.mean(losses[-steps_per_epoch:])),
        "finite": bool(np.isfinite(losses).all()),
        "trainable_parameters": sum(p.numel() for p in model.parameters()),
        "train_order_rule": "seed + epoch * 10003",
    }


def accuracy(logits: torch.Tensor, targets: torch.Tensor, mask: torch.Tensor) -> float:
    valid = (targets >= 0) & mask
    if not valid.any():
        return 0.0
    return float((logits[valid].argmax(dim=-1) == targets[valid]).float().mean())


def score_end_to_end(
    crop_predictions: torch.Tensor,
    disease_predictions: torch.Tensor,
    calibration: dict[str, Any],
    vocabulary: ConceptVocabulary,
    w1_result: dict[str, Any],
) -> dict[str, Any]:
    natural_rows = w1_result["candidate_scores"]["d0_natural"]["predictions"]
    natural_by_id = {row["sample_id"]: row for row in natural_rows}
    rows = []
    for index, sample_id in enumerate(calibration["sample_ids"]):
        source = natural_by_id[sample_id]
        crop = vocabulary.categories["crop"][int(crop_predictions[index])]
        disease = vocabulary.categories["disease"][int(disease_predictions[index])]
        rows.append(
            {
                **source,
                "prediction": closed_set_identification_answer(
                    source["task"],
                    crop,
                    disease,
                    source["prediction"],
                    preserve_disease_explanation=True,
                ),
            }
        )
    per_task = {}
    for task in sorted({row["task"] for row in rows}):
        selected = [row for row in rows if row["task"] == task]
        per_task[task] = {
            "sample_count": len(selected),
            **text_scores(
                [row["prediction"] for row in selected],
                [row["reference"] for row in selected],
            ),
        }
    aggregate = text_scores(
        [row["prediction"] for row in rows],
        [row["reference"] for row in rows],
    )
    return {
        **aggregate,
        "macro_task_token_f1": float(
            np.mean([metrics["token_f1"] for metrics in per_task.values()])
        ),
        "identification_token_f1_mean": 0.5
        * (
            per_task["plant_identification"]["token_f1"]
            + per_task["disease_identification"]["token_f1"]
        ),
        "semantic_diagnostics": semantic_scores(rows),
        "per_task": per_task,
        "predictions": rows,
    }


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    cache = torch.load(args.feature_cache, map_location="cpu", weights_only=False)
    w1_result = json.loads(args.w1_result.read_text())
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    calibration = cache["partitions"]["calibration"]
    train = cache["partitions"]["train"]
    pairs = [
        (vocabulary.categories["crop"][int(crop)], vocabulary.categories["disease"][int(disease)])
        for crop, disease in zip(train["crop_targets"], train["disease_targets"])
        if int(crop) >= 0 and int(disease) >= 0
    ]
    prior = CropConditionedDiseaseDecoder(
        vocabulary.categories["crop"],
        vocabulary.categories["disease"],
        pairs,
        smoothing=float(protocol["decoding"]["prior_smoothing"]),
        prior_strength=float(protocol["decoding"]["prior_strength"]),
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    states = {}
    for name, settings in CANDIDATES.items():
        model, training = train_candidate(
            name, settings, cache, vocabulary, protocol, args.seed, device
        )
        model.eval()
        with torch.no_grad():
            features = calibration["features"].float().to(device)
            crop_logits, disease_logits = model(features)
            conditioned_disease = prior.predict(crop_logits, disease_logits)
            crop_predictions = crop_logits.argmax(dim=-1).cpu()
            disease_predictions = conditioned_disease.cpu()
        task_ids = calibration["task_ids"]
        metrics = {
            "crop_top1_all": accuracy(
                crop_logits.cpu(), calibration["crop_targets"], torch.ones_like(task_ids, dtype=torch.bool)
            ),
            "disease_top1_all_raw": accuracy(
                disease_logits.cpu(), calibration["disease_targets"], torch.ones_like(task_ids, dtype=torch.bool)
            ),
            "crop_top1_identification": accuracy(
                crop_logits.cpu(), calibration["crop_targets"], task_ids == 1
            ),
            "disease_top1_identification_raw": accuracy(
                disease_logits.cpu(), calibration["disease_targets"], task_ids == 3
            ),
            "disease_top1_identification_conditioned": accuracy(
                F.one_hot(conditioned_disease.cpu(), num_classes=len(vocabulary.categories["disease"])).float(),
                calibration["disease_targets"],
                task_ids == 3,
            ),
        }
        end_to_end = score_end_to_end(
            crop_predictions,
            disease_predictions,
            calibration,
            vocabulary,
            w1_result,
        )
        results[name] = {
            "settings": settings,
            "training": training,
            "classification": metrics,
            "end_to_end": end_to_end,
        }
        states[name] = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        print(
            f"candidate={name} crop_id={metrics['crop_top1_identification']:.6f} "
            f"disease_id={metrics['disease_top1_identification_conditioned']:.6f} "
            f"macro_f1={end_to_end['macro_task_token_f1']:.6f}",
            flush=True,
        )
    control = w1_result["candidate_scores"]["d0_natural"]
    control_entity = 0.5 * (
        control["semantic_diagnostics"]["plant_expected_label_mention_rate"]
        + control["semantic_diagnostics"]["disease_expected_label_mention_rate"]
    )
    eligible = []
    comparisons = {}
    for name, result in results.items():
        end_to_end = result["end_to_end"]
        diagnostics = end_to_end["semantic_diagnostics"]
        entity = 0.5 * (
            diagnostics["plant_expected_label_mention_rate"]
            + diagnostics["disease_expected_label_mention_rate"]
        )
        checks = {
            "minimum_entity_mention_gain": entity - control_entity
            >= float(protocol["selection"]["minimum_entity_mention_gain_vs_d0"]),
            "minimum_identification_f1_gain": end_to_end[
                "identification_token_f1_mean"
            ]
            - control["identification_token_f1_mean"]
            >= float(protocol["selection"]["minimum_identification_f1_gain_vs_d0"]),
            "maximum_macro_f1_drop": end_to_end["macro_task_token_f1"]
            >= control["macro_task_token_f1"]
            - float(protocol["selection"]["maximum_macro_task_token_f1_drop_vs_d0"]),
            "minimum_non_empty_rate": end_to_end["non_empty_rate"]
            >= float(protocol["selection"]["minimum_non_empty_rate"]),
            "finite": result["training"]["finite"],
        }
        comparisons[name] = {
            "entity_mention_mean": entity,
            "deltas_vs_d0": {
                "entity_mention_mean": entity - control_entity,
                "identification_token_f1_mean": end_to_end[
                    "identification_token_f1_mean"
                ]
                - control["identification_token_f1_mean"],
                "macro_task_token_f1": end_to_end["macro_task_token_f1"]
                - control["macro_task_token_f1"],
            },
            "checks": checks,
        }
        if all(checks.values()):
            eligible.append(name)

    def rank(name: str) -> tuple[float, ...]:
        end_to_end = results[name]["end_to_end"]
        diagnostics = end_to_end["semantic_diagnostics"]
        entity = 0.5 * (
            diagnostics["plant_expected_label_mention_rate"]
            + diagnostics["disease_expected_label_mention_rate"]
        )
        return (
            -entity,
            -end_to_end["identification_token_f1_mean"],
            -end_to_end["macro_task_token_f1"],
        )

    winner = min(eligible, key=rank) if eligible else None
    args.output_dir.mkdir(parents=True)
    checkpoint_path = args.output_dir / "probe_candidates.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S W2 entity-probe candidates",
            "protocol_sha256": args.protocol_sha256,
            "seed": args.seed,
            "states": states,
            "winner": winner,
        },
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W2 long-tail entity-probe screening",
        "status": "ENTITY_PROBE_SCREEN_PASSED" if winner else "ENTITY_PROBE_SCREEN_FAILED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "seed": args.seed,
        "feature_cache": {
            "path": str(args.feature_cache.resolve()),
            "sha256": sha256_file(args.feature_cache),
        },
        "candidate_results": results,
        "comparisons": comparisons,
        "eligible_candidates": eligible,
        "winner": winner,
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "policy": {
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
                "eligible_candidates": eligible,
                "comparisons": comparisons,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
