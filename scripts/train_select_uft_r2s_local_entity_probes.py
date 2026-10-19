#!/usr/bin/env python3
"""Select W3 local hierarchical entity probes without tuning on Calibration."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.entity_decoding import CropConditionedDiseaseDecoder
from agrimoe.models.language.local_entity_probe import DualLocalEntityProbe
from scripts.train_select_uft_r2s_entity_probes import score_end_to_end

CANDIDATES = {
    "w30_global_independent": {
        "disease_pooling": "global",
        "joint_head": False,
    },
    "w31_fused_independent": {
        "disease_pooling": "fused",
        "joint_head": False,
    },
    "w32_global_hierarchical": {
        "disease_pooling": "global",
        "joint_head": True,
    },
    "w33_fused_hierarchical": {
        "disease_pooling": "fused",
        "joint_head": True,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--w2-result", type=Path, required=True)
    parser.add_argument("--w1-result", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W3 output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W3 screening protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "LOCAL_ENTITY_PROBE_SCREEN":
        raise ValueError("protocol does not authorize W3 probe screening")
    if args.seed != int(protocol["seed"]):
        raise ValueError("seed differs from the W3 screening protocol")
    locked = {
        "local_cache": args.local_cache,
        "w2_result": args.w2_result,
        "w1_result": args.w1_result,
        "concept_vocabulary": args.concept_vocabulary,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the W3 screening protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after W3 freeze: {relative}")
    if set(protocol["candidates"]) != set(CANDIDATES):
        raise ValueError("W3 candidate set differs from the screening protocol")
    return protocol


def deterministic_inner_split(
    partition: dict[str, Any], validation_fraction: float, seed: int
) -> tuple[torch.Tensor, torch.Tensor, dict[str, Any]]:
    """Split each observed crop/disease pair by a frozen image-level hash rule."""

    groups: dict[tuple[int, int], list[int]] = defaultdict(list)
    for index, (crop, disease) in enumerate(
        zip(partition["crop_targets"], partition["disease_targets"])
    ):
        if int(crop) >= 0 and int(disease) >= 0:
            groups[(int(crop), int(disease))].append(index)
    validation = []
    for pair, indices in sorted(groups.items()):
        if len(indices) < 2:
            continue
        ordered = sorted(
            indices,
            key=lambda index: hashlib.sha256(
                f"{seed}|{pair}|{partition['pair_ids'][index]}".encode()
            ).hexdigest(),
        )
        count = min(len(ordered) - 1, max(1, round(len(ordered) * validation_fraction)))
        validation.extend(ordered[:count])
    validation_set = set(validation)
    fit = [index for index in range(partition["count"]) if index not in validation_set]
    if not fit or not validation:
        raise ValueError("deterministic W3 inner split is empty")
    return (
        torch.tensor(fit, dtype=torch.long),
        torch.tensor(sorted(validation), dtype=torch.long),
        {
            "rule": "stratified by crop/disease pair, SHA-256(seed|pair|pair_id)",
            "fit_count": len(fit),
            "validation_count": len(validation),
            "singleton_pairs_fit_only": sum(len(indices) == 1 for indices in groups.values()),
            "observed_pair_count": len(groups),
        },
    )


def pair_mapping(
    crop_targets: torch.Tensor,
    disease_targets: torch.Tensor,
    indices: torch.Tensor,
) -> tuple[tuple[tuple[int, int], ...], torch.Tensor]:
    pairs = tuple(
        sorted(
            {
                (int(crop_targets[index]), int(disease_targets[index]))
                for index in indices
                if int(crop_targets[index]) >= 0 and int(disease_targets[index]) >= 0
            }
        )
    )
    lookup = {pair: index for index, pair in enumerate(pairs)}
    targets = torch.full_like(crop_targets, -1)
    for index, (crop, disease) in enumerate(zip(crop_targets, disease_targets)):
        targets[index] = lookup.get((int(crop), int(disease)), -1)
    return pairs, targets


def macro_recall(logits: torch.Tensor, targets: torch.Tensor) -> float:
    valid = targets >= 0
    predictions = logits[valid].argmax(dim=-1)
    targets = targets[valid]
    recalls = []
    for label in targets.unique(sorted=True):
        selected = targets == label
        recalls.append((predictions[selected] == label).float().mean())
    return float(torch.stack(recalls).mean()) if recalls else 0.0


def top1(logits: torch.Tensor, targets: torch.Tensor) -> float:
    valid = targets >= 0
    if not valid.any():
        return 0.0
    return float((logits[valid].argmax(dim=-1) == targets[valid]).float().mean())


def pair_marginals(
    pair_logits: torch.Tensor,
    pairs: tuple[tuple[int, int], ...],
    crop_classes: int,
    disease_classes: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Marginalize a Train-only joint head into crop and disease log scores."""

    crop = pair_logits.new_full((len(pair_logits), crop_classes), -torch.inf)
    disease = pair_logits.new_full((len(pair_logits), disease_classes), -torch.inf)
    for label in range(crop_classes):
        selected = [index for index, pair in enumerate(pairs) if pair[0] == label]
        if selected:
            crop[:, label] = torch.logsumexp(pair_logits[:, selected], dim=1)
    for label in range(disease_classes):
        selected = [index for index, pair in enumerate(pairs) if pair[1] == label]
        if selected:
            disease[:, label] = torch.logsumexp(pair_logits[:, selected], dim=1)
    return crop, disease


def fused_logits(
    output: dict[str, torch.Tensor | None],
    pairs: tuple[tuple[int, int], ...],
    joint_strength: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    crop_logits = output["crop_logits"].float()
    disease_logits = output["disease_logits"].float()
    pair_logits = output["pair_logits"]
    if pair_logits is None or joint_strength == 0:
        return crop_logits, disease_logits
    joint_crop, joint_disease = pair_marginals(
        pair_logits.float(), pairs, crop_logits.shape[1], disease_logits.shape[1]
    )
    return (
        crop_logits + joint_strength * joint_crop,
        disease_logits + joint_strength * joint_disease,
    )


def make_model(
    settings: dict[str, Any],
    partition: dict[str, Any],
    vocabulary: ConceptVocabulary,
    pair_count: int,
    protocol: dict[str, Any],
    device: torch.device,
) -> DualLocalEntityProbe:
    model = DualLocalEntityProbe(
        partition["token_dim"],
        len(vocabulary.categories["crop"]),
        len(vocabulary.categories["disease"]),
        crop_pooling="global",
        disease_pooling=settings["disease_pooling"],
        pair_classes=pair_count if settings["joint_head"] else None,
        pair_pooling="fused",
        hidden_dim=int(protocol["model"]["hidden_dim"]),
        attention_hidden_dim=int(protocol["model"]["attention_hidden_dim"]),
        attention_heads=int(protocol["model"]["attention_heads"]),
        dropout=float(protocol["model"]["dropout"]),
    )
    return model.to(device)


def batches(indices: torch.Tensor, batch_size: int, seed: int) -> list[torch.Tensor]:
    order = indices[
        torch.randperm(len(indices), generator=torch.Generator().manual_seed(seed))
    ]
    return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]


def train_epoch(
    model: DualLocalEntityProbe,
    partition: dict[str, Any],
    indices: torch.Tensor,
    pair_targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    protocol: dict[str, Any],
    device: torch.device,
    epoch_seed: int,
) -> list[float]:
    model.train()
    losses = []
    for selected in batches(indices, int(protocol["training"]["batch_size"]), epoch_seed):
        output = model(
            partition["projected_visual"][selected].float().to(device),
            partition["visual_mask"][selected].to(device),
        )
        crop_targets = partition["crop_targets"][selected].to(device)
        disease_targets = partition["disease_targets"][selected].to(device)
        valid_crop = crop_targets >= 0
        valid_disease = disease_targets >= 0
        loss = F.cross_entropy(
            output["crop_logits"][valid_crop], crop_targets[valid_crop]
        )
        loss = loss + F.cross_entropy(
            output["disease_logits"][valid_disease], disease_targets[valid_disease]
        )
        if output["pair_logits"] is not None:
            selected_pair = pair_targets[selected].to(device)
            valid = selected_pair >= 0
            loss = loss + float(protocol["training"]["joint_loss_weight"]) * F.cross_entropy(
                output["pair_logits"][valid], selected_pair[valid]
            )
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_(
            model.parameters(), float(protocol["training"]["max_grad_norm"])
        )
        optimizer.step()
        losses.append(float(loss.detach().cpu()))
    return losses


def predict(
    model: DualLocalEntityProbe,
    partition: dict[str, Any],
    indices: torch.Tensor,
    batch_size: int,
    device: torch.device,
) -> dict[str, torch.Tensor | None]:
    collected: dict[str, list[torch.Tensor]] = defaultdict(list)
    model.eval()
    with torch.no_grad():
        for start in range(0, len(indices), batch_size):
            selected = indices[start : start + batch_size]
            output = model(
                partition["projected_visual"][selected].float().to(device),
                partition["visual_mask"][selected].to(device),
            )
            for name in ("crop_logits", "disease_logits", "pair_logits"):
                if output[name] is not None:
                    collected[name].append(output[name].float().cpu())
    return {
        name: torch.cat(collected[name]) if collected[name] else None
        for name in ("crop_logits", "disease_logits", "pair_logits")
    }


def train_pairs(
    partition: dict[str, Any], indices: torch.Tensor, vocabulary: ConceptVocabulary
) -> list[tuple[str, str]]:
    return [
        (
            vocabulary.categories["crop"][int(partition["crop_targets"][index])],
            vocabulary.categories["disease"][int(partition["disease_targets"][index])],
        )
        for index in indices
        if int(partition["crop_targets"][index]) >= 0
        and int(partition["disease_targets"][index]) >= 0
    ]


def score_configuration(
    output: dict[str, torch.Tensor | None],
    pairs: tuple[tuple[int, int], ...],
    partition: dict[str, Any],
    indices: torch.Tensor,
    prior_pairs: list[tuple[str, str]],
    vocabulary: ConceptVocabulary,
    joint_strength: float,
    prior_strength: float,
    prior_smoothing: float,
) -> dict[str, float]:
    crop_logits, disease_logits = fused_logits(output, pairs, joint_strength)
    decoder = CropConditionedDiseaseDecoder(
        vocabulary.categories["crop"],
        vocabulary.categories["disease"],
        prior_pairs,
        smoothing=prior_smoothing,
        prior_strength=prior_strength,
    )
    disease_scores = decoder.scores(crop_logits, disease_logits)
    crop_targets = partition["crop_targets"][indices]
    disease_targets = partition["disease_targets"][indices]
    crop_prediction = crop_logits.argmax(dim=-1)
    disease_prediction = disease_scores.argmax(dim=-1)
    pair_accuracy = float(
        ((crop_prediction == crop_targets) & (disease_prediction == disease_targets))
        .float()
        .mean()
    )
    return {
        "crop_top1": top1(crop_logits, crop_targets),
        "crop_macro_recall": macro_recall(crop_logits, crop_targets),
        "disease_top1": top1(disease_scores, disease_targets),
        "disease_macro_recall": macro_recall(disease_scores, disease_targets),
        "pair_top1": pair_accuracy,
        "joint_strength": joint_strength,
        "prior_strength": prior_strength,
    }


def rank_metrics(metrics: dict[str, float]) -> tuple[float, ...]:
    mean_macro = 0.5 * (
        metrics["crop_macro_recall"] + metrics["disease_macro_recall"]
    )
    mean_top1 = 0.5 * (metrics["crop_top1"] + metrics["disease_top1"])
    return (-mean_macro, -mean_top1, -metrics["pair_top1"])


def screen_candidate(
    name: str,
    settings: dict[str, Any],
    train: dict[str, Any],
    fit_indices: torch.Tensor,
    validation_indices: torch.Tensor,
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[dict[str, Any], dict[str, torch.Tensor]]:
    pairs, pair_targets = pair_mapping(
        train["crop_targets"], train["disease_targets"], fit_indices
    )
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_model(settings, train, vocabulary, len(pairs), protocol, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    prior_pairs = train_pairs(train, fit_indices, vocabulary)
    best = None
    best_state = None
    losses = []
    for epoch in range(int(protocol["training"]["epochs"])):
        epoch_losses = train_epoch(
            model,
            train,
            fit_indices,
            pair_targets,
            optimizer,
            protocol,
            device,
            seed + epoch * 10_003,
        )
        losses.extend(epoch_losses)
        output = predict(
            model,
            train,
            validation_indices,
            int(protocol["evaluation"]["batch_size"]),
            device,
        )
        choices = []
        for joint_strength in protocol["selection"]["joint_strength_grid"]:
            if not settings["joint_head"] and float(joint_strength) != 0:
                continue
            for prior_strength in protocol["selection"]["prior_strength_grid"]:
                metrics = score_configuration(
                    output,
                    pairs,
                    train,
                    validation_indices,
                    prior_pairs,
                    vocabulary,
                    float(joint_strength),
                    float(prior_strength),
                    float(protocol["selection"]["prior_smoothing"]),
                )
                choices.append(metrics)
        epoch_best = min(choices, key=rank_metrics)
        observed = {"epoch": epoch + 1, **epoch_best}
        if best is None or (rank_metrics(observed), observed["epoch"]) < (
            rank_metrics(best),
            best["epoch"],
        ):
            best = observed
            best_state = {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            }
    if best is None or best_state is None:
        raise RuntimeError(f"candidate {name} produced no validation result")
    return (
        {
            "settings": settings,
            "best_inner_validation": best,
            "mean_training_loss": float(np.mean(losses)),
            "finite": bool(np.isfinite(losses).all()),
            "trainable_parameters": sum(parameter.numel() for parameter in model.parameters()),
        },
        best_state,
    )


def select_candidate(
    results: dict[str, dict[str, Any]], protocol: dict[str, Any]
) -> dict[str, Any]:
    control = results["w30_global_independent"]["best_inner_validation"]
    control_mean_macro = 0.5 * (
        control["crop_macro_recall"] + control["disease_macro_recall"]
    )
    eligible = []
    comparisons = {}
    for name, result in results.items():
        if name == "w30_global_independent":
            continue
        observed = result["best_inner_validation"]
        observed_mean_macro = 0.5 * (
            observed["crop_macro_recall"] + observed["disease_macro_recall"]
        )
        checks = {
            "minimum_mean_macro_recall_gain": observed_mean_macro - control_mean_macro
            >= float(protocol["selection"]["minimum_mean_macro_recall_gain"]),
            "minimum_disease_macro_recall_gain": observed["disease_macro_recall"]
            - control["disease_macro_recall"]
            >= float(protocol["selection"]["minimum_disease_macro_recall_gain"]),
            "maximum_crop_top1_drop": observed["crop_top1"]
            >= control["crop_top1"]
            - float(protocol["selection"]["maximum_crop_top1_drop"]),
            "finite": result["finite"],
        }
        comparisons[name] = {
            "deltas_vs_control": {
                "mean_macro_recall": observed_mean_macro - control_mean_macro,
                "disease_macro_recall": observed["disease_macro_recall"]
                - control["disease_macro_recall"],
                "crop_top1": observed["crop_top1"] - control["crop_top1"],
            },
            "checks": checks,
        }
        if all(checks.values()):
            eligible.append(name)
    winner = min(
        eligible,
        key=lambda name: rank_metrics(results[name]["best_inner_validation"]),
    ) if eligible else None
    return {
        "status": "INNER_SCREEN_PASSED" if winner else "INNER_SCREEN_FAILED",
        "control": "w30_global_independent",
        "winner": winner,
        "eligible_candidates": eligible,
        "comparisons": comparisons,
    }


def retrain_winner(
    winner: str,
    settings: dict[str, Any],
    epochs: int,
    train: dict[str, Any],
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
    seed: int,
    device: torch.device,
) -> tuple[DualLocalEntityProbe, tuple[tuple[int, int], ...], dict[str, Any]]:
    indices = torch.arange(train["count"])
    pairs, pair_targets = pair_mapping(
        train["crop_targets"], train["disease_targets"], indices
    )
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = make_model(settings, train, vocabulary, len(pairs), protocol, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(protocol["training"]["learning_rate"]),
        weight_decay=float(protocol["training"]["weight_decay"]),
    )
    losses = []
    for epoch in range(epochs):
        losses.extend(
            train_epoch(
                model,
                train,
                indices,
                pair_targets,
                optimizer,
                protocol,
                device,
                seed + epoch * 10_003,
            )
        )
    return model, pairs, {
        "candidate": winner,
        "epochs": epochs,
        "optimizer_steps": epochs
        * math.ceil(train["count"] / int(protocol["training"]["batch_size"])),
        "mean_loss": float(np.mean(losses)),
        "final_epoch_mean_loss": float(
            np.mean(losses[-math.ceil(train["count"] / int(protocol["training"]["batch_size"])) :])
        ),
        "finite": bool(np.isfinite(losses).all()),
    }


def calibration_result(
    model: DualLocalEntityProbe,
    pairs: tuple[tuple[int, int], ...],
    train: dict[str, Any],
    calibration: dict[str, Any],
    vocabulary: ConceptVocabulary,
    w1_result: dict[str, Any],
    settings: dict[str, Any],
    protocol: dict[str, Any],
    device: torch.device,
) -> dict[str, Any]:
    indices = torch.arange(calibration["count"])
    output = predict(
        model,
        calibration,
        indices,
        int(protocol["evaluation"]["batch_size"]),
        device,
    )
    crop_logits, disease_logits = fused_logits(
        output, pairs, float(settings["joint_strength"])
    )
    prior = CropConditionedDiseaseDecoder(
        vocabulary.categories["crop"],
        vocabulary.categories["disease"],
        train_pairs(train, torch.arange(train["count"]), vocabulary),
        smoothing=float(protocol["selection"]["prior_smoothing"]),
        prior_strength=float(settings["prior_strength"]),
    )
    disease_scores = prior.scores(crop_logits, disease_logits)
    end_to_end = score_end_to_end(
        crop_logits.argmax(dim=-1),
        disease_scores.argmax(dim=-1),
        calibration,
        vocabulary,
        w1_result,
    )
    shuffled = same_task_cyclic_permutation(calibration["task_ids"])
    shuffled_end_to_end = score_end_to_end(
        crop_logits[shuffled].argmax(dim=-1),
        disease_scores[shuffled].argmax(dim=-1),
        calibration,
        vocabulary,
        w1_result,
    )
    return {
        "classification": {
            "crop_top1_all": top1(crop_logits, calibration["crop_targets"]),
            "crop_macro_recall_all": macro_recall(
                crop_logits, calibration["crop_targets"]
            ),
            "disease_top1_all": top1(disease_scores, calibration["disease_targets"]),
            "disease_macro_recall_all": macro_recall(
                disease_scores, calibration["disease_targets"]
            ),
        },
        "end_to_end": end_to_end,
        "shuffled_image_end_to_end": shuffled_end_to_end,
        "visual_causal_deltas": {
            "macro_task_token_f1": end_to_end["macro_task_token_f1"]
            - shuffled_end_to_end["macro_task_token_f1"],
            "identification_token_f1_mean": end_to_end[
                "identification_token_f1_mean"
            ]
            - shuffled_end_to_end["identification_token_f1_mean"],
        },
    }


def complete_gate(result: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    metrics = result["end_to_end"]
    diagnostics = metrics["semantic_diagnostics"]
    deltas = result["visual_causal_deltas"]
    thresholds = protocol["complete_gate"]
    checks = {
        "minimum_macro_task_token_f1": metrics["macro_task_token_f1"]
        >= float(thresholds["minimum_macro_task_token_f1"]),
        "minimum_crop_mention_rate": diagnostics["plant_expected_label_mention_rate"]
        >= float(thresholds["minimum_crop_mention_rate"]),
        "minimum_disease_mention_rate": diagnostics[
            "disease_expected_label_mention_rate"
        ]
        >= float(thresholds["minimum_disease_mention_rate"]),
        "minimum_visual_identification_f1_drop": deltas[
            "identification_token_f1_mean"
        ]
        >= float(thresholds["minimum_visual_identification_f1_drop"]),
        "minimum_non_empty_rate": metrics["non_empty_rate"]
        >= float(thresholds["minimum_non_empty_rate"]),
    }
    return {"passed": all(checks.values()), "checks": checks}


def same_task_cyclic_permutation(task_ids: torch.Tensor) -> torch.Tensor:
    """Return a deterministic image derangement within every task group."""

    permutation = torch.arange(len(task_ids))
    for task_id in task_ids.unique(sorted=True):
        selected = torch.nonzero(task_ids == task_id, as_tuple=False).flatten()
        if len(selected) < 2:
            raise ValueError("same-task visual intervention requires two samples per task")
        permutation[selected] = selected.roll(1)
    return permutation


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    cache = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    w2_result = json.loads(args.w2_result.read_text())
    w1_result = json.loads(args.w1_result.read_text())
    if w2_result.get("winner") != "p1_mlp_ce":
        raise ValueError("W3 requires the audited W2 P1 winner")
    if cache["policy"]["formal_test_or_holdout_forwards"] != 0:
        raise ValueError("W3 cache reports forbidden Test/Holdout access")
    if cache["policy"]["target_labels_used_as_model_input"]:
        raise ValueError("W3 cache reports target-label model input")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    train = cache["partitions"]["train"]
    calibration = cache["partitions"]["calibration"]
    fit_indices, validation_indices, split_audit = deterministic_inner_split(
        train, float(protocol["inner_split"]["validation_fraction"]), args.seed
    )
    if len(fit_indices) != int(protocol["inner_split"]["expected_fit_count"]):
        raise ValueError("W3 inner-fit count differs from the screening protocol")
    if len(validation_indices) != int(
        protocol["inner_split"]["expected_validation_count"]
    ):
        raise ValueError("W3 inner-validation count differs from the screening protocol")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    results = {}
    candidate_states = {}
    for offset, (name, settings) in enumerate(CANDIDATES.items()):
        result, state = screen_candidate(
            name,
            settings,
            train,
            fit_indices,
            validation_indices,
            vocabulary,
            protocol,
            args.seed,
            device,
        )
        results[name] = result
        candidate_states[name] = state
        print(
            f"candidate={name} inner={result['best_inner_validation']}",
            flush=True,
        )
    selection = select_candidate(results, protocol)
    args.output_dir.mkdir(parents=True)
    if selection["winner"] is None:
        report = {
            "format_version": 1,
            "scope": "UFT-R2-S W3 local hierarchical entity-probe screen",
            "status": "LOCAL_ENTITY_INNER_SCREEN_FAILED",
            "protocol": str(args.protocol.resolve()),
            "protocol_sha256": args.protocol_sha256,
            "seed": args.seed,
            "inner_split": split_audit,
            "candidate_results": results,
            "selection": selection,
            "policy": {
                "calibration_forwards_after_w3_training": 0,
                "formal_test_or_holdout_forwards": 0,
                "qwen_parameter_updates": 0,
                "vision_encoder_parameter_updates": 0,
                "multi_seed_authorized": False,
            },
        }
        atomic_write_json(args.output_dir / "result.json", report)
        print(json.dumps({"status": report["status"], "selection": selection}, indent=2))
        return
    winner = selection["winner"]
    inner = results[winner]["best_inner_validation"]
    final_settings = {
        **CANDIDATES[winner],
        "joint_strength": inner["joint_strength"],
        "prior_strength": inner["prior_strength"],
    }
    model, pairs, training = retrain_winner(
        winner,
        CANDIDATES[winner],
        int(inner["epoch"]),
        train,
        vocabulary,
        protocol,
        args.seed,
        device,
    )
    calibration_audit = calibration_result(
        model,
        pairs,
        train,
        calibration,
        vocabulary,
        w1_result,
        final_settings,
        protocol,
        device,
    )
    gate = complete_gate(calibration_audit, protocol)
    checkpoint_path = args.output_dir / "winner_probe.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": "UFT-R2-S W3 local hierarchical entity probe",
            "protocol_sha256": args.protocol_sha256,
            "winner": winner,
            "settings": final_settings,
            "pairs": pairs,
            "model_state": {
                key: value.detach().cpu() for key, value in model.state_dict().items()
            },
        },
    )
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W3 local hierarchical entity-probe screen",
        "status": "LOCAL_ENTITY_COMPLETE_GATE_PASSED"
        if gate["passed"]
        else "LOCAL_ENTITY_COMPLETE_GATE_FAILED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "seed": args.seed,
        "inner_split": split_audit,
        "candidate_results": results,
        "selection": selection,
        "winner_training": training,
        "winner_settings": final_settings,
        "calibration": calibration_audit,
        "complete_gate": gate,
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "policy": {
            "calibration_forwards_after_w3_training": 1,
            "formal_test_or_holdout_forwards": 0,
            "qwen_parameter_updates": 0,
            "vision_encoder_parameter_updates": 0,
            "multi_seed_authorized": gate["passed"],
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "winner": winner,
                "winner_settings": final_settings,
                "classification": calibration_audit["classification"],
                "end_to_end": {
                    "macro_task_token_f1": calibration_audit["end_to_end"][
                        "macro_task_token_f1"
                    ],
                    "identification_token_f1_mean": calibration_audit[
                        "end_to_end"
                    ]["identification_token_f1_mean"],
                    "semantic_diagnostics": calibration_audit["end_to_end"][
                        "semantic_diagnostics"
                    ],
                },
                "complete_gate": gate,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
