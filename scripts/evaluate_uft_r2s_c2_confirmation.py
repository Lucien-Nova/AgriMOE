#!/usr/bin/env python3
"""Evaluate the frozen UFT-R2-S C2 checkpoint on its unused confirmation split."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sacrebleu.metrics import BLEU, CHRF
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts.evaluate_uft_retained_rgb import normalize, rouge_l
from scripts.train_evaluate_uft_r2s_factor import (
    CONDITIONS,
    R2SCacheDataset,
    build_candidate,
    same_task_donors,
    shared_dense_only,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--factor-protocol", type=Path, required=True)
    parser.add_argument("--factor-protocol-sha256", required=True)
    parser.add_argument("--selection", type=Path, required=True)
    parser.add_argument("--selection-sha256", required=True)
    parser.add_argument("--factor-result", type=Path, required=True)
    parser.add_argument("--factor-result-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--checkpoint-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--batch-size", type=int, default=4)
    return parser.parse_args()


def verify_file(path: Path, expected: str, label: str) -> None:
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")


def load_and_verify_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    if args.batch_size <= 0:
        raise ValueError("confirmation batch size must be positive")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite confirmation result: {args.output}")
    verify_file(args.protocol, args.protocol_sha256, "confirmation protocol")
    verify_file(args.factor_protocol, args.factor_protocol_sha256, "factor protocol")
    verify_file(args.selection, args.selection_sha256, "factor selection")
    verify_file(args.factor_result, args.factor_result_sha256, "C2 factor result")
    verify_file(args.cache, args.cache_sha256, "shared cache")
    verify_file(args.checkpoint, args.checkpoint_sha256, "C2 checkpoint")
    protocol = json.loads(args.protocol.read_text())
    factor_protocol = json.loads(args.factor_protocol.read_text())
    if protocol.get("status") != "FROZEN_C2_CONFIRMATION_EVALUATION_ONLY":
        raise ValueError("protocol does not authorize frozen C2 confirmation")
    if protocol["winner"] != "C2" or protocol["policy"]["parameter_updates"] != 0:
        raise ValueError("confirmation protocol is not a frozen C2 evaluation")
    if args.seed != int(protocol["seed"]):
        raise ValueError("confirmation seed differs from the frozen protocol")
    selection = json.loads(args.selection.read_text())
    if selection.get("winner") != "C2" or selection.get("formal_test_or_holdout_forwards") != 0:
        raise ValueError("factor selection does not authorize C2")
    factor_result = json.loads(args.factor_result.read_text())
    if factor_result.get("candidate") != "C2" or factor_result["checkpoint"]["sha256"] != args.checkpoint_sha256:
        raise ValueError("factor result and C2 checkpoint disagree")
    locked = {
        "factor_protocol": args.factor_protocol,
        "factor_selection": args.selection,
        "factor_result": args.factor_result,
        "cache": args.cache,
        "checkpoint": args.checkpoint,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the confirmation protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after freeze: {relative}")
    return protocol, factor_protocol


def confirmation_indices(payload: dict[str, Any], protocol: dict[str, Any]) -> list[int]:
    grouped: dict[str, list[int]] = defaultdict(list)
    for index in payload["partitions"]["calibration"]:
        grouped[payload["records"][index]["task"]].append(index)
    offset = int(protocol["evaluation"]["sorted_offset_per_task"])
    count = int(protocol["evaluation"]["samples_per_task"])
    selected: list[int] = []
    for task in sorted(grouped):
        ordered = sorted(grouped[task], key=lambda item: payload["records"][item]["sample_id"])
        task_indices = ordered[offset : offset + count]
        if len(task_indices) != count:
            raise ValueError(f"confirmation split lacks frozen count for {task}")
        selected.extend(task_indices)
    sample_hash = hashlib.sha256(
        "\n".join(payload["records"][index]["sample_id"] for index in selected).encode()
    ).hexdigest()
    if sample_hash != protocol["evaluation"]["sample_order_sha256"]:
        raise ValueError("confirmation sample order differs from the frozen protocol")
    return selected


def verify_disjoint_selection(
    payload: dict[str, Any], indices: list[int], factor_result_path: Path
) -> dict[str, Any]:
    factor_result = json.loads(factor_result_path.read_text())
    selection_ids = {
        row["sample_id"]
        for row in factor_result["evaluation"]["conditions"]["matched"]["predictions"]
    }
    confirmation_ids = {payload["records"][index]["sample_id"] for index in indices}
    overlap = selection_ids & confirmation_ids
    if overlap:
        raise ValueError(f"confirmation overlaps factor selection: {sorted(overlap)[:3]}")
    return {
        "factor_selection_samples": len(selection_ids),
        "confirmation_samples": len(confirmation_ids),
        "overlap": 0,
    }


def load_frozen_c2(bridge: torch.nn.Module, checkpoint: Path) -> dict[str, Any]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if payload.get("candidate") != "C2":
        raise ValueError("checkpoint is not a C2 checkpoint")
    state = payload["trainable_model"]
    expected = {name for name, parameter in bridge.named_parameters() if parameter.requires_grad}
    if set(state) != expected:
        missing = sorted(expected - set(state))
        unexpected = sorted(set(state) - expected)
        raise ValueError(f"C2 trainable state mismatch: missing={missing[:3]} unexpected={unexpected[:3]}")
    incompatible = bridge.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected C2 tensors: {incompatible.unexpected_keys[:3]}")
    bridge.requires_grad_(False)
    return {
        "path": str(checkpoint.resolve()),
        "sha256": sha256_file(checkpoint),
        "tensor_count": len(state),
        "parameter_updates": 0,
    }


def text_scores(predictions: list[str], references: list[str]) -> dict[str, float]:
    exact = [float(normalize(prediction) == normalize(reference)) for prediction, reference in zip(predictions, references)]
    token_f1 = [answer_token_f1(prediction, reference) for prediction, reference in zip(predictions, references)]
    rouge = [rouge_l(prediction, reference) for prediction, reference in zip(predictions, references)]
    # SacreBLEU reports BLEU/chrF on the conventional 0-100 scale.
    bleu_1 = BLEU(max_ngram_order=1, effective_order=True).corpus_score(predictions, [references]).score
    bleu_4 = BLEU(max_ngram_order=4, effective_order=True).corpus_score(predictions, [references]).score
    chrf = CHRF().corpus_score(predictions, [references]).score
    return {
        "exact_match": float(np.mean(exact)),
        "token_f1": float(np.mean(token_f1)),
        "rouge_l": float(np.mean(rouge)),
        "bleu_1_0_100": float(bleu_1),
        "bleu_4_0_100": float(bleu_4),
        "chrf_0_100": float(chrf),
        "non_empty_rate": float(np.mean([bool(normalize(value)) for value in predictions])),
        "mean_prediction_words": float(np.mean([len(normalize(value).split()) for value in predictions])),
        "mean_reference_words": float(np.mean([len(normalize(value).split()) for value in references])),
    }


def normalized_label(value: str) -> str:
    return normalize(value.replace("_", " ").replace("-", " "))


def label_mentioned(prediction: str, label: str) -> bool:
    predicted_tokens = normalize(prediction).split()
    label_tokens = normalized_label(label).split()
    if not label_tokens:
        return False
    width = len(label_tokens)
    return any(predicted_tokens[index : index + width] == label_tokens for index in range(len(predicted_tokens) - width + 1))


def extract_health_label(prediction: str) -> str | None:
    tokens = normalize(prediction).split()
    healthy_terms = {"healthy"}
    diseased_terms = {"diseased", "infected", "unhealthy", "infection"}
    mentions = [(index, "healthy") for index, token in enumerate(tokens) if token in healthy_terms]
    mentions.extend((index, "diseased") for index, token in enumerate(tokens) if token in diseased_terms)
    if not mentions:
        return None
    mentions.sort()
    return mentions[0][1]


def semantic_scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    plant = [row for row in rows if row["task"] == "plant_identification"]
    disease = [row for row in rows if row["task"] == "disease_identification"]
    health = [row for row in rows if row["task"] == "health_assessment"]
    health_labels = [extract_health_label(row["prediction"]) for row in health]
    health_targets = ["healthy" if normalized_label(row["disease"]) == "healthy" else "diseased" for row in health]
    return {
        "plant_expected_label_mention_rate": float(np.mean([label_mentioned(row["prediction"], row["crop"]) for row in plant])),
        "disease_expected_label_mention_rate": float(np.mean([label_mentioned(row["prediction"], row["disease"]) for row in disease])),
        "health_label_extraction_coverage": float(np.mean([label is not None for label in health_labels])),
        "health_strict_accuracy_unparsed_is_wrong": float(np.mean([label == target for label, target in zip(health_labels, health_targets)])),
        "metric_note": "Entity mention rates and health parsing are strict diagnostic heuristics, not official dataset metrics.",
    }


def stratified_macro_bootstrap(
    rows: list[dict[str, Any]], metric: str, repeats: int, seed: int
) -> dict[str, float]:
    grouped: dict[str, np.ndarray] = {}
    for task in sorted({row["task"] for row in rows}):
        grouped[task] = np.asarray([float(row[metric]) for row in rows if row["task"] == task])
    point = float(np.mean([values.mean() for values in grouped.values()]))
    generator = np.random.default_rng(seed)
    samples = []
    for _ in range(repeats):
        task_means = [generator.choice(values, size=len(values), replace=True).mean() for values in grouped.values()]
        samples.append(float(np.mean(task_means)))
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {"point": point, "ci95_lower": float(lower), "ci95_upper": float(upper), "repeats": repeats}


def paired_bootstrap(
    matched_rows: list[dict[str, Any]], intervention_rows: list[dict[str, Any]], metric: str, direction: str, repeats: int, seed: int
) -> dict[str, float]:
    if [row["sample_id"] for row in matched_rows] != [row["sample_id"] for row in intervention_rows]:
        raise ValueError("paired intervention rows are not aligned")
    if direction == "increase":
        values = np.asarray([float(other[metric]) - float(base[metric]) for base, other in zip(matched_rows, intervention_rows)])
    elif direction == "drop":
        values = np.asarray([float(base[metric]) - float(other[metric]) for base, other in zip(matched_rows, intervention_rows)])
    else:
        raise ValueError(f"unknown paired direction: {direction}")
    generator = np.random.default_rng(seed)
    samples = [float(generator.choice(values, size=len(values), replace=True).mean()) for _ in range(repeats)]
    lower, upper = np.quantile(samples, [0.025, 0.975])
    return {"point": float(values.mean()), "ci95_lower": float(lower), "ci95_upper": float(upper), "repeats": repeats}


@torch.no_grad()
def evaluate(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    payload: dict[str, Any],
    indices: list[int],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
) -> dict[str, Any]:
    donors = same_task_donors(payload, indices)
    results: dict[str, Any] = {}
    condition_rows: dict[str, list[dict[str, Any]]] = {}
    matched_predictions: list[str] | None = None
    bridge.eval()
    for condition in CONDITIONS:
        dataset = R2SCacheDataset(
            payload,
            indices,
            visual_donors=donors if condition == "same_task_shuffled" else None,
            condition=condition,
        )
        loader = DataLoader(
            dataset,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=VisionLanguageCollator(vocabulary),
        )
        losses: list[float] = []
        predictions: list[str] = []
        references: list[str] = []
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device)
            with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
                output = bridge(batch)
            with shared_dense_only(bridge):
                generated = bridge.generate(batch, max_new_tokens=int(protocol["evaluation"]["max_new_tokens"]))
            losses.extend(output["per_sample_language_loss"].float().cpu().tolist())
            predictions.extend(generated)
            references.extend(batch.answers)
            if (batch_index + 1) % 20 == 0:
                print(f"C2 confirmation condition={condition} batches={batch_index + 1}/{len(loader)}", flush=True)
        rows = []
        for index, prediction, reference, loss in zip(indices, predictions, references, losses):
            record = payload["records"][index]
            rows.append(
                {
                    "sample_id": record["sample_id"],
                    "dataset": record["dataset"],
                    "task": record["task"],
                    "crop": record["crop"],
                    "disease": record["disease"],
                    "prediction": prediction,
                    "reference": reference,
                    "language_loss": float(loss),
                    "exact_match": float(normalize(prediction) == normalize(reference)),
                    "token_f1": float(answer_token_f1(prediction, reference)),
                    "rouge_l": float(rouge_l(prediction, reference)),
                }
            )
        condition_rows[condition] = rows
        per_task = {}
        for task in sorted({row["task"] for row in rows}):
            task_rows = [row for row in rows if row["task"] == task]
            per_task[task] = {
                "sample_count": len(task_rows),
                "mean_language_loss": float(np.mean([row["language_loss"] for row in task_rows])),
                **text_scores(
                    [row["prediction"] for row in task_rows],
                    [row["reference"] for row in task_rows],
                ),
            }
        scores = text_scores(predictions, references)
        results[condition] = {
            "sample_count": len(rows),
            "mean_language_loss": float(np.mean(losses)),
            **scores,
            "macro_task_token_f1": float(np.mean([item["token_f1"] for item in per_task.values()])),
            "macro_task_rouge_l": float(np.mean([item["rouge_l"] for item in per_task.values()])),
            "per_task": per_task,
            "predictions": rows,
        }
        if condition == "matched":
            matched_predictions = predictions
            results[condition]["semantic_diagnostics"] = semantic_scores(rows)
        else:
            results[condition]["prediction_change_rate_vs_matched"] = float(
                np.mean([normalize(prediction) != normalize(matched) for prediction, matched in zip(predictions, matched_predictions or [])])
            )
    matched = results["matched"]
    for condition in CONDITIONS[1:]:
        results[condition]["delta_vs_matched"] = {
            "language_loss_increase": results[condition]["mean_language_loss"] - matched["mean_language_loss"],
            "token_f1_drop": matched["token_f1"] - results[condition]["token_f1"],
            "rouge_l_drop": matched["rouge_l"] - results[condition]["rouge_l"],
        }
    repeats = int(protocol["statistics"]["bootstrap_repeats"])
    bootstrap_seed = int(protocol["statistics"]["bootstrap_seed"])
    confidence = {
        "matched_macro_task_token_f1": stratified_macro_bootstrap(condition_rows["matched"], "token_f1", repeats, bootstrap_seed),
        "matched_macro_task_rouge_l": stratified_macro_bootstrap(condition_rows["matched"], "rouge_l", repeats, bootstrap_seed + 1),
        "matched_macro_task_exact_match": stratified_macro_bootstrap(condition_rows["matched"], "exact_match", repeats, bootstrap_seed + 2),
        "same_task_shuffled_loss_increase": paired_bootstrap(condition_rows["matched"], condition_rows["same_task_shuffled"], "language_loss", "increase", repeats, bootstrap_seed + 3),
        "same_task_shuffled_token_f1_drop": paired_bootstrap(condition_rows["matched"], condition_rows["same_task_shuffled"], "token_f1", "drop", repeats, bootstrap_seed + 4),
        "question_only_loss_increase": paired_bootstrap(condition_rows["matched"], condition_rows["question_only"], "language_loss", "increase", repeats, bootstrap_seed + 5),
        "question_only_token_f1_drop": paired_bootstrap(condition_rows["matched"], condition_rows["question_only"], "token_f1", "drop", repeats, bootstrap_seed + 6),
    }
    return {
        "records": len(indices),
        "task_counts": dict(Counter(payload["records"][index]["task"] for index in indices)),
        "conditions": results,
        "confidence_intervals": confidence,
    }


def apply_confirmation_gate(evaluation: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    thresholds = protocol["confirmation_gate"]
    matched = evaluation["conditions"]["matched"]
    shuffled = evaluation["conditions"]["same_task_shuffled"]["delta_vs_matched"]
    question = evaluation["conditions"]["question_only"]["delta_vs_matched"]
    per_task_floor = min(item["token_f1"] for item in matched["per_task"].values())
    checks = {
        "matched_macro_task_token_f1": matched["macro_task_token_f1"] >= float(thresholds["minimum_macro_task_token_f1"]),
        "matched_token_f1_ci95_lower": evaluation["confidence_intervals"]["matched_macro_task_token_f1"]["ci95_lower"] >= float(thresholds["minimum_token_f1_ci95_lower"]),
        "minimum_task_token_f1": per_task_floor >= float(thresholds["minimum_task_token_f1"]),
        "same_task_shuffled_visual_causality": shuffled["language_loss_increase"] >= float(thresholds["minimum_wrong_image_loss_increase"]) or shuffled["token_f1_drop"] >= float(thresholds["minimum_wrong_image_token_f1_drop"]),
        "question_only_visual_causality": question["language_loss_increase"] >= float(thresholds["minimum_question_only_loss_increase"]) or question["token_f1_drop"] >= float(thresholds["minimum_question_only_token_f1_drop"]),
    }
    return {
        "checks": checks,
        "passed": all(checks.values()),
        "minimum_observed_task_token_f1": float(per_task_floor),
        "interpretation": "Passing authorizes full R2-S training only; it does not authorize SOTA or publication claims.",
    }


def main() -> None:
    args = parse_args()
    protocol, factor_protocol = load_and_verify_protocol(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    payload = load_private_mmap_cache(args.cache)
    indices = confirmation_indices(payload, protocol)
    disjoint = verify_disjoint_selection(payload, indices, args.factor_result)
    device = torch.device("cuda")
    # build_candidate reconstructs exactly the preregistered C2 architecture before loading its frozen state.
    args.candidate = "C2"
    bridge, model_audit = build_candidate(args, factor_protocol, device)
    model_audit.pop("optimizer_groups")
    checkpoint_audit = load_frozen_c2(bridge, args.checkpoint)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    evaluation = evaluate(args, protocol, payload, indices, bridge, vocabulary, device)
    gate = apply_confirmation_gate(evaluation, protocol)
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S frozen C2 unused-Calibration confirmation",
        "status": "CONFIRMATION_PASSED" if gate["passed"] else "CONFIRMATION_FAILED",
        "candidate": "C2",
        "seed": args.seed,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "model": model_audit,
        "checkpoint": checkpoint_audit,
        "data_disjointness": disjoint,
        "evaluation": evaluation,
        "confirmation_gate": gate,
        "policy": {
            "parameter_updates": 0,
            "candidate_reselection": False,
            "formal_test_or_holdout_forwards": 0,
            "publication_or_sota_claim_authorized": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(json.dumps({
        "status": report["status"],
        "matched": evaluation["conditions"]["matched"] | {"predictions": "omitted"},
        "confidence_intervals": evaluation["confidence_intervals"],
        "confirmation_gate": gate,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
