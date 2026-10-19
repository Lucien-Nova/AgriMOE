#!/usr/bin/env python3
"""Audit visual causality of the W20 gate on a balanced Train-only subset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.moe.entity_conditioned import attach_entity_conditioned_controller
from agrimoe.trainers.vision_language_trainer import answer_token_f1
from scripts.diagnose_uft_r2s_w20_label_free_factor import (
    predicted_entity_targets,
    zero_semantics_batch,
)
from scripts.evaluate_uft_retained_rgb import normalize, rouge_l
from scripts.train_evaluate_uft_r2s_factor import (
    CONDITIONS,
    same_task_donors,
)
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    build_strong_baseline,
)
from scripts.train_uft_r2s_w20_posterior_gate import (
    gated_targets,
    model_args,
    slices,
)
from agrimoe.models.moe.label_free_gate import LabelFreePosteriorGate


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--gate-checkpoint", type=Path, required=True)
    parser.add_argument("--gate-checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--per-task", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--loss-only", action="store_true")
    parser.add_argument("--disable-gate", action="store_true")
    return parser.parse_args()


def train_only_indices(payload: dict, per_task: int) -> list[int]:
    if per_task <= 0:
        raise ValueError("per-task audit count must be positive")
    grouped: dict[str, list[int]] = {}
    for index in payload["partitions"]["train"]:
        grouped.setdefault(payload["records"][index]["task"], []).append(index)
    selected = []
    for task in sorted(grouped):
        ordered = sorted(grouped[task], key=lambda index: payload["records"][index]["sample_id"])
        if len(ordered) < per_task:
            raise ValueError(f"Train-only task {task} has fewer than {per_task} samples")
        selected.extend(ordered[:per_task])
    return selected


def load_gate(args: argparse.Namespace, vocabulary: ConceptVocabulary, payload: dict) -> LabelFreePosteriorGate:
    if sha256_file(args.gate_checkpoint) != args.gate_checkpoint_sha256:
        raise ValueError("W20 gate checkpoint SHA-256 mismatch")
    gate = LabelFreePosteriorGate(
        crop_classes=len(vocabulary.categories["crop"]),
        disease_classes=len(vocabulary.categories["disease"]),
        num_tasks=max(1, max(int(record["task_id"]) for record in payload["records"]) + 1),
    ).to("cuda")
    checkpoint = torch.load(args.gate_checkpoint, map_location="cpu", weights_only=False)
    gate.load_state_dict(checkpoint["trainable_model"])
    gate.eval()
    return gate


def candidate_forward(
    bridge: torch.nn.Module,
    controller: object,
    gate: LabelFreePosteriorGate | None,
    batch: object,
    vocabulary: ConceptVocabulary,
    generate_output: bool,
) -> tuple[dict, list[str], float, float]:
    zero_batch = zero_semantics_batch(batch)
    zero_targets = torch.zeros_like(zero_batch.stage2.concept_targets)
    zero_mask = torch.zeros_like(zero_batch.stage2.concept_mask)
    if gate is None:
        with controller.predicted_entity_concepts(zero_targets, zero_mask):
            output = bridge(zero_batch)
            generated = (
                bridge.generate(zero_batch, max_new_tokens=64)
                if generate_output
                else []
            )
        return output, generated, 0.0, 0.0
    with controller.predicted_entity_concepts(zero_targets, zero_mask):
        control = bridge(zero_batch)
    predicted = predicted_entity_targets(
        control["stage2_output"]["predictions"]["concept_logits"], vocabulary
    )
    crop_start, crop_end = slices(vocabulary)["crop"]
    disease_start, disease_end = slices(vocabulary)["disease"]
    gate_values = gate(
        predicted[0][:, crop_start:crop_end],
        predicted[0][:, disease_start:disease_end],
        zero_batch.stage2.task_ids,
        zero_batch.stage2.task_mask,
    )
    targets = gated_targets(predicted, gate_values, vocabulary)
    with controller.soft_predicted_entity_concepts(
        targets,
        predicted[1],
        torch.ones(len(targets), device=targets.device),
    ):
        output = bridge(zero_batch)
        generated = bridge.generate(zero_batch, max_new_tokens=64) if generate_output else []
    return (
        output,
        generated,
        float(gate_values.mean().cpu()),
        float(gate_values.max().cpu()),
    )


def score_rows(rows: list[dict], loss_only: bool) -> dict[str, float]:
    score = {
        "sample_count": len(rows),
        "mean_language_loss": float(np.mean([row["language_loss"] for row in rows])),
        "mean_gate": float(np.mean([row["gate_mean"] for row in rows])),
        "max_gate": float(max(row["gate_max"] for row in rows)),
    }
    if not loss_only:
        predictions = [row["prediction"] for row in rows]
        references = [row["reference"] for row in rows]
        score.update(
            {
                "exact_match": float(np.mean([normalize(prediction) == normalize(reference) for prediction, reference in zip(predictions, references)])),
                "token_f1": float(np.mean([row["token_f1"] for row in rows])),
                "rouge_l": float(np.mean([row["rouge_l"] for row in rows])),
            }
        )
    return score


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite visual audit: {args.output}")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("Train-only cache SHA-256 mismatch")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    payload = load_private_mmap_cache(args.cache)
    indices = train_only_indices(payload, args.per_task)
    records_by_id = {
        record["sample_id"]: record for record in payload["records"]
    }
    protocol = {"architecture": {"dedicated_question_queries": 4}}
    bridge, model_audit = build_strong_baseline(
        model_args(args), protocol, device
    )
    controller = attach_entity_conditioned_controller(bridge)
    gate = None if args.disable_gate else load_gate(args, vocabulary, payload)
    donors = same_task_donors(payload, indices)
    condition_rows: dict[str, list[dict]] = {}
    condition_gate_stats: dict[str, dict[str, float]] = {}
    bridge.eval()
    with torch.no_grad():
        for condition in CONDITIONS:
            dataset = StrongBaselineDataset(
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
            rows = []
            gate_means = []
            gate_maxima = []
            for batch in loader:
                batch = batch.to(device)
                output, generated, gate_mean, gate_max = candidate_forward(
                    bridge,
                    controller,
                    gate,
                    batch,
                    vocabulary,
                    generate_output=not args.loss_only,
                )
                losses = output["per_sample_language_loss"].float().cpu().tolist()
                for row_index, (sample_id, loss) in enumerate(
                    zip(batch.stage2.sample_ids, losses)
                ):
                    raw_sample_id = sample_id.split(":", 1)[1]
                    record = records_by_id[raw_sample_id]
                    row = {
                        "sample_id": raw_sample_id,
                        "dataset": record["dataset"],
                        "task": record["task"],
                        "language_loss": float(loss),
                        "gate_mean": gate_mean,
                        "gate_max": gate_max,
                    }
                    if not args.loss_only:
                        prediction = generated[row_index]
                        reference = batch.answers[row_index]
                        row.update(
                            {
                                "prediction": prediction,
                                "reference": reference,
                                "exact_match": float(normalize(prediction) == normalize(reference)),
                                "token_f1": float(answer_token_f1(prediction, reference)),
                                "rouge_l": float(rouge_l(prediction, reference)),
                            }
                        )
                    rows.append(row)
                gate_means.append(gate_mean)
                gate_maxima.append(gate_max)
            condition_rows[condition] = rows
            condition_gate_stats[condition] = {
                "mean_batch_gate": float(np.mean(gate_means)),
                "max_batch_gate": float(max(gate_maxima)),
            }

    matched = score_rows(condition_rows["matched"], args.loss_only)
    conditions = {}
    for condition, rows in condition_rows.items():
        score = score_rows(rows, args.loss_only)
        if condition != "matched":
            score["delta_vs_matched"] = {
                "language_loss_increase": score["mean_language_loss"] - matched["mean_language_loss"],
            }
            if not args.loss_only:
                score["delta_vs_matched"].update(
                    {
                        "token_f1_drop": matched["token_f1"] - score["token_f1"],
                        "rouge_l_drop": matched["rouge_l"] - score["rouge_l"],
                    }
                )
        conditions[condition] = score
    report = {
        "format_version": 1,
        "scope": "W20 v4 Train-only visual causality audit",
        "status": "TRAIN_ONLY_AUDIT_COMPLETE",
        "seed": args.seed,
        "records": len(indices),
        "task_counts": dict(Counter(payload["records"][index]["task"] for index in indices)),
        "conditions": conditions,
        "gate_statistics": condition_gate_stats,
        "model": model_audit,
        "gate_checkpoint": {
            "path": str(args.gate_checkpoint.resolve()),
            "sha256": args.gate_checkpoint_sha256,
        },
        "policy": {
            "partition": "Train-only",
            "source_concept_labels_used_as_model_input": False,
            "loss_only": args.loss_only,
            "gate_disabled": args.disable_gate,
            "calibration_forward_count": 0,
            "holdout_forward_count": 0,
            "formal_test_forward_count": 0,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(json.dumps({"status": report["status"], "conditions": conditions}, indent=2), flush=True)


if __name__ == "__main__":
    main()
