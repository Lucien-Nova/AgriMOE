#!/usr/bin/env python3
"""Audit W21 visual causality on a balanced Train-only subset."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.train_evaluate_uft_r2s_factor import CONDITIONS, same_task_donors
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    build_strong_baseline,
    load_potential_state,
)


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
    parser.add_argument("--w21-checkpoint", type=Path, required=True)
    parser.add_argument("--w21-checkpoint-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=20260891)
    parser.add_argument("--per-task", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=8)
    return parser.parse_args()


def train_only_indices(payload: dict, per_task: int) -> list[int]:
    """Select a deterministic equal-count subset without reading another partition."""

    grouped: dict[str, list[int]] = {}
    for index in payload["partitions"]["train"]:
        grouped.setdefault(payload["records"][index]["task"], []).append(index)
    selected: list[int] = []
    for task in sorted(grouped):
        ordered = sorted(grouped[task], key=lambda index: payload["records"][index]["sample_id"])
        if len(ordered) < per_task:
            raise ValueError(f"Train-only task {task} has fewer than {per_task} samples")
        selected.extend(ordered[:per_task])
    return selected


def model_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        seed=args.seed,
        r6_run_dir=args.r6_run_dir,
        u2_checkpoint=args.u2_checkpoint,
        qwen_model=args.qwen_model,
        concept_vocabulary=args.concept_vocabulary,
        query_config=args.query_config,
        r5_model_config=args.r5_model_config,
    )


def score(rows: list[dict]) -> dict[str, float]:
    return {
        "sample_count": len(rows),
        "mean_language_loss": float(np.mean([row["language_loss"] for row in rows])),
        "mean_gate": 0.0,
        "max_gate": 0.0,
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W21 audit: {args.output}")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("W21 audit cache SHA-256 mismatch")
    if sha256_file(args.w21_checkpoint) != args.w21_checkpoint_sha256:
        raise ValueError("W21 checkpoint SHA-256 mismatch")
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = torch.device("cuda")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    payload = load_private_mmap_cache(args.cache)
    indices = train_only_indices(payload, args.per_task)
    protocol = {"architecture": {"dedicated_question_queries": 4}}
    bridge, model_audit = build_strong_baseline(model_args(args), protocol, device)
    checkpoint = torch.load(args.w21_checkpoint, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.eval()
    donors = same_task_donors(payload, indices)
    condition_rows: dict[str, list[dict]] = {}
    gate_statistics: dict[str, dict[str, float]] = {}
    records_by_id = {record["sample_id"]: record for record in payload["records"]}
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
            rows: list[dict] = []
            for batch in loader:
                batch = batch.to(device)
                output = bridge(batch)
                losses = output["per_sample_language_loss"].float().cpu().tolist()
                for sample_id, loss in zip(batch.stage2.sample_ids, losses):
                    raw_sample_id = sample_id.split(":", 1)[1]
                    record = records_by_id[raw_sample_id]
                    rows.append(
                        {
                            "sample_id": raw_sample_id,
                            "dataset": record["dataset"],
                            "task": record["task"],
                            "language_loss": float(loss),
                        }
                    )
            condition_rows[condition] = rows
            gate_statistics[condition] = {"mean_batch_gate": 0.0, "max_batch_gate": 0.0}

    matched = score(condition_rows["matched"])
    conditions: dict[str, dict] = {}
    for condition, rows in condition_rows.items():
        report = score(rows)
        if condition != "matched":
            report["delta_vs_matched"] = {
                "language_loss_increase": report["mean_language_loss"] - matched["mean_language_loss"]
            }
        conditions[condition] = report
    report = {
        "format_version": 1,
        "scope": "AgriMoE UFT-R2-S W21 Train-only visual causality audit",
        "status": "TRAIN_ONLY_AUDIT_COMPLETE",
        "seed": args.seed,
        "records": len(indices),
        "task_counts": dict(Counter(payload["records"][index]["task"] for index in indices)),
        "conditions": conditions,
        "gate_statistics": gate_statistics,
        "model": model_audit,
        "w21_checkpoint": {
            "path": str(args.w21_checkpoint.resolve()),
            "sha256": args.w21_checkpoint_sha256,
        },
        "policy": {
            "partition": "Train-only",
            "source_concept_labels_used_as_model_input": False,
            "calibration_forward_count": 0,
            "holdout_forward_count": 0,
            "formal_test_forward_count": 0,
            "candidate_freeze_authorized": False,
        },
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
