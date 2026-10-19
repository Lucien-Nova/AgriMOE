#!/usr/bin/env python3
"""Run a Development-only forward through one frozen Stage-4 candidate."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import build_formal_prompt, score_prediction_rows
from scripts.evaluate_stage3_spectral_interventions import (
    build_bridge,
    load_resized_trainable_state,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--development-shard", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage3-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sample-count", type=int, default=2)
    parser.add_argument("--answer-mode", choices=("short", "generation"), default="short")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite smoke receipt: {args.output}")
    cache_audit = json.loads(args.cache_audit.read_text())
    if not cache_audit.get("passed"):
        raise ValueError("Stage-4 cache audit did not pass")
    state_item = cache_audit["visual"]["shard_hashes"].get(args.development_shard.stem)
    if state_item != sha256_file(args.development_shard):
        raise ValueError("Development shard SHA does not match the frozen cache audit")
    payload = torch.load(args.development_shard, map_location="cpu", weights_only=False)
    raw_samples = payload["samples"][: args.sample_count]
    samples = [
        replace(
            sample,
            question=build_formal_prompt(
                sample.question, answer_mode=args.answer_mode
            ).user,
        )
        for sample in raw_samples
    ]
    if not samples:
        raise ValueError("Development shard has no samples")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    bridge_args = SimpleNamespace(
        query_config=args.query_config,
        qwen_model=args.qwen_model,
        stage2_checkpoint=args.stage2_checkpoint,
        stage3_checkpoint=args.stage3_checkpoint,
        modality_mi_weight=0.04,
        condition_only_router=True,
        visual_condition_router=True,
        router_warmup_fraction=0.0,
        router_noise_end_fraction=0.95,
        router_freeze_fraction=1.0,
    )
    bridge, load_report = build_bridge(
        bridge_args,
        vocabulary,
        device,
        tasks=tuple(f"frozen_task_{index}" for index in range(13)),
    )
    stage4_load = load_resized_trainable_state(bridge, args.checkpoint)
    if stage4_load["exact_tensors"] != 523 or stage4_load["other_skipped_tensors"]:
        raise ValueError(f"Stage-4 checkpoint load was not exact: {stage4_load}")
    collator = VisionLanguageCollator(vocabulary)
    batch = collator(samples).to(device)
    bridge.eval()
    with torch.no_grad():
        output = bridge(batch)
        generated = bridge.generate(batch, max_new_tokens=16)
    predictions = [str(value).strip() for value in generated]
    scored_rows = [
        {
            "sample_id": sample.stage2.sample_id,
            "dataset": payload["datasets"][index],
            "task_category": str(payload["task_ids"][index]),
            "answer_mode": args.answer_mode,
            "prediction": prediction,
            "reference": sample.answer,
            "options": [],
            "valid_letters": [],
        }
        for index, (sample, prediction) in enumerate(zip(samples, predictions))
    ]
    metrics = score_prediction_rows(scored_rows)
    metrics.pop("per_sample")
    report: dict[str, Any] = {
        "format_version": 1,
        "scope": "Stage-4 candidate Development-only Runner smoke",
        "status": "STAGE4_DEVELOPMENT_SMOKE_PASSED",
        "device": str(device),
        "cache_audit_sha256": sha256_file(args.cache_audit),
        "development_shard": {
            "path": str(args.development_shard.resolve()),
            "sha256": sha256_file(args.development_shard),
            "sample_count": len(samples),
        },
        "checkpoint": {
            "path": str(args.checkpoint.resolve()),
            "sha256": sha256_file(args.checkpoint),
        },
        "checkpoint_load": {"base": load_report, "stage4": stage4_load},
        "mean_loss": float(output["loss"].detach().float().cpu()),
        "answer_mode": args.answer_mode,
        "metrics": metrics,
        "predictions_nonempty": bool(predictions) and all(predictions),
        "predictions": predictions,
        "formal_test_forward_count": 0,
        "optimizer_steps": 0,
    }
    if not report["predictions_nonempty"] or not torch.isfinite(output["loss"]):
        raise ValueError("Development smoke produced a non-finite or empty result")
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {key: value for key, value in report.items() if key != "predictions"},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
