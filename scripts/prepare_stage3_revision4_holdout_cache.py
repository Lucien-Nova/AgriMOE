#!/usr/bin/env python3
"""Build the one authorized R4 Independent-Holdout tensor cache."""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from agrimoe.data import PlantExpertVQADataset
from agrimoe.data.stage4_cache import sha256_file

try:
    from scripts.prepare_stage3_r4_vlm_cache import (
        checked_sha,
        load_source_samples,
        selected_manifest_records,
    )
    from scripts.train_stage2_vlm_acceptance import (
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
    )
except ModuleNotFoundError:
    from prepare_stage3_r4_vlm_cache import (
        checked_sha,
        load_source_samples,
        selected_manifest_records,
    )
    from train_stage2_vlm_acceptance import (
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration-freeze", type=Path, required=True)
    parser.add_argument("--calibration-freeze-sha256", required=True)
    parser.add_argument("--plant-root", type=Path, required=True)
    parser.add_argument("--holdout-manifest", type=Path, required=True)
    parser.add_argument("--holdout-manifest-sha256", required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--holdout-per-task", type=int, default=1_000)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.holdout_per_task <= 0:
        raise ValueError("Holdout quota must be positive")
    if args.output_cache.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite the one-time Holdout cache")
    freeze_sha = checked_sha(
        args.calibration_freeze,
        args.calibration_freeze_sha256,
        "Calibration freeze",
    )
    freeze = json.loads(args.calibration_freeze.read_text())
    if (
        freeze.get("decision") != "CALIBRATION_PASS_CANDIDATES_FROZEN"
        or freeze.get("holdout_access_authorized") is not True
    ):
        raise ValueError("Calibration freeze does not authorize Holdout access")
    holdout_sha = checked_sha(
        args.holdout_manifest,
        args.holdout_manifest_sha256,
        "Holdout manifest",
    )
    stage1_sha = checked_sha(
        args.stage1_checkpoint, args.stage1_checkpoint_sha256, "Stage 1 checkpoint"
    )
    dofa_sha = checked_sha(
        args.dofa_checkpoint, args.dofa_checkpoint_sha256, "DOFA checkpoint"
    )
    records = selected_manifest_records(args.holdout_manifest, args.holdout_per_task)
    if len({record["image_sha256"] for record in records}) != len(records):
        raise ValueError("Holdout cache requires one unique image per QA")

    dataset = PlantExpertVQADataset(args.plant_root, "train", require_images=False)
    sources = load_source_samples(dataset, records)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R4 Holdout cache preparation requires CUDA")
    question_embeddings = encode_qwen_questions(
        [sample.question for sample in sources], args.qwen_model, device
    )
    visual_tokenizer = build_visual_tokenizer(args, device)
    holdout = encode_samples(
        sources, visual_tokenizer, question_embeddings, device
    )
    del visual_tokenizer, question_embeddings, sources, dataset
    gc.collect()
    torch.cuda.empty_cache()

    provenance = {
        "format_version": 1,
        "namespace": "stage3-r4-independent-v1",
        "calibration_freeze": {
            "path": str(args.calibration_freeze.resolve()),
            "sha256": freeze_sha,
        },
        "holdout_manifest": {
            "path": str(args.holdout_manifest.resolve()),
            "sha256": holdout_sha,
        },
        "stage1_checkpoint": {
            "path": str(args.stage1_checkpoint.resolve()),
            "sha256": stage1_sha,
        },
        "dofa_checkpoint": {
            "path": str(args.dofa_checkpoint.resolve()),
            "sha256": dofa_sha,
        },
        "qwen_model": str(args.qwen_model.resolve()),
        "holdout_per_task": args.holdout_per_task,
    }
    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"format_version": 1, "provenance": provenance, "holdout": holdout},
        args.output_cache,
    )
    cache_sha = sha256_file(args.output_cache)
    report = {
        "format_version": 1,
        "stage": "Stage3-R4 one-time Independent-Holdout cache",
        "cache_path": str(args.output_cache.resolve()),
        "cache_sha256": cache_sha,
        "holdout_sample_count": len(holdout),
        "holdout_unique_pair_count": len(
            {sample.stage2.pair_id for sample in holdout}
        ),
        "provenance": provenance,
        "holdout_feature_forward_count": len(holdout),
        "development_forward_count": 0,
        "retained_or_sealed_test_forward_count": 0,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
