#!/usr/bin/env python3
"""Encode frozen R4 manifests into reusable Stage 2 visual-language tensors."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import PlantExpertVQADataset
from agrimoe.data.stage4_cache import sha256_file

try:
    from scripts.train_stage2_vlm_acceptance import (
        TASK_TO_ID,
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
    )
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import (
        TASK_TO_ID,
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant-root", type=Path, required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--train-manifest-sha256", required=True)
    parser.add_argument("--calibration-manifest", type=Path, required=True)
    parser.add_argument("--calibration-manifest-sha256", required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--train-per-task", type=int, default=4_000)
    parser.add_argument("--calibration-per-task", type=int, default=1_000)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def checked_sha(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(path)
    observed = sha256_file(path)
    if observed != expected:
        raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    return observed


def selected_manifest_records(path: Path, per_task: int) -> list[dict[str, Any]]:
    """Keep the locked stable order while supporting a strict-prefix smoke cache."""

    payload = json.loads(path.read_text())
    if payload.get("namespace") != "stage3-r4-independent-v1":
        raise ValueError(f"unexpected R4 manifest namespace: {path}")
    records = payload.get("records", [])
    if payload.get("record_count") != len(records):
        raise ValueError(f"invalid manifest count: {path}")
    selected = []
    task_counts: dict[str, int] = {}
    for record in records:
        task = record["unified_task"]
        count = task_counts.get(task, 0)
        if count >= per_task:
            continue
        selected.append(record)
        task_counts[task] = count + 1
    if set(task_counts) != set(TASK_TO_ID) or any(
        count != per_task for count in task_counts.values()
    ):
        raise ValueError(f"manifest cannot provide {per_task} samples per task: {path}")
    return selected


def load_source_samples(
    dataset: PlantExpertVQADataset, records: list[dict[str, Any]]
) -> list[Any]:
    """Join metadata-only records to official QA rows and decode only selected images."""

    index_by_question = {
        str(record["qa_id"]): index for index, record in enumerate(dataset.records)
    }
    samples = []
    for manifest_record in records:
        question_id = manifest_record["question_id"]
        try:
            sample = dataset[index_by_question[question_id]]
        except KeyError as error:
            raise ValueError(f"manifest QA is absent from official Train: {question_id}") from error
        # The formal registry fingerprints normalized lowercase question text.
        question_sha = hashlib.sha256(sample.question.lower().encode()).hexdigest()
        if question_sha != manifest_record["question_sha256"]:
            raise ValueError(f"question content drift for QA {question_id}")
        observed_path = str(Path(sample.image.metadata["image_path"]).resolve())
        if observed_path != str(Path(manifest_record["image_path"]).resolve()):
            raise ValueError(f"image path drift for QA {question_id}")
        task = manifest_record["unified_task"]
        samples.append(
            replace(
                sample,
                semantics=replace(
                    sample.semantics,
                    task_id=TASK_TO_ID[task],
                    task_description=task.replace("_", " "),
                ),
            )
        )
    return samples


def main() -> None:
    args = parse_args()
    if min(args.train_per_task, args.calibration_per_task) <= 0:
        raise ValueError("R4 cache quotas must be positive")
    if args.output_cache.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite an R4 cache or report")
    train_manifest_sha = checked_sha(
        args.train_manifest, args.train_manifest_sha256, "Train manifest"
    )
    calibration_manifest_sha = checked_sha(
        args.calibration_manifest,
        args.calibration_manifest_sha256,
        "Calibration manifest",
    )
    stage1_sha = checked_sha(
        args.stage1_checkpoint, args.stage1_checkpoint_sha256, "Stage 1 checkpoint"
    )
    dofa_sha = checked_sha(
        args.dofa_checkpoint, args.dofa_checkpoint_sha256, "DOFA checkpoint"
    )
    train_records = selected_manifest_records(args.train_manifest, args.train_per_task)
    calibration_records = selected_manifest_records(
        args.calibration_manifest, args.calibration_per_task
    )
    train_hashes = {record["image_sha256"] for record in train_records}
    calibration_hashes = {
        record["image_sha256"] for record in calibration_records
    }
    if train_hashes & calibration_hashes:
        raise ValueError("R4 cache inputs contain Train/Calibration image overlap")

    dataset = PlantExpertVQADataset(args.plant_root, "train", require_images=False)
    train_sources = load_source_samples(dataset, train_records)
    calibration_sources = load_source_samples(dataset, calibration_records)
    all_sources = train_sources + calibration_sources
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R4 cache preparation requires CUDA")

    question_embeddings = encode_qwen_questions(
        [sample.question for sample in all_sources], args.qwen_model, device
    )
    visual_tokenizer = build_visual_tokenizer(args, device)
    train = encode_samples(
        train_sources,
        visual_tokenizer,
        question_embeddings[: len(train_sources)],
        device,
    )
    calibration = encode_samples(
        calibration_sources,
        visual_tokenizer,
        question_embeddings[len(train_sources) :],
        device,
    )
    del visual_tokenizer, question_embeddings, all_sources, train_sources
    del calibration_sources, dataset
    gc.collect()
    torch.cuda.empty_cache()

    provenance = {
        "format_version": 1,
        "namespace": "stage3-r4-independent-v1",
        "train_manifest": {
            "path": str(args.train_manifest.resolve()),
            "sha256": train_manifest_sha,
        },
        "calibration_manifest": {
            "path": str(args.calibration_manifest.resolve()),
            "sha256": calibration_manifest_sha,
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
        "train_per_task": args.train_per_task,
        "calibration_per_task": args.calibration_per_task,
    }
    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "format_version": 1,
            "provenance": provenance,
            "train": train,
            "calibration": calibration,
        },
        args.output_cache,
    )
    cache_sha = sha256_file(args.output_cache)
    report = {
        "format_version": 1,
        "stage": "Stage3-R4 independent visual-language cache",
        "cache_path": str(args.output_cache.resolve()),
        "cache_sha256": cache_sha,
        "train_sample_count": len(train),
        "calibration_sample_count": len(calibration),
        "train_unique_pair_count": len(
            {sample.stage2.pair_id for sample in train}
        ),
        "calibration_unique_pair_count": len(
            {sample.stage2.pair_id for sample in calibration}
        ),
        "pair_overlap_count": len(
            {sample.stage2.pair_id for sample in train}
            & {sample.stage2.pair_id for sample in calibration}
        ),
        "provenance": provenance,
        "model_forward_count": len(train) + len(calibration),
        "retained_or_sealed_test_forward_count": 0,
        "holdout_model_forward_count": 0,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
