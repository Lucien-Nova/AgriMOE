#!/usr/bin/env python3
"""Freeze paired MSI/HSI development rehearsal for Stage-4 training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.formal import file_sha256, formal_text_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bigearthnet-cache", type=Path, required=True)
    parser.add_argument("--sickle-cache", type=Path, required=True)
    parser.add_argument("--honghu-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def modality_ids(sample: Any) -> list[int]:
    return sorted(set(int(value) for value in sample.stage2.modality_ids.tolist()))


def single_record(dataset: str, sample: Any) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "sample_id": sample.stage2.sample_id,
        "pair_id": sample.stage2.pair_id,
        "task_id": sample.stage2.semantics.task_id,
        "modality_ids": modality_ids(sample),
        "question_sha256": formal_text_sha256(sample.question),
        "answer_sha256": formal_text_sha256(sample.answer),
    }


def paired_record(dataset: str, first: Any, second: Any) -> dict[str, Any]:
    if first.question != second.question or first.answer != second.answer:
        raise ValueError(f"{dataset} paired views do not share question and answer")
    if first.stage2.pair_id != second.stage2.pair_id:
        raise ValueError(f"{dataset} paired views do not share pair_id")
    first_modalities = modality_ids(first)
    second_modalities = modality_ids(second)
    if first_modalities == second_modalities:
        raise ValueError(f"{dataset} paired views do not provide distinct modalities")
    return {
        "dataset": dataset,
        "pair_id": first.stage2.pair_id,
        "task_id": first.stage2.semantics.task_id,
        "question_sha256": formal_text_sha256(first.question),
        "answer_sha256": formal_text_sha256(first.answer),
        "views": [
            {
                "sample_id": first.stage2.sample_id,
                "modality_ids": first_modalities,
            },
            {
                "sample_id": second.stage2.sample_id,
                "modality_ids": second_modalities,
            },
        ],
    }


def paired_records(dataset: str, first: list[Any], second: list[Any]) -> list[dict[str, Any]]:
    if len(first) != len(second):
        raise ValueError(f"{dataset} paired split lengths differ")
    return [
        paired_record(dataset, first_sample, second_sample)
        for first_sample, second_sample in zip(first, second)
    ]


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("Stage-4 spectral rehearsal manifest already exists")
    bigearthnet = torch.load(args.bigearthnet_cache, map_location="cpu", weights_only=False)
    sickle = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    honghu = torch.load(args.honghu_cache, map_location="cpu", weights_only=False)
    if not sickle["audit"]["passed"] or not honghu["audit"]["passed"]:
        raise ValueError("source spectral cache audit did not pass")
    train = {
        "BigEarthNet-S2": [
            single_record("BigEarthNet-S2", sample) for sample in bigearthnet["train"]
        ],
        "SICKLE": paired_records(
            "SICKLE", sickle["train_rgb"], sickle["train_msi"]
        ),
        "WHU-Hi-HongHu": paired_records(
            "WHU-Hi-HongHu", honghu["train_rgb"], honghu["train_hsi"]
        ),
    }
    development = {
        "BigEarthNet-S2": [
            single_record("BigEarthNet-S2", sample) for sample in bigearthnet["val"]
        ],
        "SICKLE": paired_records(
            "SICKLE", sickle["calibration_rgb"], sickle["calibration_msi"]
        ),
        "WHU-Hi-HongHu": paired_records(
            "WHU-Hi-HongHu", honghu["calibration_rgb"], honghu["calibration_hsi"]
        ),
    }
    report = {
        "format_version": 1,
        "scope": "Stage-4 paired spectral rehearsal; development data only",
        "source_caches": {
            str(path): file_sha256(path)
            for path in (args.bigearthnet_cache, args.sickle_cache, args.honghu_cache)
        },
        "excluded_splits": [
            "SICKLE internal_test_rgb/internal_test_msi",
            "SICKLE sealed_official_val_rgb/sealed_official_val_msi",
            "WHU-Hi-HanChuan formal cache",
        ],
        "train": train,
        "development": development,
        "counts": {
            "train": {dataset: len(records) for dataset, records in train.items()},
            "development": {
                dataset: len(records) for dataset, records in development.items()
            },
        },
        "checks": {
            "all_train_sources_nonempty": all(train.values()),
            "all_development_sources_nonempty": all(development.values()),
            "sickle_test_splits_excluded": True,
            "hanchuan_formal_excluded": True,
        },
    }
    report["passed"] = all(report["checks"].values())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    summary = {
        "counts": report["counts"],
        "checks": report["checks"],
        "passed": report["passed"],
    }
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
