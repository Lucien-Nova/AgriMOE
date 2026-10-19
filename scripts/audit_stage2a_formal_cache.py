#!/usr/bin/env python3
"""Audit the locked Stage 2A Train/Development cache before formal training."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--build-report", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def source_name(sample_id: str) -> str:
    if sample_id.startswith("cddm-"):
        return "CDDM"
    if sample_id.startswith("plant-expert-"):
        return "PlantExpertVQA"
    raise ValueError(f"unknown formal Stage 2 sample source: {sample_id}")


def ordered_ids_sha256(values: list[str]) -> str:
    digest = hashlib.sha256()
    for value in values:
        digest.update(value.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def summarize_split(samples: list[Any]) -> dict[str, Any]:
    sample_ids = [sample.stage2.sample_id for sample in samples]
    pair_ids = [str(sample.stage2.pair_id) for sample in samples]
    bucket_counts = Counter(
        (source_name(sample.stage2.sample_id), sample.stage2.semantics.task_id)
        for sample in samples
    )
    finite_visual = all(torch.isfinite(sample.stage2.visual_tokens).all() for sample in samples)
    finite_text = all(
        sample.stage2.text_embedding is not None
        and torch.isfinite(sample.stage2.text_embedding).all()
        for sample in samples
    )
    rgb_only = all((sample.stage2.modality_ids == 0).all() for sample in samples)
    nonempty_qa = all(sample.question.strip() and sample.answer.strip() for sample in samples)
    return {
        "sample_count": len(samples),
        "unique_sample_id_count": len(set(sample_ids)),
        "unique_pair_id_count": len(set(pair_ids)),
        "ordered_sample_ids_sha256": ordered_ids_sha256(sample_ids),
        "ordered_pair_ids_sha256": ordered_ids_sha256(pair_ids),
        "dataset_task_counts": {
            f"{dataset}::task_{task_id}": count
            for (dataset, task_id), count in sorted(bucket_counts.items())
        },
        "finite_visual_tokens": finite_visual,
        "finite_text_embeddings": finite_text,
        "rgb_only": rgb_only,
        "nonempty_questions_and_answers": nonempty_qa,
        "sample_ids": sample_ids,
        "pair_ids": pair_ids,
    }


def main() -> None:
    args = parse_args()
    build_report = json.loads(args.build_report.read_text())
    observed_cache_sha = sha256_file(args.cache)
    if observed_cache_sha != build_report["cache_sha256"]:
        raise ValueError("formal Stage 2 cache SHA-256 differs from its build report")
    payload = torch.load(args.cache, map_location="cpu", weights_only=False)
    train = summarize_split(payload["train"])
    development = summarize_split(payload["val"])
    train_pairs = set(train.pop("pair_ids"))
    development_pairs = set(development.pop("pair_ids"))
    train_ids = set(train.pop("sample_ids"))
    development_ids = set(development.pop("sample_ids"))
    expected_train_buckets = {key: 2_000 for key in train["dataset_task_counts"]}
    expected_development_buckets = {
        key: 200 for key in development["dataset_task_counts"]
    }
    checks = {
        "format_version_is_2": payload.get("format_version") == 2,
        "provenance_matches_build_report": payload.get("provenance")
        == build_report["input_provenance"],
        "train_count_is_24000": train["sample_count"] == 24_000,
        "development_count_is_2400": development["sample_count"] == 2_400,
        "train_sample_ids_unique": train["unique_sample_id_count"] == 24_000,
        "development_sample_ids_unique": development["unique_sample_id_count"] == 2_400,
        "train_pair_ids_unique": train["unique_pair_id_count"] == 24_000,
        "development_pair_ids_unique": development["unique_pair_id_count"] == 2_400,
        "train_development_sample_ids_disjoint": not train_ids & development_ids,
        "train_development_pair_ids_disjoint": not train_pairs & development_pairs,
        "train_buckets_balanced": train["dataset_task_counts"] == expected_train_buckets,
        "development_buckets_balanced": development["dataset_task_counts"]
        == expected_development_buckets,
        "visual_tokens_finite": train["finite_visual_tokens"]
        and development["finite_visual_tokens"],
        "text_embeddings_finite": train["finite_text_embeddings"]
        and development["finite_text_embeddings"],
        "rgb_only_as_registered": train["rgb_only"] and development["rgb_only"],
        "questions_and_answers_nonempty": train["nonempty_questions_and_answers"]
        and development["nonempty_questions_and_answers"],
    }
    report = {
        "format_version": 1,
        "scope": "pre-training audit; no sealed Test access and no model forward",
        "cache": {
            "path": str(args.cache.resolve()),
            "sha256": observed_cache_sha,
        },
        "build_report": {
            "path": str(args.build_report.resolve()),
            "sha256": sha256_file(args.build_report),
        },
        "train": train,
        "development": development,
        "cross_split_pair_overlap_count": len(train_pairs & development_pairs),
        "cross_split_sample_overlap_count": len(train_ids & development_ids),
        "checks": checks,
        "passed": all(checks.values()),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2) + "\n")
    if not report["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise RuntimeError(f"formal Stage 2 cache audit failed: {failed}")


if __name__ == "__main__":
    main()
