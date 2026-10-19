#!/usr/bin/env python3
"""Assemble leakage-safe UFT U0/U1 samples from audited cache families."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import torch

from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file


QUOTAS = {
    "CDDM": 4800,
    "PlantExpertVQA": 4800,
    "AgroInstruct": 4800,
    "Agriculture-Vision": 3600,
    "BigEarthNet-S2": 2400,
    "SICKLE": 2400,
    "WHU-Hi": 1200,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage4-cache-dir", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--family-cache-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def stable_rank(sample_id: str) -> str:
    return hashlib.sha256(f"uft-cached-training-v1:{sample_id}".encode()).hexdigest()


def allowed_question_ids(audit_dir: Path) -> dict[str, set[str]]:
    files = {
        "CDDM": "uft_cddm_train.json",
        "PlantExpertVQA": "uft_plantexpertvqa_train.json",
        "AgroInstruct": "uft_agroinstruct_train.json",
    }
    return {
        dataset: {
            str(record["question_id"])
            for record in json.loads((audit_dir / name).read_text())["records"]
        }
        for dataset, name in files.items()
    }


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("refusing to overwrite assembled UFT cache")
    allowed = allowed_question_ids(args.audit_dir)
    rgb_candidates = defaultdict(list)
    shard_paths = sorted((args.stage4_cache_dir / "encoded/visual").glob("train-*.pt"))
    for shard_index, path in enumerate(shard_paths, start=1):
        payload = torch.load(path, map_location="cpu", weights_only=False)
        for question_id, dataset, sample in zip(
            payload["question_ids"], payload["datasets"], payload["samples"]
        ):
            if dataset in allowed and question_id in allowed[dataset]:
                rgb_candidates[dataset].append(sample)
        if shard_index % 32 == 0:
            print(f"scanned Stage-4 visual shards: {shard_index}/{len(shard_paths)}", flush=True)

    groups = {}
    for dataset in ("CDDM", "PlantExpertVQA", "AgroInstruct"):
        candidates = rgb_candidates[dataset]
        selected = sorted(candidates, key=lambda sample: stable_rank(sample.stage2.sample_id))[
            : QUOTAS[dataset]
        ]
        if len(selected) != QUOTAS[dataset]:
            raise ValueError(f"insufficient audited cached samples for {dataset}: {len(selected)}")
        groups[dataset] = selected

    family_files = {
        "agvision": args.family_cache_dir / "agvision.pt",
        "bigearthnet": args.family_cache_dir / "bigearthnet.pt",
        "sickle_whu": args.family_cache_dir / "sickle_whu.pt",
    }
    family_payloads = {
        name: torch.load(path, map_location="cpu", weights_only=False)
        for name, path in family_files.items()
    }
    groups["Agriculture-Vision"] = family_payloads["agvision"]["samples"]
    groups["BigEarthNet-S2"] = family_payloads["bigearthnet"]["samples"]
    spectral = family_payloads["sickle_whu"]["samples"]
    groups["SICKLE"] = [sample for sample in spectral if sample.stage2.sample_id.startswith("uft-sickle:")]
    groups["WHU-Hi"] = [sample for sample in spectral if sample.stage2.sample_id.startswith("uft-whu:")]
    if any(not samples for samples in groups.values()):
        raise ValueError("one UFT dataset group is empty")

    payload = {
        "format_version": 1,
        "scope": "UFT U0/U1 frozen-DOFA cached training",
        "epoch_quotas": QUOTAS,
        "groups": groups,
        "source_cache_sha256": {
            name: sha256_file(path) for name, path in family_files.items()
        },
    }
    atomic_torch_save(args.output, payload)
    report = {
        "format_version": 1,
        "cache": str(args.output.resolve()),
        "cache_sha256": sha256_file(args.output),
        "unique_sample_counts": {dataset: len(samples) for dataset, samples in groups.items()},
        "epoch_quotas": QUOTAS,
        "samples_per_epoch": sum(QUOTAS.values()),
        "passed": set(groups) == set(QUOTAS) and sum(QUOTAS.values()) == 24_000,
    }
    atomic_write_json(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
