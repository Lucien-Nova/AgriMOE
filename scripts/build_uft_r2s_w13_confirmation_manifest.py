#!/usr/bin/env python3
"""Freeze unused Plant Train images for one W13 prototype confirmation."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from pathlib import Path

import pandas as pd
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


def normalized_text(value: object) -> str:
    text = unicodedata.normalize("NFKC", html.unescape(str(value or "")))
    text = re.sub(r"<img>.*?</img>|<image>", " ", text, flags=re.DOTALL)
    return " ".join(text.split()).strip()


def text_sha256(value: object) -> str:
    normalized = normalized_text(value).lower()
    return hashlib.sha256(normalized.encode()).hexdigest() if normalized else ""


def normalized_label(value: object) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uft-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--seed", type=int, default=2026081413)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    crop_terms = set(vocabulary.categories["crop"])
    disease_terms = set(vocabulary.categories["disease"])
    manifest = json.loads(args.uft_manifest.read_text())
    frozen = {record["question_id"]: record for record in manifest["records"]}
    frame = pd.read_parquet(
        args.plant_parquet,
        columns=["qa_id", "image_id", "crop", "disease", "question_text", "answer"],
    )
    frame["qa_id"] = frame["qa_id"].astype(str)
    frame = frame[frame["qa_id"].isin(frozen)]
    local = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    expansion = torch.load(args.expansion_cache, map_location="cpu", weights_only=False)
    consumed_hashes = set(local["partitions"]["train"]["image_sha256"])
    consumed_hashes.update(record["image_sha256"] for record in expansion["records"])
    for exclusion_path in args.exclude_manifest:
        exclusion = json.loads(exclusion_path.read_text())
        consumed_hashes.update(record["image_sha256"] for record in exclusion["records"])

    candidates = {}
    rejected_vocabulary = 0
    rejected_consumed = 0
    for row in frame.to_dict("records"):
        frozen_row = frozen[str(row["qa_id"])]
        if text_sha256(row["question_text"]) != frozen_row["question_sha256"]:
            raise ValueError(f"question drift: {row['qa_id']}")
        if text_sha256(row["answer"]) != frozen_row["answer_sha256"]:
            raise ValueError(f"answer drift: {row['qa_id']}")
        crop = normalized_label(row["crop"])
        disease = normalized_label(row["disease"])
        if crop not in crop_terms or disease not in disease_terms:
            rejected_vocabulary += 1
            continue
        image_path = Path(frozen_row["image_reference"])
        image_hash = sha256_file(image_path)
        if image_hash in consumed_hashes:
            rejected_consumed += 1
            continue
        image_id = str(row["image_id"])
        rank = hashlib.sha256(f"{args.seed}|{image_hash}".encode()).hexdigest()
        candidate = {
            "question_id": str(row["qa_id"]),
            "image_id": image_id,
            "image_path": str(image_path.resolve()),
            "image_sha256": image_hash,
            "crop": crop,
            "disease": disease,
            "selection_rank": rank,
        }
        previous = candidates.get(image_hash)
        if previous is None or (rank, candidate["question_id"]) < (
            previous["selection_rank"],
            previous["question_id"],
        ):
            candidates[image_hash] = candidate
    selected = sorted(
        candidates.values(), key=lambda record: (record["selection_rank"], record["question_id"])
    )[: args.count]
    if len(selected) != args.count:
        raise ValueError(f"only {len(selected)} unused valid images are available")
    if {record["image_sha256"] for record in selected} & consumed_hashes:
        raise ValueError("W13 confirmation overlaps a consumed image")
    output = {
        "format_version": 1,
        "scope": "W13 one-time Plant Train-only confirmation identities",
        "status": "W13_CONFIRMATION_IDENTITIES_FROZEN",
        "seed": args.seed,
        "source": {
            "uft_manifest": str(args.uft_manifest.resolve()),
            "uft_manifest_sha256": sha256_file(args.uft_manifest),
            "plant_parquet": str(args.plant_parquet.resolve()),
            "plant_parquet_sha256": sha256_file(args.plant_parquet),
            "local_cache_sha256": sha256_file(args.local_cache),
            "expansion_cache_sha256": sha256_file(args.expansion_cache),
            "exclude_manifests": [
                {"path": str(path.resolve()), "sha256": sha256_file(path)}
                for path in args.exclude_manifest
            ],
        },
        "selection": {
            "rule": "unique image SHA-256 ranked by SHA-256(seed|image_sha256)",
            "requested": args.count,
            "selected": len(selected),
            "rejected_out_of_vocabulary_rows": rejected_vocabulary,
            "rejected_consumed_rows": rejected_consumed,
            "consumed_image_sha256_count": len(consumed_hashes),
            "selected_consumed_overlap": 0,
        },
        "records": selected,
        "policy": {
            "source_partition": "PlantExpertVQA Train only",
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "selection_uses_model_outputs": False,
        },
    }
    atomic_write_json(args.output, output)
    print(
        json.dumps(
            {
                "output": str(args.output),
                "sha256": sha256_file(args.output),
                **output["selection"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
