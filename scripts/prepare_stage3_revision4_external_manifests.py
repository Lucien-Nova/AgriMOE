#!/usr/bin/env python3
"""Freeze leakage-safe EarthVQA and AgroInstruct external R4 manifests."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from agrimoe.data import earthvqa_task_name
from agrimoe.data.stage4_cache import sha256_file

EARTH_NAMESPACE = "stage3-r3-earth-gate-v1"
AGRO_NAMESPACE = "stage3-r3-agro-caption-gate-v1"
EARTH_TASK_MAP = {
    "land_cover_description": {"r4_task_id": 0, "r4_task": "visual_description"},
    "land_cover_presence": {"r4_task_id": 2, "r4_task": "health_assessment"},
    "spatial_relation": {"r4_task_id": 5, "r4_task": "diagnostic_reasoning"},
    "geographic_context": {"r4_task_id": 5, "r4_task": "diagnostic_reasoning"},
}
AGRO_QUESTION = "Describe the crop, visible symptoms, and plant health in this image."


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout-aggregate", type=Path, required=True)
    parser.add_argument("--holdout-aggregate-sha256", required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--earth-root", type=Path, required=True)
    parser.add_argument("--agro-root", type=Path, required=True)
    parser.add_argument("--agro-audit", type=Path, required=True)
    parser.add_argument("--agro-audit-sha256", required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--registry-sha256", required=True)
    parser.add_argument("--earth-images", type=int, default=300)
    parser.add_argument("--agro-images", type=int, default=1_200)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def normalized_text(value: Any) -> str:
    """Normalize frozen text while preserving numeric zero answers."""

    raw = "" if value is None else str(value)
    text = unicodedata.normalize("NFKC", html.unescape(raw)).lower()
    text = re.sub(r"<img>.*?</img>|<image>", " ", text, flags=re.DOTALL)
    return " ".join(text.split())


def text_sha256(value: Any) -> str:
    text = normalized_text(value)
    return hashlib.sha256(text.encode()).hexdigest() if text else ""


def stable_rank(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()


def verify_authorization(path: Path, expected_sha256: str) -> dict[str, Any]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("R4 Holdout aggregate SHA-256 mismatch")
    report = json.loads(path.read_text())
    if (
        report.get("decision") != "INTERNAL_PASS"
        or report.get("external_gate_authorized") is not True
    ):
        raise ValueError("R4 Holdout report does not authorize external gates")
    for raw_path, digest in report["evidence"].items():
        evidence = Path(raw_path)
        if not evidence.is_file() or sha256_file(evidence) != digest:
            raise ValueError(f"R4 Holdout evidence drift: {evidence}")
    return report


def registry_context(path: Path) -> tuple[dict[str, str], set[str]]:
    columns = ["dataset", "split", "image_path", "image_sha256"]
    table = parquet.read_table(path, columns=columns)
    earth_hashes: dict[str, set[str]] = defaultdict(set)
    forbidden_hashes: set[str] = set()
    for row in table.to_pylist():
        digest = str(row["image_sha256"] or "")
        if not digest:
            continue
        if row["dataset"] == "EarthVQA" and row["split"] == "train":
            earth_hashes[Path(row["image_path"]).name].add(digest)
        else:
            # Exclude every other source/split, including retained EarthVQA Val/Test.
            forbidden_hashes.add(digest)
    ambiguous = [name for name, values in earth_hashes.items() if len(values) != 1]
    if ambiguous:
        raise ValueError(f"EarthVQA registry has ambiguous image hashes: {ambiguous[:3]}")
    return {name: next(iter(values)) for name, values in earth_hashes.items()}, forbidden_hashes


def build_earth_manifest(
    root: Path,
    image_hashes: dict[str, str],
    forbidden_hashes: set[str],
    image_budget: int,
) -> dict[str, Any]:
    annotation = root / "Train_QA.json"
    payload = json.loads(annotation.read_text())
    candidates = []
    for image_name, questions in payload.items():
        image_path = root / "Train/images_png" / image_name
        digest = image_hashes.get(image_name)
        if not image_path.is_file() or not digest or digest in forbidden_hashes:
            continue
        if not questions:
            continue
        if any(
            not normalized_text(row.get("Question"))
            or not normalized_text(row.get("Answer"))
            for row in questions
        ):
            raise ValueError(f"EarthVQA selected pool contains empty QA: {image_name}")
        candidates.append(
            (stable_rank(EARTH_NAMESPACE, digest), image_name, digest, image_path)
        )
    candidates.sort()
    if len(candidates) < image_budget:
        raise ValueError("EarthVQA cannot satisfy the external image budget")
    selected = candidates[:image_budget]

    records = []
    native_counts: Counter[str] = Counter()
    mapped_counts: Counter[str] = Counter()
    for image_rank, image_name, digest, image_path in selected:
        if sha256_file(image_path) != digest:
            raise ValueError(f"EarthVQA image content drift: {image_name}")
        for position, row in enumerate(payload[image_name]):
            task = earthvqa_task_name(str(row.get("Type", "")))
            mapping = EARTH_TASK_MAP[task]
            question = row.get("Question")
            answer = row.get("Answer")
            records.append(
                {
                    "question_id": f"Train:{image_name}:{position}",
                    "image_name": image_name,
                    "image_path": str(image_path.resolve()),
                    "image_sha256": digest,
                    "question_sha256": text_sha256(question),
                    "answer_sha256": text_sha256(answer),
                    "native_task": task,
                    **mapping,
                    "image_selection_rank": image_rank,
                }
            )
            native_counts[task] += 1
            mapped_counts[mapping["r4_task"]] += 1
    records.sort(
        key=lambda record: (
            tuple(EARTH_TASK_MAP).index(record["native_task"]),
            record["image_selection_rank"],
            record["question_id"],
        )
    )
    return {
        "format_version": 1,
        "scope": "Stage3-R4 one-time EarthVQA Train external gate; no model outputs",
        "dataset": "EarthVQA",
        "official_split": "Train",
        "namespace": EARTH_NAMESPACE,
        "selection": "lowest stable SHA-256 image rank; all QA per selected image",
        "selected_image_count": len(selected),
        "record_count": len(records),
        "native_task_counts": dict(sorted(native_counts.items())),
        "mapped_task_counts": dict(sorted(mapped_counts.items())),
        "task_mapping": EARTH_TASK_MAP,
        "unique_image_sha256_count": len({record["image_sha256"] for record in records}),
        "records": records,
    }


def build_agro_manifest(
    root: Path, audit_path: Path, image_budget: int, earth_hashes: set[str]
) -> dict[str, Any]:
    annotations_path = root / "data.json"
    annotations = json.loads(annotations_path.read_text())["annotations"]
    audit_rows = parquet.read_table(audit_path).to_pylist()
    if len(annotations) != len(audit_rows):
        raise ValueError("AgroInstruct audit and annotations have different lengths")
    per_image: dict[str, tuple[str, int, dict[str, Any], str]] = {}
    for position, (item, audit) in enumerate(zip(annotations, audit_rows)):
        if (
            not audit["eligible"]
            or audit["overlaps_existing_training_image"]
            or audit["overlaps_formal_image"]
            or audit["overlaps_formal_text"]
            or audit["image_sha256"] in earth_hashes
        ):
            continue
        caption = str(item.get("caption", "")).removesuffix("</s>").strip()
        if not caption or text_sha256(caption) != audit["caption_sha256"]:
            raise ValueError(f"AgroInstruct caption drift at position {position}")
        digest = str(audit["image_sha256"])
        caption_rank = stable_rank(AGRO_NAMESPACE, digest, str(position))
        candidate = (caption_rank, position, audit, caption)
        if digest not in per_image or candidate[0] < per_image[digest][0]:
            per_image[digest] = candidate
    ranked = sorted(
        (
            stable_rank(AGRO_NAMESPACE, digest),
            digest,
            candidate,
        )
        for digest, candidate in per_image.items()
    )
    if len(ranked) < image_budget:
        raise ValueError("AgroInstruct cannot satisfy the external unique-image budget")
    records = []
    for image_rank, digest, (_, position, audit, caption) in ranked[:image_budget]:
        records.append(
            {
                "question_id": f"AgroInstruct:{position}",
                "position": position,
                "archive_member": audit["archive_member"],
                "image_sha256": digest,
                "question_sha256": text_sha256(AGRO_QUESTION),
                "answer_sha256": text_sha256(caption),
                "native_task": "visual_description",
                "r4_task_id": 0,
                "r4_task": "visual_description",
                "image_selection_rank": image_rank,
            }
        )
    return {
        "format_version": 1,
        "scope": "Stage3-R4 one-time AgroInstruct external gate; no model outputs",
        "dataset": "AgroInstruct",
        "namespace": AGRO_NAMESPACE,
        "selection": "lowest stable unique-image SHA-256 rank after leakage audit",
        "fixed_question": AGRO_QUESTION,
        "selected_image_count": len(records),
        "record_count": len(records),
        "native_task_counts": {"visual_description": len(records)},
        "mapped_task_counts": {"visual_description": len(records)},
        "unique_image_sha256_count": len({record["image_sha256"] for record in records}),
        "records": records,
    }


def main() -> None:
    args = parse_args()
    if min(args.earth_images, args.agro_images) <= 0:
        raise ValueError("external image budgets must be positive")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite external manifests: {args.output_dir}")
    verify_authorization(args.holdout_aggregate, args.holdout_aggregate_sha256)
    if sha256_file(args.registry) != args.registry_sha256:
        raise ValueError("formal registry SHA-256 mismatch")
    if sha256_file(args.agro_audit) != args.agro_audit_sha256:
        raise ValueError("AgroInstruct audit SHA-256 mismatch")

    earth_hashes, forbidden_hashes = registry_context(args.registry)
    earth = build_earth_manifest(
        args.earth_root, earth_hashes, forbidden_hashes, args.earth_images
    )
    agro = build_agro_manifest(
        args.agro_root,
        args.agro_audit,
        args.agro_images,
        {record["image_sha256"] for record in earth["records"]},
    )
    earth_images = {record["image_sha256"] for record in earth["records"]}
    agro_images = {record["image_sha256"] for record in agro["records"]}
    if earth_images & agro_images:
        raise ValueError("EarthVQA and AgroInstruct external manifests overlap")

    args.output_dir.mkdir(parents=True, exist_ok=False)
    earth_path = args.output_dir / "earthvqa_train_300_images_all_qa.json"
    agro_path = args.output_dir / "agroinstruct_1200_images.json"
    earth_path.write_text(json.dumps(earth, indent=2) + "\n")
    agro_path.write_text(json.dumps(agro, indent=2) + "\n")
    lock = {
        "format_version": 1,
        "stage": "Stage3-R4 external semantic gate manifest lock",
        "model_forward_count": 0,
        "holdout_authorization": {
            "path": str(args.holdout_aggregate.resolve()),
            "sha256": args.holdout_aggregate_sha256,
        },
        "protocol": {
            "path": str(args.protocol.resolve()),
            "sha256": sha256_file(args.protocol),
        },
        "sources": {
            "earth_annotations": {
                "path": str((args.earth_root / "Train_QA.json").resolve()),
                "sha256": sha256_file(args.earth_root / "Train_QA.json"),
            },
            "agro_annotations": {
                "path": str((args.agro_root / "data.json").resolve()),
                "sha256": sha256_file(args.agro_root / "data.json"),
            },
            "agro_images_zip": {
                "path": str((args.agro_root / "imgs.zip").resolve()),
                "sha256": sha256_file(args.agro_root / "imgs.zip"),
            },
            "agro_audit": {
                "path": str(args.agro_audit.resolve()),
                "sha256": args.agro_audit_sha256,
            },
            "formal_registry": {
                "path": str(args.registry.resolve()),
                "sha256": args.registry_sha256,
            },
        },
        "manifests": {
            "EarthVQA": {
                "path": str(earth_path.resolve()),
                "sha256": sha256_file(earth_path),
                "selected_image_count": earth["selected_image_count"],
                "record_count": earth["record_count"],
            },
            "AgroInstruct": {
                "path": str(agro_path.resolve()),
                "sha256": sha256_file(agro_path),
                "selected_image_count": agro["selected_image_count"],
                "record_count": agro["record_count"],
            },
        },
        "checks": {
            "earth_image_budget_exact": earth["selected_image_count"]
            == args.earth_images,
            "agro_image_budget_exact": agro["selected_image_count"]
            == args.agro_images,
            "earth_all_qa_nonempty": all(
                record["question_sha256"] and record["answer_sha256"]
                for record in earth["records"]
            ),
            "agro_all_caption_nonempty": all(
                record["answer_sha256"] for record in agro["records"]
            ),
            "cross_dataset_image_overlap_zero": not earth_images & agro_images,
            "retained_or_sealed_test_forward_count_zero": True,
        },
    }
    lock["passed"] = all(lock["checks"].values())
    lock_path = args.output_dir / "manifest_lock.json"
    lock_path.write_text(json.dumps(lock, indent=2) + "\n")
    print(json.dumps(lock, indent=2))
    if not lock["passed"]:
        raise RuntimeError("R4 external manifest lock failed")


if __name__ == "__main__":
    main()
