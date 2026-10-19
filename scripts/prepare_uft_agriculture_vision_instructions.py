#!/usr/bin/env python3
"""Build deterministic Agriculture-Vision UFT instructions from official masks."""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


CLASSES = (
    "double_plant",
    "drydown",
    "endrow",
    "nutrient_deficiency",
    "planter_skip",
    "storm_damage",
    "water",
    "waterway",
    "weed_cluster",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--exclusions", type=Path, required=True)
    parser.add_argument("--output-jsonl", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=16)
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(" ".join(text.split()).lower().encode("utf-8")).hexdigest()


def region_name(mask: np.ndarray) -> str:
    rows, columns = np.nonzero(mask)
    if len(rows) == 0:
        return "none"
    vertical = "upper" if rows.mean() < mask.shape[0] / 3 else "lower" if rows.mean() > 2 * mask.shape[0] / 3 else "middle"
    horizontal = "left" if columns.mean() < mask.shape[1] / 3 else "right" if columns.mean() > 2 * mask.shape[1] / 3 else "center"
    return f"{vertical}-{horizontal}"


def area_bin(fraction: float) -> str:
    if fraction == 0:
        return "none"
    if fraction < 0.01:
        return "trace"
    if fraction < 0.05:
        return "small"
    if fraction < 0.20:
        return "moderate"
    return "large"


def task_record(
    sample_id: str,
    image_path: Path,
    nir_path: Path,
    task: str,
    question: str,
    answer: str,
) -> dict[str, Any]:
    return {
        "sample_id": f"agriculture-vision:{sample_id}:{task}",
        "group_id": f"agriculture-vision:{sample_id}",
        "source_sample_id": sample_id,
        "dataset": "Agriculture-Vision",
        "official_split": "train",
        "task": task,
        "rgb_path": str(image_path.resolve()),
        "nir_path": str(nir_path.resolve()),
        "question": question,
        "answer": answer,
        "question_sha256": text_sha256(question),
        "answer_sha256": text_sha256(answer),
    }


def build_identity_records(arguments: tuple[str, str]) -> tuple[dict[str, Any], ...]:
    """Build four deterministic records; designed for ordered process-pool mapping."""

    root_text, sample_id = arguments
    dataset_root = Path(root_text)
    rgb_path = dataset_root / "train/images/rgb" / f"{sample_id}.jpg"
    nir_path = dataset_root / "train/images/nir" / f"{sample_id}.jpg"
    if not rgb_path.is_file() or not nir_path.is_file():
        raise FileNotFoundError(f"missing RGB/NIR pair for {sample_id}")
    masks = {}
    fractions = {}
    for class_name in CLASSES:
        mask_path = dataset_root / "train/labels" / class_name / f"{sample_id}.png"
        with Image.open(mask_path) as image:
            mask = np.asarray(image.convert("L"), dtype=np.uint8) > 0
        masks[class_name] = mask
        fractions[class_name] = float(mask.mean())
    present = [class_name for class_name in CLASSES if fractions[class_name] > 0]
    joined = ", ".join(present) if present else "none"
    union = (
        np.logical_or.reduce([masks[class_name] for class_name in present])
        if present
        else np.zeros_like(next(iter(masks.values())))
    )
    return (
        task_record(
            sample_id,
            rgb_path,
            nir_path,
            "anomaly_presence",
            "Does this field tile contain any annotated agricultural anomaly?",
            "yes" if present else "no",
        ),
        task_record(
            sample_id,
            rgb_path,
            nir_path,
            "anomaly_multilabel_identification",
            "Which annotated agricultural anomaly types are present in this field tile?",
            joined,
        ),
        task_record(
            sample_id,
            rgb_path,
            nir_path,
            "anomaly_region_description",
            "Where is the annotated anomaly primarily located in this field tile?",
            region_name(union),
        ),
        task_record(
            sample_id,
            rgb_path,
            nir_path,
            "anomaly_area_bin",
            "What approximate area category is covered by annotated anomalies?",
            area_bin(float(union.mean())),
        ),
    )


def main() -> None:
    args = parse_args()
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if args.output_jsonl.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite Agriculture-Vision UFT instructions")
    exclusions = json.loads(args.exclusions.read_text())
    excluded_ids = {str(item["sample_id"]) for item in exclusions}
    manifest_ids = [
        line.strip()
        for line in (args.dataset_root / "manifests/train.txt").read_text().splitlines()
        if line.strip()
    ]
    selected_ids = [sample_id for sample_id in manifest_ids if sample_id not in excluded_ids]

    record_count = 0
    task_counts = {task: 0 for task in (
        "anomaly_presence",
        "anomaly_multilabel_identification",
        "anomaly_region_description",
        "anomaly_area_bin",
    )}
    arguments = ((str(args.dataset_root), sample_id) for sample_id in selected_ids)
    with args.output_jsonl.open("w") as output, concurrent.futures.ProcessPoolExecutor(
        max_workers=args.workers
    ) as executor:
        # executor.map preserves input order, so the manifest hash is independent of timing.
        for position, records in enumerate(
            executor.map(build_identity_records, arguments, chunksize=32), start=1
        ):
            for record in records:
                output.write(json.dumps(record, ensure_ascii=False) + "\n")
                record_count += 1
                task_counts[record["task"]] += 1
            if position % 5_000 == 0:
                print(f"processed Agriculture-Vision tiles: {position}", flush=True)

    report = {
        "format_version": 1,
        "scope": "deterministic UFT instructions from official Agriculture-Vision masks",
        "dataset_root": str(args.dataset_root.resolve()),
        "source_train_identity_count": len(manifest_ids),
        "excluded_identity_count": len(excluded_ids),
        "selected_identity_count": len(selected_ids),
        "record_count": record_count,
        "task_counts": task_counts,
        "records_per_identity": 4,
        "output_jsonl": str(args.output_jsonl.resolve()),
        "output_jsonl_sha256": sha256_file(args.output_jsonl),
        "model_generated_label_count": 0,
        "passed": len(selected_ids) == 56_285 and record_count == len(selected_ids) * 4,
    }
    args.output_report.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
