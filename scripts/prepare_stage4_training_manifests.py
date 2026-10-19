#!/usr/bin/env python3
"""Freeze balanced Stage-4 RGB/remote-sensing train and development manifests."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from agrimoe.data import EarthVQATrainDataset, earthvqa_task_name
from agrimoe.data.formal import file_sha256, formal_text_sha256
from scripts.train_stage2_vlm_acceptance import (
    CDDM_TASK_MAP,
    PLANT_TASK_MAP,
    classify_cddm_question,
    plant_expert_task_name,
)

DATASET_BUDGETS = {
    "CDDM": {"train": 2_000, "development": 200},
    "PlantExpertVQA": {"train": 2_000, "development": 200},
    "EarthVQA": {"train": 3_000, "development": 300},
    "AgroInstruct": {"train": 12_000, "development": 1_200},
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, required=True)
    parser.add_argument("--agro-audit", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def stable_rank(value: str) -> int:
    return int.from_bytes(hashlib.sha256(value.encode()).digest()[:8], "big")


class CandidateBuckets:
    """Keep a bounded deterministic candidate pool per partition and task."""

    def __init__(self, oversample: int = 8) -> None:
        self.oversample = oversample
        self.heaps: dict[tuple[str, str], list[tuple[int, str, dict[str, Any]]]] = defaultdict(
            list
        )

    def add(self, partition: str, task: str, record: dict[str, Any], budget: int) -> None:
        rank = stable_rank(f"{partition}:{record['question_id']}")
        record["selection_rank"] = rank
        item = (-rank, record["question_id"], record)
        heap = self.heaps[(partition, task)]
        limit = budget * self.oversample
        if len(heap) < limit:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)

    def select(
        self,
        partition: str,
        task: str,
        budget: int,
        *,
        unique_images: bool,
    ) -> list[dict[str, Any]]:
        candidates = sorted(
            (item[2] for item in self.heaps[(partition, task)]),
            key=lambda record: (record["selection_rank"], record["question_id"]),
        )
        selected = []
        used_images = set()
        for record in candidates:
            image_key = record["image_key"]
            if unique_images and image_key in used_images:
                continue
            selected.append(record)
            used_images.add(image_key)
            if len(selected) == budget:
                break
        return selected


def source_record(
    *,
    question_id: str,
    image_key: str,
    question: Any,
    answer: Any,
    task: str,
    source_annotation: Path,
    image_reference: str,
) -> dict[str, Any]:
    return {
        "question_id": question_id,
        "image_key": image_key,
        "question_sha256": formal_text_sha256(question),
        "answer_sha256": formal_text_sha256(answer),
        "task": task,
        "source_annotation": str(source_annotation.resolve()),
        "image_reference": image_reference,
    }


def cddm_candidates(root: Path) -> CandidateBuckets:
    annotation = root / "Crop_Disease_train_llava/Crop_Disease_train_llava.json"
    records = json.loads(annotation.read_text())
    buckets = CandidateBuckets()
    for item in records:
        image_relative = str(item["image"]).removeprefix("/dataset/")
        image_path = root / "CDDM-images" / image_relative
        if not image_path.is_file():
            continue
        partition = item_partition(image_relative, train_fraction=0.9, development_fraction=0.05)
        if partition not in {"train", "development"}:
            continue
        conversations = item["conversations"]
        for turn in range(0, len(conversations) - 1, 2):
            question = conversations[turn]["value"]
            answer = conversations[turn + 1]["value"]
            task = CDDM_TASK_MAP[classify_cddm_question(question)]
            record = source_record(
                question_id=f"{item['id']}:{turn // 2}",
                image_key=str(image_path.resolve()),
                question=question,
                answer=answer,
                task=task,
                source_annotation=annotation,
                image_reference=str(image_path.resolve()),
            )
            buckets.add(partition, task, record, DATASET_BUDGETS["CDDM"][partition])
    return buckets


def item_partition(
    image_key: str, *, train_fraction: float, development_fraction: float
) -> str:
    bucket = int.from_bytes(hashlib.sha256(image_key.encode()).digest()[:8], "big") % 10_000
    train_end = round(train_fraction * 10_000)
    development_end = train_end + round(development_fraction * 10_000)
    if bucket < train_end:
        return "train"
    if bucket < development_end:
        return "development"
    return "reserved_internal_test"


def plant_candidates(root: Path) -> CandidateBuckets:
    buckets = CandidateBuckets()
    for source_split, partition in (("train", "train"), ("val", "development")):
        annotation = root / "data" / f"{source_split}.parquet"
        columns = [
            "qa_id",
            "image_id",
            "image_path",
            "question_text",
            "answer",
            "question_category",
        ]
        for batch in parquet.ParquetFile(annotation).iter_batches(
            batch_size=25_000, columns=columns
        ):
            for item in batch.to_pylist():
                image_path = root / item["image_path"]
                if not image_path.is_file() or not str(item["answer"] or "").strip():
                    continue
                source_task = plant_expert_task_name(item["question_category"])
                task = PLANT_TASK_MAP[source_task]
                record = source_record(
                    question_id=str(item["qa_id"]),
                    image_key=str(item["image_id"]),
                    question=item["question_text"],
                    answer=item["answer"],
                    task=task,
                    source_annotation=annotation,
                    image_reference=str(image_path.resolve()),
                )
                buckets.add(
                    partition,
                    task,
                    record,
                    DATASET_BUDGETS["PlantExpertVQA"][partition],
                )
    return buckets


def earth_candidates(root: Path) -> CandidateBuckets:
    annotation = root / "Train_QA.json"
    payload = json.loads(annotation.read_text())
    buckets = CandidateBuckets()
    for image_name, questions in payload.items():
        partition = EarthVQATrainDataset.image_partition(image_name, 0.1)
        image_path = root / "Train/images_png" / image_name
        if not image_path.is_file():
            continue
        for position, item in enumerate(questions):
            if not str(item.get("Answer", "")).strip():
                continue
            task = earthvqa_task_name(str(item.get("Type", "")))
            record = source_record(
                question_id=f"Train:{image_name}:{position}",
                image_key=image_name,
                question=item.get("Question"),
                answer=item.get("Answer"),
                task=task,
                source_annotation=annotation,
                image_reference=str(image_path.resolve()),
            )
            buckets.add(partition, task, record, DATASET_BUDGETS["EarthVQA"][partition])
    return buckets


def agro_candidates(root: Path, audit_path: Path) -> CandidateBuckets:
    annotation = root / "data.json"
    annotations = json.loads(annotation.read_text())["annotations"]
    audit_rows = parquet.read_table(audit_path).to_pylist()
    if len(annotations) != len(audit_rows):
        raise ValueError("AgroInstruct annotation/audit row counts differ")
    buckets = CandidateBuckets(oversample=2)
    for item, audit in zip(annotations, audit_rows):
        # Prefer novel images so duplicate PlantVillage sources do not dominate Stage 4.
        if not audit["eligible"] or audit["overlaps_existing_training_image"]:
            continue
        partition = item_partition(
            audit["image_sha256"], train_fraction=0.9, development_fraction=0.1
        )
        if partition == "reserved_internal_test":
            partition = "development"
        caption = str(item["caption"]).removesuffix("</s>").strip()
        record = source_record(
            question_id=f"AgroInstruct:{audit['position']}",
            image_key=audit["image_sha256"],
            question="Describe the crop, visible symptoms, and plant health in this image.",
            answer=caption,
            task="visual_description",
            source_annotation=annotation,
            image_reference=audit["archive_member"],
        )
        buckets.add(
            partition,
            "visual_description",
            record,
            DATASET_BUDGETS["AgroInstruct"][partition],
        )
    return buckets


def freeze_dataset(
    output_dir: Path,
    dataset: str,
    buckets: CandidateBuckets,
    tasks: tuple[str, ...],
    source_files: list[Path],
    *,
    unique_images: bool,
) -> list[dict[str, Any]]:
    reports = []
    for partition in ("train", "development"):
        per_task_budget = DATASET_BUDGETS[dataset][partition]
        records = []
        task_counts = {}
        for task in tasks:
            selected = buckets.select(
                partition,
                task,
                per_task_budget,
                unique_images=unique_images,
            )
            records.extend(selected)
            task_counts[task] = len(selected)
        records.sort(key=lambda item: (item["task"], item["selection_rank"], item["question_id"]))
        manifest = {
            "format_version": 1,
            "scope": "Stage-4 preregistered training/development data; no model outputs",
            "dataset": dataset,
            "partition": partition,
            "source_files": {str(path.resolve()): file_sha256(path) for path in source_files},
            "selection": "lowest stable SHA-256 rank per task bucket",
            "unique_images_within_task": unique_images,
            "task_counts": task_counts,
            "record_count": len(records),
            "records": records,
        }
        path = output_dir / f"{dataset.lower()}_{partition}.json"
        path.write_text(json.dumps(manifest, indent=2) + "\n")
        reports.append(
            {
                "dataset": dataset,
                "partition": partition,
                "manifest": str(path),
                "manifest_sha256": file_sha256(path),
                "record_count": len(records),
                "task_counts": task_counts,
            }
        )
    return reports


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Stage-4 manifest output already exists")
    args.output_dir.mkdir(parents=True)
    cddm_root = args.datasets_root / "CDDM"
    plant_root = args.datasets_root / "PlantExpertVQA"
    earth_root = args.datasets_root / "EarthVQA"
    agro_root = args.datasets_root / "AgroInstruct"
    reports = []
    reports.extend(
        freeze_dataset(
            args.output_dir,
            "CDDM",
            cddm_candidates(cddm_root),
            tuple(CDDM_TASK_MAP.values()),
            [cddm_root / "Crop_Disease_train_llava/Crop_Disease_train_llava.json"],
            unique_images=True,
        )
    )
    reports.extend(
        freeze_dataset(
            args.output_dir,
            "PlantExpertVQA",
            plant_candidates(plant_root),
            tuple(dict.fromkeys(PLANT_TASK_MAP.values())),
            [plant_root / "data/train.parquet", plant_root / "data/val.parquet"],
            unique_images=True,
        )
    )
    reports.extend(
        freeze_dataset(
            args.output_dir,
            "EarthVQA",
            earth_candidates(earth_root),
            (
                "land_cover_description",
                "land_cover_presence",
                "spatial_relation",
                "geographic_context",
            ),
            [earth_root / "Train_QA.json"],
            unique_images=False,
        )
    )
    reports.extend(
        freeze_dataset(
            args.output_dir,
            "AgroInstruct",
            agro_candidates(agro_root, args.agro_audit),
            ("visual_description",),
            [agro_root / "data.json", agro_root / "imgs.zip", args.agro_audit],
            unique_images=True,
        )
    )
    summary = {
        "format_version": 1,
        "protocol": "Stage4_三Seed正式训练预注册协议.md",
        "manifests": reports,
        "total_train_records": sum(
            report["record_count"] for report in reports if report["partition"] == "train"
        ),
        "total_development_records": sum(
            report["record_count"]
            for report in reports
            if report["partition"] == "development"
        ),
        "checks": {
            "all_manifests_nonempty": all(report["record_count"] > 0 for report in reports),
            "all_task_buckets_nonempty": all(
                all(count > 0 for count in report["task_counts"].values()) for report in reports
            ),
        },
    }
    summary["passed"] = all(summary["checks"].values())
    path = args.output_dir / "stage4_manifest_summary.json"
    path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
