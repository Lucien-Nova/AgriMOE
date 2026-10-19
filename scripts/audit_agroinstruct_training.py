#!/usr/bin/env python3
"""Audit AgroInstruct image/caption overlap before Stage-4 training admission."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as parquet

from agrimoe.data.formal import file_sha256, formal_text_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--images-zip", type=Path, required=True)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-parquet", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def registry_hash_sets(path: Path) -> dict[str, set[str]]:
    image_hashes = defaultdict(set)
    formal_text_hashes = set()
    columns = ["role", "image_sha256", "question_sha256", "answer_sha256"]
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=50_000, columns=columns):
        for row in batch.to_pylist():
            role = row["role"]
            if row["image_sha256"]:
                image_hashes[role].add(row["image_sha256"])
            if role in {"fixed_test_candidate", "independent_test_candidate"}:
                formal_text_hashes.update(
                    digest
                    for digest in (row["question_sha256"], row["answer_sha256"])
                    if digest
                )
    return {
        "training_images": set().union(
            *(image_hashes[role] for role in ("training", "development", "consumed_test"))
        ),
        "formal_images": set().union(
            *(image_hashes[role] for role in ("fixed_test_candidate", "independent_test_candidate"))
        ),
        "formal_text": formal_text_hashes,
    }


def main() -> None:
    args = parse_args()
    if args.output_parquet.exists() or args.output_report.exists():
        raise FileExistsError("AgroInstruct audit outputs already exist")
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_report.with_suffix(args.output_report.suffix + ".lock")
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(descriptor)
    except FileExistsError as error:
        raise RuntimeError(f"another AgroInstruct audit holds {lock_path}") from error
    try:
        annotations = json.loads(args.annotations.read_text())["annotations"]
        reference = registry_hash_sets(args.registry)
        rows = []
        with zipfile.ZipFile(args.images_zip) as archive:
            members = {
                Path(info.filename).stem: info
                for info in archive.infolist()
                if not info.is_dir()
                and info.filename.startswith("imgs/")
                and not Path(info.filename).name.startswith("._")
            }
            for position, item in enumerate(annotations):
                image_id = str(item["image_id"])
                info = members.get(image_id)
                if info is None:
                    rows.append(
                        {
                            "position": position,
                            "image_id": image_id,
                            "archive_member": "",
                            "image_sha256": "",
                            "image_size_bytes": 0,
                            "caption_sha256": formal_text_sha256(item.get("caption")),
                            "missing_image": True,
                            "overlaps_existing_training_image": False,
                            "overlaps_formal_image": False,
                            "overlaps_formal_text": False,
                            "eligible": False,
                        }
                    )
                    continue
                content = archive.read(info)
                image_digest = hashlib.sha256(content).hexdigest()
                caption_digest = formal_text_sha256(
                    str(item.get("caption", "")).removesuffix("</s>")
                )
                overlaps_formal_image = image_digest in reference["formal_images"]
                overlaps_formal_text = caption_digest in reference["formal_text"]
                rows.append(
                    {
                        "position": position,
                        "image_id": image_id,
                        "archive_member": info.filename,
                        "image_sha256": image_digest,
                        "image_size_bytes": len(content),
                        "caption_sha256": caption_digest,
                        "missing_image": False,
                        "overlaps_existing_training_image": image_digest
                        in reference["training_images"],
                        "overlaps_formal_image": overlaps_formal_image,
                        "overlaps_formal_text": overlaps_formal_text,
                        "eligible": not overlaps_formal_image and not overlaps_formal_text,
                    }
                )
                if (position + 1) % 5000 == 0:
                    print(f"hashed {position + 1}/{len(annotations)} annotations", flush=True)
        args.output_parquet.parent.mkdir(parents=True, exist_ok=True)
        parquet.write_table(pa.Table.from_pylist(rows), args.output_parquet)
        image_counts = Counter(row["image_sha256"] for row in rows if row["image_sha256"])
        report: dict[str, Any] = {
            "format_version": 1,
            "scope": "AgroInstruct Stage-4 admission audit; no model outputs",
            "annotations": str(args.annotations),
            "annotations_sha256": file_sha256(args.annotations),
            "images_zip": str(args.images_zip),
            "images_zip_sha256": file_sha256(args.images_zip),
            "registry": str(args.registry),
            "registry_sha256": file_sha256(args.registry),
            "annotation_count": len(rows),
            "missing_image_count": sum(row["missing_image"] for row in rows),
            "duplicate_image_hash_count": sum(count - 1 for count in image_counts.values()),
            "existing_training_image_overlap_count": sum(
                row["overlaps_existing_training_image"] for row in rows
            ),
            "formal_image_overlap_count": sum(row["overlaps_formal_image"] for row in rows),
            "formal_text_overlap_count": sum(row["overlaps_formal_text"] for row in rows),
            "eligible_count": sum(row["eligible"] for row in rows),
            "audit_parquet": str(args.output_parquet),
            "audit_parquet_sha256": file_sha256(args.output_parquet),
        }
        report["passed"] = report["missing_image_count"] == 0 and report["eligible_count"] > 0
        args.output_report.write_text(json.dumps(report, indent=2) + "\n")
        print(json.dumps(report, indent=2))
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
