#!/usr/bin/env python3
"""Build audited Agri-LLaVA manifests for the official two-stage trainer."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from typing import Any


def file_sha256(path: Path) -> str:
    """Return a streaming SHA-256 without loading a large manifest twice."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> list[dict[str, Any]]:
    """Load and minimally validate one official LLaVA-format annotation file."""
    with path.open("r", encoding="utf-8") as handle:
        records = json.load(handle)
    if not isinstance(records, list):
        raise ValueError(f"Expected a JSON list in {path}")
    for index, record in enumerate(records):
        if not isinstance(record, dict) or not isinstance(record.get("image"), str):
            raise ValueError(f"Malformed image record at {path}:{index}")
        if not isinstance(record.get("conversations"), list):
            raise ValueError(f"Malformed conversations at {path}:{index}")
    return records


def index_images(root: Path, subdirectories: list[str]) -> dict[str, str]:
    """Map unique image basenames to paths relative to the trainer image root."""
    image_index: dict[str, str] = {}
    for subdirectory in subdirectories:
        directory = root / subdirectory
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing extracted image directory: {directory}")
        for path in directory.iterdir():
            if not path.is_file():
                continue
            if path.name in image_index:
                raise ValueError(f"Duplicate image basename across directories: {path.name}")
            image_index[path.name] = f"{subdirectory}/{path.name}"
    return image_index


def duplicate_content_groups(path: Path) -> dict[str, str]:
    """Read audited exact-duplicate groups and map basenames to stable IDs."""
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)

    basename_to_group: dict[str, str] = {}
    for group in report.get("instruction_duplicate_groups", []):
        group_id = f"instruction:sha256:{group['sha256']}"
        for image_path in group["paths"]:
            basename = Path(image_path).name
            existing = basename_to_group.setdefault(basename, group_id)
            if existing != group_id:
                raise ValueError(f"Image assigned to multiple duplicate groups: {basename}")
    if report.get("cross_stage_exact_duplicate_groups") != 0:
        raise ValueError("Cross-stage exact duplicates require an explicit contamination policy")
    return basename_to_group


def formal_overlap_basenames(path: Path) -> set[str]:
    """Return Agri-LLaVA feature images that exactly overlap formal tests."""
    with path.open("r", encoding="utf-8") as handle:
        report = json.load(handle)
    if report.get("status") not in {"PASS", "OVERLAP_DETECTED"}:
        raise ValueError(f"Unrecognized overlap audit status in {path}")

    blocked: set[str] = set()
    for source in report.get("sources", []):
        if source.get("label") != "agrillava_feature_alignment":
            continue
        for overlap in source.get("overlaps", []):
            blocked.add(Path(overlap["training_path"]).name)
    return blocked


def prepare_records(
    records: list[dict[str, Any]],
    image_index: dict[str, str],
    stage: str,
    duplicate_groups: dict[str, str] | None = None,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Resolve paths and attach grouping metadata ignored safely by LLaVA."""
    duplicate_groups = duplicate_groups or {}
    referenced_images = {record["image"] for record in records}
    missing = referenced_images - image_index.keys()
    unreferenced = image_index.keys() - referenced_images
    if missing or unreferenced:
        raise ValueError(
            f"{stage} coverage mismatch: missing={len(missing)}, unreferenced={len(unreferenced)}"
        )

    prepared: list[dict[str, Any]] = []
    group_counts: Counter[str] = Counter()
    for record in records:
        image_name = record["image"]
        group_id = duplicate_groups.get(image_name, f"{stage}:image:{image_name}")
        output_record = dict(record)
        output_record["image"] = image_index[image_name]
        output_record["content_group_id"] = group_id
        prepared.append(output_record)
        group_counts[group_id] += 1
    return prepared, group_counts


def write_json(path: Path, payload: Any) -> None:
    """Write JSON atomically so interrupted jobs never leave valid-looking files."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, separators=(",", ":"))
        handle.write("\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--duplicate-audit", type=Path, required=True)
    parser.add_argument("--formal-overlap-audit", type=Path)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()

    raw_root = args.dataset_root / "raw"
    extracted_root = args.dataset_root / "extracted"
    feature_annotation = raw_root / "feature_alignment/agri_llava_pretrain.json"
    instruction_annotation = raw_root / "instruction_tuning/agri_llava_instruction_tuning.json"

    feature_records = load_records(feature_annotation)
    instruction_records = load_records(instruction_annotation)
    feature_index = index_images(extracted_root / "feature_alignment", ["Img_1", "Img_2"])
    instruction_index = index_images(extracted_root / "instruction_tuning", ["Img"])
    duplicate_groups = duplicate_content_groups(args.duplicate_audit)

    prepared_feature, feature_groups = prepare_records(
        feature_records, feature_index, "feature"
    )
    prepared_instruction, instruction_groups = prepare_records(
        instruction_records,
        instruction_index,
        "instruction",
        duplicate_groups,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    feature_output = args.output_dir / "feature_alignment_train.json"
    instruction_output = args.output_dir / "instruction_tuning_train.json"
    write_json(feature_output, prepared_feature)
    write_json(instruction_output, prepared_instruction)

    decontaminated_feature = None
    decontaminated_output = None
    blocked_feature_images: set[str] = set()
    if args.formal_overlap_audit:
        blocked_feature_images = formal_overlap_basenames(args.formal_overlap_audit)
        decontaminated_feature = [
            record
            for record in prepared_feature
            if Path(record["image"]).name not in blocked_feature_images
        ]
        removed = len(prepared_feature) - len(decontaminated_feature)
        if removed != len(blocked_feature_images):
            raise ValueError(
                "Feature decontamination count differs from unique blocked basenames: "
                f"removed={removed}, blocked={len(blocked_feature_images)}"
            )
        decontaminated_output = args.output_dir / "feature_alignment_train_decontaminated.json"
        write_json(decontaminated_output, decontaminated_feature)

    summary = {
        "schema_version": 1,
        "status": "READY_FOR_REPRODUCTION_TRAINING",
        "dataset_root": str(args.dataset_root.resolve()),
        "feature_alignment": {
            "annotation": str(feature_output.resolve()),
            "image_folder": str((extracted_root / "feature_alignment").resolve()),
            "records": len(prepared_feature),
            "unique_images": len(feature_index),
            "content_groups": len(feature_groups),
            "sha256": file_sha256(feature_output),
        },
        "instruction_tuning": {
            "annotation": str(instruction_output.resolve()),
            "image_folder": str((extracted_root / "instruction_tuning").resolve()),
            "records": len(prepared_instruction),
            "unique_images": len(instruction_index),
            "content_groups": len(instruction_groups),
            "multi_record_content_groups": sum(count > 1 for count in instruction_groups.values()),
            "exact_duplicate_image_groups": len(set(duplicate_groups.values())),
            "sha256": file_sha256(instruction_output),
        },
        "sources": {
            "feature_annotation_sha256": file_sha256(feature_annotation),
            "instruction_annotation_sha256": file_sha256(instruction_annotation),
            "duplicate_audit_sha256": file_sha256(args.duplicate_audit),
        },
    }
    if decontaminated_feature is not None and decontaminated_output is not None:
        summary["feature_alignment_decontaminated"] = {
            "annotation": str(decontaminated_output.resolve()),
            "image_folder": str((extracted_root / "feature_alignment").resolve()),
            "records": len(decontaminated_feature),
            "removed_exact_test_overlap_images": len(blocked_feature_images),
            "sha256": file_sha256(decontaminated_output),
            "formal_use": True,
        }
        summary["feature_alignment"]["formal_use"] = False
        summary["sources"]["formal_overlap_audit_sha256"] = file_sha256(
            args.formal_overlap_audit
        )
    write_json(args.output_dir / "manifest_summary.json", summary)


if __name__ == "__main__":
    main()
