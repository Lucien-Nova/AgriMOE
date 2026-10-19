#!/usr/bin/env python3
"""Audit exact image overlap between reproduction training and sealed evaluations."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Iterable


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def sha256(path: Path) -> str:
    """Hash one candidate image using bounded memory."""
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(4 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def image_files(root: Path) -> Iterable[Path]:
    """Yield decodable-image candidates without following unrelated files."""
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def rsgpt_referenced_images(root: Path, annotation: Path) -> list[Path]:
    """Restrict RSGPT to the 2,585 images referenced by official captions."""
    with annotation.open("r", encoding="utf-8") as handle:
        records = json.load(handle)["annotations"]
    names = {record["filename"] for record in records}
    paths = [root / name for name in sorted(names)]
    missing = [path for path in paths if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"RSGPT references {len(missing)} missing images")
    return paths


def load_targets(manifests: list[Path]) -> tuple[dict[str, list[dict[str, str]]], dict[int, set[str]], dict[str, Any]]:
    """Collect frozen image hashes and sizes without reading answer fields."""
    targets_by_hash: dict[str, list[dict[str, str]]] = defaultdict(list)
    hashes_by_size: dict[int, set[str]] = defaultdict(set)
    manifest_rows = []
    missing_paths = 0

    for manifest in manifests:
        with manifest.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        dataset = str(payload.get("dataset", manifest.stem))
        split = str(payload.get("split", "unknown"))
        image_references = 0
        for record in payload.get("records", []):
            for image in record.get("images", []):
                image_hash = image.get("sha256")
                image_path = Path(str(image.get("path", "")))
                if not isinstance(image_hash, str) or len(image_hash) != 64:
                    continue
                image_references += 1
                targets_by_hash[image_hash].append(
                    {"dataset": dataset, "split": split, "path": str(image_path)}
                )
                if image_path.is_file():
                    hashes_by_size[image_path.stat().st_size].add(image_hash)
                else:
                    missing_paths += 1
        manifest_rows.append(
            {
                "path": str(manifest),
                "dataset": dataset,
                "split": split,
                "image_references": image_references,
            }
        )

    metadata = {
        "manifests": manifest_rows,
        "unique_target_hashes": len(targets_by_hash),
        "target_size_buckets": len(hashes_by_size),
        "missing_target_paths": missing_paths,
    }
    return targets_by_hash, hashes_by_size, metadata


def audit_source(
    label: str,
    paths: list[Path],
    targets_by_hash: dict[str, list[dict[str, str]]],
    hashes_by_size: dict[int, set[str]],
    workers: int,
) -> dict[str, Any]:
    """Use exact file size as a safe prefilter, then SHA-256 candidates."""
    candidates = [path for path in paths if path.stat().st_size in hashes_by_size]
    overlaps = []
    with ThreadPoolExecutor(max_workers=workers) as executor:
        for path, image_hash in zip(candidates, executor.map(sha256, candidates)):
            if image_hash not in hashes_by_size[path.stat().st_size]:
                continue
            overlaps.append(
                {
                    "training_path": str(path),
                    "sha256": image_hash,
                    "target_occurrences": targets_by_hash[image_hash],
                }
            )
    return {
        "label": label,
        "training_images": len(paths),
        "size_matched_candidates_hashed": len(candidates),
        "exact_overlap_images": len(overlaps),
        "overlaps": overlaps,
    }


def write_json(path: Path, payload: Any) -> None:
    """Atomically freeze the audit result."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    temporary.replace(path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--agri-feature-root", type=Path, required=True)
    parser.add_argument("--agri-instruction-root", type=Path, required=True)
    parser.add_argument("--rsgpt-image-root", type=Path, required=True)
    parser.add_argument("--rsgpt-annotation", type=Path, required=True)
    parser.add_argument("--target-manifests", type=Path, nargs="+", required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.workers < 1:
        raise ValueError("--workers must be positive")

    targets_by_hash, hashes_by_size, target_metadata = load_targets(args.target_manifests)
    if target_metadata["missing_target_paths"]:
        raise FileNotFoundError(
            f"Formal manifests contain {target_metadata['missing_target_paths']} missing image paths"
        )

    sources = [
        ("agrillava_feature_alignment", list(image_files(args.agri_feature_root))),
        ("agrillava_instruction_tuning", list(image_files(args.agri_instruction_root))),
        (
            "rsgpt_rsicap",
            rsgpt_referenced_images(args.rsgpt_image_root, args.rsgpt_annotation),
        ),
    ]
    source_reports = [
        audit_source(label, paths, targets_by_hash, hashes_by_size, args.workers)
        for label, paths in sources
    ]
    total_overlaps = sum(report["exact_overlap_images"] for report in source_reports)
    write_json(
        args.output,
        {
            "schema_version": 1,
            "method": "file_size_prefilter_then_sha256",
            "status": "PASS" if total_overlaps == 0 else "OVERLAP_DETECTED",
            "target": target_metadata,
            "sources": source_reports,
            "total_exact_overlap_images": total_overlaps,
        },
    )


if __name__ == "__main__":
    main()
