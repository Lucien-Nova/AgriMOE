#!/usr/bin/env python3
"""Freeze novel Plant Train image-group fit/validation identities for the 3B pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from agrimoe.data.stage4_cache import sha256_file
from scripts.audit_track_b_train_only_factors import ROOT, checked, write_json

STATUS = "TRACK_B_LABEL_FREE_TRAIN_PILOT_SPLIT_REGISTERED"


def freeze_split(rows: list[dict], forbidden: set[str], fit_per_task: int, val_per_task: int):
    """Choose images by public category and content hash; do not inspect answers."""
    if min(fit_per_task, val_per_task) <= 0:
        raise ValueError("Each category needs positive Train-fit and validation sizes")
    groups: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        if row.get("split") == "train" and row["image_sha256"] not in forbidden:
            groups[str(row["source_category"])].append(row)
    if len(groups) != 9:
        raise ValueError("The frozen pilot requires all nine PlantExpert categories")
    fit, val = [], []
    for category, items in sorted(groups.items()):
        items.sort(
            key=lambda row: (
                hashlib.sha256(
                    ("track-b-label-free-pilot-v1|" + category + "|" + row["image_sha256"]).encode()
                ).hexdigest(),
                row["sample_id"],
            )
        )
        if len(items) < fit_per_task + val_per_task:
            raise ValueError(f"Not enough unique unused Train images: {category}")
        fit.extend(items[:fit_per_task])
        val.extend(items[fit_per_task : fit_per_task + val_per_task])
    ids = [row["image_sha256"] for row in fit + val]
    if len(ids) != len(set(ids)) or forbidden.intersection(ids):
        raise ValueError("Fit and validation images are not disjoint from frozen exclusions")
    return fit, val


def compact(row: dict) -> dict:
    return {
        key: row[key]
        for key in (
            "sample_id",
            "image_sha256",
            "image_path",
            "pair_id",
            "dataset",
            "split",
            "source_category",
            "task_id",
            "question",
            "answer_mode",
        )
    }


def prepare(config: dict, output: Path) -> None:
    import torch

    if output.exists():
        raise FileExistsError(output)
    parent = json.loads(checked(config["parent_protocol"]).read_text())
    diagnostic = json.loads(checked(config["diagnostic_public"]).read_text())
    smoke = json.loads(checked(config["smoke_public"]).read_text())
    if (
        parent.get("test_allowed") is not False
        or len(diagnostic["records"]) != 72
        or len(smoke["records"]) != 4
    ):
        raise PermissionError("Train-only parent or previously consumed identities changed")
    consumed = {v["image_sha256"] for v in diagnostic["records"] + smoke["records"]}
    if len(consumed) != 76:
        raise ValueError("Previously consumed Train-only images are not unique")
    overlap = json.loads(checked(parent["content_overlap_audit"]).read_text())
    if not overlap.get("passed") or not overlap["overlap_audit"].get("passed"):
        raise PermissionError("Train/evaluation image overlap audit failed")
    old = json.loads(checked(parent["old_train_manifest"]).read_text())
    paths = sorted({Path(r["image_reference"]) for r in old["records"]})
    with ThreadPoolExecutor(max_workers=12) as pool:
        old_hashes = set(pool.map(sha256_file, paths))
    forbidden = old_hashes | consumed
    original = torch.load(
        checked(parent["source_manifest"]), map_location="cpu", weights_only=False
    )
    if (
        original.get("status") != "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN"
        or len(original.get("records", ())) != 80000
        or original.get("test_records_selected") != 0
        or original.get("development_records_selected") != 0
    ):
        raise PermissionError("Train-only input source changed")
    fit, val = freeze_split(
        original["records"], forbidden, config["fit_per_task"], config["val_per_task"]
    )
    if len(fit) != 1152 or len(val) != 144:
        raise ValueError("Train pilot split count differs")
    with ThreadPoolExecutor(max_workers=12) as pool:
        checked_sha = list(pool.map(lambda row: sha256_file(Path(row["image_path"])), fit + val))
    if any(value != row["image_sha256"] for value, row in zip(checked_sha, fit + val)):
        raise ValueError("Train-only image content changed on disk")
    output.mkdir(parents=True, exist_ok=False)
    for name, records in (("fit", fit), ("validation", val)):
        write_json(
            output / f"{name}_public.json",
            {"status": "TRAIN_ONLY_PUBLIC", "records": [compact(r) for r in records]},
        )
        write_json(
            output / f"{name}_references.json",
            {
                "status": "TRAIN_ONLY_REFERENCE",
                "records": [{"sample_id": r["sample_id"], "answer": r["answer"]} for r in records],
            },
        )
    manifest = {
        "status": "TRAIN_ONLY_FIT_VALIDATION_FROZEN",
        "old_train_unique_image_sha256": len(old_hashes),
        "prior_diagnostic_and_smoke_sha256": len(consumed),
        "selected_prior_image_overlap": len(forbidden & {v["image_sha256"] for v in fit + val}),
        "fit_count": len(fit),
        "validation_count": len(val),
        "fit_category_counts": dict(Counter(v["source_category"] for v in fit)),
        "validation_category_counts": dict(Counter(v["source_category"] for v in val)),
        "fit_answer_modes": dict(Counter(v["answer_mode"] for v in fit)),
        "validation_answer_modes": dict(Counter(v["answer_mode"] for v in val)),
        "source_manifest_sha256": parent["source_manifest"]["sha256"],
        "test_forwards": 0,
        "optimizer_updates": 0,
    }
    for name in ("fit", "validation"):
        for suffix in ("public", "references"):
            key = f"{name}_{suffix}_sha256"
            manifest[key] = sha256_file(output / f"{name}_{suffix}.json")
    write_json(output / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if sha256_file(args.protocol) != args.sha256:
        raise ValueError("Train pilot split lock changed")
    c = json.loads(args.protocol.read_text())
    if (
        c.get("status") != STATUS
        or c.get("test_allowed") is not False
        or c.get("holdout_allowed") is not False
        or c.get("fit_per_task") != 128
        or c.get("val_per_task") != 16
    ):
        raise PermissionError("Train-only pilot split boundary differs")
    for item in c["implementation"]:
        checked(item)
    out = ROOT / c["output"]
    if ROOT not in out.resolve().parents:
        raise ValueError("Train pilot output outside project")
    prepare(c, out)


if __name__ == "__main__":
    main()
