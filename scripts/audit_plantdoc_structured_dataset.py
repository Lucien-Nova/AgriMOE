#!/usr/bin/env python3
"""Pinned PlantDoc inventory, source-label, and leakage audit; no model forwards."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import subprocess
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp", ".gif", ".tif", ".tiff", ".webp"}
CROP_PREFIXES = (
    ("Bell_pepper ", "bell_pepper"),
    ("Soyabean ", "soybean"),
    ("Blueberry ", "blueberry"),
    ("Strawberry ", "strawberry"),
    ("Raspberry ", "raspberry"),
    ("Potato ", "potato"),
    ("Tomato ", "tomato"),
    ("Squash ", "squash"),
    ("Cherry ", "cherry"),
    ("Peach ", "peach"),
    ("Apple ", "apple"),
    ("Corn ", "corn"),
    ("grape ", "grape"),
)


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            value.update(block)
    return value.hexdigest()


def check(spec: dict) -> Path:
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Pinned dataset-audit input changed: {p}")
    return p


def class_metadata(folder: str) -> dict:
    """Preserve author folder labels; generic leaf classes are not certified healthy."""
    for prefix, crop in CROP_PREFIXES:
        if folder.casefold().startswith(prefix.casefold()):
            suffix = folder[len(prefix) :].strip()
            condition = suffix.casefold().strip()
            if condition == "leaf":
                condition = ""
            if not condition:
                state = "generic_leaf_class_health_unspecified"
            elif "mite" in condition:
                state = "named_pest_condition"
            else:
                state = "named_disease_condition"
            return {
                "original_class": folder,
                "crop_id": crop,
                "original_condition_suffix": suffix,
                "condition_text_from_directory": condition or None,
                "class_kind": state,
                "healthy_label_certified": False,
                "image_label_verified_by_us": False,
                "spelling_alias_applied": folder.startswith("Soyabean "),
            }
    raise ValueError(f"Unregistered author class prefix: {folder}")


def image_record(item: tuple[Path, Path]):
    from PIL import Image

    from scripts.audit_uft_r2s_w24_perceptual_overlap import perceptual_hash

    path, root = item
    relative = path.relative_to(root)
    parts = relative.parts
    if len(parts) != 3 or parts[0] not in ("train", "test"):
        raise ValueError(f"Unexpected image tree: {relative}")
    record = {
        "relative_path": str(relative),
        "split": parts[0],
        "class": parts[1],
        "image_path": str(path.resolve()),
        "sha256": digest(path),
        "size_bytes": path.stat().st_size,
    }
    record.update(class_metadata(parts[1]))
    try:
        from PIL import ImageOps

        payload = path.read_bytes()
        with Image.open(io.BytesIO(payload)) as image:
            image.load()
            record.update(
                width=image.width,
                height=image.height,
                mode=image.mode,
                image_format=image.format,
                phash=perceptual_hash(image),
                mirror_phash=perceptual_hash(ImageOps.mirror(ImageOps.exif_transpose(image))),
                decodable=True,
            )
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        record.update(decodable=False, error_type=type(exc).__name__, error=str(exc))
    return record


def exact_groups(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for row in rows:
        groups[row["sha256"]].append(row)
    return [
        {
            "sha256": sha,
            "relative_paths": [r["relative_path"] for r in items],
            "splits": sorted({r["split"] for r in items}),
            "classes": sorted({r["class"] for r in items}),
            "cross_split": len({r["split"] for r in items}) > 1,
            "conflicting_author_labels": len({r["class"] for r in items}) > 1,
        }
        for sha, items in sorted(groups.items())
        if len(items) > 1
    ]


def run(config: dict, sha: str):
    from scripts.audit_uft_r2s_w24_perceptual_overlap import BKTree

    root = Path(config["dataset_root"]).resolve()
    commit = subprocess.check_output(
        ["git", "-C", str(root), "rev-parse", "HEAD"], text=True
    ).strip()
    if commit != config["source_commit"]:
        raise ValueError("Source Git commit changed")
    if subprocess.check_output(
        ["git", "-C", str(root), "status", "--porcelain"], text=True
    ).strip():
        raise ValueError("Author checkout is modified; dataset source not pristine")
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=False)
    paths = sorted(
        p
        for split in ("train", "test")
        for p in (root / split).rglob("*")
        if p.is_file() and p.suffix.casefold() in IMAGE_SUFFIXES
    )
    print("PLANTDOC_IMAGE_INVENTORY", len(paths), flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        for i, row in enumerate(pool.map(image_record, [(p, root) for p in paths])):
            rows.append(row)
            if (i + 1) % 250 == 0:
                print("PLANTDOC_DECODE_PROGRESS", i + 1, len(paths), flush=True)
    # Reuse the bound image-only historical cache; it contains no evaluation labels.
    historical_path = check(config["historical_phash_cache"])
    tree = BKTree()
    historical = []
    past_sha = set()
    for line in historical_path.read_text().splitlines():
        if not line:
            continue
        row = json.loads(line)
        idx = len(historical)
        historical.append(row)
        past_sha.add(row["image_sha256"])
        tree.add(row["phash"], idx)
        tree.add(row["mirror_phash"], idx)
    # Newly audited local source images are reserved, not silently recycled.
    extra = check(config["reserved_source_images"])
    for row in json.loads(extra.read_text())["records"]:
        idx = len(historical)
        historical.append(row)
        past_sha.add(row["image_sha256"])
        tree.add(row["phash"], idx)
        tree.add(row["mirror_phash"], idx)
    historical_overlap = []
    safe = []
    decoded = [r for r in rows if r["decodable"]]
    for row in decoded:
        matches = tree.query(row["phash"], 4)
        exact = row["sha256"] in past_sha
        if exact or matches:
            distance, idx = (
                min(matches)
                if matches
                else (
                    0,
                    next(i for i, r in enumerate(historical) if r["image_sha256"] == row["sha256"]),
                )
            )
            historical_overlap.append(
                {
                    "relative_path": row["relative_path"],
                    "class": row["class"],
                    "exact_overlap": exact,
                    "nearest_distance": distance,
                    "matched_prior_sha256": historical[idx]["image_sha256"],
                }
            )
        else:
            safe.append(row)
    duplicates = exact_groups(rows)
    own = BKTree()
    perceptual_pairs = []
    for i, row in enumerate(decoded):
        for distance, j in own.query(row["phash"], 4):
            previous = decoded[j]
            if j >= i:
                continue
            pair = {
                "left": previous["relative_path"],
                "right": row["relative_path"],
                "distance": distance,
                "cross_split": previous["split"] != row["split"],
                "different_author_labels": previous["class"] != row["class"],
            }
            perceptual_pairs.append(pair)
        own.add(row["phash"], i)
        own.add(row["mirror_phash"], i)
    # Duplicate tree entries from symmetric image/mirror hashes are deduplicated.
    distinct = {(p["left"], p["right"]): p for p in perceptual_pairs}
    perceptual_pairs = list(distinct.values())
    conflicts = {d["sha256"] for d in duplicates if d["conflicting_author_labels"]}
    safe_unique = {}
    for row in safe:
        if row["sha256"] not in conflicts:
            safe_unique.setdefault(row["sha256"], row)
    split_counts = Counter(r["split"] for r in rows)
    class_counts = {
        split: dict(sorted(Counter(r["class"] for r in rows if r["split"] == split).items()))
        for split in ("train", "test")
    }
    report = {
        "status": "PLANTDOC_PINNED_DOWNLOAD_AND_LABEL_AUDIT_COMPLETE",
        "source_commit": commit,
        "dataset_root": str(root),
        "source_repo": config["source_repo"],
        "license_file": {"path": str(root / "LICENSE.txt"), "sha256": digest(root / "LICENSE.txt")},
        "readme_file": {"path": str(root / "README.md"), "sha256": digest(root / "README.md")},
        "expected_readme_image_count": 2598,
        "actual_image_count": len(rows),
        "readme_count_difference": len(rows) - 2598,
        "split_counts": dict(split_counts),
        "classes_per_split": {k: len(v) for k, v in class_counts.items()},
        "class_counts": class_counts,
        "unique_content_count": len({r["sha256"] for r in rows}),
        "crop_count": len({r["crop_id"] for r in rows}),
        "corrupt_image_count": len(rows) - len(decoded),
        "exact_duplicate_groups": len(duplicates),
        "exact_cross_split_duplicate_groups": sum(d["cross_split"] for d in duplicates),
        "exact_conflicting_label_groups": sum(d["conflicting_author_labels"] for d in duplicates),
        "within_dataset_perceptual_candidate_pairs": len(perceptual_pairs),
        "cross_split_perceptual_candidate_pairs": sum(p["cross_split"] for p in perceptual_pairs),
        "historical_exact_overlap_images": sum(r["exact_overlap"] for r in historical_overlap),
        "historical_near_or_exact_overlap_images": len(historical_overlap),
        "perceptual_history_safe_images": len(safe),
        "safe_unique_nonconflicting_content_count": len(safe_unique),
        "safe_unique_crop_counts": dict(Counter(r["crop_id"] for r in safe_unique.values())),
        "safe_unique_class_kind_counts": dict(
            Counter(r["class_kind"] for r in safe_unique.values())
        ),
        "healthy_state_not_inferred_from_generic_leaf_label": True,
        "physical_specimen_independence_certified": False,
        "confirmation_cohort_approved": False,
        "labels_not_modified": True,
        "train_images_used_for_optimizer_updates": 0,
        "model_forwards": 0,
        "test_model_forwards": 0,
        "perceptual_radius": 4,
        "heuristic_not_proof_of_same_specimen": True,
        "config_sha256": sha,
        "next_action": "AUTHOR_LABEL_AND_SPLIT_DUPLICATE_REVIEW_REQUIRED_BEFORE_CONFIRMATION",
    }
    for name, obj in [
        ("inventory.json", {"records": rows}),
        ("exact_duplicates.json", {"groups": duplicates}),
        ("internal_perceptual_pairs.json", {"pairs": perceptual_pairs}),
        ("historical_overlap.json", {"records": historical_overlap}),
        ("history_safe_unique_labelled_public.json", {"records": list(safe_unique.values())}),
        ("audit_report.json", report),
    ]:
        (out / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("PlantDoc audit registration changed")
    c = json.loads(args.config.read_text())
    if c.get("status") != "PLANTDOC_PINNED_CPU_AUDIT_REGISTERED" or c.get("model_forwards") != 0:
        raise PermissionError("Only dataset identity/label CPU audit permitted")
    for spec in c["implementation"]:
        check(spec)
    run(c, args.sha256)


if __name__ == "__main__":
    main()
