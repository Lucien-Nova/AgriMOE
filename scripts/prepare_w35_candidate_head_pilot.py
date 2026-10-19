#!/usr/bin/env python3
"""Freeze public-only image identities for a bounded W35 candidate-head Train pilot."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SHORT_TASKS = {"Plant Species Identification": 1, "General Health Assessment": 2}
GEN_TASKS = {
    "Comprehensive Description": 0,
    "Specific Disease Identification": 3,
    "Visual Attribute Grounding": 4,
    "Causal Reasoning": 5,
}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def rank(row: dict) -> tuple[str, str]:
    return hashlib.sha256(("w35-answer-head-v1|" + row["image_sha256"]).encode()).hexdigest(), row[
        "sample_id"
    ]


def choose(
    rows: list[dict], fit_per_category: int | dict[str, int], val_per_category: int
) -> dict[str, list[dict]]:
    """Pick validation first, then fit, from public fields; never inspect answers."""
    buckets = defaultdict(list)
    for row in rows:
        if row.get("split") != "train":
            raise PermissionError("Only Train rows may enter pilot")
        buckets[row["source_category"]].append(row)
    chosen = {"validation": [], "fit": [], "generation_replay": [], "smoke": []}
    used = set()
    for category in sorted(SHORT_TASKS):
        values = sorted(buckets[category], key=rank)
        fresh = [r for r in values if r["image_sha256"] not in used]
        if len(fresh) < val_per_category:
            raise ValueError(f"Not enough independent validation images: {category}")
        chosen["validation"].extend(fresh[:val_per_category])
        used.update(r["image_sha256"] for r in chosen["validation"])
    for category in sorted(SHORT_TASKS):
        fresh = [r for r in sorted(buckets[category], key=rank) if r["image_sha256"] not in used]
        fit_count = (
            fit_per_category[category] if isinstance(fit_per_category, dict) else fit_per_category
        )
        if len(fresh) < fit_count:
            raise ValueError(f"Not enough unused fit images: {category}: {len(fresh)}")
        chosen["fit"].extend(fresh[:fit_count])
        used.update(r["image_sha256"] for r in chosen["fit"])
    for category in sorted(GEN_TASKS):
        fresh = [r for r in sorted(buckets[category], key=rank) if r["image_sha256"] not in used]
        if len(fresh) < 8:
            raise ValueError(f"Insufficient generation replay images: {category}")
        chosen["generation_replay"].extend(fresh[:8])
        used.update(r["image_sha256"] for r in chosen["generation_replay"])
    for category in sorted(SHORT_TASKS):
        fresh = [r for r in sorted(buckets[category], key=rank) if r["image_sha256"] not in used]
        if len(fresh) < 4:
            raise ValueError("Insufficient engineering smoke images")
        chosen["smoke"].extend(fresh[:4])
        used.update(r["image_sha256"] for r in chosen["smoke"])
    combined = [r for part in chosen.values() for r in part]
    if len({r["image_sha256"] for r in combined}) != len(combined):
        raise ValueError("Duplicate image content in frozen pilot")
    return chosen


def prepare(config: dict) -> None:
    import pyarrow.parquet as pq

    from agrimoe.evaluation.formal_vlm import normalize_vqa_answer

    out = ROOT / config["output"]
    if out.exists():
        raise FileExistsError(out)
    source = Path(config["source_parquet"]["path"])
    registry = ROOT / config["exclusion_registry"]["path"]
    for p, expected in (
        (source, config["source_parquet"]["sha256"]),
        (registry, config["exclusion_registry"]["sha256"]),
    ):
        if digest(p) != expected:
            raise ValueError(f"Frozen source/exclusion changed: {p}")
    old = json.loads(registry.read_text())["records"]
    forbidden = {r["image_sha256"] for r in old}
    used_paths = {str(Path(p).resolve()) for r in old for p in r["all_registry_paths"]}
    bound_files = []
    base = ROOT / "outputs"
    for d in sorted(base.iterdir()):
        if not d.is_dir() or not d.name.startswith(
            ("uft_r2s_", "w35_", "track_b_label_free", "track_b_train_only")
        ):
            continue
        for name in (
            "manifest.json",
            "confirmation_manifest.json",
            "public.json",
            "cohort_public.json",
            "fit_public.json",
            "validation_public.json",
        ):
            p = d / name
            if not p.is_file() or p.stat().st_size > 40 * 2**20:
                continue
            payload = json.loads(p.read_text())
            records = payload.get("records", [])
            hashes = {
                r["image_sha256"] for r in records if isinstance(r, dict) and "image_sha256" in r
            }
            if hashes:
                forbidden.update(hashes)
                bound_files.append(
                    {"path": str(p), "sha256": digest(p), "image_hash_count": len(hashes)}
                )
    image_root = source.parents[1]
    public = []
    # No reference answer, crop or disease fields are read during identity selection.
    columns = [
        "qa_id",
        "image_id",
        "image_path",
        "question_text",
        "question_category",
        "dataset_source",
    ]
    for batch in pq.ParquetFile(source).iter_batches(batch_size=25000, columns=columns):
        for r in batch.to_pylist():
            category = str(r["question_category"])
            if category not in SHORT_TASKS and category not in GEN_TASKS:
                continue
            path = (image_root / str(r["image_path"])).resolve()
            if str(path) in used_paths or not path.is_file():
                continue
            public.append(
                {
                    "sample_id": str(r["qa_id"]),
                    "image_path": str(path),
                    "image_id": str(r["image_id"]),
                    "source_category": category,
                    "dataset_source": str(r["dataset_source"]),
                    "question": str(r["question_text"]),
                    "dataset": "PlantExpertVQA",
                    "task_id": (SHORT_TASKS | GEN_TASKS)[category],
                    "split": "train",
                    "answer_mode": "short" if category in SHORT_TASKS else "generation",
                }
            )
    paths = sorted({r["image_path"] for r in public})
    with ThreadPoolExecutor(max_workers=8) as pool:
        hashes = dict(zip(paths, pool.map(lambda p: digest(Path(p)), paths)))
    # One public QA per category/image, stable by ID; same-image groups kept disjoint globally.
    unique = {}
    for row in sorted(public, key=lambda r: r["sample_id"]):
        image_sha = hashes[row["image_path"]]
        if image_sha in forbidden:
            continue
        row.update(image_sha256=image_sha, pair_id="answer-head-image:" + image_sha)
        unique.setdefault((row["source_category"], image_sha), row)
    print(
        "UNUSED_TRAIN_CATEGORY_CAPACITY",
        dict(Counter(r["source_category"] for r in unique.values())),
        flush=True,
    )
    # Validation is novel to all audited history. Fit may reuse legitimate Train
    # support, but never feedback/evaluation identities or the new validation images.
    import torch

    spec = config["fit_source_manifest"]
    fit_source = Path(spec["path"])
    if digest(fit_source) != spec["sha256"]:
        raise ValueError("Audited Train fit source changed")
    source_payload = torch.load(fit_source, map_location="cpu", weights_only=False)
    if (
        source_payload.get("status") != "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN"
        or source_payload.get("test_records_selected") != 0
        or source_payload.get("development_records_selected") != 0
    ):
        raise PermissionError("Fit source is not registered Train-only")
    feedback_hashes = {
        r["image_sha256"]
        for r in old
        if any(
            any(
                word in m.lower()
                for word in (
                    "formal_registry",
                    "development",
                    "calibration",
                    "holdout",
                    "confirmation",
                )
            )
            for m in r["memberships"]
        )
    }
    for spec in bound_files:
        for r in json.loads(Path(spec["path"]).read_text()).get("records", []):
            if isinstance(r, dict) and "image_sha256" in r:
                feedback_hashes.add(r["image_sha256"])
    choices = {"validation": [], "fit": [], "generation_replay": [], "smoke": []}
    buckets = defaultdict(list)
    for r in unique.values():
        buckets[r["source_category"]].append(r)
    used = set()
    for category in sorted(SHORT_TASKS):
        fresh = [r for r in sorted(buckets[category], key=rank) if r["image_sha256"] not in used]
        if len(fresh) < config["validation_per_category"]:
            raise ValueError("Novel Train validation capacity insufficient")
        choices["validation"].extend(fresh[: config["validation_per_category"]])
        used.update(r["image_sha256"] for r in choices["validation"])
    fit_buckets = defaultdict(list)
    for r in source_payload["records"]:
        if r["source_category"] not in SHORT_TASKS or r["split"] != "train":
            continue
        if r["image_sha256"] in feedback_hashes or r["image_sha256"] in used:
            continue
        fit_buckets[r["source_category"]].append(
            {
                key: r[key]
                for key in (
                    "sample_id",
                    "image_path",
                    "source_category",
                    "question",
                    "dataset",
                    "task_id",
                    "split",
                    "answer_mode",
                    "image_sha256",
                    "pair_id",
                )
            }
        )
    for category in sorted(SHORT_TASKS):
        fresh = [
            r for r in sorted(fit_buckets[category], key=rank) if r["image_sha256"] not in used
        ]
        count = config["fit_per_category"][category]
        if len(fresh) < count:
            raise ValueError(f"Audited fit source too small: {category}: {len(fresh)}")
        choices["fit"].extend(fresh[:count])
        used.update(r["image_sha256"] for r in choices["fit"])
    for category in sorted(GEN_TASKS):
        fresh = [r for r in sorted(buckets[category], key=rank) if r["image_sha256"] not in used]
        if len(fresh) < 8:
            raise ValueError(f"Generation replay support too small: {category}")
        choices["generation_replay"].extend(fresh[:8])
        used.update(r["image_sha256"] for r in choices["generation_replay"])
    for category in sorted(SHORT_TASKS):
        fresh = [r for r in sorted(buckets[category], key=rank) if r["image_sha256"] not in used]
        if len(fresh) < 4:
            raise ValueError("Smoke public support too small")
        choices["smoke"].extend(fresh[:4])
        used.update(r["image_sha256"] for r in choices["smoke"])
    all_rows = [r for part in choices.values() for r in part]
    if len({r["image_sha256"] for r in all_rows}) != len(all_rows):
        raise ValueError("Pilot image groups overlap")
    selected = {r["sample_id"] for rows in choices.values() for r in rows}
    fit_ids = {r["sample_id"] for r in choices["fit"]}
    # Answers are only accessed after public fit/validation identities have been selected.
    # Validation refs are saved separately; no coverage-driven filtering is allowed.
    references = {}
    for batch in pq.ParquetFile(source).iter_batches(batch_size=25000, columns=["qa_id", "answer"]):
        for r in batch.to_pylist():
            sid = str(r["qa_id"])
            if sid in selected:
                if sid in references:
                    raise ValueError("Duplicate selected QA identity in Train parquet")
                references[sid] = str(r["answer"])
    if set(references) != selected:
        raise ValueError("Train references missing from frozen public selection")
    candidates = {}
    for category in sorted(SHORT_TASKS):
        counts = defaultdict(Counter)
        for r in choices["fit"]:
            if r["source_category"] == category:
                text = references[r["sample_id"]]
                normalized = normalize_vqa_answer(text)
                if normalized:
                    counts[normalized][text] += 1
        # Entire Train-fit answer inventory, no validation-based candidate pruning.
        candidates[category] = [
            max(c.items(), key=lambda x: (x[1], x[0]))[0] for _, c in sorted(counts.items())
        ]
        if not 2 <= len(candidates[category]) <= config["maximum_candidate_count"]:
            raise ValueError(
                f"Candidate inventory outside head budget: {category}: {len(candidates[category])}"
            )
    out.mkdir(parents=True, exist_ok=False)
    for part, rows in choices.items():
        write_json(out / f"{part}_public.json", {"status": "TRAIN_ONLY_PUBLIC", "records": rows})
        write_json(
            out / f"{part}_references.json",
            {
                "status": "TRAIN_ONLY_REFERENCES",
                "records": [
                    {"sample_id": r["sample_id"], "answer": references[r["sample_id"]]}
                    for r in rows
                ],
            },
        )
    write_json(out / "candidates.json", {"status": "FIT_ONLY_CANDIDATES", "candidates": candidates})
    files = {p.name: digest(p) for p in out.iterdir() if p.is_file()}
    write_json(
        out / "manifest.json",
        {
            "status": "W35_CANDIDATE_HEAD_TRAIN_SPLIT_FROZEN",
            "source_sha256": config["source_parquet"]["sha256"],
            "exclusion_registry_sha256": config["exclusion_registry"]["sha256"],
            "additional_feedback_files": bound_files,
            "excluded_image_hashes": len(forbidden),
            "fit_source_manifest_sha256": config["fit_source_manifest"]["sha256"],
            "fit_uses_legal_historical_train_support": True,
            "validation_parent_train_and_feedback_overlap": 0,
            "unique_unused_train_image_count": len(set(hashes.values()) - forbidden),
            "partition_counts": {k: len(v) for k, v in choices.items()},
            "partition_category_counts": {
                k: dict(Counter(r["source_category"] for r in v)) for k, v in choices.items()
            },
            "candidate_counts": {k: len(v) for k, v in candidates.items()},
            "selected_image_overlap": 0,
            "fit_ids_count": len(fit_ids),
            "file_sha256": files,
            "test_forwards": 0,
            "development_forwards": 0,
            "perceptual_or_specimen_level_independence_certified": False,
            "candidates_use_validation_answers": False,
            "validation_coverage_used_for_selection": False,
        },
    )
    print(
        json.dumps(json.loads((out / "manifest.json").read_text()), ensure_ascii=False, indent=2),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Split config changed")
    c = json.loads(args.config.read_text())
    if (
        c.get("status") != "W35_CANDIDATE_HEAD_SPLIT_REGISTERED"
        or c.get("test_allowed") is not False
    ):
        raise PermissionError("Train-only split required")
    spec = c["implementation"]
    if spec["sha256"] != digest(Path(__file__)):
        raise ValueError("Split implementation changed")
    prepare(c)


if __name__ == "__main__":
    main()
