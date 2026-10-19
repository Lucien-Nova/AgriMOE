#!/usr/bin/env python3
"""CPU-only Train confirmation capacity and content/perceptual independence audit."""

from __future__ import annotations

import argparse
import io
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.prepare_w35_candidate_head_pilot import digest, write_json

ROOT = Path(__file__).resolve().parents[1]
HEALTH = "General Health Assessment"
SPECIES = "Plant Species Identification"


def sampling_stratum(category: str, question: str, annotation_category: str) -> str:
    """Use Train metadata/public question for design, not predictions or answer text."""
    if category == HEALTH:
        value = annotation_category.strip().casefold()
        return {"healthy": "health_healthy", "disease": "health_diseased"}.get(
            value, "health_other"
        )
    if category == SPECIES:
        text = question.strip().casefold()
        if text.startswith(("what ", "which ", "identify ", "name ")):
            return "species_direct"
        if text.startswith(("is ", "are ", "does ", "do ", "can ", "could ", "would ")):
            return "species_named_judgment"
        return "species_other"
    return "unsupported"


def check(spec: dict) -> Path:
    p = Path(spec["path"])
    if not p.is_absolute():
        p = ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Audit artifact changed: {p}")
    return p


def visual_hash(path: str, expected: str | None):
    from PIL import Image, ImageOps

    from scripts.audit_uft_r2s_w24_perceptual_overlap import perceptual_hash

    p = Path(path)
    payload = p.read_bytes()
    import hashlib

    sha = hashlib.sha256(payload).hexdigest()
    if expected is not None and sha != expected:
        raise ValueError(f"Image content changed: {p}")
    with Image.open(io.BytesIO(payload)) as image:
        ph = perceptual_hash(image)
        mirror = perceptual_hash(ImageOps.mirror(ImageOps.exif_transpose(image)))
    return {"image_sha256": sha, "path": str(p), "phash": ph, "mirror_phash": mirror}


def run(config: dict, config_sha: str):
    import hashlib

    import pyarrow.parquet as pq

    from scripts.audit_uft_r2s_w24_perceptual_overlap import BKTree

    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    write_json(
        output / "state.json",
        {"phase": "CPU_SOURCE_IDENTITY_AUDIT", "config_sha256": config_sha, "model_forwards": 0},
    )
    source = check(config["source_parquet"])
    reg = check(config["historical_registry"])
    prior = json.loads(reg.read_text())["records"]
    history = {r["image_sha256"]: r["canonical_image_path"] for r in prior}
    forbidden = set(history)
    used_paths = {str(Path(p).resolve()) for r in prior for p in r["all_registry_paths"]}
    sources = []
    unresolved = set()
    outputs = ROOT / "outputs"
    for d in sorted(outputs.iterdir()):
        if (
            not d.is_dir()
            or d.resolve() == output.resolve()
            or not d.name.startswith(
                ("uft_r2s_", "w35_", "track_b_label_free", "track_b_train_only")
            )
        ):
            continue
        for name in (
            "manifest.json",
            "confirmation_manifest.json",
            "public.json",
            "cohort_public.json",
            "fit_public.json",
            "validation_public.json",
            "smoke_public.json",
            "generation_replay_public.json",
        ):
            p = d / name
            if not p.is_file() or p.stat().st_size > 40 * 2**20:
                continue
            obj = json.loads(p.read_text())
            rows = obj.get("records", [])
            hashes = set()
            for r in rows:
                if not isinstance(r, dict) or not r.get("image_sha256"):
                    continue
                h = r["image_sha256"]
                hashes.add(h)
                forbidden.add(h)
                path = r.get("image_path") or r.get("canonical_image_path")
                if h not in history:
                    if path and Path(path).is_file():
                        history[h] = str(Path(path).resolve())
                    else:
                        unresolved.add(h)
            if hashes:
                sources.append({"path": str(p), "sha256": digest(p), "images": len(hashes)})
    unresolved -= set(history)
    # Selection reads no answer/reference column. Metadata strata stay private.
    source_root = source.parents[1]
    rows = []
    for batch in pq.ParquetFile(source).iter_batches(
        batch_size=25000,
        columns=[
            "qa_id",
            "image_path",
            "image_id",
            "question_text",
            "question_category",
            "category",
            "dataset_source",
        ],
    ):
        for r in batch.to_pylist():
            category = str(r["question_category"])
            if category not in (HEALTH, SPECIES):
                continue
            path = (source_root / str(r["image_path"])).resolve()
            if str(path) in used_paths or not path.is_file():
                continue
            row = {
                "sample_id": str(r["qa_id"]),
                "image_path": str(path),
                "image_id": str(r["image_id"]),
                "question": str(r["question_text"]),
                "source_category": category,
                "task_id": 2 if category == HEALTH else 1,
                "dataset": "PlantExpertVQA",
                "answer_mode": "short",
                "split": "train",
                "dataset_source": str(r["dataset_source"]),
                "_private_sampling_stratum": sampling_stratum(
                    category, str(r["question_text"]), str(r["category"])
                ),
            }
            rows.append(row)
    paths = sorted({r["image_path"] for r in rows})
    print("HASHING_PUBLIC_CANDIDATE_IMAGES", len(paths), flush=True)
    candidate_images = {}
    with ThreadPoolExecutor(max_workers=config["workers"]) as pool:
        for i, data in enumerate(pool.map(lambda p: visual_hash(p, None), paths)):
            candidate_images[data["path"]] = data
            if (i + 1) % 500 == 0:
                print("CANDIDATE_HASH_PROGRESS", i + 1, len(paths), flush=True)
    unique = {}
    for row in sorted(rows, key=lambda r: r["sample_id"]):
        h = candidate_images[row["image_path"]]["image_sha256"]
        if h in forbidden:
            continue
        row["image_sha256"] = h
        row["pair_id"] = "head-confirmation-image:" + h
        unique.setdefault((row["_private_sampling_stratum"], h), row)
    pool = list(unique.values())
    counts = Counter(r["_private_sampling_stratum"] for r in pool)
    write_json(
        output / "exact_capacity.json",
        {
            "status": "EXACT_CONTENT_CAPACITY_AUDITED",
            "strata_counts": dict(counts),
            "unique_image_count": len({r["image_sha256"] for r in pool}),
            "unresolved_prior_content_hashes": len(unresolved),
            "source_sha256": config["source_parquet"]["sha256"],
            "history_sources": sources,
            "validation_answers_read": False,
            "model_forwards": 0,
        },
    )
    print("EXACT_ONLY_STRATA_CAPACITY", dict(counts), flush=True)
    # Do not waste model inference if even the pre-registered raw capacity is missing.
    exact_fail = {
        k: {"available": counts[k], "required": v}
        for k, v in config["quotas"].items()
        if counts[k] < v
    }
    if exact_fail or unresolved:
        result = {
            "status": "W35_HEAD_CONFIRMATION_DATA_CAPACITY_FAILED",
            "passed": False,
            "reason": "Exact/public support or historical path coverage insufficient",
            "failed_strata": exact_fail,
            "unresolved_history_count": len(unresolved),
            "strata_counts": dict(counts),
            "model_forwards": 0,
            "validation_answers_read": False,
            "not_a_model_performance_failure": True,
            "config_sha256": config_sha,
        }
        write_json(output / "audit_report.json", result)
        write_json(output / "state.json", result)
        print(json.dumps(result, indent=2), flush=True)
        return
    tree = BKTree()
    history_rows = []
    hist = sorted(history.items())
    write_json(
        output / "state.json",
        {
            "phase": "HASHING_HISTORICAL_IMAGES_CPU",
            "historical_count": len(hist),
            "model_forwards": 0,
        },
    )
    print("HASHING_HISTORICAL_IMAGES", len(hist), flush=True)
    with (output / "historical_perceptual_hashes.jsonl").open("x") as handle:
        with ThreadPoolExecutor(max_workers=config["workers"]) as workers:
            for i, data in enumerate(workers.map(lambda item: visual_hash(item[1], item[0]), hist)):
                tree.add(data["phash"], i)
                tree.add(data["mirror_phash"], i)
                history_rows.append(data)
                handle.write(json.dumps(data) + "\n")
                if (i + 1) % 2000 == 0:
                    handle.flush()
                    print("HISTORICAL_PHASH_PROGRESS", i + 1, len(hist), flush=True)
                    write_json(
                        output / "state.json",
                        {
                            "phase": "HASHING_HISTORICAL_IMAGES_CPU",
                            "completed": i + 1,
                            "total": len(hist),
                            "model_forwards": 0,
                        },
                    )
    safe = []
    near = []
    for row in pool:
        data = candidate_images[row["image_path"]]
        matches = tree.query(data["phash"], config["phash_radius"])
        if matches:
            distance, pos = min(matches)
            near.append(
                {
                    "sample_id": row["sample_id"],
                    "image_sha256": row["image_sha256"],
                    "matched_prior_sha256": history_rows[pos]["image_sha256"],
                    "distance": distance,
                }
            )
        else:
            safe.append(row)
    # The confirmation set itself uses one representative per perceptual family.
    buckets = defaultdict(list)
    for row in safe:
        buckets[row["_private_sampling_stratum"]].append(row)
    chosen = []
    used = set()
    selected_tree = BKTree()
    for bucket, needed in sorted(
        config["quotas"].items(), key=lambda item: (len(buckets[item[0]]), item[0])
    ):
        ordered = sorted(
            buckets[bucket],
            key=lambda r: (
                hashlib.sha256(("head-confirmation-v1|" + r["image_sha256"]).encode()).hexdigest(),
                r["sample_id"],
            ),
        )
        accepted = 0
        for row in ordered:
            h = row["image_sha256"]
            ph = candidate_images[row["image_path"]]["phash"]
            if h in used or selected_tree.query(ph, config["phash_radius"]):
                continue
            chosen.append(row)
            used.add(h)
            selected_tree.add(ph, len(chosen) - 1)
            selected_tree.add(candidate_images[row["image_path"]]["mirror_phash"], len(chosen) - 1)
            accepted += 1
            if accepted == needed:
                break
        if accepted < needed:
            break
    selected_counts = Counter(r["_private_sampling_stratum"] for r in chosen)
    failed = {
        k: {"selected": selected_counts[k], "required": v}
        for k, v in config["quotas"].items()
        if selected_counts[k] < v
    }
    write_json(
        output / "near_history_candidates.json",
        {
            "records": near,
            "phash_radius": config["phash_radius"],
            "limit": "pHash is heuristic; close hashes do not prove identical specimen",
        },
    )
    if failed:
        result = {
            "status": "W35_HEAD_CONFIRMATION_DATA_CAPACITY_FAILED",
            "passed": False,
            "reason": "Insufficient support after history and within-fold perceptual exclusion",
            "failed_strata": failed,
            "exact_strata_counts": dict(counts),
            "perceptual_safe_strata_counts": dict(
                Counter(r["_private_sampling_stratum"] for r in safe)
            ),
            "near_history_row_count": len(near),
            "model_forwards": 0,
            "validation_answers_read": False,
            "not_a_model_performance_failure": True,
            "config_sha256": config_sha,
        }
        write_json(output / "audit_report.json", result)
        write_json(output / "state.json", result)
        print(json.dumps(result, indent=2), flush=True)
        return
    selected_ids = {r["sample_id"] for r in chosen}
    refs = {}
    # Reference texts are written only after public/metadata-only cohort identity is fixed.
    for batch in pq.ParquetFile(source).iter_batches(batch_size=25000, columns=["qa_id", "answer"]):
        for r in batch.to_pylist():
            if str(r["qa_id"]) in selected_ids:
                refs[str(r["qa_id"])] = str(r["answer"])
    if set(refs) != selected_ids:
        raise ValueError("Selected Train references missing")
    public = [{k: v for k, v in r.items() if not k.startswith("_private")} for r in chosen]
    references = [
        {
            "sample_id": r["sample_id"],
            "answer": refs[r["sample_id"]],
            "sampling_stratum": r["_private_sampling_stratum"],
        }
        for r in chosen
    ]
    write_json(output / "public.json", {"status": "TRAIN_ONLY_PUBLIC", "records": public})
    write_json(
        output / "references.json", {"status": "TRAIN_ONLY_REFERENCES", "records": references}
    )
    files = {
        k: {"path": str((output / n).resolve()), "sha256": digest(output / n)}
        for k, n in [("public", "public.json"), ("references", "references.json")]
    }
    result = {
        "status": "W35_HEAD_CONFIRMATION_COHORT_FROZEN",
        "passed": True,
        "sample_count": len(chosen),
        "strata_counts": dict(selected_counts),
        "files": files,
        "config_sha256": config_sha,
        "phash_radius": config["phash_radius"],
        "history_image_count": len(history),
        "exact_history_overlap": 0,
        "perceptual_history_neighbors": 0,
        "physical_specimen_independence_certified": False,
        "validation_answers_used_for_selection": False,
        "model_forwards": 0,
        "test_forwards": 0,
        "development_forwards": 0,
    }
    write_json(output / "manifest.json", result)
    write_json(output / "audit_report.json", result)
    write_json(output / "state.json", result)
    print(json.dumps(result, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Confirmation pool protocol changed")
    c = json.loads(args.config.read_text())
    if (
        c.get("status") != "W35_HEAD_CONFIRMATION_POOL_AUDIT_REGISTERED"
        or c.get("test_allowed") is not False
        or c.get("phash_radius") != 4
    ):
        raise PermissionError("Only registered CPU Train image audit allowed")
    for item in c["implementation"]:
        check(item)
    run(c, args.sha256)


if __name__ == "__main__":
    main()
