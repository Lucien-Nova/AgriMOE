#!/usr/bin/env python3
"""Prepare untouched PlantDoc Train images for a frozen native Dense confirmation."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from scripts.audit_w35_head_confirmation_pool import visual_hash
from scripts.plantdoc_semantic_schema import CROP_ALIASES, HEALTHY_AUTHOR_CLASSES
from scripts.prepare_plantdoc_head_confirmation import crop_balanced
from scripts.prepare_w35_candidate_head_pilot import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def checked(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Native confirmation source changed: {p}")
    return p


def prepare(config):
    from scripts.audit_uft_r2s_w24_perceptual_overlap import BKTree

    source = json.loads(checked(config["clean_inventory"]).read_text())["records"]
    fit = json.loads(checked(config["joint_fit_public"]).read_text())["records"]
    old = json.loads(checked(config["consumed_plantdoc_public"]).read_text())["records"]
    feedback = json.loads(checked(config["joint_validation_public"]).read_text())["records"]
    forbidden = {r["image_sha256"] for r in old + fit + feedback}
    # Verify and screen current fit content because the older global cache
    # predates this joint-training fit selection.
    tree = BKTree()
    history = []
    with ThreadPoolExecutor(max_workers=8) as pool:
        for row in pool.map(
            lambda r: visual_hash(r["image_path"], r["image_sha256"]), fit + feedback
        ):
            i = len(history)
            history.append(row)
            tree.add(row["phash"], i)
            tree.add(row["mirror_phash"], i)
    safe = []
    near = []
    for row in source:
        if row["split"] != "train" or row["sha256"] in forbidden:
            continue
        matches = tree.query(row["phash"], 4)
        if matches:
            distance, i = min(matches)
            near.append(
                {
                    "image_sha256": row["sha256"],
                    "joint_fit_neighbor_sha256": history[i]["image_sha256"],
                    "distance": distance,
                }
            )
        else:
            safe.append(row)
    used = set()
    selection = []
    pools = {
        "health_healthy": [r for r in safe if r["class"] in HEALTHY_AUTHOR_CLASSES],
        "health_diseased": [r for r in safe if r["class_kind"] == "named_disease_condition"],
        "species_direct": safe,
        "species_named_judgment": safe,
    }
    for bucket, pool in pools.items():
        selection.extend(
            (bucket, r) for r in crop_balanced(pool, 100, "native-confirm-v1|" + bucket, used)
        )
    public = []
    references = []
    named = 0
    crop_names = sorted(CROP_ALIASES)
    import hashlib

    for bucket, row in selection:
        subtype = (
            "health"
            if bucket.startswith("health")
            else ("direct" if bucket == "species_direct" else "named")
        )
        sid = "native-confirmation:" + row["sha256"]
        record = {
            "sample_id": sid,
            "dataset": "PlantDoc",
            "split": "train",
            "image_sha256": row["sha256"],
            "image_path": row["image_path"],
            "pair_id": "plantdoc-image:" + row["sha256"],
            "source_category": "General Health Assessment"
            if subtype == "health"
            else "Plant Species Identification",
            "task_id": 2 if subtype == "health" else 1,
            "answer_mode": "short",
            "public_subtype": subtype,
        }
        if subtype == "health":
            label = "healthy" if bucket == "health_healthy" else "diseased"
            record["question"] = (
                "Is the plant healthy or diseased? Answer with only Healthy or Diseased."
            )
        elif subtype == "direct":
            label = row["crop_id"]
            record["question"] = "What crop is shown in this image? Answer with only the crop name."
        else:
            positive = named % 2 == 0
            named += 1
            others = [c for c in crop_names if c != row["crop_id"]]
            index = int(
                hashlib.sha256(("native-asked-crop-v1|" + row["sha256"]).encode()).hexdigest(), 16
            ) % len(others)
            asked = row["crop_id"] if positive else others[index]
            record["asked_crop"] = asked
            record["question"] = (
                f"Is the leaf from a {asked.replace('_', ' ')} plant? Answer with only Yes or No."
            )
            label = "yes" if positive else "no"
        public.append(record)
        references.append(
            {
                "sample_id": sid,
                "answer": label.replace("_", " "),
                "semantic_label": label,
                "sampling_stratum": bucket,
                "crop_label": row["crop_id"],
                "author_class": row["class"],
                "label_provenance": "author folder benchmark label; controlled QA",
                "individual_image_verified_by_us": False,
            }
        )
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=False)
    write_json(out / "public.json", {"status": "NATIVE_CONFIRMATION_PUBLIC", "records": public})
    write_json(
        out / "references.json", {"status": "NATIVE_CONFIRMATION_REFERENCES", "records": references}
    )
    write_json(out / "joint_fit_near_duplicates.json", {"records": near})
    report = {
        "status": "NATIVE_DENSE_CONFIRMATION_COHORT_FROZEN",
        "passed": True,
        "sample_count": 400,
        "strata_counts": dict(Counter(r["sampling_stratum"] for r in references)),
        "files": {
            k: {"path": str((out / n).resolve()), "sha256": digest(out / n)}
            for k, n in [("public", "public.json"), ("references", "references.json")]
        },
        "used_previous_plantdoc_confirmation": False,
        "joint_fit_exact_overlap": 0,
        "joint_feedback_exact_overlap": 0,
        "joint_feedback_perceptual_neighbors": 0,
        "joint_fit_perceptual_neighbors": 0,
        "phash_radius": 4,
        "new_qa_synthetic": True,
        "physical_specimen_independence_certified": False,
        "official_test_used": False,
        "crop_taxonomy_not_restricted_to_fit_coverage": True,
        "source_count_after_exclusions": len(safe),
        "model_forwards": 0,
        "config_sha256": config["config_sha256"],
    }
    write_json(out / "manifest.json", report)
    print(json.dumps(report, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    if digest(a.config) != a.sha256:
        raise ValueError("Data registration changed")
    c = json.loads(a.config.read_text())
    c["config_sha256"] = a.sha256
    if c["status"] != "NATIVE_DENSE_CONFIRMATION_DATA_REGISTERED":
        raise PermissionError("Wrong data registration")
    for spec in c["implementation"]:
        checked(spec)
    prepare(c)


if __name__ == "__main__":
    main()
