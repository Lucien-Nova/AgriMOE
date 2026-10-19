#!/usr/bin/env python3
"""Register a new, author-label-based PlantDoc Train semantic confirmation cohort."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path

from scripts.plantdoc_semantic_schema import CROP_ALIASES, HEALTHY_AUTHOR_CLASSES
from scripts.prepare_w35_candidate_head_pilot import digest, write_json

ROOT = Path(__file__).resolve().parents[1]


def check(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"PlantDoc cohort dependency changed: {p}")
    return p


def ranked(rows, namespace):
    return sorted(
        rows,
        key=lambda r: (
            hashlib.sha256((namespace + "|" + r["sha256"]).encode()).hexdigest(),
            r["relative_path"],
        ),
    )


def crop_balanced(rows, count, namespace, used):
    groups = defaultdict(list)
    for row in ranked(rows, namespace):
        if row["sha256"] not in used:
            groups[row["crop_id"]].append(row)
    selected = []
    while len(selected) < count:
        progress = False
        for crop in sorted(groups):
            if len(selected) == count:
                break
            values = groups[crop]
            while values and values[0]["sha256"] in used:
                values.pop(0)
            if values:
                row = values.pop(0)
                selected.append(row)
                used.add(row["sha256"])
                progress = True
        if not progress:
            raise ValueError(f"Insufficient author-labelled cohort capacity: {namespace}")
    return selected


def run(config, sha):
    inventory = json.loads(check(config["clean_inventory"]).read_text())
    if inventory.get("status") != "PLANTDOC_CANDIDATE_IDENTITIES_NOT_CONFIRMATION":
        raise ValueError("Wrong curated source inventory")
    rows = [r for r in inventory["records"] if r["split"] == "train"]
    if any(r["crop_id"] not in CROP_ALIASES for r in rows):
        raise ValueError("Unregistered source crop label")
    original_sha = [r["sha256"] for r in rows]
    if len(original_sha) != len(set(original_sha)):
        raise ValueError("Curated source content is not unique")
    freeze = json.loads(check(config["freeze_manifest"]).read_text())
    if freeze.get("status") != "W35_HEAD_CONFIRMATION_FREEZE":
        raise ValueError("Wrong frozen model family")
    out = ROOT / config["output"]
    out.mkdir(parents=True, exist_ok=False)
    healthy = [r for r in rows if r["class"] in HEALTHY_AUTHOR_CLASSES]
    diseased = [r for r in rows if r["class_kind"] == "named_disease_condition"]
    # Author healthy taxonomy, not biological specimen certification. Pest-only
    # classes are excluded from the healthy/diseased task, but remain in crop tasks.
    used = set()
    chosen = []
    for bucket, pool in [
        ("health_healthy", healthy),
        ("health_diseased", diseased),
        ("species_direct", rows),
        ("species_named_judgment", rows),
    ]:
        selected = crop_balanced(
            pool, config["quota_per_stratum"], "plantdoc-semantic-v1|" + bucket, used
        )
        chosen.extend((bucket, r) for r in selected)
    public = []
    references = []
    crops = sorted(CROP_ALIASES)
    named_counter = 0
    for bucket, row in chosen:
        h = row["sha256"]
        subtype = (
            "health"
            if bucket.startswith("health")
            else ("direct" if bucket == "species_direct" else "named")
        )
        sid = "plantdoc-head-confirmation:" + h
        record = {
            "dataset": "PlantDoc",
            "split": "train",
            "sample_id": sid,
            "image_path": row["image_path"],
            "image_sha256": h,
            "source_category": "General Health Assessment"
            if subtype == "health"
            else "Plant Species Identification",
            "task_id": 2 if subtype == "health" else 1,
            "answer_mode": "short",
            "pair_id": "plantdoc-image:" + h,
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
            positive = named_counter % 2 == 0
            named_counter += 1
            if positive:
                asked = row["crop_id"]
            else:
                alternatives = [c for c in crops if c != row["crop_id"]]
                index = int(
                    hashlib.sha256(("plantdoc-public-negative-v1|" + h).encode()).hexdigest(), 16
                ) % len(alternatives)
                asked = alternatives[index]
            label = "yes" if positive else "no"
            record["asked_crop"] = asked
            record["question"] = (
                f"Is the leaf in this image from a {asked.replace('_', ' ')} plant? "
                "Answer with only Yes or No."
            )
        public.append(record)
        references.append(
            {
                "sample_id": sid,
                "answer": label.replace("_", " "),
                "semantic_label": label,
                "sampling_stratum": bucket,
                "original_author_class": row["class"],
                "source_crop_id": row["crop_id"],
                "label_provenance": "author class folder; controlled QA from fixed source taxonomy",
                "image_verified_by_us": False,
            }
        )
    if len(used) != len(public) or len(public) != 4 * config["quota_per_stratum"]:
        raise ValueError("Cohort image independence or quota failed")
    write_json(
        out / "public.json", {"status": "PLANTDOC_TRAIN_CONFIRMATION_PUBLIC", "records": public}
    )
    write_json(
        out / "references.json",
        {"status": "PLANTDOC_TRAIN_CONFIRMATION_REFERENCES", "records": references},
    )
    counts = Counter(r["sampling_stratum"] for r in references)
    by_crop = {
        bucket: dict(Counter(r["crop_id"] for b, r in chosen if b == bucket)) for bucket in counts
    }
    manifest = {
        "status": "PLANTDOC_TRAIN_CONFIRMATION_COHORT_FROZEN",
        "passed": True,
        "sample_count": len(public),
        "strata_counts": dict(counts),
        "crop_counts_per_stratum": by_crop,
        "files": {
            k: {"path": str((out / n).resolve()), "sha256": digest(out / n)}
            for k, n in [("public", "public.json"), ("references", "references.json")]
        },
        "source_inventory_sha256": config["clean_inventory"]["sha256"],
        "source_commit": "5467f6012d78d1c446145d5f582da6096f852ae8",
        "official_test_used": False,
        "author_label_ontology_reviewed": True,
        "individual_images_medically_or_botanically_verified": False,
        "physical_specimen_independence_certified": False,
        "question_templates_synthetic_and_label_grounded": True,
        "source_reference_not_rewritten_to_fit_candidate_dictionary": True,
        "candidate_inventory_coverage_used_for_selection": False,
        "all_source_crops_kept_in_sampling": True,
        "parameters_updated": 0,
        "model_forwards": 0,
        "config_sha256": sha,
        "scoring_protocol": (
            "NEW PlantDoc semantic classification metrics; raw text strict reported; "
            "not old Test rescore"
        ),
    }
    write_json(out / "manifest.json", manifest)
    print(json.dumps(manifest, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("New semantic cohort registration changed")
    c = json.loads(args.config.read_text())
    if (
        c.get("status") != "PLANTDOC_HEAD_SEMANTIC_COHORT_REGISTERED"
        or c.get("quota_per_stratum") != 100
    ):
        raise PermissionError("Fixed cross-source confirmation cohort required")
    for spec in c["implementation"]:
        check(spec)
    run(c, args.sha256)


if __name__ == "__main__":
    main()
