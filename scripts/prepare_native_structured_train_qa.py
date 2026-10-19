#!/usr/bin/env python3
"""Add source-label-backed structured QA to frozen Train-fit, never to feedback/Test."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CROP_ALIASES = {"peas": "pea", "eggplant_brinjal": "eggplant", "pepper_bell": "bell_pepper"}


def digest(path: Path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8 * 2**20), b""):
            h.update(block)
    return h.hexdigest()


def checked(spec):
    p = Path(spec["path"])
    p = p if p.is_absolute() else ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Structured Train artifact changed: {p}")
    return p


def crop_label(values):
    if not values or len(values) != 1:
        return None
    value = str(values[0]).strip().casefold()
    if value in ("", "unknown", "unspecified"):
        return None
    return CROP_ALIASES.get(value, value)


def negative_crop_assignment(rows, metadata, seed):
    """Derange crop labels while matching positive/negative question frequencies."""
    labelled = [
        (row, crop_label(metadata[row["sample_id"]].get("crop")))
        for row in rows
        if row["task_id"] == 1
    ]
    labelled = [(row, crop) for row, crop in labelled if crop is not None]
    if not labelled:
        return {}
    counts = Counter(crop for _, crop in labelled)
    largest = max(counts.values())
    n = len(labelled)
    if len(counts) < 2 or 2 * largest > n:
        raise ValueError("Cannot balance negative crop questions: majority exceeds half")
    labelled.sort(
        key=lambda pair: (
            pair[1],
            hashlib.sha256((str(seed) + "|" + pair[0]["image_sha256"]).encode()).hexdigest(),
            pair[0]["sample_id"],
        )
    )
    shift = largest + int(hashlib.sha256(str(seed).encode()).hexdigest(), 16) % (
        n - 2 * largest + 1
    )
    assigned = {
        row["sample_id"]: labelled[(i + shift) % n][1] for i, (row, _) in enumerate(labelled)
    }
    if any(assigned[row["sample_id"]] == crop for row, crop in labelled):
        raise RuntimeError("Negative crop assignment contains a false negative")
    if Counter(assigned.values()) != counts:
        raise RuntimeError("Question-only crop prior was not balanced")
    return assigned


def generated_examples(rows, metadata, seed):
    """No source labels in public model inputs; all labels remain answer-side."""
    if {r["sample_id"] for r in rows} != set(metadata):
        raise ValueError("Fit public identities and source Train metadata differ")
    if any(row.get("split") != "train" for row in rows):
        raise PermissionError("Structured augmentation is Train-fit only")
    negatives = negative_crop_assignment(rows, metadata, seed)
    public = []
    references = []
    omitted = Counter()

    def append(row, kind, question, answer):
        sid = "native-structured:" + row["sample_id"] + ":" + kind
        record = {**row, "sample_id": sid, "question": question, "answer_mode": "short"}
        # Every field supplied to the model is public; canonical labels are
        # supervised targets, not added concept or Router inputs.
        public.append(record)
        references.append(
            {
                "sample_id": sid,
                "answer": answer,
                "source_question_id": row["sample_id"],
                "target_kind": kind,
                "label_provenance": "original audited Train annotation metadata",
                "not_an_original_source_vqa": True,
            }
        )

    for row in rows:
        if row.get("split") != "train":
            raise PermissionError("Structured augmentation is Train-fit only")
        label = metadata[row["sample_id"]]
        if row["task_id"] == 1:
            crop = crop_label(label.get("crop"))
            if crop is None:
                omitted["ambiguous_crop"] += 1
                continue
            append(
                row,
                "crop_name",
                "What crop is shown in this image? Answer with only the crop name.",
                crop.replace("_", " "),
            )
            negative = negatives[row["sample_id"]]
            append(
                row,
                "named_positive",
                f"Is this a {crop.replace('_', ' ')} plant? Answer with only Yes or No.",
                "Yes",
            )
            append(
                row,
                "named_negative",
                f"Is this a {negative.replace('_', ' ')} plant? Answer with only Yes or No.",
                "No",
            )
        elif row["task_id"] == 2:
            disease = label.get("disease")
            if (
                not disease
                or len(disease) != 1
                or str(disease[0]).casefold() in ("unknown", "unspecified", "")
            ):
                omitted["ambiguous_health"] += 1
                continue
            state = "Healthy" if str(disease[0]).casefold() == "healthy" else "Diseased"
            append(
                row,
                "health_state",
                "Is the plant healthy or diseased? Answer with only Healthy or Diseased.",
                state,
            )
    if len({r["sample_id"] for r in public}) != len(public):
        raise ValueError("Duplicate generated QA IDs")
    return public, references, dict(omitted)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Structured Train registration changed")
    c = json.loads(args.config.read_text())
    if (
        c.get("status") != "NATIVE_STRUCTURED_TRAIN_QA_REGISTERED"
        or c.get("test_allowed") is not False
    ):
        raise PermissionError("Train-only structured QA registration required")
    for spec in c["implementation"]:
        checked(spec)
    rows = json.loads(checked(c["fit_public"]).read_text())["records"]
    import torch

    source = torch.load(checked(c["source_manifest"]), map_location="cpu", weights_only=False)
    if source.get("status") != "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN":
        raise PermissionError("Only registered Train source metadata is permitted")
    ids = {r["sample_id"] for r in rows}
    meta = {}
    for r in source["records"]:
        if r["sample_id"] in ids:
            if r["split"] != "train":
                raise PermissionError("Fit source contains a non-Train record")
            if r["sample_id"] in meta:
                raise ValueError("Duplicate metadata join")
            s = r["semantics"]
            meta[r["sample_id"]] = {"crop": s.crop, "disease": s.disease}
    pub, refs, omitted = generated_examples(rows, meta, c["seed"])
    out = ROOT / c["output"]
    out.mkdir(parents=True, exist_ok=False)
    for name, payload in [
        ("public.json", {"status": "STRUCTURED_TRAIN_PUBLIC", "records": pub}),
        ("references.json", {"status": "STRUCTURED_TRAIN_REFERENCES", "records": refs}),
    ]:
        (out / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    report = {
        "status": "NATIVE_STRUCTURED_TRAIN_QA_PREPARED",
        "source_fit_count": len(rows),
        "new_qa_count": len(pub),
        "unique_fit_images_used": len({r["image_sha256"] for r in pub}),
        "target_kind_counts": dict(Counter(r["target_kind"] for r in refs)),
        "health_target_counts": dict(
            Counter(r["answer"] for r in refs if r["target_kind"] == "health_state")
        ),
        "crop_name_target_counts": dict(
            Counter(r["answer"] for r in refs if r["target_kind"] == "crop_name")
        ),
        "omissions": omitted,
        "original_source_qa_modified": False,
        "metadata_passed_to_model": False,
        "validation_or_test_references_read": False,
        "model_forwards": 0,
        "image_group_split_required_for_future_training": True,
        "pending_current_joint_pilot_review": True,
        "named_question_crop_frequency_matched_by_yes_no": True,
        "negative_asked_crop_differs_from_image_crop": True,
        "question_only_crop_prior_bayes_accuracy": 0.5,
        "config_sha256": args.sha256,
        "file_sha256": {name: digest(out / name) for name in ("public.json", "references.json")},
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
