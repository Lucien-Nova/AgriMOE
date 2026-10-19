#!/usr/bin/env python3
"""Source-label-backed, position-balanced crop MCQ training QA, not eval generation."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from scripts.prepare_native_structured_train_qa import checked, crop_label, digest

ROOT = Path(__file__).resolve().parents[1]


def make_mcq(rows, metadata, seed):
    if any(r.get("split") != "train" for r in rows):
        raise PermissionError("MCQ preparation is Train-fit only")
    if {r["sample_id"] for r in rows} != set(metadata):
        raise ValueError("MCQ metadata join differs")
    labelled = [
        (r, crop_label(metadata[r["sample_id"]].get("crop"))) for r in rows if r["task_id"] == 1
    ]
    labelled = [(r, label) for r, label in labelled if label is not None]
    crops = sorted({label for _, label in labelled})
    if len(crops) < 4:
        raise ValueError("Four-way MCQ needs at least4 known source classes")
    labelled.sort(
        key=lambda item: (
            item[1],
            hashlib.sha256((str(seed) + "|" + item[0]["image_sha256"]).encode()).hexdigest(),
        )
    )
    n = len(labelled)
    block = n // 4
    counts = Counter(label for _, label in labelled)
    if n % 4 or max(counts.values()) > block:
        raise ValueError("MCQ groups need count divisible by4 and no crop above quarter")
    public = []
    refs = []
    letters = ("A", "B", "C", "D")
    # Each orbit contains four different classes. Its exact text repeats with
    # each letter correct once, removing full-question as well as letter priors.
    for orbit in range(block):
        group = [labelled[orbit + k * block] for k in range(4)]
        options = [label for _, label in group]
        if len(set(options)) != 4:
            raise RuntimeError("Same-class image in balanced MCQ orbit")
        random.Random(f"{seed}|crop-mcq-orbit|{orbit}").shuffle(options)
        question = (
            "What crop is shown in this image?\nOptions:\n"
            + "\n".join(
                f"{letter}. {crop.replace('_', ' ')}" for letter, crop in zip(letters, options)
            )
            + "\nAnswer with only one uppercase option letter."
        )
        for row, label in group:
            sid = "native-crop-mcq:" + row["sample_id"]
            public.append(
                {
                    **row,
                    "sample_id": sid,
                    "question": question,
                    "answer_mode": "choice",
                    "options": [c.replace("_", " ") for c in options],
                    "valid_letters": list(letters),
                }
            )
            refs.append(
                {
                    "sample_id": sid,
                    "answer": letters[options.index(label)],
                    "source_question_id": row["sample_id"],
                    "source_crop_label": label,
                    "label_provenance": "original audited Train image crop annotation",
                    "not_original_source_question": True,
                }
            )
    return public, refs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    a = p.parse_args()
    if digest(a.config) != a.sha256:
        raise ValueError("MCQ registration changed")
    c = json.loads(a.config.read_text())
    if c.get("status") != "NATIVE_CROP_MCQ_TRAIN_REGISTERED" or c.get("test_allowed") is not False:
        raise PermissionError("Train-only crop MCQ preparation required")
    for spec in c["implementation"]:
        checked(spec)
    fit = json.loads(checked(c["fit_public"]).read_text())["records"]
    import torch

    source = torch.load(checked(c["source_manifest"]), map_location="cpu", weights_only=False)
    if source.get("status") != "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN":
        raise PermissionError("Only audited source Train metadata allowed")
    ids = {r["sample_id"] for r in fit}
    meta = {}
    for r in source["records"]:
        if r["sample_id"] in ids:
            if r["split"] != "train":
                raise PermissionError("Non-Train metadata")
            meta[r["sample_id"]] = {"crop": r["semantics"].crop}
    pub, refs = make_mcq(fit, meta, c["seed"])
    out = ROOT / c["output"]
    out.mkdir(parents=True, exist_ok=False)
    for name, payload in [
        ("public.json", {"status": "CONTROLLED_TRAIN_MCQ_PUBLIC", "records": pub}),
        ("references.json", {"status": "CONTROLLED_TRAIN_MCQ_REFERENCES", "records": refs}),
    ]:
        (out / name).write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    report = {
        "status": "NATIVE_CROP_MCQ_TRAIN_PREPARED",
        "source_fit_count": len(fit),
        "mcq_count": len(pub),
        "unique_source_images": len({r["image_sha256"] for r in pub}),
        "correct_letter_counts": dict(Counter(r["answer"] for r in refs)),
        "source_crop_counts": dict(Counter(r["source_crop_label"] for r in refs)),
        "original_qa_modified": False,
        "metadata_used_as_neural_condition": False,
        "eval_or_test_labels_used": False,
        "training_launched": False,
        "model_forwards": 0,
        "scope_limit": "Crop MCQ format only; not pest/management/counting/bbox supervision",
        "full_question_groups_answer_balanced": True,
        "question_only_prior_bayes_accuracy": 0.25,
        "config_sha256": a.sha256,
        "files": {name: digest(out / name) for name in ("public.json", "references.json")},
    }
    (out / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
