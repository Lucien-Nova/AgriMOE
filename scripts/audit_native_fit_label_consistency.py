#!/usr/bin/env python3
"""Train-only source metadata/answer consistency audit for structured supervision."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

from scripts.native_confirmation_schema import parsed_crop
from scripts.plantdoc_semantic_schema import health_prediction
from scripts.prepare_native_structured_train_qa import checked, crop_label, digest

ROOT = Path(__file__).resolve().parents[1]


def compare(row, metadata):
    if row.get("split") != "train":
        raise PermissionError("Label audit may inspect Train-fit only")
    if row["task_id"] == 1:
        expected = crop_label(metadata.get("crop"))
        observed = parsed_crop(row["answer"])
        kind = "crop"
    elif row["task_id"] == 2:
        disease = metadata.get("disease")
        if (
            not disease
            or len(disease) != 1
            or str(disease[0]).casefold() in ("unknown", "unspecified", "")
        ):
            expected = None
        else:
            expected = "healthy" if str(disease[0]).casefold() == "healthy" else "diseased"
        observed = health_prediction(row["answer"])
        kind = "health"
        answer = row["answer"].strip().casefold().rstrip(".!?")
        question = row.get("question", "").casefold()
        positive_healthy_question = bool(re.search(r"\bhealthy\b", question)) and not re.search(
            r"\b(?:unhealthy|diseased|not|or)\b", question
        )
        if observed == "unknown" and positive_healthy_question and answer in ("yes", "no"):
            if answer == "no" and expected == "healthy":
                return {
                    "status": "explicit_conflict",
                    "kind": kind,
                    "metadata_label": expected,
                    "source_answer_label": "negated_healthy",
                    "scope": "QA polarity contradicts metadata; not an image diagnosis",
                }
            if answer == "yes":
                observed = "healthy"
    else:
        return {"status": "outside_structured_scope"}
    status = (
        "metadata_unresolved"
        if expected is None
        else (
            "answer_unresolved"
            if observed == "unknown"
            else "consistent"
            if observed == expected
            else "explicit_conflict"
        )
    )
    return {
        "status": status,
        "kind": kind,
        "metadata_label": expected,
        "source_answer_label": observed,
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Label audit registration changed")
    c = json.loads(args.config.read_text())
    if (
        c.get("status") != "NATIVE_FIT_LABEL_CONSISTENCY_REGISTERED"
        or c.get("test_allowed") is not False
    ):
        raise PermissionError("Train-only source label consistency required")
    for spec in c["implementation"]:
        checked(spec)
    fit = json.loads(checked(c["fit_public"]).read_text())["records"]
    import torch

    source = torch.load(checked(c["source_manifest"]), map_location="cpu", weights_only=False)
    if source.get("status") != "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN":
        raise ValueError("Wrong audited Train source")
    ids = {r["sample_id"] for r in fit}
    selected = {r["sample_id"]: r for r in source["records"] if r["sample_id"] in ids}
    if set(selected) != ids:
        raise ValueError("Source Train join mismatch")
    counts = defaultdict(Counter)
    conflicts = []
    unresolved = []
    for public in fit:
        row = selected[public["sample_id"]]
        if row["image_sha256"] != public["image_sha256"] or row["question"] != public["question"]:
            raise ValueError("Source image/question identity mismatch")
        s = row["semantics"]
        result = compare(row, {"crop": s.crop, "disease": s.disease})
        kind = result.get("kind", "other")
        counts[kind][result["status"]] += 1
        if result["status"] == "explicit_conflict":
            conflicts.append(
                {
                    "sample_id": row["sample_id"],
                    "image_sha256": row["image_sha256"],
                    "source_category": row["source_category"],
                    "question": row["question"],
                    "original_answer": row["answer"],
                    **result,
                }
            )
        elif result["status"] in ("answer_unresolved", "metadata_unresolved"):
            unresolved.append({"sample_id": row["sample_id"], **result})
    out = ROOT / c["output"]
    out.mkdir(parents=True, exist_ok=False)
    result = {
        "status": "NATIVE_FIT_LABEL_CONSISTENCY_AUDIT_COMPLETE",
        "fit_count": len(fit),
        "counts": {k: dict(v) for k, v in counts.items()},
        "explicit_conflict_count": len(conflicts),
        "metadata_or_text_parse_does_not_certify_image_truth": True,
        "unresolved_not_treated_as_wrong_label": True,
        "source_labels_or_answers_modified": False,
        "confirmation_or_test_labels_read": False,
        "model_forwards": 0,
        "config_sha256": args.sha256,
    }
    (out / "audit_report.json").write_text(json.dumps(result, indent=2) + "\n")
    (out / "explicit_conflicts.json").write_text(
        json.dumps({"records": conflicts}, ensure_ascii=False, indent=2) + "\n"
    )
    (out / "unresolved.json").write_text(json.dumps({"records": unresolved}, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
