#!/usr/bin/env python3
"""Audit source Train QA annotation applicability; never create inferred confirmation truth."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def check(spec: dict) -> Path:
    p = Path(spec["path"])
    if not p.is_absolute():
        p = ROOT / p
    if digest(p) != spec["sha256"]:
        raise ValueError(f"Annotation audit input changed: {p}")
    return p


def first_pair(record: dict) -> tuple[str, str] | None:
    messages = record.get("conversations", [])
    if (
        len(messages) < 2
        or messages[0].get("from") not in ("human", "user")
        or messages[1].get("from") not in ("gpt", "assistant")
    ):
        return None
    question = str(messages[0].get("value", "")).replace("<image>", "").strip()
    answer = str(messages[1].get("value", "")).strip()
    return (question, answer) if question and answer else None


def question_schema(question: str) -> str:
    q = " ".join(question.casefold().split())
    if re.search(
        r"\b(?:healthy|unhealthy|diseased)\b|\boverall health\b|"
        r"\bhealth (?:status|condition)\b|\bhealth of\b",
        q,
    ):
        return "health_status"
    # Plant species, not crop management, parts, disease names, or symptoms.
    if re.search(
        r"\b(?:what|which)\s+(?:(?:kind|type|species)\s+of\s+)?(?:crop|plant|species)\s+(?:is|are|can|does|do|this|that|shown|seen|pictured)\b",
        q,
    ) or re.search(r"\b(?:identify|name)\s+(?:the\s+)?(?:crop|plant|species)\b", q):
        return "species_direct"
    if re.match(r"^(?:is|are)\s+(?:this|that|these|those|it)\b", q) and re.search(
        r"\b(?:a|an)\s+\w+(?:\s+\w+)?\s+(?:leaf|leaves|plant|crop)\b", q
    ):
        return "potential_species_named_judgment"
    return "other_or_descriptive"


def explicit_health_annotation(answer: str) -> str:
    """Conservative text-evidence status, NOT verified image truth or a target label."""
    a = " ".join(answer.casefold().split())
    if re.search(
        r"\b(?:may|might|could|possibly|probably|uncertain|cannot determine|not clear)\b", a
    ):
        return "uncertain_source_text"
    # Ignore generic recommendations or hypothetical statements as image facts.
    if re.search(r"\b(?:should|recommended|prevent|ensure|keep)\b", a) and not re.search(
        r"\b(?:is|are|looks?|appears?|shows?|exhibits?)\b", a
    ):
        return "advice_not_state"
    if re.search(r"\b(?:not|no|without)\s+(?:clearly\s+)?(?:diseased|infected|unhealthy)\b", a):
        return "negated_state_requires_review"
    diseased = bool(
        re.search(
            r"\b(?:unhealthy|diseased|infected)\b|\bnot\s+(?:entirely\s+)?healthy\b|"
            r"\baffected by\s+(?:a\s+)?disease\b|\bsuffering from\b|"
            r"\b(?:shows?|exhibits?)\s+(?:clear\s+)?(?:signs|symptoms)\s+of\s+"
            r"(?:a\s+)?disease\b",
            a,
        )
    )
    healthy_text = re.sub(r"\bnot\s+(?:entirely\s+)?healthy\b", "", a)
    healthy = bool(
        re.search(
            r"\bhealthy\b|\bdisease[- ]free\b|\bno\s+(?:signs|symptoms)\s+of\s+disease\b",
            healthy_text,
        )
    )
    if healthy and diseased:
        return "conflicting_source_text"
    if diseased:
        return "explicit_diseased_text"
    if healthy:
        return "explicit_healthy_text"
    return "unresolved_source_text"


def answer_surface(answer: str) -> str:
    a = answer.strip()
    if re.fullmatch(r"(?:yes|no)[.!]?", a, re.IGNORECASE):
        return "yes_no_only"
    count = len(re.findall(r"[\w]+(?:[-'][\w]+)*", a))
    return "short_surface_at_most_8_words" if count <= 8 else "descriptive_surface_over_8_words"


def run(config: dict, sha: str):
    source = check(config["source_json"])
    safe = check(config["perceptual_safe_public"])
    freeze = json.loads(check(config["freeze_manifest"]).read_text())
    if freeze.get("status") != "W35_HEAD_CONFIRMATION_FREEZE":
        raise ValueError("Head freeze changed")
    output = ROOT / config["output"]
    output.mkdir(parents=True, exist_ok=False)
    rows = json.loads(source.read_text())
    safe_rows = json.loads(safe.read_text())["records"]
    safe_paths = {str(Path(r["path"]).resolve()): r["image_sha256"] for r in safe_rows}
    candidate_file = check(freeze["files"]["candidates"])
    candidates = json.loads(candidate_file.read_text())["candidates"]

    # Coverage is reported descriptively after source-task assignment only; it
    # never filters records or invents labels/schema to match the head outputs.
    def normalize(x: str) -> str:
        return re.sub(r"\s+", " ", x.casefold().strip())

    counters = defaultdict(Counter)
    review = []
    all_strict_covered = 0
    by_sha = defaultdict(set)
    root = Path(config["image_root"])
    seen = set()
    for index, record in enumerate(rows):
        path = str((root / str(record["image"])).resolve())
        if path not in safe_paths or index in config["previously_inspected_record_indices"]:
            continue
        pair = first_pair(record)
        if pair is None:
            continue
        q, a = pair
        kind = question_schema(q)
        h = safe_paths[path]
        identity = (h, kind, q)
        if identity in seen:
            continue
        seen.add(identity)
        surface = answer_surface(a)
        counters[kind]["records"] += 1
        counters[kind][surface] += 1
        by_sha[kind].add(h)
        health = explicit_health_annotation(a) if kind == "health_status" else "not_health_task"
        if kind == "health_status":
            counters[kind][health] += 1
        dictionary = candidates[
            "General Health Assessment"
            if kind == "health_status"
            else "Plant Species Identification"
        ]
        covered = normalize(a) in {normalize(c) for c in dictionary}
        counters[kind]["literal_fit_inventory_covered_descriptive_only"] += covered
        all_strict_covered += covered
        if kind != "other_or_descriptive":
            review.append(
                {
                    "source_record_index": index,
                    "image_sha256": h,
                    "image_path": path,
                    "question": q,
                    "original_source_answer": a,
                    "question_schema": kind,
                    "answer_surface": surface,
                    "text_evidence_status_not_verified_image_truth": health,
                    "cannot_be_used_as_confirmation_label_without_review": True,
                }
            )
    report = {
        "status": "W35_SUPPLEMENT_ANNOTATION_SCHEMA_AUDIT_COMPLETE",
        "passed_for_confirmation": False,
        "source_qa_count": len(rows),
        "first_turn_only": True,
        "source_task_counts": {
            k: {**dict(c), "unique_images": len(by_sha[k])} for k, c in counters.items()
        },
        "source_health_text_is_not_image_verified_truth": True,
        "source_has_structured_crop_health_labels": False,
        "literal_inventory_coverage_not_used_for_selection": True,
        "reference_texts_not_rewritten_to_fit_candidates": True,
        "new_confirmation_questions_or_targets_created": False,
        "model_forwards": 0,
        "test_forwards": 0,
        "development_forwards": 0,
        "config_sha256": sha,
        "next_action": "ANNOTATION_VERIFICATION_AND_ANSWER_SCHEMA_REGISTRATION_REQUIRED",
    }
    (output / "annotation_review_required_private.json").write_text(
        json.dumps({"records": review}, ensure_ascii=False, indent=2) + "\n"
    )
    (output / "audit_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    )
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--sha256", required=True)
    args = p.parse_args()
    if digest(args.config) != args.sha256:
        raise ValueError("Source-schema audit registration changed")
    c = json.loads(args.config.read_text())
    if (
        c.get("status") != "W35_SUPPLEMENT_ANNOTATION_SCHEMA_AUDIT_REGISTERED"
        or c.get("test_allowed") is not False
    ):
        raise PermissionError("Source Train annotation audit only")
    for spec in c["implementation"]:
        check(spec)
    run(c, args.sha256)


if __name__ == "__main__":
    main()
