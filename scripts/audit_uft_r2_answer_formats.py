#!/usr/bin/env python3
"""Audit Train-only answer schemas before freezing UFT-R2 format supervision."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import math
import re
import statistics
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pyarrow.parquet as parquet

from agrimoe.data.cddm import classify_cddm_question
from agrimoe.data.plant_expert import plant_expert_task_name
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file


CDDM_TASK_MAP = {
    "image_description": "visual_description",
    "crop_identification": "plant_identification",
    "disease_presence": "health_assessment",
    "disease_identification": "disease_identification",
    "symptom_description": "visual_symptom_analysis",
    "disease_diagnosis": "diagnostic_reasoning",
}
PLANT_TASK_MAP = {
    "unspecified": "visual_description",
    "comprehensive_description": "visual_description",
    "plant_species_identification": "plant_identification",
    "existence_sanity_check": "health_assessment",
    "general_health_assessment": "health_assessment",
    "specific_disease_identification": "disease_identification",
    "detailed_verification": "visual_symptom_analysis",
    "visual_attribute_grounding": "visual_symptom_analysis",
    "causal_reasoning": "diagnostic_reasoning",
    "counterfactual_reasoning": "diagnostic_reasoning",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cddm-manifest", type=Path, required=True)
    parser.add_argument("--plant-manifest", type=Path, required=True)
    parser.add_argument("--cddm-annotation", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def normalized_text(value: Any) -> str:
    """Match the formal registry normalization used by the leakage audit."""

    text = unicodedata.normalize("NFKC", html.unescape(str(value or ""))).lower()
    text = re.sub(r"<img>.*?</img>|<image>", " ", text, flags=re.DOTALL)
    return " ".join(text.split())


def text_sha256(value: Any) -> str:
    normalized = normalized_text(value)
    return hashlib.sha256(normalized.encode()).hexdigest() if normalized else ""


def lexical_tokens(value: str) -> list[str]:
    return re.findall(r"[a-z0-9]+(?:[-'][a-z0-9]+)?", normalized_text(value))


def answer_schema(answer: str, answer_type: str) -> str:
    tokens = lexical_tokens(answer)
    normalized_type = normalized_text(answer_type).replace(" ", "_")
    if normalized_type:
        return f"declared:{normalized_type}"
    if tokens and tokens[0] in {"yes", "no"}:
        return "inferred:yes_no_sentence"
    if len(tokens) <= 3:
        return "inferred:very_short"
    if len(tokens) <= 10:
        return "inferred:short"
    if len(tokens) <= 30:
        return "inferred:medium"
    return "inferred:long"


def load_manifest(path: Path, expected_dataset: str) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    payload = json.loads(path.read_text())
    if payload.get("dataset") != expected_dataset:
        raise ValueError(f"unexpected dataset in {path}: {payload.get('dataset')}")
    records = payload.get("records")
    if not isinstance(records, list) or payload.get("record_count") != len(records):
        raise ValueError(f"invalid record count in {path}")
    by_id = {str(record["question_id"]): record for record in records}
    if len(by_id) != len(records):
        raise ValueError(f"duplicate question IDs in {path}")
    return payload, by_id


def iter_cddm(annotation: Path, selected_ids: set[str]) -> Iterable[dict[str, str]]:
    payload = json.loads(annotation.read_text())
    for conversation in payload:
        turns = conversation["conversations"]
        for turn_index in range(0, len(turns) - 1, 2):
            question_id = f"{conversation['id']}:{turn_index // 2}"
            if question_id not in selected_ids:
                continue
            question = str(turns[turn_index].get("value", ""))
            answer = str(turns[turn_index + 1].get("value", ""))
            source_task = classify_cddm_question(question)
            yield {
                "question_id": question_id,
                "question": question,
                "answer": answer,
                "unified_task": CDDM_TASK_MAP[source_task],
                "source_task": source_task,
                "answer_type": "",
            }


def iter_plant(annotation: Path, selected_ids: set[str]) -> Iterable[dict[str, str]]:
    source = parquet.ParquetFile(annotation)
    columns = [
        "qa_id",
        "question_text",
        "answer",
        "answer_type",
        "question_category",
    ]
    for batch in source.iter_batches(batch_size=25_000, columns=columns):
        values = batch.to_pydict()
        for index, raw_id in enumerate(values["qa_id"]):
            question_id = str(raw_id)
            if question_id not in selected_ids:
                continue
            source_task = plant_expert_task_name(str(values["question_category"][index] or ""))
            yield {
                "question_id": question_id,
                "question": str(values["question_text"][index] or ""),
                "answer": str(values["answer"][index] or ""),
                "unified_task": PLANT_TASK_MAP[source_task],
                "source_task": source_task,
                "answer_type": str(values["answer_type"][index] or ""),
            }


def percentile(values: list[int], quantile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * quantile
    lower, upper = math.floor(position), math.ceil(position)
    if lower == upper:
        return float(ordered[lower])
    weight = position - lower
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def summarize_records(records: list[dict[str, str]]) -> dict[str, Any]:
    if not records:
        raise ValueError("cannot summarize an empty answer group")
    lengths = [len(lexical_tokens(record["answer"])) for record in records]
    normalized_answers = [normalized_text(record["answer"]) for record in records]
    schemas = Counter(answer_schema(record["answer"], record["answer_type"]) for record in records)
    first_tokens = [tokens[0] for record in records if (tokens := lexical_tokens(record["answer"]))]
    yes_no_prefix = sum(token in {"yes", "no"} for token in first_tokens)
    top_answers = Counter(normalized_answers).most_common(12)
    return {
        "count": len(records),
        "answer_token_length": {
            "mean": statistics.fmean(lengths),
            "median": statistics.median(lengths),
            "p90": percentile(lengths, 0.90),
            "p95": percentile(lengths, 0.95),
            "maximum": max(lengths),
        },
        "yes_no_prefix_count": yes_no_prefix,
        "yes_no_prefix_rate": yes_no_prefix / len(records),
        "unique_normalized_answer_count": len(set(normalized_answers)),
        "schema_counts": dict(sorted(schemas.items())),
        "top_normalized_answers": [
            {"answer": answer, "count": count} for answer, count in top_answers
        ],
    }


def audit_dataset(
    dataset: str,
    manifest: dict[str, Any],
    manifest_by_id: dict[str, dict[str, Any]],
    source_records: Iterable[dict[str, str]],
) -> dict[str, Any]:
    resolved: dict[str, dict[str, str]] = {}
    hash_mismatches = []
    task_mismatches = []
    for record in source_records:
        question_id = record["question_id"]
        if question_id in resolved:
            raise ValueError(f"duplicate source question ID: {dataset}:{question_id}")
        selected = manifest_by_id[question_id]
        if selected["question_sha256"] != text_sha256(record["question"]):
            hash_mismatches.append({"question_id": question_id, "field": "question"})
        if selected["answer_sha256"] != text_sha256(record["answer"]):
            hash_mismatches.append({"question_id": question_id, "field": "answer"})
        if selected["task"] != record["unified_task"]:
            task_mismatches.append(question_id)
        resolved[question_id] = record

    missing = sorted(set(manifest_by_id) - set(resolved))
    if missing or hash_mismatches or task_mismatches:
        raise ValueError(
            f"{dataset} join failed: missing={len(missing)}, "
            f"hash_mismatches={len(hash_mismatches)}, task_mismatches={len(task_mismatches)}"
        )

    records = list(resolved.values())
    grouped: dict[str, list[dict[str, str]]] = defaultdict(list)
    for record in records:
        grouped[record["unified_task"]].append(record)
    return {
        "manifest_record_count": manifest["record_count"],
        "resolved_record_count": len(records),
        "all_manifest_text_hashes_verified": True,
        "all_manifest_task_mappings_verified": True,
        "overall": summarize_records(records),
        "per_unified_task": {
            task: summarize_records(task_records)
            for task, task_records in sorted(grouped.items())
        },
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite answer-format audit: {args.output}")
    cddm_manifest, cddm_by_id = load_manifest(args.cddm_manifest, "CDDM")
    plant_manifest, plant_by_id = load_manifest(args.plant_manifest, "PlantExpertVQA")

    report = {
        "format_version": 1,
        "scope": "UFT-R2 Train-only answer-format preflight; no model forward",
        "data_boundary": {
            "allowed": ["CDDM UFT Train manifest", "PlantExpertVQA UFT Train manifest"],
            "development_or_test_read": False,
            "model_forward_count": 0,
            "candidate_selection_performed": False,
        },
        "sources": {
            "cddm_manifest": {"path": str(args.cddm_manifest.resolve()), "sha256": sha256_file(args.cddm_manifest)},
            "plant_manifest": {"path": str(args.plant_manifest.resolve()), "sha256": sha256_file(args.plant_manifest)},
            "cddm_train_annotation": {"path": str(args.cddm_annotation.resolve()), "sha256": sha256_file(args.cddm_annotation)},
            "plant_train_annotation": {"path": str(args.plant_parquet.resolve()), "sha256": sha256_file(args.plant_parquet)},
        },
        "datasets": {
            "CDDM": audit_dataset(
                "CDDM", cddm_manifest, cddm_by_id, iter_cddm(args.cddm_annotation, set(cddm_by_id))
            ),
            "PlantExpertVQA": audit_dataset(
                "PlantExpertVQA", plant_manifest, plant_by_id, iter_plant(args.plant_parquet, set(plant_by_id))
            ),
        },
        "allowed_use": [
            "freeze task-balanced sampling strata",
            "define answer-schema auxiliary supervision",
            "size UFT-R2 Train/Calibration manifests",
        ],
        "forbidden_use": [
            "infer UFT-v1 Test performance",
            "select a model checkpoint",
            "modify any frozen Test prediction",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(json.dumps({"output": str(args.output), "sha256": sha256_file(args.output)}, indent=2))


if __name__ == "__main__":
    main()
