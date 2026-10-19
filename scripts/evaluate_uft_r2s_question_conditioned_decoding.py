#!/usr/bin/env python3
"""Re-score frozen W4 predictions with preregistered Train-only answer retrieval."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.entity_retrieval_decoding import (
    EntityAnswerRecord,
    TrainOnlyDiseaseAnswerIndex,
    question_conditioned_identification_answer,
)
from scripts.evaluate_uft_r2s_closed_set_decoding import score_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--w4-result", type=Path, required=True)
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W5 result: {args.output}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W5 protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "QUESTION_CONDITIONED_DECODING_CONFIRMATION":
        raise ValueError("protocol does not authorize W5 decoding")
    paths = {
        "w4_result": args.w4_result,
        "source_cache": args.source_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }
    for name, path in paths.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W5 protocol")
    root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(root / relative) != expected:
            raise ValueError(f"implementation changed after W5 freeze: {relative}")
    return protocol


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    w4 = json.loads(args.w4_result.read_text())
    if w4.get("winner") != "w41_plant_only":
        raise ValueError("W5 requires the audited W4 Plant-only winner")
    source = load_private_mmap_cache(args.source_cache)
    records_by_id = {record["sample_id"]: record for record in source["records"]}
    train_records = []
    for index in source["partitions"]["train"]:
        record = source["records"][index]
        if record["task"] == "disease_identification":
            train_records.append(
                EntityAnswerRecord(
                    sample_id=record["sample_id"],
                    question=record["question"],
                    answer=record["answer"],
                    disease=record["disease"],
                )
            )
    disease_index = TrainOnlyDiseaseAnswerIndex(train_records)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    source_rows = w4["calibration"]["end_to_end"]["predictions"]
    decoded_rows = []
    audit_counts: Counter[str] = Counter()
    for row in source_rows:
        source_record = records_by_id[row["sample_id"]]
        prediction, audit = question_conditioned_identification_answer(
            row["task"],
            row["prediction"],
            source_record["question"],
            vocabulary.categories["crop"],
            vocabulary.categories["disease"],
            disease_index,
        )
        if audit.get("fallback"):
            audit_counts[f"fallback:{row['task']}"] += 1
        subtype = audit.get("question_subtype")
        if subtype:
            audit_counts[f"subtype:{subtype}"] += 1
        decoded_rows.append({**row, "prediction": prediction})
    score = score_rows(decoded_rows)
    control = w4["calibration"]["end_to_end"]
    checks = {
        "minimum_macro_gain": score["macro_task_token_f1"]
        - control["macro_task_token_f1"]
        >= float(protocol["acceptance"]["minimum_macro_gain"]),
        "minimum_identification_gain": score["identification_token_f1_mean"]
        - control["identification_token_f1_mean"]
        >= float(protocol["acceptance"]["minimum_identification_gain"]),
        "minimum_non_empty_rate": score["non_empty_rate"]
        >= float(protocol["acceptance"]["minimum_non_empty_rate"]),
    }
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W5 question-conditioned Train-only decoding",
        "status": "QUESTION_CONDITIONED_DECODING_PASSED"
        if all(checks.values())
        else "QUESTION_CONDITIONED_DECODING_FAILED",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "control": {
            "macro_task_token_f1": control["macro_task_token_f1"],
            "identification_token_f1_mean": control["identification_token_f1_mean"],
        },
        "score": score,
        "deltas": {
            "macro_task_token_f1": score["macro_task_token_f1"]
            - control["macro_task_token_f1"],
            "identification_token_f1_mean": score["identification_token_f1_mean"]
            - control["identification_token_f1_mean"],
        },
        "checks": checks,
        "decoding_audit": {
            "train_answer_count": len(train_records),
            "counts": dict(sorted(audit_counts.items())),
            "target_labels_used_for_decoding": False,
            "model_forwards": 0,
            "parameter_updates": 0,
            "formal_test_or_holdout_forwards": 0,
        },
    }
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "control": report["control"],
                "score": {
                    "macro_task_token_f1": score["macro_task_token_f1"],
                    "identification_token_f1_mean": score[
                        "identification_token_f1_mean"
                    ],
                    "semantic_diagnostics": score["semantic_diagnostics"],
                },
                "deltas": report["deltas"],
                "checks": checks,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
