#!/usr/bin/env python3
"""Audit whether W22J wrong-image donors are semantic counterfactuals."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W22K_ANSWER_AWARE_DONOR_AUDIT_PREREGISTERED"
TOKEN_PATTERN = re.compile(r"[a-z0-9]+")
STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "be",
    "for",
    "in",
    "is",
    "it",
    "of",
    "on",
    "or",
    "that",
    "the",
    "this",
    "to",
    "with",
    "would",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify the preregistration and every Train-only input before reading data."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22K protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22K")
    expected_output = resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output.resolve():
        raise ValueError("W22K output differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W22K output: {args.output}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        required_status = specification.get("required_status")
        if required_status is not None:
            payload = json.loads(path.read_text())
            if payload.get("status") != required_status:
                raise ValueError(f"W22K parent status differs: {name}")
    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected != "registered_before_implementation":
            raise ValueError("W22K implementation must be frozen before later reuse")
        implementation[relative] = {
            "path": str(path.resolve()),
            "sha256": sha256_file(path),
            "registration": expected,
        }
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
    }


@lru_cache(maxsize=None)
def normalized_tokens(text: str) -> frozenset[str]:
    """Tokenize only for deterministic answer-overlap auditing."""

    return frozenset(
        token
        for token in TOKEN_PATTERN.findall(text.lower().replace("_", " "))
        if token not in STOPWORDS
    )


def answer_jaccard(left: str, right: str) -> float:
    left_tokens = normalized_tokens(left)
    right_tokens = normalized_tokens(right)
    union = left_tokens | right_tokens
    return float(len(left_tokens & right_tokens) / len(union)) if union else 1.0


def answer_polarity(text: str) -> str:
    """Extract only explicit short-answer polarity; all prose remains neutral."""

    normalized = text.strip().lower()
    if normalized.startswith("yes"):
        return "yes"
    if normalized.startswith("no"):
        return "no"
    return "neutral"


def is_healthy(record: dict[str, Any]) -> bool:
    return str(record["disease"]).strip().lower() == "healthy"


def donor_group_key(record: dict[str, Any], category: str) -> str:
    """Reproduce the exact W22F/W22J donor grouping contract."""

    return category if category in source.REPAIRED_CATEGORIES else record["task"]


def candidate_score(
    record: dict[str, Any], donor: dict[str, Any], category: str
) -> tuple[float, ...]:
    """Rank deterministic Train-only counterfactual donors by semantic contrast."""

    opposite_health = float(is_healthy(record) != is_healthy(donor))
    source_polarity = answer_polarity(record["answer"])
    donor_polarity = answer_polarity(donor["answer"])
    opposite_explicit_polarity = float(
        source_polarity in {"yes", "no"}
        and donor_polarity in {"yes", "no"}
        and source_polarity != donor_polarity
    )
    different_disease = float(record["disease"] != donor["disease"])
    different_crop = float(record["crop"] != donor["crop"])
    answer_distance = 1.0 - answer_jaccard(record["answer"], donor["answer"])
    # Visual Attribute Grounding benefits first from healthy/diseased opposition;
    # Detailed Verification benefits first from disease and answer disagreement.
    if category == source.VISUAL_ATTRIBUTE:
        return (
            opposite_health,
            opposite_explicit_polarity,
            answer_distance,
            different_disease,
            different_crop,
        )
    if category == source.DETAILED_VERIFICATION:
        return (
            different_disease,
            opposite_explicit_polarity,
            answer_distance,
            opposite_health,
            different_crop,
        )
    return (
        opposite_explicit_polarity,
        different_disease,
        answer_distance,
        opposite_health,
        different_crop,
    )


def answer_aware_donors(
    payload: dict[str, Any], indices: list[int], categories: dict[str, str]
) -> tuple[dict[int, int], dict[str, Any]]:
    """Choose the strongest available semantic donor without leaving Train."""

    grouped: dict[str, list[int]] = defaultdict(list)
    for index in indices:
        record = payload["records"][index]
        category = categories[record["sample_id"]]
        grouped[donor_group_key(record, category)].append(index)

    donors = {}
    opposite_health_available = Counter()
    for members in grouped.values():
        ordered = sorted(members, key=lambda item: payload["records"][item]["sample_id"])
        for index in ordered:
            record = payload["records"][index]
            category = categories[record["sample_id"]]
            candidates = [
                candidate
                for candidate in ordered
                if payload["records"][candidate]["image_sha256"] != record["image_sha256"]
                and (
                    payload["records"][candidate]["crop"],
                    payload["records"][candidate]["disease"],
                )
                != (record["crop"], record["disease"])
            ]
            if not candidates:
                raise ValueError(f"W22K found no distinct candidate for {index}")
            if any(is_healthy(record) != is_healthy(payload["records"][item]) for item in candidates):
                opposite_health_available[category] += 1
            donors[index] = max(
                candidates,
                key=lambda item: (
                    candidate_score(record, payload["records"][item], category),
                    payload["records"][item]["sample_id"],
                ),
            )
    return donors, {"opposite_health_available": dict(opposite_health_available)}


def pair_rows(
    payload: dict[str, Any],
    indices: list[int],
    donors: dict[int, int],
    categories: dict[str, str],
) -> list[dict[str, Any]]:
    """Create compact pair-level semantics without exporting answer text."""

    rows = []
    for index in indices:
        record = payload["records"][index]
        donor = payload["records"][donors[index]]
        rows.append(
            {
                "sample_id": record["sample_id"],
                "donor_sample_id": donor["sample_id"],
                "task": record["task"],
                "source_category": categories[record["sample_id"]],
                "content_distinct": record["image_sha256"] != donor["image_sha256"],
                "entity_distinct": (record["crop"], record["disease"])
                != (donor["crop"], donor["disease"]),
                "different_crop": record["crop"] != donor["crop"],
                "different_disease": record["disease"] != donor["disease"],
                "opposite_health": is_healthy(record) != is_healthy(donor),
                "exact_answer_match": record["answer"].strip().lower()
                == donor["answer"].strip().lower(),
                "same_answer_polarity": answer_polarity(record["answer"])
                == answer_polarity(donor["answer"]),
                "answer_jaccard": answer_jaccard(record["answer"], donor["answer"]),
            }
        )
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate the pair semantics used for the next-candidate decision."""

    if not rows:
        raise ValueError("cannot summarize an empty W22K group")
    jaccards = np.asarray([row["answer_jaccard"] for row in rows], dtype=np.float64)
    boolean_keys = (
        "content_distinct",
        "entity_distinct",
        "different_crop",
        "different_disease",
        "opposite_health",
        "exact_answer_match",
        "same_answer_polarity",
    )
    return {
        "sample_count": len(rows),
        **{
            f"{key}_fraction": float(np.mean([row[key] for row in rows]))
            for key in boolean_keys
        },
        "mean_answer_jaccard": float(jaccards.mean()),
        "p90_answer_jaccard": float(np.quantile(jaccards, 0.9)),
        "answer_jaccard_ge_0_7_fraction": float(np.mean(jaccards >= 0.7)),
    }


def grouped_summary(rows: list[dict[str, Any]], key: str) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in rows:
        grouped[row[key]].append(row)
    return {name: summarize(group) for name, group in sorted(grouped.items())}


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    cache_path = resolve_workspace_path(protocol["parents"]["expanded_cache"]["path"])
    parquet_path = resolve_workspace_path(protocol["parents"]["plant_train_parquet"]["path"])
    payload = load_private_mmap_cache(cache_path)
    indices = list(payload["partitions"]["train"])
    if len(indices) != int(protocol["audit_contract"]["training_records"]):
        raise ValueError("W22K Train record count differs from the preregistration")
    categories, category_audit = source.source_categories(payload, parquet_path)

    current_donors = source.donor_groups(payload, indices, categories)
    proposed_donors, availability = answer_aware_donors(payload, indices, categories)
    current_rows = pair_rows(payload, indices, current_donors, categories)
    proposed_rows = pair_rows(payload, indices, proposed_donors, categories)
    current_by_category = grouped_summary(current_rows, "source_category")
    proposed_by_category = grouped_summary(proposed_rows, "source_category")

    visual_current = current_by_category[source.VISUAL_ATTRIBUTE]
    visual_proposed = proposed_by_category[source.VISUAL_ATTRIBUTE]
    detailed_current = current_by_category[source.DETAILED_VERIFICATION]
    thresholds = protocol["decision_thresholds"]
    checks = {
        "all_current_donors_content_distinct": summarize(current_rows)[
            "content_distinct_fraction"
        ]
        == 1.0,
        "visual_current_same_health_is_high": (
            1.0 - visual_current["opposite_health_fraction"]
            >= float(thresholds["minimum_visual_current_same_health_fraction"])
        ),
        "visual_answer_aware_opposite_health_is_high": (
            visual_proposed["opposite_health_fraction"]
            >= float(thresholds["minimum_visual_proposed_opposite_health_fraction"])
        ),
        "detailed_current_answers_are_already_distinct": (
            detailed_current["mean_answer_jaccard"]
            <= float(thresholds["maximum_detailed_current_mean_answer_jaccard"])
            and detailed_current["exact_answer_match_fraction"]
            <= float(thresholds["maximum_detailed_current_exact_answer_match_fraction"])
        ),
    }
    if not checks["all_current_donors_content_distinct"]:
        raise RuntimeError("W22K detected matched content in the current donor stream")

    changed = sum(current_donors[index] != proposed_donors[index] for index in indices)
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W22K_ANSWER_AWARE_DONOR_AUDIT_COMPLETE",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256_file(args.protocol),
        "artifact_audit": artifact_audit,
        "category_audit": category_audit,
        "selection_audit": {
            "partition": "train",
            "record_count": len(indices),
            "answer_text_exported": False,
            "donor_changed_count": changed,
            "donor_changed_fraction": float(changed / len(indices)),
            **availability,
        },
        "current_donors": {
            "overall": summarize(current_rows),
            "by_task": grouped_summary(current_rows, "task"),
            "by_source_category": current_by_category,
        },
        "answer_aware_donors": {
            "overall": summarize(proposed_rows),
            "by_task": grouped_summary(proposed_rows, "task"),
            "by_source_category": proposed_by_category,
        },
        "decision_checks": checks,
        "diagnosis": {
            "visual_attribute_donor_contract_deficient": bool(
                checks["visual_current_same_health_is_high"]
                and checks["visual_answer_aware_opposite_health_is_high"]
            ),
            "detailed_verification_donor_semantics_primary_bottleneck": not bool(
                checks["detailed_current_answers_are_already_distinct"]
            ),
            "next_candidate_constraint": (
                "Use answer-aware opposite-health donors for Visual Attribute Grounding; "
                "do not claim donor semantics alone explains Detailed Verification, and "
                "pair its strict donors with a decoder-conditioning capacity repair."
            ),
        },
        "policy_audit": {
            "train_partition_only": True,
            "model_parameter_updates": 0,
            "optimizer_steps": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output, result)
    print(json.dumps({"status": result["status"], "diagnosis": result["diagnosis"]}, indent=2))


if __name__ == "__main__":
    main()
