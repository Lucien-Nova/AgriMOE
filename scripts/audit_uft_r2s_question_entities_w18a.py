#!/usr/bin/env python3
"""Audit W18-A question entity roles on frozen PlantExpertVQA Train identities."""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.formal import formal_text_sha256
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.question_entity_resolver import (
    EntityCategory,
    QuestionEntityResolution,
    QuestionEntityRoleResolver,
)
from scripts.train_select_uft_r2s_local_entity_probes import deterministic_inner_split
from scripts.train_select_uft_r2s_plant_expansion import (
    expansion_partition,
    old_plant_partition,
)

ENTITY_CATEGORIES: tuple[EntityCategory, ...] = ("crop", "disease")


@dataclass(frozen=True)
class SourceRecord:
    """Question-visible source fields and labels reserved only for offline scoring."""

    question_id: str
    question: str
    task: str
    crop: str
    disease: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--train-manifest", type=Path, required=True)
    parser.add_argument("--r2-train-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def normalize_label(value: object) -> str:
    """Match the canonical PlantExpertVQA label normalization used in UFT."""

    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Verify all identities before reading source question text."""

    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W18-A output: {args.output_dir}")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-A protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18A_FROZEN_TRAIN_ONLY_ENTITY_ROLE_AUDIT":
        raise ValueError("protocol does not authorize W18-A audit")
    for name, path in {
        "train_manifest": args.train_manifest,
        "r2_train_manifest": args.r2_train_manifest,
        "plant_parquet": args.plant_parquet,
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the frozen W18-A protocol")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"implementation changed after W18-A freeze: {relative}")
    return protocol


def load_source_records(
    manifests: dict[str, tuple[Path, int]], parquet_path: Path
) -> tuple[dict[str, list[SourceRecord]], dict[str, SourceRecord], dict[str, Any]]:
    """Resolve disjoint frozen Train pools and validate every visible question hash."""

    manifest_by_id: dict[str, dict[str, Any]] = {}
    ordered_ids: dict[str, list[str]] = {}
    manifest_audit = {}
    for domain_name, (manifest_path, expected_count) in manifests.items():
        manifest = json.loads(manifest_path.read_text())
        manifest_records = manifest["records"]
        if len(manifest_records) != expected_count:
            raise ValueError(f"W18-A {domain_name} count differs from protocol")
        domain_ids = [str(record["question_id"]) for record in manifest_records]
        if len(set(domain_ids)) != len(domain_ids):
            raise ValueError(f"W18-A {domain_name} contains duplicate question IDs")
        overlap = set(domain_ids) & set(manifest_by_id)
        if overlap:
            raise ValueError(f"W18-A frozen Train pools overlap: {sorted(overlap)[:4]}")
        ordered_ids[domain_name] = domain_ids
        manifest_by_id.update(
            {str(record["question_id"]): record for record in manifest_records}
        )
        manifest_audit[domain_name] = {
            "manifest_scope": manifest.get("scope"),
            "manifest_partition": manifest.get("partition"),
            "record_count": len(domain_ids),
        }

    columns = ["qa_id", "question_text", "question_category", "crop", "disease"]
    source_by_id: dict[str, SourceRecord] = {}
    for batch in parquet.ParquetFile(parquet_path).iter_batches(
        batch_size=25_000, columns=columns
    ):
        for row in batch.to_pylist():
            question_id = str(row["qa_id"])
            if question_id not in manifest_by_id:
                continue
            if question_id in source_by_id:
                raise ValueError(f"duplicate source question ID: {question_id}")
            question = str(row["question_text"] or "").strip()
            if formal_text_sha256(question) != manifest_by_id[question_id]["question_sha256"]:
                raise ValueError(f"question identity drift: {question_id}")
            source_by_id[question_id] = SourceRecord(
                question_id=question_id,
                question=question,
                task=str(row["question_category"] or "").strip(),
                crop=normalize_label(row["crop"]),
                disease=normalize_label(row["disease"]),
            )
        if len(source_by_id) == len(manifest_by_id):
            break
    missing = sorted(set(manifest_by_id).difference(source_by_id))
    if missing:
        raise ValueError(f"frozen Train IDs are missing from Parquet: {missing[:4]}")
    domains = {
        domain_name: [source_by_id[question_id] for question_id in question_ids]
        for domain_name, question_ids in ordered_ids.items()
    }
    return domains, source_by_id, {
        "manifests": manifest_audit,
        "total_disjoint_record_count": len(source_by_id),
        "answers_loaded": False,
    }


def w17_validation_ids(
    local_cache_path: Path,
    expansion_cache_path: Path,
    vocabulary: ConceptVocabulary,
    protocol: dict[str, Any],
) -> dict[str, list[str]]:
    """Rebuild the exact W17 old/new validation identities without model inference."""

    local = torch.load(local_cache_path, map_location="cpu", weights_only=False)
    expansion_cache = torch.load(
        expansion_cache_path, map_location="cpu", weights_only=False
    )
    old = old_plant_partition(local["partitions"]["train"])
    new, expansion_audit = expansion_partition(expansion_cache, vocabulary)
    split = protocol["domains"]["w17_split"]
    _, old_validation, _ = deterministic_inner_split(
        old, float(split["validation_fraction"]), int(split["seed"])
    )
    _, new_validation, _ = deterministic_inner_split(
        new, float(split["validation_fraction"]), int(split["seed"])
    )
    observed = {
        "old_validation": len(old_validation),
        "new_validation": len(new_validation),
    }
    if observed != split["expected_counts"]:
        raise ValueError(f"W18-A reconstructed W17 counts differ: {observed}")
    if expansion_audit != split["expected_expansion_audit"]:
        raise ValueError("W18-A expansion filtering differs from W17")

    def selected_ids(partition: dict[str, Any], indices: torch.Tensor) -> list[str]:
        return [
            str(partition["sample_ids"][int(index)]).removeprefix("r2s-plant:")
            for index in indices
        ]

    old_ids = selected_ids(old, old_validation)
    new_ids = selected_ids(new, new_validation)
    if set(old_ids) & set(new_ids):
        raise ValueError("W18-A old/new validation identities overlap")
    return {
        "old_validation": old_ids,
        "new_validation": new_ids,
        "pooled_w17_validation": old_ids + new_ids,
    }


def _example(
    record: SourceRecord,
    resolution: QuestionEntityResolution,
    category: EntityCategory,
) -> dict[str, Any]:
    return {
        "question_id": record.question_id,
        "question": record.question,
        "task": record.task,
        "reference": getattr(record, category),
        "resolution": resolution.to_dict(),
    }


def audit_entity(
    records: list[SourceRecord],
    resolutions: dict[str, QuestionEntityResolution],
    category: EntityCategory,
    vocabulary_terms: set[str],
    example_limit: int,
) -> dict[str, Any]:
    """Score target precision and comparison safety without feeding labels back."""

    roles = Counter()
    valid_reference_count = 0
    mention_record_count = 0
    target_record_count = 0
    target_scored_count = 0
    target_correct_count = 0
    target_unscored_count = 0
    comparison_sensitive_count = 0
    comparison_false_override_count = 0
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in records:
        resolution = resolutions[record.question_id]
        mentions = resolution.mentions_for(category)
        role = resolution.role_for(category)
        roles[role] += 1
        reference = getattr(record, category)
        reference_valid = reference in vocabulary_terms
        valid_reference_count += int(reference_valid)
        if mentions:
            mention_record_count += 1
        target_terms = {mention.canonical_term for mention in mentions if mention.role == "target"}
        if target_terms:
            target_record_count += 1
            if reference_valid and len(target_terms) == 1:
                target_scored_count += 1
                if next(iter(target_terms)) == reference:
                    target_correct_count += 1
                elif len(examples["target_errors"]) < example_limit:
                    examples["target_errors"].append(
                        _example(record, resolution, category)
                    )
            else:
                target_unscored_count += 1
                if len(examples["target_unscored"]) < example_limit:
                    examples["target_unscored"].append(
                        _example(record, resolution, category)
                    )
        comparison_sensitive = bool(mentions) and (
            bool(resolution.comparison_cues)
            or resolution.task == "detailed_verification"
            or any(mention.role == "comparison" for mention in mentions)
        )
        if comparison_sensitive:
            comparison_sensitive_count += 1
            if target_terms:
                comparison_false_override_count += 1
                if len(examples["comparison_false_overrides"]) < example_limit:
                    examples["comparison_false_overrides"].append(
                        _example(record, resolution, category)
                    )
            elif len(examples["comparison_protected"]) < example_limit:
                examples["comparison_protected"].append(
                    _example(record, resolution, category)
                )
        if role == "ambiguous" and len(examples["ambiguous"]) < example_limit:
            examples["ambiguous"].append(_example(record, resolution, category))
    target_precision = (
        target_correct_count / target_scored_count if target_scored_count else None
    )
    false_override_rate = (
        comparison_false_override_count / comparison_sensitive_count
        if comparison_sensitive_count
        else None
    )
    count = len(records)
    return {
        "record_count": count,
        "valid_reference_count": valid_reference_count,
        "role_record_counts": dict(sorted(roles.items())),
        "mention_record_coverage": mention_record_count / count if count else 0.0,
        "target_record_coverage": (
            target_record_count / valid_reference_count if valid_reference_count else 0.0
        ),
        "target_record_count": target_record_count,
        "target_scored_count": target_scored_count,
        "target_correct_count": target_correct_count,
        "target_unscored_count": target_unscored_count,
        "target_precision": target_precision,
        "comparison_sensitive_count": comparison_sensitive_count,
        "comparison_false_override_count": comparison_false_override_count,
        "comparison_false_override_rate": false_override_rate,
        "examples": dict(examples),
    }


def audit_domain(
    records: list[SourceRecord],
    resolutions: dict[str, QuestionEntityResolution],
    vocabulary: ConceptVocabulary,
    example_limit: int,
) -> dict[str, Any]:
    """Report aggregate and official-category metrics for one frozen domain."""

    aggregate = {
        category: audit_entity(
            records,
            resolutions,
            category,
            set(vocabulary.categories[category]),
            example_limit,
        )
        for category in ENTITY_CATEGORIES
    }
    grouped: dict[str, list[SourceRecord]] = defaultdict(list)
    for record in records:
        grouped[record.task or "unspecified"].append(record)
    by_task = {
        task: {
            category: audit_entity(
                task_records,
                resolutions,
                category,
                set(vocabulary.categories[category]),
                0,
            )
            for category in ENTITY_CATEGORIES
        }
        for task, task_records in sorted(grouped.items())
    }
    return {"record_count": len(records), "aggregate": aggregate, "by_task": by_task}


def evaluate_gate(domains: dict[str, Any], protocol: dict[str, Any]) -> dict[str, Any]:
    """Apply the preregistered precision and false-override thresholds exactly once."""

    gate = protocol["acceptance_gate"]
    checks: dict[str, bool] = {}
    for domain_name in gate["required_domains"]:
        for category in gate["required_categories"]:
            metrics = domains[domain_name]["aggregate"][category]
            prefix = f"{domain_name}:{category}"
            precision = metrics["target_precision"]
            false_override = metrics["comparison_false_override_rate"]
            checks[f"{prefix}:minimum_target_records"] = (
                metrics["target_scored_count"]
                >= int(gate["minimum_target_records"][domain_name])
            )
            checks[f"{prefix}:target_precision"] = (
                precision is not None
                and precision >= float(gate["minimum_target_precision"])
            )
            checks[f"{prefix}:comparison_support"] = (
                metrics["comparison_sensitive_count"]
                >= int(gate["minimum_comparison_records"][domain_name])
            )
            checks[f"{prefix}:comparison_false_override"] = (
                false_override is not None
                and false_override <= float(gate["maximum_comparison_false_override_rate"])
            )
    return {"checks": checks, "passed": all(checks.values())}


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    source_domains, records_by_id, source_audit = load_source_records(
        {
            "full_train": (
                args.train_manifest,
                int(protocol["domains"]["manifest_counts"]["full_train"]),
            ),
            "r2_train_pool": (
                args.r2_train_manifest,
                int(protocol["domains"]["manifest_counts"]["r2_train_pool"]),
            ),
        },
        args.plant_parquet,
    )
    validation_ids = w17_validation_ids(
        args.local_cache, args.expansion_cache, vocabulary, protocol
    )
    r2_question_ids = {record.question_id for record in source_domains["r2_train_pool"]}
    for domain_name, question_ids in validation_ids.items():
        missing = sorted(set(question_ids).difference(r2_question_ids))
        if missing:
            raise ValueError(f"{domain_name} IDs are outside frozen R2 Train: {missing[:4]}")

    resolver = QuestionEntityRoleResolver(
        crops=vocabulary.categories["crop"],
        diseases=vocabulary.categories["disease"],
    )
    # Resolver calls receive only question and task. Labels remain outside the call and
    # are used afterward to estimate precision, so no target leakage is possible.
    resolutions = {
        record.question_id: resolver.resolve(record.question, record.task)
        for record in records_by_id.values()
    }
    domain_records = dict(source_domains)
    domain_records.update(
        {
            domain_name: [records_by_id[question_id] for question_id in question_ids]
            for domain_name, question_ids in validation_ids.items()
        }
    )
    domains = {
        domain_name: audit_domain(
            records,
            resolutions,
            vocabulary,
            int(protocol["reporting"]["example_limit"]),
        )
        for domain_name, records in domain_records.items()
    }
    acceptance = evaluate_gate(domains, protocol)
    report = {
        "format_version": 1,
        "scope": "UFT-R2-S W18-A frozen Train-only question entity role audit",
        "status": (
            "W18A_TRAIN_AUDIT_PASSED"
            if acceptance["passed"]
            else "W18A_TRAIN_AUDIT_FAILED"
        ),
        "protocol_sha256": args.protocol_sha256,
        "source_audit": source_audit,
        "domains": domains,
        "acceptance": acceptance,
        "policy": {
            "answers_loaded": False,
            "labels_passed_to_resolver": False,
            "optimizer_steps": 0,
            "model_forwards": 0,
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
            "multi_seed_authorized": False,
            "w18b_authorized": bool(acceptance["passed"]),
        },
    }
    args.output_dir.mkdir(parents=True)
    output = args.output_dir / "result.json"
    atomic_write_json(output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "acceptance": acceptance,
                "output": str(output.resolve()),
                "output_sha256": sha256_file(output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
