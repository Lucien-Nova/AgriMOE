#!/usr/bin/env python3
"""Freeze a model-blind Plant Train-only confirmation manifest for W18-B-D3."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.plant_expert import PLANT_EXPERT_TASKS, plant_expert_task_name
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.question_entity_resolver import QuestionEntityRoleResolver
from scripts.build_uft_r2s_factor_cache import normalized_label, text_sha256

STRATA = ("implicit_disease", "explicit_target", "comparison", "other_absent")
UNIFIED_TASK_TO_ID = {
    "visual_description": 0,
    "plant_identification": 1,
    "health_assessment": 2,
    "disease_identification": 3,
    "visual_symptom_analysis": 4,
    "diagnostic_reasoning": 5,
}
PLANT_TO_UNIFIED_TASK = {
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
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--plant-root", type=Path, required=True)
    parser.add_argument("--local-cache", type=Path, required=True)
    parser.add_argument("--expansion-cache", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--exclude-manifest", type=Path, action="append", default=[])
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists():
        raise FileExistsError(args.output)
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W18-D identity protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "W18D_CONFIRMATION_IDENTITY_BUILD_ONLY":
        raise ValueError("protocol does not authorize W18-D identity construction")
    locked = {
        "plant_parquet": args.plant_parquet,
        "local_cache": args.local_cache,
        "expansion_cache": args.expansion_cache,
        "concept_vocabulary": args.concept_vocabulary,
    }
    for name, path in locked.items():
        if sha256_file(path) != protocol["runtime_inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from the W18-D identity protocol")
    expected_exclusions = protocol["runtime_inputs"]["exclude_manifests"]
    if len(args.exclude_manifest) != len(expected_exclusions):
        raise ValueError("W18-D exclusion-manifest count differs from protocol")
    for path, expected in zip(args.exclude_manifest, expected_exclusions):
        if sha256_file(path) != expected["sha256"]:
            raise ValueError(f"W18-D exclusion manifest changed: {path}")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"W18-D identity implementation changed: {relative}")
    return protocol


def image_rank(seed: int, image_id: str) -> str:
    return hashlib.sha256(f"w18d-prefilter|{seed}|{image_id}".encode()).hexdigest()


def prefilter_images(path: Path, seed: int, count: int) -> tuple[set[str], dict[str, str]]:
    """Select a model-blind image-ID pool before reading questions or labels."""

    unique_paths: dict[str, str] = {}
    for batch in parquet.ParquetFile(path).iter_batches(
        batch_size=50_000, columns=["image_id", "image_path"]
    ):
        for row in batch.to_pylist():
            image_id = str(row["image_id"])
            unique_paths.setdefault(image_id, str(row["image_path"]))
    selected = heapq.nsmallest(
        count, unique_paths, key=lambda image_id: (image_rank(seed, image_id), image_id)
    )
    return set(selected), unique_paths


def consumed_hashes(args: argparse.Namespace) -> set[str]:
    """Combine every prior Train/Calibration/confirmation image identity."""

    local = torch.load(args.local_cache, map_location="cpu", weights_only=False)
    consumed = set()
    for partition in local["partitions"].values():
        consumed.update(partition["image_sha256"])
    expansion = torch.load(args.expansion_cache, map_location="cpu", weights_only=False)
    consumed.update(record["image_sha256"] for record in expansion["records"])
    for path in args.exclude_manifest:
        manifest = json.loads(path.read_text())
        consumed.update(record["image_sha256"] for record in manifest["records"])
    return consumed


def candidate_stratum(task: str, disease_role: str) -> str | None:
    if task == "specific_disease_identification" and disease_role == "absent":
        return "implicit_disease"
    if disease_role == "target":
        return "explicit_target"
    if disease_role == "comparison":
        return "comparison"
    if disease_role == "absent":
        return "other_absent"
    return None


def collect_candidates(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    image_pool: set[str],
    vocabulary: ConceptVocabulary,
) -> dict[tuple[str, str], list[dict[str, Any]]]:
    """Resolve question roles only inside the prefiltered image-ID pool."""

    resolver = QuestionEntityRoleResolver(
        crops=vocabulary.categories["crop"], diseases=vocabulary.categories["disease"]
    )
    crops = set(vocabulary.categories["crop"])
    diseases = set(vocabulary.categories["disease"])
    seed = int(protocol["seed"])
    candidates: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    columns = [
        "qa_id",
        "image_id",
        "image_path",
        "crop",
        "disease",
        "question_text",
        "question_category",
    ]
    for batch in parquet.ParquetFile(args.plant_parquet).iter_batches(
        batch_size=25_000, columns=columns
    ):
        for row in batch.to_pylist():
            image_id = str(row["image_id"])
            if image_id not in image_pool:
                continue
            crop = normalized_label(row["crop"])
            disease = normalized_label(row["disease"])
            if crop not in crops or disease not in diseases:
                continue
            question = str(row["question_text"] or "").strip()
            category = str(row["question_category"] or "").strip()
            question_task = plant_expert_task_name(category)
            unified_task = PLANT_TO_UNIFIED_TASK[question_task]
            resolution = resolver.resolve(question, category)
            role = resolution.role_for("disease")
            stratum = candidate_stratum(question_task, role)
            if stratum is None:
                continue
            target_terms = sorted(
                {
                    mention.canonical_term
                    for mention in resolution.mentions_for("disease")
                    if mention.role == "target"
                }
            )
            if stratum == "explicit_target" and len(target_terms) != 1:
                continue
            domain_value = int(
                hashlib.sha256(f"w18d-domain|{seed}|{image_id}".encode()).hexdigest(), 16
            )
            domain = "a" if domain_value % 2 == 0 else "b"
            qa_id = str(row["qa_id"])
            rank = hashlib.sha256(
                f"w18d-select|{seed}|{domain}|{stratum}|{image_id}|{qa_id}".encode()
            ).hexdigest()
            candidates[(domain, stratum)].append(
                {
                    "question_id": qa_id,
                    "image_id": image_id,
                    "image_relative": str(row["image_path"]),
                    "crop": crop,
                    "disease": disease,
                    "question_sha256": text_sha256(question),
                    "question_category": category,
                    "question_task": question_task,
                    "question_task_id": PLANT_EXPERT_TASKS.index(question_task),
                    "unified_task": unified_task,
                    "task_id": UNIFIED_TASK_TO_ID[unified_task],
                    "disease_role": role,
                    "disease_evidence": target_terms[0] if target_terms else None,
                    "domain": domain,
                    "stratum": stratum,
                    "selection_rank": rank,
                }
            )
    for rows in candidates.values():
        rows.sort(key=lambda row: (row["selection_rank"], row["question_id"]))
    return candidates


def select_records(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    candidates: dict[tuple[str, str], list[dict[str, Any]]],
    consumed: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Fill frozen domain/stratum quotas while enforcing content-level exclusion."""

    selected = []
    selected_images = set()
    audit: Counter[str] = Counter()
    quotas = protocol["selection"]["per_domain_stratum_count"]
    for domain in ("a", "b"):
        for stratum in STRATA:
            needed = int(quotas[stratum])
            for candidate in candidates[(domain, stratum)]:
                if needed == 0:
                    break
                if candidate["image_id"] in selected_images:
                    audit["rejected_selected_image_reuse"] += 1
                    continue
                path = args.plant_root / candidate["image_relative"]
                if not path.is_file():
                    audit["rejected_missing_image"] += 1
                    continue
                image_sha = sha256_file(path)
                if image_sha in consumed:
                    audit["rejected_consumed_content"] += 1
                    continue
                if image_sha in {record["image_sha256"] for record in selected}:
                    audit["rejected_selected_content_reuse"] += 1
                    continue
                record = {
                    **candidate,
                    "image_path": str(path.resolve()),
                    "image_sha256": image_sha,
                }
                selected.append(record)
                selected_images.add(candidate["image_id"])
                needed -= 1
            if needed:
                raise ValueError(f"W18-D lacks {needed} records for {domain}:{stratum}")
    return selected, audit


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    image_pool, all_image_paths = prefilter_images(
        args.plant_parquet,
        int(protocol["seed"]),
        int(protocol["selection"]["prefilter_image_count"]),
    )
    consumed = consumed_hashes(args)
    candidates = collect_candidates(args, protocol, image_pool, vocabulary)
    records, rejection_audit = select_records(args, protocol, candidates, consumed)
    counts = Counter(f"{record['domain']}:{record['stratum']}" for record in records)
    disease_classes = {
        domain: len({record["disease"] for record in records if record["domain"] == domain})
        for domain in ("a", "b")
    }
    minimum_classes = int(protocol["selection"]["minimum_disease_classes_per_domain"])
    if min(disease_classes.values()) < minimum_classes:
        raise ValueError(f"W18-D disease-class support is insufficient: {disease_classes}")
    selected_hashes = {record["image_sha256"] for record in records}
    if selected_hashes & consumed or len(selected_hashes) != len(records):
        raise ValueError("W18-D selected identities overlap consumed or each other")
    output = {
        "format_version": 1,
        "scope": "W18-D one-time Plant Train-only D3 confirmation identities",
        "status": "W18D_CONFIRMATION_IDENTITIES_FROZEN",
        "protocol_sha256": args.protocol_sha256,
        "seed": int(protocol["seed"]),
        "source": {
            "plant_parquet": str(args.plant_parquet.resolve()),
            "plant_parquet_sha256": sha256_file(args.plant_parquet),
            "plant_root": str(args.plant_root.resolve()),
        },
        "selection": {
            "prefilter_rule": "lowest SHA-256(seed|image_id) before reading labels/questions",
            "prefilter_image_count": len(image_pool),
            "source_unique_image_count": len(all_image_paths),
            "selected_count": len(records),
            "domain_stratum_counts": dict(sorted(counts.items())),
            "disease_classes_per_domain": disease_classes,
            "consumed_image_sha256_count": len(consumed),
            "selected_consumed_overlap": 0,
            **dict(rejection_audit),
        },
        "records": records,
        "policy": {
            "source_partition": "PlantExpertVQA Train only",
            "selection_uses_model_outputs": False,
            "answer_text_loaded": False,
            "calibration_forwards": 0,
            "formal_test_or_holdout_forwards": 0,
        },
    }
    atomic_write_json(args.output, output)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
                **output["selection"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
