#!/usr/bin/env python3
"""Freeze model-blind, content-disjoint W19-A5 confirmation identities."""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from agrimoe.data import ConceptVocabulary
from agrimoe.data.plant_expert import normalize_plant_expert_label
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts.build_uft_r2s_factor_cache import text_sha256
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)


EXPECTED_STATUS = "W19A5_CONTENT_DISJOINT_CONFIRMATION_IDENTITY_BUILD_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def nested_value(payload: dict[str, Any], field: str) -> Any:
    value: Any = payload
    for key in field.split("."):
        value = value[key]
    return value


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify immutable parents and data sources before selecting an identity."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W19-A5 identity construction")
    if args.output.resolve() != resolve_workspace_path(protocol["output"]).resolve():
        raise ValueError("W19-A5 output path differs from the preregistration")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W19-A5 manifest: {args.output}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        payload = json.loads(path.read_text())
        if payload.get("status") != specification["required_status"]:
            raise ValueError(f"parent {name} has not reached its required status")
        if "required_decision" in specification:
            required = specification["required_decision"]
            if nested_value(payload, required["field"]) != required["value"]:
                raise ValueError(f"parent {name} does not authorize identity construction")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        path = resolve_workspace_path(specification["path"])
        if name == "plant_root":
            if not path.is_dir():
                raise FileNotFoundError(path)
            runtime_inputs[name] = {"path": str(path.resolve()), "is_directory": True}
            continue
        runtime_inputs[name] = verify_file(
            path, specification["sha256"], name
        )

    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation[relative] = verify_file(path, expected, relative)
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def prefilter_rank(seed: int, image_id: str) -> str:
    return hashlib.sha256(f"w19a5-prefilter|{seed}|{image_id}".encode()).hexdigest()


def domain_name(seed: int, image_id: str) -> str:
    digest = hashlib.sha256(f"w19a5-domain|{seed}|{image_id}".encode()).hexdigest()
    return "a" if int(digest, 16) % 2 == 0 else "b"


def candidate_rank(
    seed: int, domain: str, category: str, image_id: str, question_id: str
) -> str:
    value = f"w19a5-select|{seed}|{domain}|{category}|{image_id}|{question_id}"
    return hashlib.sha256(value.encode()).hexdigest()


def load_image_prefilter(
    path: Path, seed: int, count: int
) -> tuple[set[str], dict[str, str]]:
    """Rank only image identity before reading question text or labels."""

    unique_paths: dict[str, str] = {}
    for batch in parquet.ParquetFile(path).iter_batches(
        batch_size=50_000, columns=["image_id", "image_path"]
    ):
        for row in batch.to_pylist():
            image_id = str(row["image_id"])
            image_path = str(row["image_path"])
            previous = unique_paths.setdefault(image_id, image_path)
            if previous != image_path:
                raise ValueError(f"Plant Train image path drift for {image_id}")
    selected = heapq.nsmallest(
        count,
        unique_paths,
        key=lambda image_id: (prefilter_rank(seed, image_id), image_id),
    )
    if len(selected) != count:
        raise ValueError("Plant Train cannot satisfy the preregistered image prefilter")
    return set(selected), unique_paths


def load_formal_registry(path: Path) -> tuple[dict[str, dict[str, str]], int]:
    """Load pre-existing hashes without reading answer text from the source Parquet."""

    columns = [
        "dataset",
        "split",
        "question_id",
        "image_path",
        "image_sha256",
        "question_sha256",
        "answer_sha256",
    ]
    registry: dict[str, dict[str, str]] = {}
    unique_images: set[str] = set()
    for batch in parquet.ParquetFile(path).iter_batches(
        batch_size=100_000, columns=columns
    ):
        for row in batch.to_pylist():
            if row["dataset"] != "PlantExpertVQA" or row["split"] != "train":
                continue
            question_id = str(row["question_id"])
            record = {
                "image_path": str(Path(row["image_path"]).resolve()),
                "image_sha256": str(row["image_sha256"]),
                "question_sha256": str(row["question_sha256"]),
                "answer_sha256": str(row["answer_sha256"]),
            }
            if question_id in registry and registry[question_id] != record:
                raise ValueError(f"formal registry contains conflicting {question_id}")
            registry[question_id] = record
            unique_images.add(record["image_path"])
    if not registry:
        raise ValueError("formal registry has no PlantExpertVQA Train records")
    return registry, len(unique_images)


def collect_candidates(
    protocol: dict[str, Any],
    parquet_path: Path,
    plant_root: Path,
    prefiltered_images: set[str],
    registry: dict[str, dict[str, str]],
    exclusion_hashes: set[str],
    vocabulary: ConceptVocabulary,
) -> tuple[dict[tuple[str, str], list[dict[str, Any]]], Counter[str]]:
    """Build ranked candidates without loading the source answer column."""

    seed = int(protocol["seed"])
    allowed_categories = set(protocol["selection"]["question_categories"])
    crop_vocabulary = set(vocabulary.categories["crop"])
    disease_vocabulary = set(vocabulary.categories["disease"])
    candidates: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    audit: Counter[str] = Counter()
    columns = [
        "qa_id",
        "image_id",
        "image_path",
        "crop",
        "disease",
        "question_text",
        "question_category",
    ]
    for batch in parquet.ParquetFile(parquet_path).iter_batches(
        batch_size=25_000, columns=columns
    ):
        for row in batch.to_pylist():
            image_id = str(row["image_id"])
            if image_id not in prefiltered_images:
                continue
            category = str(row["question_category"] or "").strip()
            if category not in allowed_categories:
                audit["rejected_unregistered_category"] += 1
                continue
            question_id = str(row["qa_id"])
            formal = registry.get(question_id)
            if formal is None:
                raise ValueError(f"formal registry is missing question {question_id}")
            image_path = (plant_root / str(row["image_path"])).resolve()
            if str(image_path) != formal["image_path"]:
                raise ValueError(f"formal image path differs for {question_id}")
            if formal["image_sha256"] in exclusion_hashes:
                audit["rejected_consumed_content"] += 1
                continue
            observed_question_sha256 = text_sha256(row["question_text"])
            if observed_question_sha256 != formal["question_sha256"]:
                raise ValueError(f"question identity differs for {question_id}")
            if not formal["answer_sha256"]:
                raise ValueError(f"formal answer hash is empty for {question_id}")

            crop = normalize_plant_expert_label(str(row["crop"] or ""))
            disease = normalize_plant_expert_label(str(row["disease"] or ""))
            domain = domain_name(seed, image_id)
            candidates[(domain, category)].append(
                {
                    "question_id": question_id,
                    "image_id": image_id,
                    "image_relative": str(row["image_path"]),
                    "image_path": str(image_path),
                    "image_sha256": formal["image_sha256"],
                    "question_sha256": formal["question_sha256"],
                    "answer_sha256": formal["answer_sha256"],
                    "question_category": category,
                    "crop_metric_label": crop if crop in crop_vocabulary else None,
                    "disease_metric_label": disease
                    if disease in disease_vocabulary
                    else None,
                    "domain": domain,
                    "selection_rank": candidate_rank(
                        seed, domain, category, image_id, question_id
                    ),
                }
            )
    for rows in candidates.values():
        rows.sort(key=lambda row: (row["selection_rank"], row["question_id"]))
    return candidates, audit


def select_records(
    protocol: dict[str, Any],
    candidates: dict[tuple[str, str], list[dict[str, Any]]],
    exclusion_hashes: set[str],
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Fill every fixed domain/category quota with global content deduplication."""

    quota = int(protocol["selection"]["records_per_domain_category"])
    used_image_ids: set[str] = set()
    used_image_hashes: set[str] = set()
    selected = []
    audit: Counter[str] = Counter()
    for domain in protocol["selection"]["domains"]:
        for category in protocol["selection"]["question_categories"]:
            accepted = 0
            for candidate in candidates[(domain, category)]:
                if candidate["image_id"] in used_image_ids:
                    audit["rejected_selected_image_id_reuse"] += 1
                    continue
                if candidate["image_sha256"] in used_image_hashes:
                    audit["rejected_selected_content_reuse"] += 1
                    continue
                if candidate["image_sha256"] in exclusion_hashes:
                    raise ValueError("consumed content survived candidate filtering")
                image_path = Path(candidate["image_path"])
                if not image_path.is_file():
                    raise FileNotFoundError(image_path)
                if sha256_file(image_path) != candidate["image_sha256"]:
                    raise ValueError(f"selected raw image changed: {image_path}")
                selected.append(candidate)
                used_image_ids.add(candidate["image_id"])
                used_image_hashes.add(candidate["image_sha256"])
                accepted += 1
                if accepted == quota:
                    break
            if accepted != quota:
                raise ValueError(
                    f"W19-A5 lacks {quota - accepted} records for {domain}:{category}"
                )
    return selected, audit


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    inputs = protocol["runtime_inputs"]
    parquet_path = resolve_workspace_path(inputs["plant_train_parquet"]["path"])
    plant_root = resolve_workspace_path(inputs["plant_root"]["path"])
    registry_path = resolve_workspace_path(inputs["formal_registry"]["path"])
    exclusion_path = resolve_workspace_path(inputs["complete_image_exclusion"]["path"])
    exclusion_hashes = set(exclusion_path.read_text().splitlines())
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(inputs["concept_vocabulary"]["path"])
    )

    prefiltered, source_images = load_image_prefilter(
        parquet_path,
        int(protocol["seed"]),
        int(protocol["selection"]["prefilter_image_count"]),
    )
    registry, registry_unique_images = load_formal_registry(registry_path)
    candidates, candidate_audit = collect_candidates(
        protocol,
        parquet_path,
        plant_root,
        prefiltered,
        registry,
        exclusion_hashes,
        vocabulary,
    )
    records, selection_rejections = select_records(
        protocol, candidates, exclusion_hashes
    )

    domain_category_counts = Counter(
        f"{record['domain']}:{record['question_category']}" for record in records
    )
    selected_image_ids = {record["image_id"] for record in records}
    selected_hashes = {record["image_sha256"] for record in records}
    selected_exclusion_overlap = len(selected_hashes.intersection(exclusion_hashes))
    expected = protocol["acceptance"]
    checks = {
        "source_unique_image_count": len(source_images)
        == int(expected["source_unique_image_count"]),
        "registry_unique_image_count_matches_source": registry_unique_images
        == len(source_images),
        "prefilter_image_count": len(prefiltered)
        == int(expected["prefilter_image_count"]),
        "complete_exclusion_hash_count": len(exclusion_hashes)
        == int(expected["complete_exclusion_hash_count"]),
        "selected_count": len(records) == int(expected["selected_count"]),
        "domain_count": len({record["domain"] for record in records})
        == int(expected["domain_count"]),
        "question_category_count": len(
            {record["question_category"] for record in records}
        )
        == int(expected["question_category_count"]),
        "each_domain_category_count": all(
            count == int(expected["each_domain_category_count"])
            for count in domain_category_counts.values()
        )
        and len(domain_category_counts)
        == int(expected["domain_count"]) * int(expected["question_category_count"]),
        "unique_image_id_count": len(selected_image_ids)
        == int(expected["unique_image_id_count"]),
        "unique_image_sha256_count": len(selected_hashes)
        == int(expected["unique_image_sha256_count"]),
        "selected_exclusion_overlap": selected_exclusion_overlap
        == int(expected["selected_exclusion_overlap"]),
        "all_selected_raw_hashes_reverified": True,
        "all_question_hashes_match_formal_registry": True,
        "all_answer_hashes_sourced_from_formal_registry": all(
            bool(record["answer_sha256"]) for record in records
        ),
        "model_forwards": int(expected["model_forwards"]) == 0,
        "parameter_updates": int(expected["parameter_updates"]) == 0,
    }
    if not all(checks.values()):
        raise RuntimeError(f"W19-A5 identity acceptance failed: {checks}")

    manifest = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": "W19A5_CONTENT_DISJOINT_CONFIRMATION_IDENTITIES_FROZEN",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "selection": {
            "seed": int(protocol["seed"]),
            "source_unique_image_count": len(source_images),
            "registry_unique_image_count": registry_unique_images,
            "prefilter_image_count": len(prefiltered),
            "complete_exclusion_hash_count": len(exclusion_hashes),
            "selected_count": len(records),
            "domain_category_counts": dict(sorted(domain_category_counts.items())),
            "unique_image_id_count": len(selected_image_ids),
            "unique_image_sha256_count": len(selected_hashes),
            "selected_exclusion_overlap": selected_exclusion_overlap,
            "candidate_audit": dict(sorted(candidate_audit.items())),
            "selection_rejection_audit": dict(sorted(selection_rejections.items())),
            "selection_uses_model_outputs": False,
            "answer_text_loaded": False,
        },
        "engineering_checks": checks,
        "records": records,
        "policy_audit": {
            "model_modules_loaded": 0,
            "model_forwards": 0,
            "parameter_updates": 0,
            "answer_text_loaded": False,
            "calibration_forwards": 0,
            "old_holdout_forwards": 0,
            "w18d_confirmation_forwards": 0,
            "formal_test_forwards": 0,
            "confirmation_consumed": False,
        },
    }
    atomic_write_json(args.output, manifest)
    print(
        json.dumps(
            {
                "output": str(args.output.resolve()),
                "sha256": sha256_file(args.output),
                "status": manifest["status"],
                **manifest["selection"],
            },
            indent=2,
            ensure_ascii=False,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
