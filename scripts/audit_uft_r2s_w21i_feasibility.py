#!/usr/bin/env python3
"""Count answer-blind, content-disjoint Plant identities available to W21."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import build_uft_r2s_w19a5_confirmation_manifest as selection


QUESTION_CATEGORIES = (
    "Existence & Sanity Check",
    "Counterfactual Reasoning",
    "Causal Reasoning",
    "Comprehensive Description",
    "Visual Attribute Grounding",
    "Detailed Verification",
    "Specific Disease Identification",
    "General Health Assessment",
    "Plant Species Identification",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plant-train-parquet", type=Path, required=True)
    parser.add_argument("--plant-root", type=Path, required=True)
    parser.add_argument("--formal-registry", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--base-exclusion", type=Path, required=True)
    parser.add_argument("--consumed-manifest", type=Path, action="append", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def manifest_hashes(path: Path) -> set[str]:
    payload = json.loads(path.read_text())
    return {record["image_sha256"] for record in payload["records"]}


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W21 feasibility report: {args.output}")
    base = set(args.base_exclusion.read_text().splitlines())
    consumed = [manifest_hashes(path) for path in args.consumed_manifest]
    boundaries = [base, *consumed]
    pairwise_overlap = {}
    for left in range(len(boundaries)):
        for right in range(left + 1, len(boundaries)):
            pairwise_overlap[f"{left}:{right}"] = len(boundaries[left].intersection(boundaries[right]))
    if any(pairwise_overlap.values()):
        raise ValueError(f"W21 exclusion boundaries overlap: {pairwise_overlap}")
    exclusion = set().union(*boundaries)

    # Every source image is admitted to the answer-blind prefilter. Candidate collection
    # reads question category and precomputed answer hashes, never source answer text.
    prefiltered, source_images = selection.load_image_prefilter(
        args.plant_train_parquet, args.seed, 105_586
    )
    registry, registry_unique_images = selection.load_formal_registry(args.formal_registry)
    protocol = {
        "seed": args.seed,
        "selection": {"question_categories": list(QUESTION_CATEGORIES)},
    }
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    candidates, candidate_audit = selection.collect_candidates(
        protocol,
        args.plant_train_parquet,
        args.plant_root,
        prefiltered,
        registry,
        exclusion,
        vocabulary,
    )
    cell_counts = {}
    cell_unique_images = {}
    for domain in ("a", "b"):
        for category in QUESTION_CATEGORIES:
            rows = candidates[(domain, category)]
            key = f"{domain}:{category}"
            cell_counts[key] = len(rows)
            cell_unique_images[key] = len({row["image_sha256"] for row in rows})

    report = {
        "format_version": 1,
        "scope": "W21 fourth confirmation answer-blind feasibility audit",
        "status": "W21I_FEASIBILITY_AUDIT_COMPLETE",
        "seed": args.seed,
        "inputs": {
            "plant_train_parquet": {"path": str(args.plant_train_parquet.resolve()), "sha256": sha256_file(args.plant_train_parquet)},
            "formal_registry": {"path": str(args.formal_registry.resolve()), "sha256": sha256_file(args.formal_registry)},
            "concept_vocabulary": {"path": str(args.concept_vocabulary.resolve()), "sha256": sha256_file(args.concept_vocabulary)},
            "base_exclusion": {"path": str(args.base_exclusion.resolve()), "sha256": sha256_file(args.base_exclusion)},
            "consumed_manifests": [
                {"path": str(path.resolve()), "sha256": sha256_file(path)}
                for path in args.consumed_manifest
            ],
        },
        "source_unique_image_count": len(source_images),
        "registry_unique_image_count": registry_unique_images,
        "boundary_hash_counts": [len(boundary) for boundary in boundaries],
        "pairwise_overlap": pairwise_overlap,
        "combined_exclusion_hash_count": len(exclusion),
        "candidate_question_counts": cell_counts,
        "candidate_unique_image_counts": cell_unique_images,
        "candidate_audit": dict(sorted(candidate_audit.items())),
        "policy": {
            "model_modules_loaded": 0,
            "model_forwards": 0,
            "answer_text_loaded": False,
            "parameter_updates": 0,
            "calibration_forwards": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
