#!/usr/bin/env python3
"""Audit and freeze the data boundary for AgriMoE Unified Final Training."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import pyarrow.parquet as parquet


EVALUATION_ROLES = {
    "fixed_test_candidate",
    "independent_test_candidate",
    "unscorable_test",
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".tif", ".tiff"}
TRAINING_WEIGHTS = {
    "CDDM": 0.20,
    "PlantExpertVQA": 0.20,
    "AgroInstruct": 0.20,
    "Agriculture-Vision": 0.15,
    "BigEarthNet-S2": 0.10,
    "SICKLE": 0.10,
    "WHU-Hi": 0.05,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--holdout-size", type=int, default=256)
    parser.add_argument("--holdout-seed", type=int, default=20260809)
    parser.add_argument("--reuse-agriculture-audit-dir", type=Path)
    return parser.parse_args()


def sha256_file(path: Path, chunk_size: int = 4 * 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_json(payload: Any) -> str:
    encoded = json.dumps(
        payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n")


def stable_rank(namespace: str, identity: str, seed: int) -> str:
    return hashlib.sha256(f"{namespace}:{seed}:{identity}".encode("utf-8")).hexdigest()


def load_manifest(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict) or not isinstance(payload.get("records"), list):
        raise ValueError(f"unsupported retained manifest: {path}")
    return payload


def manifest_image_hashes(
    payload: dict[str, Any], registry_path_hashes: dict[str, str]
) -> tuple[set[str], list[str]]:
    """Resolve selected RGB files and return exact content hashes plus missing paths."""

    hashes: set[str] = set()
    missing: list[str] = []
    for record in payload["records"]:
        image_key = str(record["image_key"])
        # AgroInstruct image keys were already content hashes from the ZIP admission audit.
        if len(image_key) == 64 and all(char in "0123456789abcdef" for char in image_key):
            hashes.add(image_key)
            continue
        image_path = Path(record["image_reference"])
        if not image_path.is_file():
            missing.append(str(image_path))
            continue
        registered_hash = registry_path_hashes.get(str(image_path))
        hashes.add(registered_hash or sha256_file(image_path))
    return hashes, missing


def load_registry(
    path: Path,
) -> tuple[dict[str, Any], dict[str, set[str]], dict[str, str]]:
    columns = [
        "dataset",
        "split",
        "role",
        "image_exists",
        "image_path",
        "image_sha256",
        "question_sha256",
        "answer_sha256",
    ]
    table = parquet.read_table(path, columns=columns)
    frame = table.to_pandas()
    inventory: dict[str, Any] = {}
    evaluation_hashes: dict[str, set[str]] = defaultdict(set)
    path_hashes: dict[str, str] = {}
    for (dataset, role, split), group in frame.groupby(
        ["dataset", "role", "split"], dropna=False, sort=True
    ):
        dataset_name = str(dataset)
        role_name = str(role)
        inventory.setdefault(dataset_name, []).append(
            {
                "role": role_name,
                "split": str(split),
                "qa_rows": int(len(group)),
                "unique_image_hashes": int(group["image_sha256"].replace("", None).nunique()),
                "unique_question_hashes": int(
                    group["question_sha256"].replace("", None).nunique()
                ),
                "image_exists_rows": int(group["image_exists"].fillna(False).sum()),
            }
        )
        if role_name in EVALUATION_ROLES:
            evaluation_hashes[dataset_name].update(
                value for value in group["image_sha256"].tolist() if value
            )
        for image_path, image_hash in zip(group["image_path"], group["image_sha256"]):
            if image_path and image_hash:
                path_hashes[str(image_path)] = image_hash
    return (
        {"row_count": int(table.num_rows), "datasets": inventory},
        evaluation_hashes,
        path_hashes,
    )


def registry_eval_text_sets(path: Path) -> tuple[set[str], set[tuple[str, str]]]:
    table = parquet.read_table(
        path, columns=["role", "question_sha256", "answer_sha256"]
    )
    questions: set[str] = set()
    pairs: set[tuple[str, str]] = set()
    for batch in table.to_batches(max_chunksize=200_000):
        rows = batch.to_pylist()
        for row in rows:
            if row["role"] not in EVALUATION_ROLES:
                continue
            question = row["question_sha256"] or ""
            answer = row["answer_sha256"] or ""
            if question:
                questions.add(question)
            if question and answer:
                pairs.add((question, answer))
    return questions, pairs


def audit_selected_rgb_manifests(
    paths: dict[str, Path],
    evaluation_hashes: dict[str, set[str]],
    registry_path_hashes: dict[str, str],
    evaluation_questions: set[str],
    evaluation_qa_pairs: set[tuple[str, str]],
) -> tuple[dict[str, Any], set[str]]:
    report: dict[str, Any] = {}
    all_training_hashes: set[str] = set()
    for dataset, path in paths.items():
        payload = load_manifest(path)
        image_hashes, missing = manifest_image_hashes(payload, registry_path_hashes)
        question_hashes = {
            str(record["question_sha256"])
            for record in payload["records"]
            if record.get("question_sha256")
        }
        qa_pairs = {
            (str(record["question_sha256"]), str(record["answer_sha256"]))
            for record in payload["records"]
            if record.get("question_sha256") and record.get("answer_sha256")
        }
        overlaps = {
            eval_dataset: len(image_hashes & hashes)
            for eval_dataset, hashes in evaluation_hashes.items()
            if eval_dataset in {"EarthVQA", "AgMMU", "AgroMind"}
        }
        report[dataset] = {
            "manifest": str(path),
            "manifest_sha256": sha256_file(path),
            "selected_qa_records": int(payload["record_count"]),
            "unique_selected_images": len(image_hashes),
            "missing_selected_image_count": len(missing),
            "missing_selected_images": missing[:20],
            "evaluation_image_overlap_counts": overlaps,
            # Repeated generic questions are reported, but only exact QA pairs are leakage evidence.
            "evaluation_question_template_overlap_count": len(
                question_hashes & evaluation_questions
            ),
            "evaluation_exact_qa_overlap_count": len(qa_pairs & evaluation_qa_pairs),
            "passed": not missing and not any(overlaps.values()),
        }
        all_training_hashes.update(image_hashes)
    return report, all_training_hashes


def prepare_safe_rgb_manifests(
    source_paths: dict[str, Path],
    output_dir: Path,
    evaluation_hashes: dict[str, set[str]],
    registry_path_hashes: dict[str, str],
) -> dict[str, Path]:
    """Create UFT-specific copies after removing images shared with evaluation-only sets."""

    forbidden_hashes = set().union(
        *(evaluation_hashes.get(dataset, set()) for dataset in ("EarthVQA", "AgMMU", "AgroMind"))
    )
    prepared: dict[str, Path] = {}
    for dataset, source_path in source_paths.items():
        source = load_manifest(source_path)
        retained_records = []
        excluded_records = []
        excluded_hashes: set[str] = set()
        for record in source["records"]:
            image_key = str(record["image_key"])
            if len(image_key) == 64 and all(
                character in "0123456789abcdef" for character in image_key
            ):
                image_hash = image_key
            else:
                image_hash = registry_path_hashes.get(str(record["image_reference"]), "")
                if not image_hash:
                    image_hash = sha256_file(Path(record["image_reference"]))
            if image_hash in forbidden_hashes:
                excluded_records.append(
                    {
                        "question_id": record["question_id"],
                        "image_reference": record["image_reference"],
                        "image_sha256": image_hash,
                        "reason": "exact image duplicate with evaluation-only dataset",
                    }
                )
                excluded_hashes.add(image_hash)
            else:
                retained_records.append(record)
        output = {
            "format_version": 1,
            "dataset": dataset,
            "partition": "UFT-Train",
            "scope": "UFT RGB training after evaluation-only image exclusion",
            "parent_manifest": str(source_path),
            "parent_manifest_sha256": sha256_file(source_path),
            "record_count": len(retained_records),
            "excluded_record_count": len(excluded_records),
            "excluded_unique_image_count": len(excluded_hashes),
            "task_counts": dict(Counter(record["task"] for record in retained_records)),
            "records": retained_records,
            "exclusions": excluded_records,
        }
        output_path = output_dir / f"uft_{dataset.lower()}_train.json"
        write_json(output_path, output)
        prepared[dataset] = output_path
    return prepared


def all_image_paths(root: Path) -> Iterable[Path]:
    for path in root.rglob("*"):
        if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES:
            yield path


def audit_agriculture_vision(
    dataset_root: Path,
    audit_path: Path,
    agromind_root: Path,
    evaluation_hashes: dict[str, set[str]],
) -> tuple[dict[str, Any], list[dict[str, str]], set[str]]:
    audit = json.loads(audit_path.read_text())
    split_counts = {item["split"]: int(item["sample_count"]) for item in audit["splits"]}
    agromind_by_name: dict[str, list[Path]] = defaultdict(list)
    for path in all_image_paths(agromind_root):
        agromind_by_name[path.name].append(path)

    train_rgb_root = dataset_root / "train" / "images" / "rgb"
    excluded: list[dict[str, str]] = []
    train_hashes: set[str] = set()
    for position, image_path in enumerate(sorted(train_rgb_root.glob("*.jpg")), start=1):
        image_hash = sha256_file(image_path)
        train_hashes.add(image_hash)
        # Basename matching limits extra hashing while final equality remains content-based.
        for external_path in agromind_by_name.get(image_path.name, []):
            if sha256_file(external_path) == image_hash:
                excluded.append(
                    {
                        "sample_id": image_path.stem,
                        "training_image": str(image_path),
                        "evaluation_image": str(external_path),
                        "image_sha256": image_hash,
                        "reason": "exact image duplicate with AgroMind evaluation-only set",
                    }
                )
                break
        if position % 10_000 == 0:
            print(f"hashed Agriculture-Vision RGB train images: {position}", flush=True)

    exact_eval_overlaps = {
        dataset: len(train_hashes & hashes)
        for dataset, hashes in evaluation_hashes.items()
        if dataset in {"EarthVQA", "AgMMU", "AgroMind"}
    }
    excluded_hashes = {item["image_sha256"] for item in excluded}
    report = {
        "dataset_audit": str(audit_path),
        "dataset_audit_sha256": sha256_file(audit_path),
        "split_counts": split_counts,
        "train_rgb_hashed_count": len(train_hashes),
        "evaluation_image_overlap_counts": exact_eval_overlaps,
        "excluded_train_image_count": len(excluded_hashes),
        "uft_train_image_count": split_counts["train"] - len(excluded_hashes),
        "conversion_policy": {
            "unit": "one source tile remains one split identity",
            "modalities": ["RGB", "NIR"],
            "tasks": [
                "anomaly_presence",
                "anomaly_multilabel_identification",
                "anomaly_region_description",
                "anomaly_area_bin",
            ],
            "answer_source": "official nine-class masks; deterministic templates only",
            "pixel_decoder_training": False,
        },
        "passed": audit.get("status") == "aligned"
        and split_counts.get("train") == len(train_hashes),
    }
    return report, excluded, train_hashes - excluded_hashes


def reserve_bigearthnet_holdout(
    metadata_path: Path,
    stage1_manifest_path: Path,
    holdout_size: int,
    seed: int,
) -> tuple[dict[str, Any], dict[str, Any]]:
    metadata = pd.read_parquet(metadata_path)
    stage1_manifest = json.loads(stage1_manifest_path.read_text())
    historically_seen = {str(item["patch_id"]) for item in stage1_manifest["patches"]}
    official_test = metadata[metadata["split"] == "test"].copy()
    official_test["patch_id"] = official_test["patch_id"].astype(str)
    candidates = official_test[~official_test["patch_id"].isin(historically_seen)].copy()
    candidates["rank"] = candidates["patch_id"].map(
        lambda patch_id: stable_rank("uft-spectral-independent-holdout-v1", patch_id, seed)
    )
    selected = candidates.sort_values(["rank", "patch_id"]).head(holdout_size)
    if len(selected) != holdout_size:
        raise ValueError("insufficient never-selected BigEarthNet official Test candidates")

    records = []
    for row in selected.itertuples(index=False):
        labels = sorted(str(value) for value in row.labels)
        records.append(
            {
                "patch_id": row.patch_id,
                "official_split": "test",
                "country": str(row.country),
                "labels": labels,
                "pair_id": f"sentinel2-derived:{row.patch_id}",
                "selection_rank": row.rank,
                "expected_band_count": 12,
                "extraction_status": "reserved_not_extracted",
            }
        )
    manifest = {
        "format_version": 1,
        "name": "UFT-Spectral-Independent-Holdout",
        "status": "identity_reserved_no_model_forward",
        "selection_namespace": "uft-spectral-independent-holdout-v1",
        "selection_seed": seed,
        "record_count": len(records),
        "source_metadata": str(metadata_path),
        "source_metadata_sha256": sha256_file(metadata_path),
        "historically_seen_manifest": str(stage1_manifest_path),
        "historically_seen_manifest_sha256": sha256_file(stage1_manifest_path),
        "records": records,
    }
    report = {
        "official_metadata_patch_count": int(len(metadata)),
        "official_split_counts": {
            str(key): int(value) for key, value in metadata["split"].value_counts().items()
        },
        "historically_seen_patch_count": len(historically_seen),
        "official_test_patch_count": int(len(official_test)),
        "never_selected_official_test_candidate_count": int(len(candidates)),
        "reserved_holdout_count": len(records),
        "reserved_seen_overlap_count": len(
            {item["patch_id"] for item in records} & historically_seen
        ),
        "label_coverage": sorted({label for item in records for label in item["labels"]}),
        "country_count": len({item["country"] for item in records}),
        "passed": len(records) == holdout_size
        and not ({item["patch_id"] for item in records} & historically_seen),
        "remaining_gate": "extract 12 bands, hash each band, verify readability, then seal before UFT",
    }
    return manifest, report


def main() -> None:
    args = parse_args()
    project_root = args.project_root.resolve()
    code_root = project_root / "AgriMoE"
    dataset_root = project_root / "datasets"
    output_dir = args.output_dir.resolve()
    if output_dir.exists():
        raise FileExistsError(f"refusing to overwrite UFT audit: {output_dir}")
    output_dir.mkdir(parents=True)

    registry_path = code_root / "outputs/formal_suite_v1/data_registry.parquet"
    registry_inventory, evaluation_hashes, registry_path_hashes = load_registry(registry_path)
    evaluation_questions, evaluation_qa_pairs = registry_eval_text_sets(registry_path)

    retained_root = code_root / "outputs/stage4_data_v1/manifests_retained"
    source_manifests = {
        "CDDM": retained_root / "cddm_train.json",
        "PlantExpertVQA": retained_root / "plantexpertvqa_train.json",
        "AgroInstruct": retained_root / "agroinstruct_train.json",
    }
    selected_manifests = prepare_safe_rgb_manifests(
        source_manifests, output_dir, evaluation_hashes, registry_path_hashes
    )
    selected_rgb_report, selected_rgb_hashes = audit_selected_rgb_manifests(
        selected_manifests,
        evaluation_hashes,
        registry_path_hashes,
        evaluation_questions,
        evaluation_qa_pairs,
    )

    if args.reuse_agriculture_audit_dir is not None:
        reuse_dir = args.reuse_agriculture_audit_dir.resolve()
        reused_evaluation = json.loads(
            (reuse_dir / "evaluation_overlap_audit.json").read_text()
        )
        agriculture_report = reused_evaluation["agriculture_vision"]
        agriculture_exclusions = json.loads(
            (reuse_dir / "agriculture_vision_train_exclusions.json").read_text()
        )
        agriculture_hashes: set[str] = set()
        agriculture_report["reused_content_hash_audit"] = str(reuse_dir)
        agriculture_report["reused_content_hash_audit_sha256"] = sha256_file(
            reuse_dir / "evaluation_overlap_audit.json"
        )
    else:
        agriculture_report, agriculture_exclusions, agriculture_hashes = (
            audit_agriculture_vision(
                dataset_root / "Agriculture-Vision/Agriculture-Vision-2021",
                dataset_root
                / "Agriculture-Vision/Agriculture-Vision-2021/manifests/audit.json",
                dataset_root / "AgroMind",
                evaluation_hashes,
            )
        )
    write_json(output_dir / "agriculture_vision_train_exclusions.json", agriculture_exclusions)

    bigearth_manifest, bigearth_report = reserve_bigearthnet_holdout(
        dataset_root / "BigEarthNet-S2/metadata.parquet",
        dataset_root / "BigEarthNet-S2/manifests/stage1_formal_v1.json",
        args.holdout_size,
        args.holdout_seed,
    )
    write_json(output_dir / "uft_spectral_independent_holdout_reserved.json", bigearth_manifest)

    agro_audit_path = code_root / "outputs/stage4_data_v1/agroinstruct_admission_audit.json"
    agro_audit = json.loads(agro_audit_path.read_text())
    agriculture_audit = json.loads(
        (dataset_root / "Agriculture-Vision/Agriculture-Vision-2021/manifests/audit.json").read_text()
    )
    bigearth_stage1 = json.loads(
        (dataset_root / "BigEarthNet-S2/manifests/stage1_formal_v1.json").read_text()
    )
    sickle = pd.read_csv(dataset_root / "SICKLE/selected/sickle_dataset_tabular.csv")
    whu = json.loads(
        (dataset_root / "whu_hi/manifests/longkou_stage1_formal_train_v1.json").read_text()
    )
    plant_statistics = json.loads(
        (dataset_root / "PlantExpertVQA/data/split_statistics.json").read_text()
    )

    training_inventory = {
        "sampling_weights": TRAINING_WEIGHTS,
        "datasets": {
            "CDDM": {
                "raw_registry": registry_inventory["datasets"]["CDDM"],
                "uft_fixed_train_records": selected_rgb_report["CDDM"]["selected_qa_records"],
                "uft_fixed_train_images": selected_rgb_report["CDDM"]["unique_selected_images"],
                "selection_reason": "retained leakage-safe Stage-4 manifest",
            },
            "PlantExpertVQA": {
                "official_statistics": plant_statistics,
                "raw_registry": registry_inventory["datasets"]["PlantExpertVQA"],
                "uft_fixed_train_records": selected_rgb_report["PlantExpertVQA"][
                    "selected_qa_records"
                ],
                "uft_fixed_train_images": selected_rgb_report["PlantExpertVQA"][
                    "unique_selected_images"
                ],
                "selection_reason": "retained leakage-safe Stage-4 manifest",
            },
            "AgroInstruct": {
                "annotation_count": int(agro_audit["annotation_count"]),
                "eligible_image_grounded_count": int(agro_audit["eligible_count"]),
                "missing_image_count": int(agro_audit["missing_image_count"]),
                "uft_fixed_train_records": selected_rgb_report["AgroInstruct"][
                    "selected_qa_records"
                ],
                "uft_fixed_train_images": selected_rgb_report["AgroInstruct"][
                    "unique_selected_images"
                ],
                "text_only_admitted_count": 0,
            },
            "Agriculture-Vision": agriculture_report,
            "BigEarthNet-S2": {
                "metadata_patch_count": bigearth_report["official_metadata_patch_count"],
                "metadata_split_counts": bigearth_report["official_split_counts"],
                "locked_uft_train_patch_count": int(bigearth_stage1["split_counts"]["train"]),
                "locked_uft_validation_patch_count": int(
                    bigearth_stage1["split_counts"]["val"]
                ),
                "historical_stage1_test_patch_count": int(
                    bigearth_stage1["split_counts"]["test"]
                ),
            },
            "SICKLE": {
                "official_identity_count": int(len(sickle)),
                "official_split_counts": {
                    str(key): int(value) for key, value in sickle["SPLIT"].value_counts().items()
                },
                "locked_uft_train_identity_count": int((sickle["SPLIT"] == "train").sum()),
                "grouping_identity": "UNIQUE_ID/PLOT_ID; no QA-row random split",
            },
            "WHU-Hi": {
                "scene": whu["scene"],
                "locked_uft_train_patch_count": int(whu["split_counts"]["train"]),
                "locked_validation_patch_count": int(whu["split_counts"]["val"]),
                "historical_test_patch_count": int(whu["split_counts"]["test"]),
                "grouping_identity": "scene + patch coordinates",
            },
        },
    }
    write_json(output_dir / "training_inventory.json", training_inventory)

    external_evaluation_inventory = {
        dataset: registry_inventory["datasets"].get(dataset, [])
        for dataset in ("EarthVQA", "AgMMU", "AgroMind")
    }
    cross_training_overlap = {
        dataset: sum(
            item["evaluation_image_overlap_counts"].get(dataset, 0)
            for item in selected_rgb_report.values()
        )
        for dataset in ("EarthVQA", "AgMMU", "AgroMind")
    }
    evaluation_audit = {
        "evaluation_only_inventory": external_evaluation_inventory,
        "selected_rgb_training": selected_rgb_report,
        "agriculture_vision": agriculture_report,
        "post_exclusion_cross_training_image_overlap_counts": cross_training_overlap,
        "historical_checkpoint_lineage": {
            "r6_parent_training_sources": [
                "CDDM",
                "PlantExpertVQA",
                "BigEarthNet-S2",
                "SICKLE",
                "WHU-Hi",
            ],
            "no_local_lineage_evidence_of_training": ["EarthVQA", "AgMMU", "AgroMind"],
            "qualification": "local checkpoint lineage only; foundation-model pretraining is unknown",
        },
        "passed": all(item["passed"] for item in selected_rgb_report.values())
        and agriculture_report["passed"]
        and not any(cross_training_overlap.values()),
    }
    write_json(output_dir / "evaluation_overlap_audit.json", evaluation_audit)

    holdout_path = output_dir / "uft_spectral_independent_holdout_reserved.json"
    report = {
        "format_version": 1,
        "stage": "UFT data terminal audit v1",
        "status": "CONDITIONAL_PASS",
        "registry": str(registry_path),
        "registry_sha256": sha256_file(registry_path),
        "registry_row_count": registry_inventory["row_count"],
        "training_inventory": str(output_dir / "training_inventory.json"),
        "evaluation_overlap_audit": str(output_dir / "evaluation_overlap_audit.json"),
        "bigearthnet_holdout_reservation": str(holdout_path),
        "checks": {
            "selected_rgb_manifests_readable_and_present": all(
                item["passed"] for item in selected_rgb_report.values()
            ),
            "evaluation_only_image_overlap_removed": not any(
                cross_training_overlap.values()
            ),
            "agriculture_vision_components_aligned": agriculture_audit["status"] == "aligned",
            "agroinstruct_image_grounded_only": agro_audit["missing_image_count"] == 0,
            "bigearthnet_holdout_identity_disjoint": bigearth_report["passed"],
            "sickle_official_train_nonempty": int((sickle["SPLIT"] == "train").sum()) > 0,
            "whu_locked_train_nonempty": int(whu["split_counts"]["train"]) > 0,
        },
        "blocking_before_preregistration": [
            "Extract the 256 reserved BigEarthNet patches from the source archive.",
            "Verify all 12 bands, write per-band SHA-256, and seal the final Holdout manifest.",
            "Generate deterministic Agriculture-Vision instruction records after applying exclusions.",
            "Register fixed global steps, effective batch size, and three new UFT seeds.",
        ],
        "formal_or_test_forward_count": 0,
        "passed_for_training_launch": False,
    }
    write_json(output_dir / "audit_report.json", report)

    artifact_names = [
        "agriculture_vision_train_exclusions.json",
        "audit_report.json",
        "evaluation_overlap_audit.json",
        "training_inventory.json",
        "uft_agroinstruct_train.json",
        "uft_cddm_train.json",
        "uft_plantexpertvqa_train.json",
        "uft_spectral_independent_holdout_reserved.json",
    ]
    lock = {
        "format_version": 1,
        "scope": "UFT audit artifacts before immutable preregistration",
        "artifacts": {
            name: sha256_file(output_dir / name) for name in artifact_names
        },
        "aggregate_sha256": sha256_json(
            {name: sha256_file(output_dir / name) for name in artifact_names}
        ),
    }
    write_json(output_dir / "artifact_lock.json", lock)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
