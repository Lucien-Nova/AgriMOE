#!/usr/bin/env python3
"""Adapt the audited PlantExpertVQA-80k Train cohort for Qwen2.5-VL."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from agrimoe.data.plant_expert import normalize_plant_expert_label
from agrimoe.data.semantics import AgriculturalSemantics, ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language import answer_mode_id

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INDEX = ROOT / "outputs/agrimoe_fullscale_data_20260915_v1/index.json"
DEFAULT_PREFLIGHT = (
    ROOT / "outputs/agrimoe_fullscale_data_20260915_v1/cpu_preflight_pass.json"
)
DEFAULT_PARQUET = ROOT.parent / "datasets/PlantExpertVQA/data/train.parquet"
DEFAULT_VOCABULARY = ROOT / "configs/concepts/agri_vqa_unified_v1.json"
DEFAULT_OUTPUT = (
    ROOT / "outputs/qwen25_vl7b_rgb_plantexpert80k_manifest_20260920_v1"
)

INDEX_SHA256 = "b9b42ab2676e5e6d4d4f75e40fe3a5256bf1f607db865cd11bf80fa9f8199882"
PREFLIGHT_SHA256 = "1dc8fc9d3fd502f79fc05c0947ff44ac0802ed9736dcaaefab59837f5baf2e87"
PARQUET_SHA256 = "4420a5a188b61c6eebb165682df181fb90babbf5606d5fac048d2b3a2d05ab76"
VOCABULARY_SHA256 = "2c3e91376551f179ef5184b145e8521a48fd666f6fa1c20d47a021f3396ebe66"
EXPECTED_RECORDS = 80_000
EXPECTED_TASK_COUNTS = {
    0: 10_000,
    1: 9_220,
    2: 9_780,
    3: 12_000,
    4: 17_000,
    5: 22_000,
}
EXPECTED_MODE_COUNTS = {"generation": 61_000, "short": 19_000}
EXPECTED_CONCEPT_COUNTS = {"crop": 68_343, "disease": 69_061}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--index", type=Path, default=DEFAULT_INDEX)
    parser.add_argument("--preflight", type=Path, default=DEFAULT_PREFLIGHT)
    parser.add_argument("--plant-parquet", type=Path, default=DEFAULT_PARQUET)
    parser.add_argument("--vocabulary", type=Path, default=DEFAULT_VOCABULARY)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    return parser.parse_args()


def checked_file(path: Path, expected_sha256: str, label: str) -> Path:
    resolved = path.expanduser().resolve()
    if not resolved.is_file() or sha256_file(resolved) != expected_sha256:
        raise ValueError(f"{label} identity differs")
    return resolved


def selected_plant_records(index: Mapping[str, Any]) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    for specification in index["shards"]:
        path = Path(specification["path"]).expanduser().resolve()
        if sha256_file(path) != specification["sha256"]:
            raise ValueError(f"full-scale shard identity differs: {path}")
        with path.open(encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("dataset") == "PlantExpertVQA":
                    records.append(record)
    if len(records) != EXPECTED_RECORDS:
        raise ValueError("audited full-scale source does not contain PlantExpertVQA-80k")
    return records


def selected_metadata(
    parquet_path: Path, question_ids: set[str]
) -> dict[str, dict[str, Any]]:
    columns = ("qa_id", "crop", "disease", "cognitive_level")
    joined: dict[str, dict[str, Any]] = {}
    for batch in parquet.ParquetFile(parquet_path).iter_batches(
        batch_size=25_000, columns=columns
    ):
        for row in batch.to_pylist():
            question_id = str(row["qa_id"])
            if question_id in question_ids:
                if question_id in joined:
                    raise ValueError(f"duplicate PlantExpertVQA question ID: {question_id}")
                joined[question_id] = row
    if set(joined) != question_ids:
        raise ValueError("PlantExpertVQA-80k questions do not join exactly to Train parquet")
    return joined


def optional_concept(
    value: Any, *, field: str, vocabulary: ConceptVocabulary
) -> tuple[str, ...] | None:
    normalized = normalize_plant_expert_label(str(value or ""))
    if normalized in {"", "unknown"}:
        return None
    if normalized not in vocabulary.categories[field]:
        raise ValueError(f"unknown {field} concept: {normalized}")
    return (normalized,)


def adapt_record(
    source: Mapping[str, Any],
    metadata: Mapping[str, Any],
    vocabulary: ConceptVocabulary,
) -> dict[str, Any]:
    if source.get("dataset") != "PlantExpertVQA":
        raise ValueError("Qwen RGB-80k adapter received a non-PlantExpertVQA row")
    if str(source.get("source_split", "")).lower() != "train":
        raise PermissionError("Qwen RGB-80k adapter received a non-Train row")
    if str(metadata.get("qa_id")) != str(source.get("question_id")):
        raise ValueError("PlantExpertVQA metadata question identity differs")
    mode = str(source["answer_mode"])
    if mode not in EXPECTED_MODE_COUNTS:
        raise ValueError(f"unsupported PlantExpertVQA answer mode: {mode}")
    task_description = str(source["task"]).replace("_", " ")
    cognitive_level = str(metadata.get("cognitive_level") or "").strip()
    if cognitive_level:
        task_description = f"{task_description}; {cognitive_level}"
    semantics = AgriculturalSemantics(
        task_id=int(source["task_id"]),
        task_description=task_description,
        crop=optional_concept(metadata.get("crop"), field="crop", vocabulary=vocabulary),
        disease=optional_concept(
            metadata.get("disease"), field="disease", vocabulary=vocabulary
        ),
    )
    return {
        "sample_id": str(source["sample_id"]),
        "image_sha256": str(source["content_sha256"]),
        "image_path": str(Path(source["image_path"]).expanduser().resolve()),
        "dataset": "PlantExpertVQA",
        "split": "train",
        "task_id": int(source["task_id"]),
        "question": str(source["question"]),
        "answer": str(source["answer"]),
        "answer_mode": mode,
        "answer_mode_id": answer_mode_id(mode),
        "semantics": semantics,
        "pair_id": str(source["visual_group_id"]),
        "visual_group_id": str(source["visual_group_id"]),
        "question_id": str(source["question_id"]),
        "source_category": str(source["source_category"]),
    }


def ordered_identity(records: list[dict[str, Any]]) -> str:
    rows = [
        "\t".join(
            (
                str(record["sample_id"]),
                str(record["image_sha256"]),
                str(record["dataset"]),
                str(record["task_id"]),
                str(record["answer_mode"]),
            )
        )
        for record in records
    ]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def main() -> None:
    args = parse_args()
    index_path = checked_file(args.index, INDEX_SHA256, "full-scale index")
    preflight_path = checked_file(
        args.preflight, PREFLIGHT_SHA256, "full-scale CPU preflight"
    )
    parquet_path = checked_file(args.plant_parquet, PARQUET_SHA256, "PlantExpert Train")
    vocabulary_path = checked_file(
        args.vocabulary, VOCABULARY_SHA256, "agricultural concept vocabulary"
    )
    index = json.loads(index_path.read_text())
    preflight = json.loads(preflight_path.read_text())
    if (
        preflight.get("status") != "AGRIMOE_FULLSCALE_CPU_PREFLIGHT_PASS"
        or preflight.get("passed") is not True
        or int(preflight.get("record_count", -1)) != 95_996
        or int(preflight.get("unique_visual_group_count", -1)) != 95_996
        or preflight.get("evaluation_answers_read") is not False
        or preflight.get("evaluation_predictions_read") is not False
    ):
        raise ValueError("full-scale CPU preflight is not a sealed Train-only source")

    sources = selected_plant_records(index)
    question_ids = {str(record["question_id"]) for record in sources}
    if len(question_ids) != EXPECTED_RECORDS:
        raise ValueError("PlantExpertVQA-80k source has duplicate question IDs")
    metadata = selected_metadata(parquet_path, question_ids)
    vocabulary = ConceptVocabulary.load(vocabulary_path)
    records = [
        adapt_record(source, metadata[str(source["question_id"])], vocabulary)
        for source in sources
    ]

    task_counts = Counter(int(record["task_id"]) for record in records)
    mode_counts = Counter(str(record["answer_mode"]) for record in records)
    visual_groups = {str(record["visual_group_id"]) for record in records}
    image_hashes = {str(record["image_sha256"]) for record in records}
    crop_observed = sum(record["semantics"].crop is not None for record in records)
    disease_observed = sum(record["semantics"].disease is not None for record in records)
    checks = {
        "record_count_80000": len(records) == EXPECTED_RECORDS,
        "task_quotas_exact": dict(task_counts) == EXPECTED_TASK_COUNTS,
        "answer_mode_quotas_exact": dict(mode_counts) == EXPECTED_MODE_COUNTS,
        "one_record_per_visual_group": len(visual_groups) == EXPECTED_RECORDS,
        "one_record_per_image_hash": len(image_hashes) == EXPECTED_RECORDS,
        "all_rows_train": all(record["split"] == "train" for record in records),
        "all_images_present": all(Path(record["image_path"]).is_file() for record in records),
        "crop_semantics_count_exact": crop_observed == EXPECTED_CONCEPT_COUNTS["crop"],
        "disease_semantics_count_exact": disease_observed
        == EXPECTED_CONCEPT_COUNTS["disease"],
        "development_rows_zero": True,
        "test_rows_zero": True,
        "evaluation_answers_not_read": preflight["evaluation_answers_read"] is False,
        "evaluation_predictions_not_read": preflight["evaluation_predictions_read"]
        is False,
    }
    if not all(checks.values()):
        raise RuntimeError(f"Qwen RGB-80k manifest audit failed: {checks}")

    output_dir = args.output_dir.expanduser().resolve()
    manifest_path = output_dir / "manifest.pt"
    report_path = output_dir / "report.json"
    if manifest_path.exists() or report_path.exists():
        raise FileExistsError(f"refusing to overwrite Qwen RGB-80k manifest: {output_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "format_version": 1,
        "status": "QWEN25_VL7B_RGB_PLANTEXPERT80K_TRAIN_MANIFEST_FROZEN",
        "scope": (
            "Train-only RGB expansion from the audited unique-image PlantExpertVQA-80k "
            "cohort; no Development/Test rows or evaluation labels"
        ),
        "records": records,
        "ordered_identity_sha256": ordered_identity(records),
        "development_records_selected": 0,
        "test_records_selected": 0,
        "source": {
            "fullscale_index": {"path": str(index_path), "sha256": INDEX_SHA256},
            "fullscale_preflight": {
                "path": str(preflight_path),
                "sha256": PREFLIGHT_SHA256,
            },
            "plant_parquet": {"path": str(parquet_path), "sha256": PARQUET_SHA256},
            "concept_vocabulary": {
                "path": str(vocabulary_path),
                "sha256": VOCABULARY_SHA256,
            },
        },
    }
    atomic_torch_save(manifest_path, payload)
    report = {
        key: value for key, value in payload.items() if key != "records"
    } | {
        "manifest": {
            "path": str(manifest_path),
            "sha256": sha256_file(manifest_path),
            "record_count": len(records),
        },
        "task_counts": {str(key): value for key, value in sorted(task_counts.items())},
        "answer_mode_counts": dict(sorted(mode_counts.items())),
        "unique_visual_group_count": len(visual_groups),
        "unique_image_hash_count": len(image_hashes),
        "crop_semantics_observed": crop_observed,
        "crop_semantics_unobserved": EXPECTED_RECORDS - crop_observed,
        "disease_semantics_observed": disease_observed,
        "disease_semantics_unobserved": EXPECTED_RECORDS - disease_observed,
        "checks": checks,
    }
    atomic_write_json(report_path, report)
    print(json.dumps(report, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
