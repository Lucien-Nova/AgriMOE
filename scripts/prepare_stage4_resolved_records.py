#!/usr/bin/env python3
"""Resolve frozen Stage-4 manifests into immutable, streamable JSONL records."""

from __future__ import annotations

import argparse
import json
import re
from collections import defaultdict
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from agrimoe.data import normalize_plant_expert_label
from agrimoe.data.formal import formal_text_sha256
from agrimoe.data.stage4_cache import (
    atomic_write_json,
    sha256_file,
    write_jsonl_atomic,
)

TASK_TO_ID = {
    "visual_description": 0,
    "plant_identification": 1,
    "health_assessment": 2,
    "disease_identification": 3,
    "visual_symptom_analysis": 4,
    "diagnostic_reasoning": 5,
}
EARTH_TASK_IDS = {
    "land_cover_description": 6,
    "land_cover_presence": 7,
    "spatial_relation": 8,
    "geographic_context": 9,
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path, required=True)
    parser.add_argument("--input-lock", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def cddm_concepts(path: Path) -> tuple[list[str] | None, list[str] | None]:
    values = [
        re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")
        for value in path.parent.name.split(",")
    ]
    crop = [values[0]] if values and values[0] else None
    disease = [values[1]] if len(values) > 1 and values[1] else None
    return crop, disease


def base_record(
    manifest: dict[str, Any],
    manifest_path: Path,
    source: dict[str, Any],
    question: Any,
    answer: Any,
    *,
    crop: list[str] | None = None,
    disease: list[str] | None = None,
    image_container: str | None = None,
) -> dict[str, Any]:
    """Create one resolved row while rechecking the frozen text digests."""
    if formal_text_sha256(question) != source["question_sha256"]:
        raise ValueError(f"question hash mismatch: {source['question_id']}")
    if formal_text_sha256(answer) != source["answer_sha256"]:
        raise ValueError(f"answer hash mismatch: {source['question_id']}")
    question_text = str(question).strip()
    answer_text = str(answer).strip()
    if not question_text or not answer_text:
        raise ValueError(f"resolved text is empty: {source['question_id']}")
    task_id = EARTH_TASK_IDS.get(source["task"], TASK_TO_ID.get(source["task"]))
    if task_id is None:
        raise ValueError(f"unknown Stage-4 task: {source['task']}")
    return {
        "dataset": manifest["dataset"],
        "partition": manifest["partition"],
        "question_id": source["question_id"],
        "sample_id": f"stage4-{manifest['dataset']}-{source['question_id']}",
        "pair_id": f"stage4-image:{manifest['dataset']}:{source['image_key']}",
        "task": source["task"],
        "task_id": task_id,
        "question": question_text,
        "answer": answer_text,
        "question_sha256": source["question_sha256"],
        "answer_sha256": source["answer_sha256"],
        "image_reference": source["image_reference"],
        "image_container": image_container,
        "crop": crop,
        "disease": disease,
        "manifest": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        # Phase-0 normalization treated numeric zero as false/empty. We validate that frozen
        # legacy digest above but preserve the semantically correct string "0" for training.
        "legacy_numeric_zero_answer_hash": isinstance(answer, (int, float))
        and not isinstance(answer, bool)
        and answer == 0
        and source["answer_sha256"] == "",
    }


def resolve_cddm(
    manifest: dict[str, Any], manifest_path: Path, root: Path
) -> list[dict[str, Any]]:
    annotation = root / "Crop_Disease_train_llava/Crop_Disease_train_llava.json"
    needed = {record["question_id"].rsplit(":", 1)[0] for record in manifest["records"]}
    items = {
        str(item["id"]): item
        for item in json.loads(annotation.read_text())
        if str(item["id"]) in needed
    }
    output = []
    for record in manifest["records"]:
        source_id, turn_text = record["question_id"].rsplit(":", 1)
        item = items[source_id]
        turn = int(turn_text) * 2
        image_path = Path(record["image_reference"])
        crop, disease = cddm_concepts(image_path)
        output.append(
            base_record(
                manifest,
                manifest_path,
                record,
                item["conversations"][turn]["value"],
                item["conversations"][turn + 1]["value"],
                crop=crop,
                disease=disease,
            )
        )
    return output


def resolve_plant(
    manifest: dict[str, Any], manifest_path: Path, root: Path
) -> list[dict[str, Any]]:
    needed = {record["question_id"] for record in manifest["records"]}
    items: dict[str, dict[str, Any]] = {}
    columns = ["qa_id", "question_text", "answer", "crop", "disease"]
    for split in ("train", "val"):
        source = parquet.ParquetFile(root / "data" / f"{split}.parquet")
        for batch in source.iter_batches(batch_size=25_000, columns=columns):
            for item in batch.to_pylist():
                question_id = str(item["qa_id"])
                if question_id in needed:
                    items[question_id] = item
    if missing := needed.difference(items):
        raise ValueError(f"PlantExpertVQA rows missing: {len(missing)}")
    output = []
    for record in manifest["records"]:
        item = items[record["question_id"]]
        crop_value = normalize_plant_expert_label(item["crop"])
        disease_value = normalize_plant_expert_label(item["disease"])
        output.append(
            base_record(
                manifest,
                manifest_path,
                record,
                item["question_text"],
                item["answer"],
                crop=None if crop_value in {"", "unknown"} else [crop_value],
                disease=None if disease_value in {"", "unknown"} else [disease_value],
            )
        )
    return output


def resolve_earth(
    manifest: dict[str, Any], manifest_path: Path, root: Path
) -> list[dict[str, Any]]:
    items = json.loads((root / "Train_QA.json").read_text())
    output = []
    for record in manifest["records"]:
        _, image_name, position_text = record["question_id"].split(":", 2)
        item = items[image_name][int(position_text)]
        output.append(
            base_record(
                manifest,
                manifest_path,
                record,
                item["Question"],
                item["Answer"],
            )
        )
    return output


def resolve_agro(
    manifest: dict[str, Any], manifest_path: Path, root: Path
) -> list[dict[str, Any]]:
    items = json.loads((root / "data.json").read_text())["annotations"]
    archive = root / "imgs.zip"
    question = "Describe the crop, visible symptoms, and plant health in this image."
    return [
        base_record(
            manifest,
            manifest_path,
            record,
            question,
            str(items[int(record["question_id"].split(":", 1)[1])]["caption"])
            .removesuffix("</s>")
            .strip(),
            image_container=str(archive),
        )
        for record in manifest["records"]
    ]


RESOLVERS = {
    "CDDM": resolve_cddm,
    "PlantExpertVQA": resolve_plant,
    "EarthVQA": resolve_earth,
    "AgroInstruct": resolve_agro,
}


def prepare_records(
    manifest_dir: Path, datasets_root: Path
) -> dict[str, list[dict[str, Any]]]:
    partitions: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(manifest_dir.glob("*.json")):
        manifest = json.loads(path.read_text())
        if manifest.get("dataset") not in RESOLVERS or "records" not in manifest:
            continue
        resolver = RESOLVERS[manifest["dataset"]]
        records = resolver(manifest, path, datasets_root / manifest["dataset"])
        if len(records) != manifest["record_count"]:
            raise ValueError(f"resolved count mismatch: {path}")
        partitions[manifest["partition"]].extend(records)
    return dict(partitions)


def main() -> None:
    args = parse_args()
    lock = json.loads(args.input_lock.read_text())
    if not lock["passed"] or not lock["status"]["ready_for_resumable_cache_build"]:
        raise ValueError("Stage-4 input lock does not authorize cache construction")
    metadata_path = args.output_dir / "resolved_records_index.json"
    if metadata_path.exists():
        metadata = json.loads(metadata_path.read_text())
        valid = metadata["input_lock_sha256"] == sha256_file(args.input_lock) and all(
            Path(item["path"]).is_file()
            and sha256_file(Path(item["path"])) == item["sha256"]
            for item in metadata["partitions"].values()
        )
        if valid:
            print(json.dumps({"reused": True, **metadata["counts"]}, indent=2))
            return
        raise FileExistsError("resolved record index exists but fails integrity checks")

    partitions = prepare_records(args.manifest_dir, args.datasets_root)
    index: dict[str, Any] = {
        "format_version": 1,
        "scope": "Stage-4 source-resolved RGB/remote training records",
        "input_lock": str(args.input_lock),
        "input_lock_sha256": sha256_file(args.input_lock),
        "partitions": {},
        "counts": {},
    }
    for partition, records in sorted(partitions.items()):
        path = args.output_dir / f"{partition}.jsonl"
        write_jsonl_atomic(path, records)
        index["partitions"][partition] = {
            "path": str(path),
            "sha256": sha256_file(path),
            "record_count": len(records),
        }
        index["counts"][partition] = len(records)
    index["legacy_numeric_zero_answer_hash_count"] = sum(
        record["legacy_numeric_zero_answer_hash"]
        for records in partitions.values()
        for record in records
    )
    index["passed"] = index["counts"] == {"development": 4683, "train": 48000}
    if not index["passed"]:
        raise ValueError(f"resolved Stage-4 count mismatch: {index['counts']}")
    atomic_write_json(metadata_path, index)
    print(json.dumps({"reused": False, **index["counts"]}, indent=2))


if __name__ == "__main__":
    main()
