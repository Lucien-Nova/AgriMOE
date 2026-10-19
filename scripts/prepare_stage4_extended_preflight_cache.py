#!/usr/bin/env python3
"""Encode one sample per Stage-4 dataset-task bucket for extended preflight."""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
import torch
from PIL import Image
from torchvision.transforms import functional as vision_functional

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    UnifiedAgriSample,
    normalize_plant_expert_label,
)
from agrimoe.data.formal import file_sha256, formal_text_sha256
from scripts.train_stage2_vlm_acceptance import (
    TASK_TO_ID,
    build_visual_tokenizer,
    encode_qwen_questions,
    encode_samples,
)

EARTH_TASK_IDS = {
    "land_cover_description": 6,
    "land_cover_presence": 7,
    "spatial_relation": 8,
    "geographic_context": 9,
}


@dataclass(frozen=True)
class PreflightSourceSample:
    sample_id: str
    image: UnifiedAgriSample
    semantics: AgriculturalSemantics
    question: str
    answer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-dir", type=Path, required=True)
    parser.add_argument("--datasets-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--samples-per-task", type=int, default=1)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def selected_manifest_records(
    manifest_dir: Path, partition: str, samples_per_task: int
) -> list[dict[str, Any]]:
    if samples_per_task <= 0:
        raise ValueError("samples_per_task must be positive")
    selected = []
    for path in sorted(manifest_dir.glob(f"*_{partition}.json")):
        manifest = json.loads(path.read_text())
        records_by_task: dict[str, list[dict[str, Any]]] = {}
        for record in manifest["records"]:
            records_by_task.setdefault(record["task"], []).append(record)
        for records in records_by_task.values():
            selected.extend(
                {"dataset": manifest["dataset"], **record}
                for record in records[:samples_per_task]
            )
    return selected


def rgb_tensor(image: Image.Image) -> torch.Tensor:
    resized = vision_functional.resize(image.convert("RGB"), [224, 224])
    return vision_functional.pil_to_tensor(resized).float().div_(255.0)


def concepts_from_cddm_path(path: Path) -> tuple[tuple[str, ...] | None, tuple[str, ...] | None]:
    folder = path.parent.name
    parts = [re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_") for value in folder.split(",")]
    crop = (parts[0],) if parts and parts[0] else None
    disease = (parts[1],) if len(parts) > 1 and parts[1] else None
    return crop, disease


def make_sample(
    record: dict[str, Any],
    question: str,
    answer: str,
    image: Image.Image,
    *,
    crop: tuple[str, ...] | None = None,
    disease: tuple[str, ...] | None = None,
) -> PreflightSourceSample:
    if formal_text_sha256(question) != record["question_sha256"]:
        raise ValueError(f"question hash mismatch: {record['question_id']}")
    if formal_text_sha256(answer) != record["answer_sha256"]:
        raise ValueError(f"answer hash mismatch: {record['question_id']}")
    task_id = EARTH_TASK_IDS.get(record["task"], TASK_TO_ID.get(record["task"]))
    if task_id is None:
        raise ValueError(f"unknown Stage-4 task: {record['task']}")
    semantics = AgriculturalSemantics(
        task_id=task_id,
        task_description=record["task"].replace("_", " "),
        crop=crop,
        disease=disease,
    )
    pair_id = f"stage4-preflight-image:{record['dataset']}:{record['image_key']}"
    unified = UnifiedAgriSample(
        sample_id=pair_id,
        rgb=rgb_tensor(image),
        sensor_id=f"{record['dataset']}-RGB",
        scale_id="stage4-preflight",
        pair_id=pair_id,
        metadata={"source_dataset": record["dataset"]},
    )
    return PreflightSourceSample(
        sample_id=f"stage4-{record['dataset']}-{record['question_id']}",
        image=unified,
        semantics=semantics,
        question=question.strip(),
        answer=answer.strip(),
    )


def resolve_cddm(records: list[dict[str, Any]], root: Path) -> list[PreflightSourceSample]:
    annotation = root / "Crop_Disease_train_llava/Crop_Disease_train_llava.json"
    needed = {record["question_id"].rsplit(":", 1)[0] for record in records}
    source = {
        str(item["id"]): item
        for item in json.loads(annotation.read_text())
        if str(item["id"]) in needed
    }
    output = []
    for record in records:
        source_id, turn_text = record["question_id"].rsplit(":", 1)
        item = source[source_id]
        turn = int(turn_text) * 2
        image_path = Path(record["image_reference"])
        crop, disease = concepts_from_cddm_path(image_path)
        with Image.open(image_path) as image:
            output.append(
                make_sample(
                    record,
                    item["conversations"][turn]["value"],
                    item["conversations"][turn + 1]["value"],
                    image,
                    crop=crop,
                    disease=disease,
                )
            )
    return output


def resolve_plant(records: list[dict[str, Any]], root: Path) -> list[PreflightSourceSample]:
    needed = {record["question_id"] for record in records}
    source = {}
    for split in ("train", "val"):
        path = root / "data" / f"{split}.parquet"
        columns = ["qa_id", "question_text", "answer", "crop", "disease"]
        for batch in parquet.ParquetFile(path).iter_batches(batch_size=25_000, columns=columns):
            for item in batch.to_pylist():
                if str(item["qa_id"]) in needed:
                    source[str(item["qa_id"])] = item
    output = []
    for record in records:
        item = source[record["question_id"]]
        crop_value = normalize_plant_expert_label(item["crop"])
        disease_value = normalize_plant_expert_label(item["disease"])
        crop = None if crop_value in {"", "unknown"} else (crop_value,)
        disease = None if disease_value in {"", "unknown"} else (disease_value,)
        with Image.open(record["image_reference"]) as image:
            output.append(
                make_sample(
                    record,
                    item["question_text"],
                    item["answer"],
                    image,
                    crop=crop,
                    disease=disease,
                )
            )
    return output


def resolve_earth(records: list[dict[str, Any]], root: Path) -> list[PreflightSourceSample]:
    source = json.loads((root / "Train_QA.json").read_text())
    output = []
    for record in records:
        _, image_name, position_text = record["question_id"].split(":", 2)
        item = source[image_name][int(position_text)]
        with Image.open(record["image_reference"]) as image:
            output.append(make_sample(record, item["Question"], str(item["Answer"]), image))
    return output


def resolve_agro(records: list[dict[str, Any]], root: Path) -> list[PreflightSourceSample]:
    source = json.loads((root / "data.json").read_text())["annotations"]
    output = []
    with zipfile.ZipFile(root / "imgs.zip") as archive:
        for record in records:
            position = int(record["question_id"].split(":", 1)[1])
            item = source[position]
            content = archive.read(record["image_reference"])
            with Image.open(io.BytesIO(content)) as image:
                output.append(
                    make_sample(
                        record,
                        "Describe the crop, visible symptoms, and plant health in this image.",
                        str(item["caption"]).removesuffix("</s>").strip(),
                        image,
                    )
                )
    return output


def resolve_records(
    records: list[dict[str, Any]], datasets_root: Path
) -> list[PreflightSourceSample]:
    grouped = {
        dataset: [record for record in records if record["dataset"] == dataset]
        for dataset in {record["dataset"] for record in records}
    }
    return [
        *resolve_cddm(grouped["CDDM"], datasets_root / "CDDM"),
        *resolve_plant(grouped["PlantExpertVQA"], datasets_root / "PlantExpertVQA"),
        *resolve_earth(grouped["EarthVQA"], datasets_root / "EarthVQA"),
        *resolve_agro(grouped["AgroInstruct"], datasets_root / "AgroInstruct"),
    ]


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("Stage-4 extended preflight cache already exists")
    train_records = selected_manifest_records(
        args.manifest_dir, "train", args.samples_per_task
    )
    development_records = selected_manifest_records(
        args.manifest_dir, "development", args.samples_per_task
    )
    train_sources = resolve_records(train_records, args.datasets_root)
    development_sources = resolve_records(development_records, args.datasets_root)
    all_sources = train_sources + development_sources
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    question_embeddings = encode_qwen_questions(
        [sample.question for sample in all_sources], args.qwen_model, device
    )
    tokenizer = build_visual_tokenizer(args, device)
    train = encode_samples(
        train_sources,
        tokenizer,
        question_embeddings[: len(train_sources)],
        device,
    )
    development = encode_samples(
        development_sources,
        tokenizer,
        question_embeddings[len(train_sources) :],
        device,
    )
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    for sample in train + development:
        vocabulary.encode(sample.stage2.semantics)
    payload = {
        "scope": "Stage-4 four-dataset extended preflight; development only",
        "manifest_dir": str(args.manifest_dir),
        "manifest_hashes": {
            str(path): file_sha256(path)
            for path in sorted(args.manifest_dir.glob("*.json"))
            if "records" in json.loads(path.read_text())
        },
        "train": train,
        "development": development,
        "train_source_counts": dict(
            __import__("collections").Counter(record["dataset"] for record in train_records)
        ),
        "development_source_counts": dict(
            __import__("collections").Counter(
                record["dataset"] for record in development_records
            )
        ),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output)
    report = {
        "cache": str(args.output),
        "cache_sha256": file_sha256(args.output),
        "train_count": len(train),
        "development_count": len(development),
        "train_source_counts": payload["train_source_counts"],
        "development_source_counts": payload["development_source_counts"],
        "samples_per_task": args.samples_per_task,
        "passed": len(train) == 17 * args.samples_per_task
        and len(development) == 17 * args.samples_per_task,
    }
    args.output.with_suffix(".json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
