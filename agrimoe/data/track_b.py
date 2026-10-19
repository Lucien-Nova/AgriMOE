"""Frozen-manifest data resolution for Track B VLM adaptation."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet

from agrimoe.data.formal import formal_text_sha256


@dataclass(frozen=True)
class TrackBSample:
    """One resolved image, question, and answer backed by a frozen manifest row."""

    question_id: str
    dataset: str
    image_path: Path
    question: str
    answer: str
    task: str
    answer_mode: str = "generation"


class CDDMConversationIndex:
    """Resolve frozen CDDM question IDs against the original LLaVA conversations."""

    def __init__(self, source: Path) -> None:
        payload = json.loads(source.read_text())
        self._records = {str(record["id"]): record for record in payload}

    def resolve(self, record: dict[str, Any]) -> TrackBSample:
        conversation_id, pair_text = str(record["question_id"]).rsplit(":", 1)
        pair_index = int(pair_text)
        source = self._records[conversation_id]
        turns = source["conversations"]
        human_index = pair_index * 2
        answer_index = human_index + 1
        if answer_index >= len(turns):
            raise ValueError(f"invalid CDDM conversation pair: {record['question_id']}")
        question = str(turns[human_index]["value"]).replace("<image>", "").strip()
        answer = str(turns[answer_index]["value"]).strip()
        if formal_text_sha256(question) != record["question_sha256"]:
            raise ValueError(f"CDDM question identity drift: {record['question_id']}")
        if formal_text_sha256(answer) != record["answer_sha256"]:
            raise ValueError(f"CDDM answer identity drift: {record['question_id']}")
        image_path = Path(record["image_reference"])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        return TrackBSample(
            question_id=str(record["question_id"]),
            dataset="CDDM",
            image_path=image_path,
            question=question,
            answer=answer,
            task=str(record.get("task", "unknown")),
        )


class PlantExpertParquetIndex:
    """Resolve selected PlantExpertVQA IDs without materializing the full parquet table."""

    _GENERATION_CATEGORIES = {
        "Causal Reasoning",
        "Comprehensive Description",
        "Counterfactual Reasoning",
        "Detailed Verification",
        "Specific Disease Identification",
        "Visual Attribute Grounding",
    }

    def __init__(self, source: Path, question_ids: set[str]) -> None:
        columns = [
            "qa_id",
            "question_text",
            "answer",
            "question_category",
        ]
        records: dict[str, dict[str, Any]] = {}
        for batch in parquet.ParquetFile(source).iter_batches(
            batch_size=25_000, columns=columns
        ):
            for row in batch.to_pylist():
                question_id = str(row["qa_id"])
                if question_id not in question_ids:
                    continue
                if question_id in records:
                    raise ValueError(
                        f"duplicate PlantExpertVQA source question ID: {question_id}"
                    )
                records[question_id] = row
            if len(records) == len(question_ids):
                break
        missing = sorted(question_ids - records.keys())
        if missing:
            raise ValueError(
                "PlantExpertVQA manifest IDs are missing from the frozen parquet: "
                f"{missing[:3]}"
            )
        self._records = records

    def resolve(self, record: dict[str, Any]) -> TrackBSample:
        question_id = str(record["question_id"])
        source = self._records[question_id]
        question = str(source["question_text"] or "").strip()
        answer = str(source["answer"] or "").strip()
        if formal_text_sha256(question) != record["question_sha256"]:
            raise ValueError(f"PlantExpertVQA question identity drift: {question_id}")
        if formal_text_sha256(answer) != record["answer_sha256"]:
            raise ValueError(f"PlantExpertVQA answer identity drift: {question_id}")
        image_path = Path(record["image_reference"])
        if not image_path.is_file():
            raise FileNotFoundError(image_path)
        category = str(source["question_category"] or "").strip()
        answer_mode = (
            "generation" if category in self._GENERATION_CATEGORIES else "short"
        )
        return TrackBSample(
            question_id=question_id,
            dataset="PlantExpertVQA",
            image_path=image_path,
            question=question,
            answer=answer,
            task=str(record.get("task", "unknown")),
            answer_mode=answer_mode,
        )


def _manifest_records(path: Path, limit: int | None) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text())
    records = payload["records"]
    if limit is not None:
        if limit < 0:
            raise ValueError("manifest limit cannot be negative")
        records = records[:limit]
    question_ids = [str(record["question_id"]) for record in records]
    if len(set(question_ids)) != len(question_ids):
        raise ValueError("Track B manifest contains duplicate question IDs")
    return records


def load_cddm_manifest(path: Path, *, limit: int | None = None) -> list[TrackBSample]:
    """Resolve a frozen CDDM Train or Development manifest without changing its order."""

    records = _manifest_records(path, limit)
    sources = {Path(record["source_annotation"]) for record in records}
    if len(sources) != 1:
        raise ValueError("CDDM Track B manifest must resolve to one frozen annotation source")
    index = CDDMConversationIndex(next(iter(sources)))
    return [index.resolve(record) for record in records]


def load_plantexpert_manifest(
    path: Path, *, limit: int | None = None
) -> list[TrackBSample]:
    """Resolve a frozen PlantExpertVQA manifest in its immutable registered order."""

    records = _manifest_records(path, limit)
    sources = {Path(record["source_annotation"]) for record in records}
    if len(sources) != 1:
        raise ValueError(
            "PlantExpertVQA Track B manifest must resolve to one frozen parquet source"
        )
    question_ids = {str(record["question_id"]) for record in records}
    index = PlantExpertParquetIndex(next(iter(sources)), question_ids)
    return [index.resolve(record) for record in records]


def load_track_b_manifest(
    path: Path, *, dataset: str, limit: int | None = None
) -> list[TrackBSample]:
    """Resolve one registered Track B manifest using its declared dataset loader."""

    loaders = {
        "CDDM": load_cddm_manifest,
        "PlantExpertVQA": load_plantexpert_manifest,
    }
    try:
        loader = loaders[dataset]
    except KeyError as error:
        raise ValueError(f"unsupported Track B dataset: {dataset}") from error
    return loader(path, limit=limit)


def balanced_interleave(
    samples_by_dataset: dict[str, list[TrackBSample]], *, seed: int, epoch: int
) -> list[TrackBSample]:
    """Shuffle within each dataset and interleave without replacement for one epoch."""

    if not samples_by_dataset or any(not samples for samples in samples_by_dataset.values()):
        raise ValueError("balanced Track B interleave requires non-empty datasets")
    import random

    ordered: dict[str, list[TrackBSample]] = {}
    for position, dataset in enumerate(sorted(samples_by_dataset)):
        values = list(samples_by_dataset[dataset])
        random.Random(seed + epoch * 10_003 + position * 1_009).shuffle(values)
        ordered[dataset] = values
    result = []
    maximum = max(len(samples) for samples in ordered.values())
    for position in range(maximum):
        for dataset in sorted(ordered):
            samples = ordered[dataset]
            if position < len(samples):
                result.append(samples[position])
    if len(result) != sum(len(samples) for samples in ordered.values()):
        raise RuntimeError("balanced Track B interleave changed the registered sample count")
    return result
