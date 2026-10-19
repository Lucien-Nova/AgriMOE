"""Read-only datasets for leakage-audited retained evaluation manifests."""

from __future__ import annotations

import ast
import hashlib
import html
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
from torch.utils.data import Dataset


@dataclass(frozen=True)
class FormalEvaluationSample:
    """One source-backed evaluation record in frozen manifest order."""

    sample_id: str
    question_id: str
    dataset: str
    split: str
    task_category: str
    question: str
    answer: str
    image_paths: tuple[Path, ...]
    answer_mode: str = "short"
    options: tuple[str, ...] = ()
    valid_letters: tuple[str, ...] = ()
    image_labels: tuple[str, ...] = ()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalized_formal_text(value: Any) -> str:
    """Match the normalization frozen by the Phase-0 registry builder."""

    text = unicodedata.normalize("NFKC", html.unescape(str(value or ""))).lower()
    text = re.sub(r"<img>.*?</img>|<image>", " ", text, flags=re.DOTALL)
    return " ".join(text.split())


def formal_text_sha256(value: Any) -> str:
    text = normalized_formal_text(value)
    return hashlib.sha256(text.encode()).hexdigest() if text else ""


def _record(
    question: Any,
    answer: Any,
    task_category: Any,
    image_paths: list[Path],
    *,
    answer_mode: str = "short",
    options: list[str] | None = None,
    valid_letters: list[str] | None = None,
    image_labels: list[str] | None = None,
) -> dict[str, Any]:
    if answer_mode not in {
        "choice",
        "multi_choice",
        "short",
        "numeric",
        "numeric_range",
        "bbox",
        "generation",
    }:
        raise ValueError(f"unsupported formal answer mode: {answer_mode}")
    return {
        "question": str(question or "").strip(),
        "answer": str(answer or "").strip(),
        "task_category": str(task_category or ""),
        "image_paths": tuple(path.resolve() for path in image_paths),
        "answer_mode": answer_mode,
        "options": tuple(options or ()),
        "valid_letters": tuple(valid_letters or ()),
        "image_labels": tuple(image_labels or ()),
    }


def _insert_unique(
    records: dict[str, dict[str, Any]], question_id: str, record: dict[str, Any]
) -> None:
    previous = records.get(question_id)
    if previous is not None and previous != record:
        raise ValueError(f"conflicting duplicate source question_id: {question_id}")
    records[question_id] = record


def _load_cddm(path: Path) -> dict[str, dict[str, Any]]:
    records = {}
    for row in json.loads(path.read_text()):
        image = path.parents[1] / "CDDM-images" / str(row["image"]).removeprefix(
            "/dataset/"
        )
        question_id = str(row["question_id"])
        _insert_unique(
            records,
            question_id,
            _record(
                row["question"],
                row["answer"],
                "disease_diagnosis",
                [image],
                answer_mode="generation",
            ),
        )
    return records


def _load_plantexpert(path: Path) -> dict[str, dict[str, Any]]:
    root = path.parents[1]
    columns = ["qa_id", "image_path", "question_text", "answer", "question_category"]
    records = {}
    for batch in parquet.ParquetFile(path).iter_batches(batch_size=25_000, columns=columns):
        for row in batch.to_pylist():
            question_id = str(row["qa_id"])
            _insert_unique(
                records,
                question_id,
                _record(
                    row["question_text"],
                    row["answer"],
                    row["question_category"],
                    [root / row["image_path"]],
                    answer_mode=(
                        "generation"
                        if row["question_category"]
                        in {
                            "Causal Reasoning",
                            "Comprehensive Description",
                            "Counterfactual Reasoning",
                            "Detailed Verification",
                            "Specific Disease Identification",
                            "Visual Attribute Grounding",
                        }
                        else "short"
                    ),
                ),
            )
    return records


def _load_earthvqa(path: Path, split: str) -> dict[str, dict[str, Any]]:
    split_name = split.capitalize()
    root = path.parent
    records = {}
    for image_name, questions in json.loads(path.read_text()).items():
        for index, row in enumerate(questions):
            question_id = f"{split_name}:{image_name}:{index}"
            _insert_unique(
                records,
                question_id,
                _record(
                    row.get("Question"),
                    row.get("Answer"),
                    row.get("Type"),
                    [root / split_name / "images_png" / image_name],
                    answer_mode={
                        "basic counting": "numeric_range",
                        "reasoning-based counting": "numeric",
                    }.get(str(row.get("Type", "")).casefold(), "short"),
                ),
            )
    return records


def _load_agmmu(path: Path) -> dict[str, dict[str, Any]]:
    root = path.parent
    records = {}
    for row in json.loads(path.read_text()):
        question_id = str(row["faq-id"])
        images = [
            root / str(reference).removeprefix("./dataset/AgMMU/")
            for reference in (row.get("images") or [])
        ]
        options = [str(option).strip() for option in row.get("options", ())]
        letters = [chr(ord("A") + index) for index in range(len(options))]
        _insert_unique(
            records,
            question_id,
            _record(
                row.get("question"),
                row.get("answer"),
                row.get("qtype"),
                images,
                answer_mode="choice",
                options=options,
                valid_letters=letters,
                image_labels=[f"Image {index + 1}" for index in range(len(images))],
            ),
        )
    return records


def _agromind_images(root: Path, row: dict[str, Any]) -> list[Path]:
    references = []
    if row.get("image_path"):
        references.append(str(row["image_path"]))
    if isinstance(row.get("options"), dict):
        references.extend(
            str(value)
            for value in row["options"].values()
            if Path(str(value)).suffix.lower()
            in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
        )
    return [root / reference.removeprefix("./") for reference in references]


def _load_agromind(path: Path) -> dict[str, dict[str, Any]]:
    task = path.stem
    records = {}
    for position, row in enumerate(json.loads(path.read_text())):
        question_id = f"{task}:{row.get('item_id', position)}:{position}"
        raw_options = row.get("options") if isinstance(row.get("options"), dict) else {}
        option_items = [(str(key).upper(), str(value)) for key, value in raw_options.items()]
        image_option = bool(option_items) and all(
            Path(value).suffix.casefold()
            in {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}
            for _, value in option_items
        )
        valid_letters = [key for key, _ in option_items]
        options = (
            [f"image {key}" for key in valid_letters]
            if image_option
            else [value for _, value in option_items]
        )
        try:
            parsed_answer = ast.literal_eval(str(row.get("answer", "")))
        except (SyntaxError, ValueError):
            parsed_answer = None
        answer_mode = (
            "multi_choice"
            if option_items and isinstance(parsed_answer, list)
            else "choice" if option_items else "short"
        )
        question = str(row.get("question", ""))
        if not option_items and task == "BD":
            answer_mode = "bbox"
        elif not option_items and re.search(r"\bhow many\b", question, re.IGNORECASE):
            answer_mode = "numeric"
        images = _agromind_images(path.parent, row)
        _insert_unique(
            records,
            question_id,
            _record(
                question,
                row.get("answer"),
                task,
                images,
                answer_mode=answer_mode,
                options=options,
                valid_letters=valid_letters,
                image_labels=(
                    valid_letters
                    if image_option
                    else [f"Image {index + 1}" for index in range(len(images))]
                ),
            ),
        )
    return records


def _load_source_records(
    dataset: str, split: str, source_paths: list[Path]
) -> dict[str, dict[str, Any]]:
    loaders = {
        "CDDM": lambda path: _load_cddm(path),
        "PlantExpertVQA": lambda path: _load_plantexpert(path),
        "EarthVQA": lambda path: _load_earthvqa(path, split),
        "AgMMU": lambda path: _load_agmmu(path),
        "AgroMind": lambda path: _load_agromind(path),
    }
    if dataset not in loaders:
        raise ValueError(f"unsupported retained evaluation dataset: {dataset}")
    records: dict[str, dict[str, Any]] = {}
    for source_path in source_paths:
        for question_id, record in loaders[dataset](source_path).items():
            _insert_unique(records, question_id, record)
    return records


def load_formal_source_records(
    dataset: str, split: str, source_paths: list[Path]
) -> dict[str, dict[str, Any]]:
    """Resolve source answer contracts without constructing a retained dataset."""

    return _load_source_records(dataset, split, source_paths)


class RetainedEvaluationDataset(Dataset):
    """Resolve a frozen retained manifest against immutable source annotations."""

    def __init__(
        self,
        manifest_path: str | Path,
        *,
        expected_manifest_sha256: str,
        verify_image_hashes: bool = True,
    ) -> None:
        self.manifest_path = Path(manifest_path)
        actual_manifest_sha = file_sha256(self.manifest_path)
        if actual_manifest_sha != expected_manifest_sha256:
            raise ValueError(
                "retained manifest SHA mismatch: "
                f"expected={expected_manifest_sha256} actual={actual_manifest_sha}"
            )
        manifest = json.loads(self.manifest_path.read_text())
        if manifest.get("role") not in {
            "fixed_test_candidate",
            "independent_test_candidate",
        }:
            raise ValueError("manifest is not a retained formal candidate")
        if len(manifest["records"]) != manifest["retained_question_count"]:
            raise ValueError("retained manifest count does not match records")

        source_hashes = manifest["source_annotation_sha256"]
        source_paths = [Path(path) for path in manifest["source_annotations"]]
        for source_path in source_paths:
            actual_sha = file_sha256(source_path)
            if actual_sha != source_hashes[str(source_path)]:
                raise ValueError(f"source annotation SHA mismatch: {source_path}")
        source_records = _load_source_records(
            manifest["dataset"], manifest["split"], source_paths
        )

        samples = []
        image_hash_cache: dict[Path, str] = {}
        seen_question_ids = set()
        for retained in manifest["records"]:
            question_id = str(retained["question_id"])
            if question_id in seen_question_ids:
                raise ValueError(f"duplicate retained question_id: {question_id}")
            seen_question_ids.add(question_id)
            source = source_records.get(question_id)
            if source is None:
                raise ValueError(f"retained question missing from source: {question_id}")
            if formal_text_sha256(source["question"]) != retained["question_sha256"]:
                raise ValueError(f"question hash mismatch: {question_id}")
            if not normalized_formal_text(source["answer"]):
                raise ValueError(f"retained question has blank source answer: {question_id}")
            if str(retained["task_category"]) != source["task_category"]:
                raise ValueError(f"task category mismatch: {question_id}")

            image_indices = [image["index"] for image in retained["images"]]
            if image_indices != list(range(len(image_indices))):
                raise ValueError(f"retained image indices are not contiguous: {question_id}")
            retained_images = tuple(Path(image["path"]).resolve() for image in retained["images"])
            if retained_images != source["image_paths"]:
                raise ValueError(f"image order/path mismatch: {question_id}")
            if verify_image_hashes:
                for image, image_path in zip(retained["images"], retained_images):
                    if not image_path.is_file():
                        raise FileNotFoundError(f"retained image missing: {image_path}")
                    if image_path not in image_hash_cache:
                        image_hash_cache[image_path] = file_sha256(image_path)
                    actual_sha = image_hash_cache[image_path]
                    if actual_sha != image["sha256"]:
                        raise ValueError(f"retained image SHA mismatch: {image_path}")
            samples.append(
                FormalEvaluationSample(
                    sample_id=str(retained["sample_id"]),
                    question_id=question_id,
                    dataset=manifest["dataset"],
                    split=manifest["split"],
                    task_category=str(retained["task_category"]),
                    question=source["question"],
                    answer=source["answer"],
                    image_paths=retained_images,
                    answer_mode=source["answer_mode"],
                    options=source["options"],
                    valid_letters=source["valid_letters"],
                    image_labels=source["image_labels"],
                )
            )
        self.samples = samples
        self.manifest_sha256 = actual_manifest_sha
        self.registry_sha256 = manifest["registry_sha256"]

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> FormalEvaluationSample:
        return self.samples[index]
