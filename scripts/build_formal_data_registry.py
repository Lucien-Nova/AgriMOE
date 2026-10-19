#!/usr/bin/env python3
"""Build the Phase-0 cross-dataset registry and formal-split leakage audit."""

from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq

REGISTRY_SCHEMA = pa.schema(
    [
        ("dataset", pa.string()),
        ("split", pa.string()),
        ("role", pa.string()),
        ("evidence_level", pa.string()),
        ("sample_id", pa.string()),
        ("question_id", pa.string()),
        ("image_index", pa.int16()),
        ("image_path", pa.string()),
        ("requires_image", pa.bool_()),
        ("image_exists", pa.bool_()),
        ("image_size_bytes", pa.int64()),
        ("image_sha256", pa.string()),
        ("question_sha256", pa.string()),
        ("answer_present", pa.bool_()),
        ("answer_sha256", pa.string()),
        ("task_category", pa.string()),
        ("source_annotation", pa.string()),
    ]
)

TRAIN_ROLES = {"training", "development", "consumed_test"}
FORMAL_ROLES = {"fixed_test_candidate", "independent_test_candidate"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--hash-workers", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=25_000)
    return parser.parse_args()


def normalized_text(value: Any) -> str:
    """Normalize markup and whitespace before exact question/answer hashing."""

    text = unicodedata.normalize("NFKC", html.unescape(str(value or ""))).lower()
    text = re.sub(r"<img>.*?</img>|<image>", " ", text, flags=re.DOTALL)
    return " ".join(text.split())


def text_sha256(value: Any) -> str:
    text = normalized_text(value)
    return hashlib.sha256(text.encode()).hexdigest() if text else ""


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def base_row(
    *,
    dataset: str,
    split: str,
    role: str,
    level: str,
    sample_id: Any,
    question_id: Any,
    image_path: Path | None,
    image_index: int,
    question: Any,
    answer: Any,
    task_category: Any,
    source_annotation: Path,
    requires_image: bool,
) -> dict[str, Any]:
    return {
        "dataset": dataset,
        "split": split,
        "role": role,
        "evidence_level": level,
        "sample_id": str(sample_id),
        "question_id": str(question_id),
        "image_index": image_index,
        "image_path": str(image_path.resolve()) if image_path is not None else "",
        "requires_image": requires_image,
        "image_exists": False,
        "image_size_bytes": 0,
        "image_sha256": "",
        "question_sha256": text_sha256(question),
        "answer_present": bool(normalized_text(answer)),
        "answer_sha256": text_sha256(answer),
        "task_category": str(task_category or ""),
        "source_annotation": str(source_annotation.resolve()),
    }


def cddm_rows(root: Path) -> tuple[Iterator[dict[str, Any]], dict[str, Any]]:
    llava_path = root / "Crop_Disease_train_llava/Crop_Disease_train_llava.json"
    qwen_path = root / "Crop_Disease_train_qwenvl/Crop_Disease_train_qwenvl.json"
    llava = json.loads(llava_path.read_text())
    qwen = json.loads(qwen_path.read_text())
    qwen_by_id = {str(record["id"]): record for record in qwen}
    alias_checks = {
        "llava_records": len(llava),
        "qwen_records": len(qwen),
        "id_sets_match": {str(record["id"]) for record in llava} == set(qwen_by_id),
        "first_turn_answers_match": True,
    }
    for record in llava:
        qwen_record = qwen_by_id.get(str(record["id"]))
        alias_checks["first_turn_answers_match"] &= bool(
            qwen_record
            and qwen_record["conversations"][1]["value"]
            == record["conversations"][1]["value"]
        )

    def iterator() -> Iterator[dict[str, Any]]:
        for record in llava:
            image = root / "CDDM-images" / str(record["image"]).removeprefix("/dataset/")
            conversations = record["conversations"]
            for turn in range(0, len(conversations) - 1, 2):
                question = conversations[turn]["value"]
                answer = conversations[turn + 1]["value"]
                yield base_row(
                    dataset="CDDM",
                    split="train",
                    role="training",
                    level="C",
                    sample_id=record["id"],
                    question_id=f"{record['id']}:{turn // 2}",
                    image_path=image,
                    image_index=0,
                    question=question,
                    answer=answer,
                    task_category="multi_turn_disease_vqa",
                    source_annotation=llava_path,
                    requires_image=True,
                )
        diagnosis_path = root / "test_dataset/disease_diagnosis.json"
        for record in json.loads(diagnosis_path.read_text()):
            image = root / "CDDM-images" / str(record["image"]).removeprefix("/dataset/")
            yield base_row(
                dataset="CDDM",
                split="test_diagnosis",
                role="fixed_test_candidate",
                level="B",
                sample_id=record["question_id"],
                question_id=record["question_id"],
                image_path=image,
                image_index=0,
                question=record["question"],
                answer=record["answer"],
                task_category="disease_diagnosis",
                source_annotation=diagnosis_path,
                requires_image=True,
            )
        # disease_knowledge is intentionally excluded from the current visual diagnosis scope.
        knowledge_path = root / "test_dataset/disease_knowledge.json"
        for record in json.loads(knowledge_path.read_text()):
            image = root / "CDDM-images" / str(record["image"]).removeprefix("/dataset/")
            yield base_row(
                dataset="CDDM",
                split="test_knowledge_excluded",
                role="development",
                level="C",
                sample_id=record["question_id"],
                question_id=record["question_id"],
                image_path=image,
                image_index=0,
                question=record["question"],
                answer=record["answer"],
                task_category="knowledge_excluded",
                source_annotation=knowledge_path,
                requires_image=True,
            )

    return iterator(), alias_checks


def plantexpert_rows(root: Path) -> Iterator[dict[str, Any]]:
    roles = {
        "train": ("training", "C"),
        "val": ("development", "C"),
        "test": ("fixed_test_candidate", "B"),
    }
    for split, (role, level) in roles.items():
        annotation = root / f"data/{split}.parquet"
        parquet = pq.ParquetFile(annotation)
        columns = [
            "qa_id",
            "image_path",
            "question_text",
            "answer",
            "question_category",
        ]
        for batch in parquet.iter_batches(batch_size=25_000, columns=columns):
            data = batch.to_pydict()
            for index, qa_id in enumerate(data["qa_id"]):
                yield base_row(
                    dataset="PlantExpertVQA",
                    split=split,
                    role=role,
                    level=level,
                    sample_id=qa_id,
                    question_id=qa_id,
                    image_path=root / data["image_path"][index],
                    image_index=0,
                    question=data["question_text"][index],
                    answer=data["answer"][index],
                    task_category=data["question_category"][index],
                    source_annotation=annotation,
                    requires_image=True,
                )


def earthvqa_rows(root: Path) -> Iterator[dict[str, Any]]:
    split_config = {
        "Train": ("training", "C"),
        "Val": ("fixed_test_candidate", "B"),
        # Official local test answers are blank, so it is unscorable without a server.
        "Test": ("unscorable_test", "D"),
    }
    for split, (role, level) in split_config.items():
        annotation = root / f"{split}_QA.json"
        records = json.loads(annotation.read_text())
        for image_name, questions in records.items():
            image = root / split / "images_png" / image_name
            for index, item in enumerate(questions):
                question_id = f"{split}:{image_name}:{index}"
                yield base_row(
                    dataset="EarthVQA",
                    split=split.lower(),
                    role=role,
                    level=level,
                    sample_id=image_name,
                    question_id=question_id,
                    image_path=image,
                    image_index=0,
                    question=item.get("Question"),
                    answer=item.get("Answer"),
                    task_category=item.get("Type"),
                    source_annotation=annotation,
                    requires_image=True,
                )


def agmmu_rows(root: Path) -> Iterator[dict[str, Any]]:
    annotation = root / "agmmu_e_filtered_hf1.json"
    records = json.loads(annotation.read_text())
    for record in records:
        images = record.get("images") or []
        question_id = str(record["faq-id"])
        for image_index, image_ref in enumerate(images or [None]):
            image = None
            if image_ref:
                relative = str(image_ref).removeprefix("./dataset/AgMMU/")
                image = root / relative
            yield base_row(
                dataset="AgMMU",
                split="filtered_eval",
                role="independent_test_candidate",
                level="A",
                sample_id=question_id,
                question_id=question_id,
                image_path=image,
                image_index=image_index,
                question=record.get("question"),
                answer=record.get("answer"),
                task_category=record.get("qtype"),
                source_annotation=annotation,
                requires_image=bool(images),
            )


def extract_agromind_images(record: dict[str, Any]) -> list[str]:
    references = []
    if record.get("image_path"):
        references.append(str(record["image_path"]))
    options = record.get("options")
    if isinstance(options, dict):
        references.extend(
            str(value)
            for value in options.values()
            if Path(str(value)).suffix.lower() in IMAGE_EXTENSIONS
        )
    return references


def agromind_rows(root: Path) -> Iterator[dict[str, Any]]:
    for annotation in sorted(root.glob("*.json")):
        records = json.loads(annotation.read_text())
        task = annotation.stem
        for position, record in enumerate(records):
            question_id = f"{task}:{record.get('item_id', position)}:{position}"
            images = extract_agromind_images(record)
            for image_index, image_ref in enumerate(images or [None]):
                image = root / str(image_ref).removeprefix("./") if image_ref else None
                yield base_row(
                    dataset="AgroMind",
                    split=task,
                    role="independent_test_candidate",
                    level="A",
                    sample_id=question_id,
                    question_id=question_id,
                    image_path=image,
                    image_index=image_index,
                    question=record.get("question"),
                    answer=record.get("answer"),
                    task_category=task,
                    source_annotation=annotation,
                    requires_image=bool(images),
                )


def bigearthnet_rows(root: Path) -> Iterator[dict[str, Any]]:
    annotation = root / "manifests/acceptance_v2_768.json"
    manifest = json.loads(annotation.read_text())
    for record in manifest["patches"]:
        patch_root = Path(manifest["data_root"]) / record["split"] / record["patch_id"]
        yield base_row(
            dataset="BigEarthNet-S2",
            split=record["split"],
            role="development" if record["split"] != "test" else "consumed_test",
            level="C",
            sample_id=record["patch_id"],
            question_id="",
            image_path=patch_root,
            image_index=0,
            question="",
            answer="",
            task_category="multilabel_patch",
            source_annotation=annotation,
            requires_image=True,
        )


def whu_manifest_rows(root: Path) -> Iterator[dict[str, Any]]:
    configurations = {
        "honghu_spectral_transfer_development_v1.json": ("development", "C"),
        "hanchuan_sealed_formal_test_v1.json": ("consumed_test", "A"),
        "honghu_external_v1.json": ("consumed_test", "C"),
    }
    for filename, (role, level) in configurations.items():
        annotation = root / "whu_hi/manifests" / filename
        if not annotation.exists():
            continue
        manifest = json.loads(annotation.read_text())
        split_records = manifest.get("splits") or {"external": manifest.get("patches", [])}
        for split, records in split_records.items():
            for record in records:
                yield base_row(
                    dataset=manifest["scene"],
                    split=split,
                    role=role,
                    level=level,
                    sample_id=record["sample_id"],
                    question_id=record["pair_id"],
                    image_path=None,
                    image_index=0,
                    question=manifest.get("question"),
                    answer=record.get("answer", record.get("class_name")),
                    task_category="spectral_pair",
                    source_annotation=annotation,
                    requires_image=False,
                )


def write_rows(path: Path, iterators: Iterable[Iterable[dict[str, Any]]], batch_size: int) -> int:
    writer = pq.ParquetWriter(path, REGISTRY_SCHEMA, compression="zstd")
    pending: list[dict[str, Any]] = []
    total = 0
    try:
        for iterator in iterators:
            for row in iterator:
                pending.append(row)
                if len(pending) >= batch_size:
                    writer.write_table(pa.Table.from_pylist(pending, schema=REGISTRY_SCHEMA))
                    total += len(pending)
                    pending.clear()
        if pending:
            writer.write_table(pa.Table.from_pylist(pending, schema=REGISTRY_SCHEMA))
            total += len(pending)
    finally:
        writer.close()
    return total


def hash_image(path_text: str) -> tuple[str, bool, int, str]:
    if not path_text:
        return path_text, False, 0, ""
    path = Path(path_text)
    if not path.is_file():
        # BigEarthNet samples are directories; hash their stable patch ID through sample_id instead.
        return path_text, path.exists(), 0, ""
    return path_text, True, path.stat().st_size, file_sha256(path)


def attach_image_hashes(raw_path: Path, output_path: Path, workers: int) -> dict[str, Any]:
    table = pq.read_table(raw_path, columns=["image_path"])
    unique_paths = sorted(set(table.column("image_path").to_pylist()))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        metadata = dict(
            (path, (exists, size, digest))
            for path, exists, size, digest in executor.map(hash_image, unique_paths)
        )
    reader = pq.ParquetFile(raw_path)
    writer = pq.ParquetWriter(output_path, REGISTRY_SCHEMA, compression="zstd")
    try:
        for batch in reader.iter_batches(batch_size=25_000):
            rows = batch.to_pylist()
            for row in rows:
                exists, size, digest = metadata[row["image_path"]]
                row["image_exists"] = exists
                row["image_size_bytes"] = size
                row["image_sha256"] = digest
            writer.write_table(pa.Table.from_pylist(rows, schema=REGISTRY_SCHEMA))
    finally:
        writer.close()
    return {
        "unique_image_paths": len(unique_paths) - ("" in unique_paths),
        "existing_image_files": sum(bool(value[0] and value[2]) for value in metadata.values()),
        "missing_image_paths": sum(bool(path and not value[0]) for path, value in metadata.items()),
    }


def audit_registry(
    path: Path, alias_checks: dict[str, Any]
) -> tuple[dict[str, Any], dict[str, Any]]:
    dataset_counts: Counter[tuple[str, str, str]] = Counter()
    missing_counts: Counter[tuple[str, str]] = Counter()
    blank_answer_counts: Counter[tuple[str, str]] = Counter()
    formal_blank_answer_count = 0
    image_usage: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    question_usage: dict[str, set[tuple[str, str, str]]] = defaultdict(set)
    parquet = pq.ParquetFile(path)
    columns = [
        "dataset",
        "split",
        "role",
        "image_sha256",
        "requires_image",
        "image_exists",
        "question_sha256",
        "answer_present",
    ]
    for batch in parquet.iter_batches(batch_size=50_000, columns=columns):
        data = batch.to_pydict()
        for index, dataset in enumerate(data["dataset"]):
            split = data["split"][index]
            role = data["role"][index]
            key = (dataset, split, role)
            dataset_counts[key] += 1
            if data["requires_image"][index] and not data["image_exists"][index]:
                missing_counts[(dataset, split)] += 1
            if not data["answer_present"][index]:
                blank_answer_counts[(dataset, split)] += 1
                if role in FORMAL_ROLES:
                    formal_blank_answer_count += 1
            image_digest = data["image_sha256"][index]
            if image_digest:
                image_usage[image_digest].add(key)
            question_digest = data["question_sha256"][index]
            if question_digest:
                question_usage[question_digest].add(key)

    def leakage_examples(usage: dict[str, set[tuple[str, str, str]]]) -> list[dict[str, Any]]:
        output = []
        for digest, locations in usage.items():
            roles = {location[2] for location in locations}
            if roles.intersection(TRAIN_ROLES) and roles.intersection(FORMAL_ROLES):
                output.append(
                    {
                        "sha256": digest,
                        "locations": [
                            {"dataset": item[0], "split": item[1], "role": item[2]}
                            for item in sorted(locations)
                        ],
                    }
                )
        return output

    image_leakage = leakage_examples(image_usage)
    question_overlap = leakage_examples(question_usage)
    expected_blank_earth_test = blank_answer_counts[("EarthVQA", "test")]
    formal_missing = sum(
        count
        for (dataset, split), count in missing_counts.items()
        if any(
            key[0] == dataset and key[1] == split and key[2] in FORMAL_ROLES
            for key in dataset_counts
        )
    )
    checks = {
        "cddm_annotation_aliases_match": all(
            bool(value) for name, value in alias_checks.items() if name.endswith("match")
        ),
        "earthvqa_test_is_correctly_marked_unscorable": expected_blank_earth_test > 0,
        "scorable_formal_candidate_rows_have_answers": formal_blank_answer_count == 0,
        "formal_candidate_images_are_complete": formal_missing == 0,
        "no_train_formal_image_overlap": not image_leakage,
    }
    audit = {
        "format_version": 1,
        "scope": "Phase-0 registry audit; false checks require retained-manifest remediation",
        "checks": checks,
        "ready_for_formal_evaluation": all(checks.values()),
        "cddm_format_alias_audit": alias_checks,
        "dataset_row_counts": [
            {"dataset": key[0], "split": key[1], "role": key[2], "rows": value}
            for key, value in sorted(dataset_counts.items())
        ],
        "missing_image_counts": [
            {"dataset": key[0], "split": key[1], "rows": value}
            for key, value in sorted(missing_counts.items())
        ],
        "blank_answer_counts": [
            {"dataset": key[0], "split": key[1], "rows": value}
            for key, value in sorted(blank_answer_counts.items())
        ],
        "train_formal_image_overlap_count": len(image_leakage),
        "train_formal_image_overlap_examples": image_leakage[:100],
        "train_formal_exact_question_overlap_count": len(question_overlap),
        "train_formal_exact_question_overlap_examples": question_overlap[:100],
    }
    role_summary = {
        "format_version": 1,
        "levels": {
            "A": "independent formal candidate or consumed independent formal evidence",
            "B": "fixed held-out candidate within a dataset used by the project",
            "C": "training, development, calibration or consumed test evidence",
            "D": "unscorable or incomplete local split",
        },
        "roles": audit["dataset_row_counts"],
        "formal_readiness": {
            "ready": audit["ready_for_formal_evaluation"],
            "required_remediation": [name for name, passed in checks.items() if not passed],
        },
    }
    return audit, role_summary


def run(args: argparse.Namespace) -> None:
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output_path = args.output_dir / "data_registry.parquet"
    audit_path = args.output_dir / "leakage_audit.json"
    roles_path = args.output_dir / "dataset_roles.json"
    raw_path = args.output_dir / ".data_registry_raw.parquet"
    if any(path.exists() for path in (output_path, audit_path, roles_path, raw_path)):
        raise FileExistsError("Phase-0 registry outputs already exist; refusing to overwrite")

    cddm, alias_checks = cddm_rows(args.datasets_root / "CDDM")
    iterators = [
        cddm,
        plantexpert_rows(args.datasets_root / "PlantExpertVQA"),
        earthvqa_rows(args.datasets_root / "EarthVQA"),
        agmmu_rows(args.datasets_root / "AgMMU"),
        agromind_rows(args.datasets_root / "AgroMind"),
        bigearthnet_rows(args.datasets_root / "BigEarthNet-S2"),
        whu_manifest_rows(args.datasets_root),
    ]
    row_count = write_rows(raw_path, iterators, args.batch_size)
    print(f"wrote {row_count} raw registry rows", flush=True)
    image_summary = attach_image_hashes(raw_path, output_path, args.hash_workers)
    print(f"attached image hashes: {image_summary}", flush=True)
    raw_path.unlink()
    audit, roles = audit_registry(output_path, alias_checks)
    audit["registry"] = {
        "path": str(output_path),
        "rows": row_count,
        "sha256": file_sha256(output_path),
        **image_summary,
    }
    audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    roles_path.write_text(json.dumps(roles, indent=2) + "\n")
    print(
        json.dumps(
            {
                "registry": audit["registry"],
                "checks": audit["checks"],
                "ready_for_formal_evaluation": audit["ready_for_formal_evaluation"],
            },
            indent=2,
        )
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_dir / ".build.lock"
    try:
        descriptor = os.open(lock_path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.close(descriptor)
    except FileExistsError as error:
        raise RuntimeError(f"another Phase-0 registry build holds {lock_path}") from error
    try:
        run(args)
    finally:
        lock_path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
