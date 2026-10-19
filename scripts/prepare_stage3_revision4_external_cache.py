#!/usr/bin/env python3
"""Build the frozen EarthVQA and AgroInstruct R4 external tensor cache."""

from __future__ import annotations

import argparse
import gc
import hashlib
import io
import json
import zipfile
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import functional as vision_functional

from agrimoe.data import (
    AgriculturalSemantics,
    Stage2Sample,
    UnifiedAgriSample,
    VisionLanguageSample,
)
from agrimoe.data.stage4_cache import sha256_file

try:
    from scripts.prepare_stage3_r4_vlm_cache import checked_sha
    from scripts.prepare_stage3_revision4_external_manifests import (
        AGRO_QUESTION,
        text_sha256,
    )
    from scripts.train_stage2_vlm_acceptance import (
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
    )
except ModuleNotFoundError:
    from prepare_stage3_r4_vlm_cache import checked_sha
    from prepare_stage3_revision4_external_manifests import (
        AGRO_QUESTION,
        text_sha256,
    )
    from train_stage2_vlm_acceptance import (
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
    )


@dataclass(frozen=True)
class ExternalSourceSample:
    """Minimal source contract consumed by the frozen Stage 1 encoder."""

    sample_id: str
    image: UnifiedAgriSample
    semantics: AgriculturalSemantics
    question: str
    answer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest-lock", type=Path, required=True)
    parser.add_argument("--manifest-lock-sha256", required=True)
    parser.add_argument("--earth-root", type=Path, required=True)
    parser.add_argument("--agro-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def load_locked_manifests(
    lock_path: Path, expected_sha256: str
) -> tuple[dict[str, Any], dict[str, dict[str, Any]]]:
    """Load only manifests whose identities are authorized by the frozen lock."""

    checked_sha(lock_path, expected_sha256, "external manifest lock")
    lock = json.loads(lock_path.read_text())
    if lock.get("passed") is not True or lock.get("model_forward_count") != 0:
        raise ValueError("external manifest lock is not authorized for cache building")
    manifests = {}
    for dataset in ("EarthVQA", "AgroInstruct"):
        record = lock["manifests"][dataset]
        path = Path(record["path"])
        checked_sha(path, record["sha256"], f"{dataset} manifest")
        payload = json.loads(path.read_text())
        if payload.get("dataset") != dataset:
            raise ValueError(f"wrong dataset in locked manifest: {dataset}")
        if payload.get("record_count") != len(payload.get("records", [])):
            raise ValueError(f"invalid locked record count: {dataset}")
        manifests[dataset] = payload
    return lock, manifests


def rgb_tensor(image: Image.Image) -> torch.Tensor:
    """Apply the same deterministic RGB preprocessing used by Stage 2."""

    resized = vision_functional.resize(image.convert("RGB"), [224, 224])
    return vision_functional.pil_to_tensor(resized).float().div_(255.0)


def make_source(
    *,
    dataset: str,
    digest: str,
    image: Image.Image,
    task_id: int,
    task: str,
    question: str,
    answer: str,
) -> ExternalSourceSample:
    pair_id = f"stage3-r4-external:{dataset}:{digest}"
    return ExternalSourceSample(
        sample_id=pair_id,
        image=UnifiedAgriSample(
            sample_id=pair_id,
            rgb=rgb_tensor(image),
            sensor_id=f"{dataset}-RGB",
            scale_id="stage3-r4-external",
            pair_id=pair_id,
            metadata={"source_dataset": dataset, "image_sha256": digest},
        ),
        semantics=AgriculturalSemantics(
            task_id=task_id,
            task_description=task.replace("_", " "),
        ),
        question=question,
        answer=answer,
    )


def resolve_earth(
    root: Path, manifest: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, ExternalSourceSample]]:
    """Resolve every official QA while decoding each selected image only once."""

    annotations = json.loads((root / "Train_QA.json").read_text())
    resolved = []
    representatives = {}
    for record in manifest["records"]:
        _, image_name, position_text = record["question_id"].split(":", 2)
        item = annotations[image_name][int(position_text)]
        question = str(item["Question"])
        answer = str(item["Answer"])
        if text_sha256(question) != record["question_sha256"]:
            raise ValueError(f"EarthVQA question drift: {record['question_id']}")
        if text_sha256(answer) != record["answer_sha256"]:
            raise ValueError(f"EarthVQA answer drift: {record['question_id']}")
        resolved.append({**record, "question": question, "answer": answer})
        digest = record["image_sha256"]
        if digest in representatives:
            continue
        image_path = root / "Train" / "images_png" / image_name
        if sha256_file(image_path) != digest:
            raise ValueError(f"EarthVQA image drift: {image_name}")
        with Image.open(image_path) as image:
            representatives[digest] = make_source(
                dataset="EarthVQA",
                digest=digest,
                image=image,
                task_id=int(record["r4_task_id"]),
                task=record["r4_task"],
                question=question,
                answer=answer,
            )
    return resolved, representatives


def resolve_agro(
    root: Path, manifest: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, ExternalSourceSample]]:
    """Resolve captions from the official archive and verify image bytes."""

    annotations = json.loads((root / "data.json").read_text())["annotations"]
    resolved = []
    representatives = {}
    with zipfile.ZipFile(root / "imgs.zip") as archive:
        for record in manifest["records"]:
            item = annotations[int(record["position"])]
            answer = str(item["caption"]).removesuffix("</s>").strip()
            if text_sha256(AGRO_QUESTION) != record["question_sha256"]:
                raise ValueError(f"AgroInstruct question drift: {record['question_id']}")
            if text_sha256(answer) != record["answer_sha256"]:
                raise ValueError(f"AgroInstruct caption drift: {record['question_id']}")
            content = archive.read(record["archive_member"])
            digest = hashlib.sha256(content).hexdigest()
            if digest != record["image_sha256"]:
                raise ValueError(f"AgroInstruct image drift: {record['question_id']}")
            resolved.append({**record, "question": AGRO_QUESTION, "answer": answer})
            with Image.open(io.BytesIO(content)) as image:
                representatives[digest] = make_source(
                    dataset="AgroInstruct",
                    digest=digest,
                    image=image,
                    task_id=int(record["r4_task_id"]),
                    task=record["r4_task"],
                    question=AGRO_QUESTION,
                    answer=answer,
                )
    return resolved, representatives


def materialize_samples(
    records: list[dict[str, Any]],
    visual_by_hash: dict[str, Stage2Sample],
    question_embeddings: torch.Tensor,
) -> tuple[list[VisionLanguageSample], list[dict[str, Any]]]:
    """Attach unique visual tensors to each QA without copying visual storage."""

    samples = []
    metadata = []
    for index, record in enumerate(records):
        visual = visual_by_hash[record["image_sha256"]]
        semantics = AgriculturalSemantics(
            task_id=int(record["r4_task_id"]),
            task_description=record["r4_task"].replace("_", " "),
        )
        stage2 = replace(
            visual,
            sample_id=record["question_id"],
            semantics=semantics,
            text_embedding=question_embeddings[index],
        )
        samples.append(
            VisionLanguageSample(stage2, record["question"], record["answer"])
        )
        metadata.append(
            {
                "question_id": record["question_id"],
                "image_sha256": record["image_sha256"],
                "native_task": record["native_task"],
                "r4_task_id": int(record["r4_task_id"]),
                "r4_task": record["r4_task"],
            }
        )
    return samples, metadata


def main() -> None:
    args = parse_args()
    if args.output_cache.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite the frozen external cache")
    lock, manifests = load_locked_manifests(
        args.manifest_lock, args.manifest_lock_sha256
    )
    stage1_sha = checked_sha(
        args.stage1_checkpoint, args.stage1_checkpoint_sha256, "Stage 1 checkpoint"
    )
    dofa_sha = checked_sha(
        args.dofa_checkpoint, args.dofa_checkpoint_sha256, "DOFA checkpoint"
    )
    earth_records, earth_representatives = resolve_earth(
        args.earth_root, manifests["EarthVQA"]
    )
    agro_records, agro_representatives = resolve_agro(
        args.agro_root, manifests["AgroInstruct"]
    )
    representatives = {**earth_representatives, **agro_representatives}
    if len(representatives) != len(earth_representatives) + len(agro_representatives):
        raise ValueError("external datasets unexpectedly share an image digest")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("R4 external cache preparation requires CUDA")
    all_records = earth_records + agro_records
    question_embeddings = encode_qwen_questions(
        [record["question"] for record in all_records], args.qwen_model, device
    )
    visual_tokenizer = build_visual_tokenizer(args, device)
    ordered_representatives = list(representatives.values())
    # Text vectors are placeholders here; all QA-specific vectors are attached below.
    visual_samples = encode_samples(
        ordered_representatives,
        visual_tokenizer,
        torch.zeros((len(ordered_representatives), 1)),
        device,
    )
    visual_by_hash = {
        source.image.metadata["image_sha256"]: encoded.stage2
        for source, encoded in zip(ordered_representatives, visual_samples)
    }
    earth, earth_metadata = materialize_samples(
        earth_records,
        visual_by_hash,
        question_embeddings[: len(earth_records)],
    )
    agro, agro_metadata = materialize_samples(
        agro_records,
        visual_by_hash,
        question_embeddings[len(earth_records) :],
    )
    del visual_tokenizer, question_embeddings, visual_samples
    del ordered_representatives, representatives
    gc.collect()
    torch.cuda.empty_cache()

    provenance = {
        "format_version": 1,
        "namespace": "stage3-r4-external-semantic-v1",
        "manifest_lock": {
            "path": str(args.manifest_lock.resolve()),
            "sha256": args.manifest_lock_sha256,
        },
        "holdout_authorization": lock["holdout_authorization"],
        "stage1_checkpoint": {
            "path": str(args.stage1_checkpoint.resolve()),
            "sha256": stage1_sha,
        },
        "dofa_checkpoint": {
            "path": str(args.dofa_checkpoint.resolve()),
            "sha256": dofa_sha,
        },
        "qwen_model": str(args.qwen_model.resolve()),
    }
    payload = {
        "format_version": 1,
        "provenance": provenance,
        "datasets": {"EarthVQA": earth, "AgroInstruct": agro},
        "metadata": {
            "EarthVQA": earth_metadata,
            "AgroInstruct": agro_metadata,
        },
    }
    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output_cache)
    cache_sha = sha256_file(args.output_cache)
    report = {
        "format_version": 1,
        "stage": "Stage3-R4 external semantic tensor cache",
        "cache_path": str(args.output_cache.resolve()),
        "cache_sha256": cache_sha,
        "dataset_sample_counts": {
            "EarthVQA": len(earth),
            "AgroInstruct": len(agro),
        },
        "unique_visual_forward_counts": {
            "EarthVQA": len(earth_representatives),
            "AgroInstruct": len(agro_representatives),
        },
        "total_visual_forward_count": len(visual_by_hash),
        "total_question_embedding_count": len(all_records),
        "provenance": provenance,
        "training_forward_count": 0,
        "retained_or_sealed_test_forward_count": 0,
        "holdout_model_forward_count": 0,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
