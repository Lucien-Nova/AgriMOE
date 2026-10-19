#!/usr/bin/env python3
"""Build the exact Train/Calibration visual cache for fresh-parent AgriMoE Track B."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import pyarrow.parquet as parquet
import torch
from PIL import Image
from transformers import AutoTokenizer, Qwen2ForCausalLM

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    MultimodalCollator,
    Stage2Sample,
    UnifiedAgriSample,
    VisionLanguageSample,
)
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.data.track_b import TrackBSample, load_track_b_manifest
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer

ROOT = Path(__file__).resolve().parents[1]
TASKS = (
    "visual_description",
    "plant_identification",
    "health_assessment",
    "disease_identification",
    "visual_symptom_analysis",
    "diagnostic_reasoning",
)
TASK_TO_ID = {name: index for index, name in enumerate(TASKS)}

CONTRACT_PATH = ROOT / "configs/formal_comparisons/stage2/track_b_data_contract_v1.json"
CONTRACT_SHA256 = "496ff9f25eab8161501a2da51a64ca9ce85ed75bd221b838448e4d38808ff73a"
STAGE1_SHA256 = "f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, default=CONTRACT_PATH)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-audit", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--visual-batch-size", type=int, default=8)
    parser.add_argument("--text-batch-size", type=int, default=32)
    parser.add_argument("--rebuild", action="store_true")
    return parser.parse_args()


def _normalize(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def _checked_file(path: Path, expected_sha256: str | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    if not resolved.is_file():
        raise FileNotFoundError(resolved)
    observed = sha256_file(resolved)
    if expected_sha256 is not None and observed != expected_sha256:
        raise ValueError(
            f"file identity mismatch for {resolved}: expected={expected_sha256} observed={observed}"
        )
    return {"path": str(resolved), "bytes": resolved.stat().st_size, "sha256": observed}


def _load_contract(path: Path) -> dict[str, Any]:
    if sha256_file(path) != CONTRACT_SHA256:
        raise ValueError("Track B data contract SHA-256 mismatch")
    contract = json.loads(path.read_text())
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("Track B contract is not Test-sealed")
    if contract.get("sealed_evaluation", {}).get("forward_count_before_final_execution_lock") != 0:
        raise PermissionError("cache builder refuses a contract with prior Test forwards")
    return contract


def _plant_rows(source: Path, question_ids: set[str]) -> dict[str, dict[str, Any]]:
    columns = [
        "qa_id",
        "crop",
        "disease",
        "question_category",
        "cognitive_level",
    ]
    found: dict[str, dict[str, Any]] = {}
    for batch in parquet.ParquetFile(source).iter_batches(batch_size=25_000, columns=columns):
        for row in batch.to_pylist():
            question_id = str(row["qa_id"])
            if question_id in question_ids:
                if question_id in found:
                    raise ValueError(f"duplicate PlantExpertVQA question ID: {question_id}")
                found[question_id] = row
        if len(found) == len(question_ids):
            break
    missing = question_ids.difference(found)
    if missing:
        raise ValueError(f"PlantExpertVQA manifest rows missing from parquet: {sorted(missing)[:3]}")
    return found


def _build_semantic_samples(
    groups: dict[str, list[TrackBSample]], vocabulary: ConceptVocabulary
) -> dict[str, list[VisionLanguageSample]]:
    """Attach only audited source metadata; no model-predicted labels are introduced."""

    plant_rows: dict[str, dict[str, Any]] = {}
    # The source parquet path is recovered from the frozen manifest records, not guessed from
    # the split name. This keeps the builder valid for both Train and Calibration manifests.
    samples = groups.get("PlantExpertVQA", [])
    if samples:
        # TrackBSample intentionally does not retain source_annotation. The image root and
        # split are enough to identify the local parquet deterministically in this registry.
        plant_root = next(
            path.parents[1]
            for path in (sample.image_path for sample in samples)
            if path.parent.name == "images"
        )
        source_candidates = [
            plant_root / "data" / "train.parquet",
            plant_root / "data" / "val.parquet",
        ]
        question_ids = {sample.question_id for sample in samples}
        for source in source_candidates:
            if source.is_file():
                try:
                    plant_rows.update(
                        _plant_rows(source, question_ids - plant_rows.keys())
                    )
                except ValueError:
                    continue
        if question_ids.difference(plant_rows):
            raise ValueError("could not resolve all PlantExpertVQA rows from local parquet files")

    output: dict[str, list[VisionLanguageSample]] = {}
    for dataset, samples in groups.items():
        converted: list[VisionLanguageSample] = []
        for sample in samples:
            task_id = TASK_TO_ID.get(sample.task)
            if task_id is None:
                raise ValueError(f"unknown frozen Track B task: {sample.task}")
            if sample.dataset == "CDDM":
                class_name = sample.image_path.parent.name
                if "," not in class_name:
                    raise ValueError(f"CDDM image class has no crop,disease pair: {class_name}")
                crop, disease = (_normalize(part) for part in class_name.split(",", maxsplit=1))
                semantics = AgriculturalSemantics(
                    task_id=task_id,
                    task_description=sample.task.replace("_", " "),
                    crop=(crop,),
                    organ=("leaf",),
                    disease=(disease,),
                )
            else:
                row = plant_rows[sample.question_id]
                crop = _normalize(row.get("crop"))
                disease = _normalize(row.get("disease"))
                semantics = AgriculturalSemantics(
                    task_id=task_id,
                    task_description=sample.task.replace("_", " "),
                    crop=None if crop in {"", "unknown"} else (crop,),
                    disease=None if disease in {"", "unknown"} else (disease,),
                )
            # Fail before any GPU work if the source labels are not in the registered vocabulary.
            vocabulary.encode(semantics)
            converted.append(
                VisionLanguageSample(
                    stage2=Stage2Sample(
                        sample_id=f"{sample.dataset.lower()}::{sample.question_id}",
                        visual_tokens=torch.empty(1, 256),
                        modality_ids=torch.zeros(1, dtype=torch.long),
                        semantics=semantics,
                        pair_id=f"{sample.dataset.lower()}::image::{sample.image_path}",
                    ),
                    question=sample.question,
                    answer=sample.answer,
                    answer_mode=sample.answer_mode,
                )
            )
        output[dataset] = converted
    return output


def _load_question_embeddings(
    questions: list[str], model_path: Path, device: torch.device, batch_size: int
) -> list[torch.Tensor]:
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = Qwen2ForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(device)
    model.eval()
    outputs: list[torch.Tensor] = []
    with torch.inference_mode():
        for start in range(0, len(questions), batch_size):
            encoded = tokenizer(
                questions[start : start + batch_size],
                padding=True,
                truncation=True,
                max_length=128,
                return_tensors="pt",
            ).to(device)
            embeddings = model.get_input_embeddings()(encoded.input_ids)
            mask = encoded.attention_mask.to(embeddings.dtype)[:, :, None]
            pooled = ((embeddings * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1)).float().cpu()
            outputs.extend(pooled.unbind(0))
    del model, tokenizer
    torch.cuda.empty_cache()
    return outputs


def _load_rgb(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        resampling = getattr(Image, "Resampling", Image)
        image = image.convert("RGB").resize((224, 224), resampling.BILINEAR)
        return torch.from_numpy(__import__("numpy").asarray(image)).permute(2, 0, 1).float().div_(255.0)


def _build_visual_tokenizer(args: argparse.Namespace, device: torch.device) -> DOFAStage1VisualTokenizer:
    visual_encoder = DOFABackboneAdapter(
        str(args.dofa_checkpoint),
        source_root=str(args.dofa_source_root),
        image_size=224,
        frozen=True,
    )
    tokenizer = DOFAStage1VisualTokenizer(
        visual_encoder,
        WavelengthAwareBandTokenizer(256),
        torch.nn.Sequential(torch.nn.LayerNorm(768), torch.nn.Linear(768, 256)),
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(args.stage1_checkpoint)
    return tokenizer.to(device).eval()


def _encode_group(
    samples: list[VisionLanguageSample],
    question_embeddings: list[torch.Tensor],
    visual_tokenizer: DOFAStage1VisualTokenizer,
    device: torch.device,
    batch_size: int,
) -> list[VisionLanguageSample]:
    collator = MultimodalCollator(variable_bands="pad")
    encoded: list[VisionLanguageSample] = []
    with torch.inference_mode():
        for start in range(0, len(samples), batch_size):
            chunk = samples[start : start + batch_size]
            images = [
                UnifiedAgriSample(
                    sample_id=sample.stage2.sample_id,
                    rgb=_load_rgb(Path(sample.stage2.pair_id.rsplit("::", 1)[-1])),
                    sensor_id="TrackB-RGB",
                    scale_id="plant-closeup",
                    pair_id=sample.stage2.pair_id,
                )
                for sample in chunk
            ]
            visual = visual_tokenizer(collator(images).to(device))
            for offset, sample in enumerate(chunk):
                valid = visual.mask[offset]
                stage2 = Stage2Sample(
                    sample_id=sample.stage2.sample_id,
                    visual_tokens=visual.tokens[offset][valid].float().cpu(),
                    modality_ids=visual.modality_ids[offset][valid].cpu(),
                    semantics=sample.stage2.semantics,
                    text_embedding=question_embeddings[start + offset],
                    pair_id=sample.stage2.pair_id,
                    token_type_ids=visual.token_type_ids[offset][valid].cpu(),
                    token_wavelengths=visual.wavelengths[offset][valid].float().cpu(),
                )
                encoded.append(
                    VisionLanguageSample(
                        stage2=stage2,
                        question=sample.question,
                        answer=sample.answer,
                        answer_mode=sample.answer_mode,
                    )
                )
            if (start // batch_size) % 100 == 0:
                print(f"encoded_visual={min(start + len(chunk), len(samples))}/{len(samples)}", flush=True)
    return encoded


def main() -> None:
    args = parse_args()
    if args.visual_batch_size <= 0 or args.text_batch_size <= 0:
        raise ValueError("cache batch sizes must be positive")
    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        raise RuntimeError("Track B cache construction requires CUDA")
    device = torch.device(args.device)
    contract = _load_contract(args.contract.resolve())
    stage1_identity = _checked_file(args.stage1_checkpoint, STAGE1_SHA256)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    if args.output_cache.exists() and not args.rebuild:
        raise FileExistsError(f"refusing to overwrite cache: {args.output_cache}")

    manifest_groups: dict[str, list[TrackBSample]] = {}
    manifest_identity: dict[str, dict[str, Any]] = {}
    for section_name in ("training", "calibration"):
        entries = contract[section_name]["manifests"]
        for entry in entries:
            path = Path(entry["path"])
            identity = _checked_file(path, entry["sha256"])
            samples = load_track_b_manifest(path, dataset=entry["dataset"])
            if len(samples) != int(entry["records"]):
                raise ValueError(f"manifest count drifted: {path}")
            manifest_identity[f"{section_name}/{entry['dataset']}"] = identity
            manifest_groups[f"{section_name}/{entry['dataset']}"] = samples

    train_groups = _build_semantic_samples(
        {dataset: manifest_groups[f"training/{dataset}"] for dataset in ("CDDM", "PlantExpertVQA")},
        vocabulary,
    )
    calibration_groups = _build_semantic_samples(
        {dataset: manifest_groups[f"calibration/{dataset}"] for dataset in ("CDDM", "PlantExpertVQA")},
        vocabulary,
    )
    all_samples = [sample for group in train_groups.values() for sample in group]
    all_samples += [sample for group in calibration_groups.values() for sample in group]
    text_embeddings = _load_question_embeddings(
        [sample.question for sample in all_samples],
        args.qwen_model,
        device,
        args.text_batch_size,
    )
    train_count = sum(len(group) for group in train_groups.values())
    train_text = text_embeddings[:train_count]
    calibration_text = text_embeddings[train_count:]
    visual_tokenizer = _build_visual_tokenizer(args, device)
    train_encoded = _encode_group(
        [sample for group in train_groups.values() for sample in group],
        train_text,
        visual_tokenizer,
        device,
        args.visual_batch_size,
    )
    calibration_encoded = _encode_group(
        [sample for group in calibration_groups.values() for sample in group],
        calibration_text,
        visual_tokenizer,
        device,
        args.visual_batch_size,
    )
    del visual_tokenizer
    torch.cuda.empty_cache()

    provenance = {
        "format_version": 1,
        "scope": "fresh-parent AgriMoE Track B Train plus Calibration visual cache",
        "contract": _checked_file(args.contract.resolve(), CONTRACT_SHA256),
        "stage1_checkpoint": stage1_identity,
        "dofa_checkpoint": _checked_file(args.dofa_checkpoint),
        "qwen_model": {"path": str(args.qwen_model.resolve())},
        "concept_vocabulary": _checked_file(args.concept_vocabulary),
        "manifests": manifest_identity,
        "selection": {
            "train_records": len(train_encoded),
            "calibration_records": len(calibration_encoded),
            "sealed_test_used": False,
            "question_embedding_model": "raw Qwen2.5-3B-Instruct input embeddings",
        },
    }
    payload = {
        "format_version": 1,
        "provenance": provenance,
        "train": train_encoded,
        "calibration": calibration_encoded,
    }
    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output_cache.with_suffix(args.output_cache.suffix + ".tmp")
    temporary.unlink(missing_ok=True)
    torch.save(payload, temporary)
    temporary.replace(args.output_cache)
    audit = {
        "status": "PASS",
        "cache_path": str(args.output_cache.resolve()),
        "cache_sha256": sha256_file(args.output_cache),
        "provenance": provenance,
        "train_count": len(train_encoded),
        "calibration_count": len(calibration_encoded),
        "sealed_test_used": False,
    }
    args.output_audit.parent.mkdir(parents=True, exist_ok=True)
    args.output_audit.write_text(json.dumps(audit, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(audit, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
