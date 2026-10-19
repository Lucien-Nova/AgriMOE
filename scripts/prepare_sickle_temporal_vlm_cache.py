#!/usr/bin/env python3
"""Build audited paired RGB/MSI temporal VLM tokens from official SICKLE splits."""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass, replace
from datetime import date
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional
from transformers import AutoTokenizer, Qwen2ForCausalLM

from agrimoe.data import (
    SICKLE_SENSOR_WAVELENGTHS_NM,
    AgriculturalSemantics,
    MultimodalCollator,
    SickleTemporalDataset,
    SickleTemporalSample,
    Stage2Sample,
    UnifiedAgriSample,
    VisionLanguageSample,
    merge_temporal_stage2_samples,
)
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer

CROP_TASK_ID = 10
TRANSPLANT_TASK_ID = 11
MAJOR_CROPS = ("Paddy", "Banana", "Coconut")
RGB_BAND_INDICES = (3, 2, 1)  # Sentinel-2 B4/B3/B2 in display RGB order.


@dataclass(frozen=True)
class TaskSelection:
    """One official table row selected for a label-preserving VLM task."""

    index: int
    sample_id: str
    task: str
    answer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sickle-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    parser.add_argument("--train-crop", type=int, default=24)
    parser.add_argument("--train-transplant", type=int, default=24)
    parser.add_argument("--val-crop", type=int, default=12)
    parser.add_argument("--val-transplant", type=int, default=12)
    parser.add_argument("--max-acquisitions", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260830)
    parser.add_argument("--device", default="cuda:1")
    parser.add_argument("--rebuild", action="store_true")
    return parser.parse_args()


def _positive_day(value: Any) -> int | None:
    """Normalize SICKLE's numeric day field while rejecting 0/0.0 missing labels."""

    try:
        numeric = float(value)
    except (TypeError, ValueError):
        return None
    if not torch.isfinite(torch.tensor(numeric)) or numeric <= 0 or not numeric.is_integer():
        return None
    return int(numeric)


def select_task_rows(
    records: list[dict[str, Any]],
    crop_count: int,
    transplant_count: int,
    seed: int,
) -> list[TaskSelection]:
    """Select balanced major crops and positive transplant labels deterministically."""

    if crop_count < 0 or transplant_count < 0 or crop_count % len(MAJOR_CROPS):
        raise ValueError("crop_count must be non-negative and divisible by three")
    generator = random.Random(seed)
    transplant_candidates = [
        index
        for index, row in enumerate(records)
        if row.get("CROP") == "Paddy" and _positive_day(row.get("TRANSPLANTING_DAY"))
    ]
    generator.shuffle(transplant_candidates)
    if len(transplant_candidates) < transplant_count:
        raise ValueError("not enough positive Paddy transplanting-day records")
    transplant_indices = transplant_candidates[:transplant_count]
    used_ids = {str(records[index]["UNIQUE_ID"]) for index in transplant_indices}

    selections: list[TaskSelection] = []
    per_crop = crop_count // len(MAJOR_CROPS)
    for crop in MAJOR_CROPS:
        candidates = [
            index
            for index, row in enumerate(records)
            if row.get("CROP") == crop and str(row["UNIQUE_ID"]) not in used_ids
        ]
        generator.shuffle(candidates)
        if len(candidates) < per_crop:
            raise ValueError(f"not enough non-overlapping {crop} crop records")
        for index in candidates[:per_crop]:
            row = records[index]
            selections.append(
                TaskSelection(index, str(row["UNIQUE_ID"]), "crop", str(row["CROP"]))
            )
            used_ids.add(str(row["UNIQUE_ID"]))

    for index in transplant_indices:
        row = records[index]
        day = _positive_day(row.get("TRANSPLANTING_DAY"))
        if day is None:
            raise AssertionError("selected transplant record lost its positive label")
        selections.append(
            TaskSelection(index, str(row["UNIQUE_ID"]), "transplant", str(day))
        )
    generator.shuffle(selections)
    return selections


def task_semantics(task: str) -> AgriculturalSemantics:
    """Create task-only semantics so crop/day answers cannot leak into Query-Former targets."""

    if task == "crop":
        return AgriculturalSemantics(
            task_id=CROP_TASK_ID,
            task_description="Identify the crop from a multispectral temporal sequence.",
        )
    if task == "transplant":
        return AgriculturalSemantics(
            task_id=TRANSPLANT_TASK_ID,
            task_description="Estimate the paddy transplanting day from a temporal sequence.",
        )
    raise ValueError(f"unknown SICKLE VLM task: {task}")


def task_question(task: str) -> str:
    if task == "crop":
        return "Which crop type is cultivated in this plot?"
    if task == "transplant":
        return "On which day of the standard season was this paddy transplanted?"
    raise ValueError(f"unknown SICKLE VLM task: {task}")


def isolate_plot_acquisition(
    image: torch.Tensor,
    pixel_valid_mask: torch.Tensor,
    plot_labels: torch.Tensor,
    plot_id: int,
    output_size: int = 33,
) -> torch.Tensor:
    """Crop one plot, impute cloudy target pixels, and remove neighboring-field content."""

    if image.ndim != 3 or pixel_valid_mask.shape != image.shape[-2:]:
        raise ValueError("image must be [C,H,W] and pixel_valid_mask must match [H,W]")
    if plot_labels.shape != image.shape[-2:]:
        raise ValueError("plot_labels must match the acquisition grid")
    target_mask = plot_labels.round().long() == int(plot_id)
    coordinates = target_mask.nonzero(as_tuple=False)
    if coordinates.numel() == 0:
        raise ValueError(f"plot ID {plot_id} is absent from the target mask")
    top, left = coordinates.min(dim=0).values.tolist()
    bottom, right = (coordinates.max(dim=0).values + 1).tolist()
    cropped = image[:, top:bottom, left:right].clone()
    crop_target = target_mask[top:bottom, left:right]
    crop_valid = pixel_valid_mask[top:bottom, left:right].bool() & crop_target
    if crop_valid.any():
        fill = cropped[:, crop_valid].mean(dim=1)
    else:
        # The loader may retain the least-cloudy date when no valid fraction passes.
        # Using the target-plot mean remains deterministic and avoids neighboring pixels.
        fill = cropped[:, crop_target].mean(dim=1)
    cropped[:, crop_target & ~crop_valid] = fill[:, None]
    cropped[:, ~crop_target] = 0.0
    return functional.interpolate(
        cropped[None], size=(output_size, output_size), mode="bilinear", align_corners=False
    )[0]


def paired_temporal_sources(
    sample: SickleTemporalSample,
    selection: TaskSelection,
    output_size: int = 33,
) -> tuple[list[UnifiedAgriSample], list[UnifiedAgriSample], list[date]]:
    """Create same-date RGB/MSI acquisitions isolated to the selected official plot."""

    mask_layers = sample.target.get("mask_layers")
    if mask_layers is None or mask_layers.ndim != 3:
        raise ValueError(f"sample {sample.sample_id} has no aligned plot mask layers")
    plot_id = int(float(sample.target["plot_id"]))
    valid_indices = sample.time_masks["S2"].nonzero(as_tuple=False).flatten().tolist()
    rgb_sources: list[UnifiedAgriSample] = []
    msi_sources: list[UnifiedAgriSample] = []
    dates: list[date] = []
    for timestep in valid_indices:
        acquisition_date = sample.dates["S2"][timestep]
        if acquisition_date is None:
            raise ValueError("a valid temporal slot cannot have a missing date")
        msi = isolate_plot_acquisition(
            sample.sensor_data["S2"][timestep],
            sample.pixel_valid_masks["S2"][timestep],
            mask_layers[0],
            plot_id,
            output_size,
        )
        pair_id = f"sickle:{selection.task}:{sample.sample_id}:{acquisition_date.isoformat()}"
        common = {
            "sensor_id": "Sentinel-2-MSI",
            "scale_id": "SICKLE-target-plot",
            "pair_id": pair_id,
            "target": sample.target,
            "metadata": {
                "source": "SICKLE",
                "task": selection.task,
                "acquisition_date": acquisition_date.isoformat(),
                "plot_id": plot_id,
            },
        }
        msi_sources.append(
            UnifiedAgriSample(
                sample_id=f"{pair_id}:msi",
                msi=msi,
                wavelengths={
                    "msi": torch.tensor(SICKLE_SENSOR_WAVELENGTHS_NM["S2"]) / 1000.0
                },
                **common,
            )
        )
        rgb_sources.append(
            UnifiedAgriSample(
                sample_id=f"{pair_id}:rgb",
                rgb=msi[list(RGB_BAND_INDICES)],
                **common,
            )
        )
        dates.append(acquisition_date)
    return rgb_sources, msi_sources, dates


def build_visual_tokenizer(args: argparse.Namespace, device: torch.device) -> nn.Module:
    visual_encoder = DOFABackboneAdapter(
        str(args.dofa_checkpoint),
        source_root=str(args.dofa_source_root),
        image_size=224,
        frozen=True,
    )
    tokenizer = DOFAStage1VisualTokenizer(
        visual_encoder,
        WavelengthAwareBandTokenizer(256),
        nn.Sequential(
            nn.LayerNorm(visual_encoder.feature_dim),
            nn.Linear(visual_encoder.feature_dim, 256),
        ),
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(args.stage1_checkpoint)
    return tokenizer.to(device).eval()


def encode_questions(model_path: Path, device: torch.device) -> dict[str, torch.Tensor]:
    questions = [task_question("crop"), task_question("transplant")]
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = Qwen2ForCausalLM.from_pretrained(
        model_path, local_files_only=True, torch_dtype=torch.bfloat16
    ).to(device).eval()
    with torch.no_grad():
        encoded = tokenizer(questions, padding=True, return_tensors="pt").to(device)
        embeddings = model.get_input_embeddings()(encoded.input_ids)
        mask = encoded.attention_mask.to(embeddings.dtype)[:, :, None]
        pooled = ((embeddings * mask).sum(1) / mask.sum(1).clamp_min(1)).float().cpu()
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return {"crop": pooled[0], "transplant": pooled[1]}


def encode_acquisitions(
    sources: list[UnifiedAgriSample], visual_tokenizer: nn.Module, device: torch.device
) -> list[Stage2Sample]:
    batch = MultimodalCollator(variable_bands="pad")(sources).to(device)
    with torch.no_grad():
        visual = visual_tokenizer(batch)
    encoded = []
    for index, source in enumerate(sources):
        valid = visual.mask[index]
        encoded.append(
            Stage2Sample(
                sample_id=source.sample_id,
                visual_tokens=visual.tokens[index][valid].float().cpu(),
                modality_ids=visual.modality_ids[index][valid].cpu(),
                semantics=AgriculturalSemantics(task_id=0),  # Replaced before temporal merge.
                pair_id=source.pair_id,
                token_type_ids=visual.token_type_ids[index][valid].cpu(),
                token_wavelengths=visual.wavelengths[index][valid].float().cpu(),
            )
        )
    return encoded


def build_temporal_pair(
    sample: SickleTemporalSample,
    selection: TaskSelection,
    visual_tokenizer: nn.Module,
    question_embedding: torch.Tensor,
    device: torch.device,
) -> tuple[VisionLanguageSample, VisionLanguageSample, dict[str, Any]]:
    rgb_sources, msi_sources, dates = paired_temporal_sources(sample, selection)
    rgb_encoded = encode_acquisitions(rgb_sources, visual_tokenizer, device)
    msi_encoded = encode_acquisitions(msi_sources, visual_tokenizer, device)
    semantics = task_semantics(selection.task)
    rgb_encoded = [
        replace(item, semantics=semantics, text_embedding=question_embedding)
        for item in rgb_encoded
    ]
    msi_encoded = [
        replace(item, semantics=semantics, text_embedding=question_embedding)
        for item in msi_encoded
    ]
    offsets = torch.tensor([(stamp - dates[0]).days for stamp in dates], dtype=torch.float32)
    base_pair_id = f"sickle:{selection.task}:{sample.sample_id}"
    rgb = merge_temporal_stage2_samples(
        rgb_encoded, offsets, sample_id=f"{base_pair_id}:rgb", pair_id=base_pair_id
    )
    msi = merge_temporal_stage2_samples(
        msi_encoded, offsets, sample_id=f"{base_pair_id}:msi", pair_id=base_pair_id
    )
    question = task_question(selection.task)
    audit = {
        "sample_id": sample.sample_id,
        "pair_id": base_pair_id,
        "task": selection.task,
        "answer": selection.answer,
        "dates": [stamp.isoformat() for stamp in dates],
        "day_offsets": offsets.int().tolist(),
        "rgb_tokens": len(rgb.visual_tokens),
        "msi_tokens": len(msi.visual_tokens),
        "msi_band_tokens": int((msi.token_type_ids == 1).sum()),
        "msi_wavelength_tokens": int(torch.isfinite(msi.token_wavelengths).sum()),
    }
    return (
        VisionLanguageSample(rgb, question, selection.answer),
        VisionLanguageSample(msi, question, selection.answer),
        audit,
    )


def build_split(
    dataset: SickleTemporalDataset,
    selections: list[TaskSelection],
    visual_tokenizer: nn.Module,
    question_embeddings: dict[str, torch.Tensor],
    device: torch.device,
) -> tuple[list[VisionLanguageSample], list[VisionLanguageSample], list[dict[str, Any]]]:
    rgb, msi, audit = [], [], []
    for position, selection in enumerate(selections, start=1):
        rgb_sample, msi_sample, record = build_temporal_pair(
            dataset[selection.index],
            selection,
            visual_tokenizer,
            question_embeddings[selection.task],
            device,
        )
        rgb.append(rgb_sample)
        msi.append(msi_sample)
        audit.append(record)
        print(
            f"encoded {dataset.split} {position}/{len(selections)}: {selection.sample_id}",
            flush=True,
        )
    return rgb, msi, audit


def audit_cache_payload(
    payload: dict[str, Any], records_by_split: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """Strictly verify official labels, pairing, modalities and spectral token metadata."""

    checks = {
        "paired_lengths_match": True,
        "pair_ids_and_text_match": True,
        "official_labels_match": True,
        "task_ids_match": True,
        "concept_answers_absent": True,
        "rgb_contains_only_spatial_rgb_tokens": True,
        "msi_retains_physical_band_tokens": True,
        "train_val_sample_ids_disjoint": True,
    }
    split_ids: dict[str, set[str]] = {}
    details: dict[str, Any] = {}
    for split in ("train", "val"):
        rgb_samples = payload[f"{split}_rgb"]
        msi_samples = payload[f"{split}_msi"]
        audit_records = payload["audit"]["records"][split]
        checks["paired_lengths_match"] &= (
            len(rgb_samples) == len(msi_samples) == len(audit_records)
        )
        official = {str(row["UNIQUE_ID"]): row for row in records_by_split[split]}
        split_ids[split] = {record["sample_id"] for record in audit_records}
        task_counts = {"crop": 0, "transplant": 0}
        acquisition_counts = []
        for rgb, msi, record in zip(rgb_samples, msi_samples, audit_records):
            task = record["task"]
            task_counts[task] += 1
            row = official[record["sample_id"]]
            expected_answer = (
                str(row["CROP"])
                if task == "crop"
                else str(_positive_day(row["TRANSPLANTING_DAY"]))
            )
            checks["official_labels_match"] &= (
                rgb.answer == msi.answer == record["answer"] == expected_answer
            )
            checks["pair_ids_and_text_match"] &= (
                rgb.stage2.pair_id == msi.stage2.pair_id == record["pair_id"]
                and rgb.question == msi.question == task_question(task)
                and torch.equal(rgb.stage2.text_embedding, msi.stage2.text_embedding)
            )
            expected_task_id = CROP_TASK_ID if task == "crop" else TRANSPLANT_TASK_ID
            checks["task_ids_match"] &= (
                rgb.stage2.semantics.task_id
                == msi.stage2.semantics.task_id
                == expected_task_id
            )
            for semantics in (rgb.stage2.semantics, msi.stage2.semantics):
                checks["concept_answers_absent"] &= all(
                    getattr(semantics, field) is None
                    for field in (
                        "crop",
                        "organ",
                        "symptom",
                        "disease",
                        "growth",
                        "spatial",
                        "spectral",
                    )
                )
            checks["rgb_contains_only_spatial_rgb_tokens"] &= bool(
                (rgb.stage2.modality_ids == 0).all()
                and (rgb.stage2.token_type_ids == 0).all()
                and torch.isnan(rgb.stage2.token_wavelengths).all()
            )
            band_mask = msi.stage2.token_type_ids == 1
            spatial_mask = msi.stage2.token_type_ids == 0
            acquisition_count = len(record["dates"])
            acquisition_counts.append(acquisition_count)
            checks["msi_retains_physical_band_tokens"] &= bool(
                (msi.stage2.modality_ids == 1).all()
                and int(band_mask.sum()) == 12 * acquisition_count
                and torch.isfinite(msi.stage2.token_wavelengths[band_mask]).all()
                and torch.isnan(msi.stage2.token_wavelengths[spatial_mask]).all()
                and record["msi_band_tokens"] == 12 * acquisition_count
                and record["msi_wavelength_tokens"] == 12 * acquisition_count
            )
        details[split] = {
            "samples": len(rgb_samples),
            "task_counts": task_counts,
            "acquisition_count_min": min(acquisition_counts),
            "acquisition_count_max": max(acquisition_counts),
            "unique_sample_ids": len(split_ids[split]),
        }
    checks["train_val_sample_ids_disjoint"] = not bool(
        split_ids["train"].intersection(split_ids["val"])
    )
    report = {"checks": checks, "details": details, "passed": all(checks.values())}
    if not report["passed"]:
        failed = [name for name, passed in checks.items() if not passed]
        raise ValueError(f"SICKLE temporal cache audit failed: {failed}")
    return report


def main() -> None:
    args = parse_args()
    if args.cache_path.is_file() and not args.rebuild:
        print(f"cache already exists: {args.cache_path}")
        return
    device = torch.device(args.device)
    datasets = {
        split: SickleTemporalDataset(
            args.sickle_root,
            split,
            sensors=("S2",),
            output_size=33,
            max_acquisitions=args.max_acquisitions,
        )
        for split in ("train", "val")
    }
    selections = {
        "train": select_task_rows(
            datasets["train"].records, args.train_crop, args.train_transplant, args.seed
        ),
        "val": select_task_rows(
            datasets["val"].records, args.val_crop, args.val_transplant, args.seed + 1
        ),
    }
    question_embeddings = encode_questions(args.qwen_model, device)
    visual_tokenizer = build_visual_tokenizer(args, device)
    payload: dict[str, Any] = {}
    audit_records: dict[str, Any] = {}
    for split in ("train", "val"):
        rgb, msi, split_audit = build_split(
            datasets[split], selections[split], visual_tokenizer, question_embeddings, device
        )
        payload[f"{split}_rgb"] = rgb
        payload[f"{split}_msi"] = msi
        audit_records[split] = split_audit
    audit = {
        "format_version": 1,
        "protocol": "official-split-paired-S2-temporal-RGB-MSI",
        "seed": args.seed,
        "max_acquisitions": args.max_acquisitions,
        "task_ids": {"crop": CROP_TASK_ID, "transplant": TRANSPLANT_TASK_ID},
        "counts": {
            split: {
                task: sum(record.task == task for record in selections[split])
                for task in ("crop", "transplant")
            }
            for split in ("train", "val")
        },
        "records": audit_records,
    }
    payload["audit"] = audit
    audit["validation"] = audit_cache_payload(
        payload, {split: datasets[split].records for split in ("train", "val")}
    )
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    args.audit_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.cache_path)
    args.audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit["counts"], indent=2))


if __name__ == "__main__":
    main()
