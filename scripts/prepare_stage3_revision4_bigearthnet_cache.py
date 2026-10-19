#!/usr/bin/env python3
"""Build paired BigEarthNet RGB/MSI cache for frozen Stage3-R4 diagnostics."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import (
    AgriculturalSemantics,
    BigEarthNetMSIPatchDataset,
    BigEarthNetTextDataset,
    UnifiedAgriSample,
    VisionLanguageSample,
)
from agrimoe.data.stage4_cache import sha256_file

try:
    from scripts.prepare_stage3_r4_vlm_cache import checked_sha
    from scripts.train_stage2_vlm_acceptance import (
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
    )
except ModuleNotFoundError:
    from prepare_stage3_r4_vlm_cache import checked_sha
    from train_stage2_vlm_acceptance import (
        build_visual_tokenizer,
        encode_qwen_questions,
        encode_samples,
    )


TASKS = {
    "description": {"r4_task_id": 0, "annotation_type": "captioning"},
    "presence": {"r4_task_id": 2, "category": "presence"},
    "spatial": {"r4_task_id": 5, "category": "adjacency"},
}
PARTITIONS = {
    "calibration": {"local_split": "val", "text_split": "validation"},
    "formal": {"local_split": "test", "text_split": "test"},
}


@dataclass(frozen=True)
class BigEarthNetSource:
    """Minimal source interface consumed by the frozen Stage 1 tokenizer."""

    sample_id: str
    image: UnifiedAgriSample
    semantics: AgriculturalSemantics
    question: str
    answer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-manifest", type=Path, required=True)
    parser.add_argument("--image-manifest-sha256", required=True)
    parser.add_argument("--label-index", type=Path, required=True)
    parser.add_argument("--label-index-sha256", required=True)
    parser.add_argument("--text-parquet", type=Path, required=True)
    parser.add_argument("--text-parquet-sha256", required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint-sha256", required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--pairs-per-task", type=int, default=16)
    parser.add_argument("--selection-seed", type=int, default=20260808)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def task_for_row(row: dict[str, Any]) -> str | None:
    """Map only the three preregistered native question families to R4 rows."""

    annotation_type = str(row["type"])
    category = None if row["category"] in {None, "None"} else str(row["category"])
    for task, rule in TASKS.items():
        if rule.get("annotation_type") == annotation_type:
            return task
        if rule.get("category") == category:
            return task
    return None


def stable_rank(seed: int, partition: str, task: str, patch_id: str) -> str:
    """Create a deterministic selection rank independent of parquet row order."""

    value = f"{seed}:{partition}:{task}:{patch_id}".encode()
    return hashlib.sha256(value).hexdigest()


def select_sources(
    args: argparse.Namespace, partition: str
) -> tuple[list[BigEarthNetSource], list[dict[str, Any]]]:
    """Select disjoint patches per task from one official BigEarthNet split."""

    split = PARTITIONS[partition]
    images = BigEarthNetMSIPatchDataset(
        args.image_manifest,
        split["local_split"],
        include_derived_rgb=True,
        label_index_path=args.label_index,
    )
    annotations = BigEarthNetTextDataset(
        images,
        args.text_parquet,
        splits=(split["text_split"],),
        annotation_types=("binary", "captioning"),
    )
    # Retain one stable annotation per patch and task before quota selection.
    candidates: dict[str, dict[str, int]] = {task: {} for task in TASKS}
    for annotation_index, (row, image_index) in enumerate(annotations.records):
        task = task_for_row(row)
        if task is None:
            continue
        patch_id = images.records[image_index]["patch_id"]
        previous = candidates[task].get(patch_id)
        if previous is None:
            candidates[task][patch_id] = annotation_index
            continue
        previous_id = int(annotations.records[previous][0]["ID"])
        if int(row["ID"]) < previous_id:
            candidates[task][patch_id] = annotation_index

    selected_indices: dict[str, list[int]] = {task: [] for task in TASKS}
    used_patches: set[str] = set()
    for task in TASKS:
        ranked = sorted(
            candidates[task].items(),
            key=lambda item: stable_rank(
                args.selection_seed, partition, task, item[0]
            ),
        )
        for patch_id, annotation_index in ranked:
            if patch_id in used_patches:
                continue
            selected_indices[task].append(annotation_index)
            used_patches.add(patch_id)
            if len(selected_indices[task]) == args.pairs_per_task:
                break
        if len(selected_indices[task]) != args.pairs_per_task:
            raise ValueError(
                f"{partition}/{task} provides only {len(selected_indices[task])} "
                f"disjoint patches for quota {args.pairs_per_task}"
            )

    sources = []
    metadata = []
    for task, indices in selected_indices.items():
        for annotation_index in indices:
            annotation = annotations[annotation_index]
            source_id = f"r4-ben-{partition}-{annotation.annotation_id}"
            source = BigEarthNetSource(
                sample_id=source_id,
                image=annotation.image,
                semantics=AgriculturalSemantics(
                    task_id=int(TASKS[task]["r4_task_id"]),
                    task_description=task,
                    spectral=(),
                ),
                question=annotation.instruction,
                answer=annotation.response,
            )
            sources.append(source)
            metadata.append(
                {
                    "source_id": source_id,
                    "pair_id": source.image.pair_id,
                    "patch_id": source.image.sample_id,
                    "native_task": task,
                    "r4_task_id": int(TASKS[task]["r4_task_id"]),
                    "annotation_id": annotation.annotation_id,
                    "official_split": annotation.official_split,
                }
            )
    return sources, metadata


def paired_views(
    sources: list[BigEarthNetSource],
) -> tuple[list[BigEarthNetSource], list[BigEarthNetSource]]:
    """Create task-identical RGB and twelve-band MSI counterfactual views."""

    rgb_sources = []
    msi_sources = []
    for source in sources:
        image = source.image
        if image.rgb is None or image.msi is None or "msi" not in image.wavelengths:
            raise ValueError("BigEarthNet source lacks paired RGB/MSI tensors")
        if image.pair_id is None:
            raise ValueError("BigEarthNet paired source has no pair ID")
        rgb_image = replace(
            image,
            sample_id=f"{image.sample_id}:rgb",
            msi=None,
            wavelengths={},
        )
        msi_image = replace(
            image,
            sample_id=f"{image.sample_id}:msi",
            rgb=None,
            wavelengths={"msi": image.wavelengths["msi"]},
        )
        rgb_sources.append(
            replace(source, sample_id=f"{source.sample_id}:rgb", image=rgb_image)
        )
        msi_sources.append(
            replace(source, sample_id=f"{source.sample_id}:msi", image=msi_image)
        )
    return rgb_sources, msi_sources


def audit_partition(
    rgb: list[VisionLanguageSample],
    msi: list[VisionLanguageSample],
    expected_per_task: int,
) -> dict[str, Any]:
    """Audit paired text, task balance, modality IDs and wavelength tokens."""

    rgb.sort(key=lambda sample: sample.stage2.pair_id or "")
    msi.sort(key=lambda sample: sample.stage2.pair_id or "")
    task_counts = Counter(sample.stage2.semantics.task_id for sample in rgb)
    pair_checks = [
        rgb_sample.stage2.pair_id == msi_sample.stage2.pair_id
        and rgb_sample.question == msi_sample.question
        and rgb_sample.answer == msi_sample.answer
        and rgb_sample.stage2.semantics.task_id
        == msi_sample.stage2.semantics.task_id
        and torch.equal(
            rgb_sample.stage2.text_embedding, msi_sample.stage2.text_embedding
        )
        for rgb_sample, msi_sample in zip(rgb, msi)
    ]
    checks = {
        "paired_lengths_match": len(rgb) == len(msi),
        "task_counts_exact": task_counts
        == Counter(
            {int(rule["r4_task_id"]): expected_per_task for rule in TASKS.values()}
        ),
        "pair_text_task_identity": all(pair_checks),
        "rgb_tokens_are_rgb_only": all(
            bool((sample.stage2.modality_ids == 0).all()) for sample in rgb
        ),
        "msi_tokens_are_msi_only": all(
            bool((sample.stage2.modality_ids == 1).all()) for sample in msi
        ),
        "msi_has_twelve_wavelength_tokens": all(
            int(torch.isfinite(sample.stage2.token_wavelengths).sum()) == 12
            for sample in msi
        ),
    }
    return {
        "pair_count": len(rgb),
        "unique_pair_count": len(
            {sample.stage2.pair_id for sample in rgb}
        ),
        "task_counts": {str(key): value for key, value in sorted(task_counts.items())},
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    args = parse_args()
    if args.pairs_per_task <= 0:
        raise ValueError("pairs-per-task must be positive")
    if args.output_cache.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite frozen BigEarthNet cache outputs")
    manifest_sha = checked_sha(
        args.image_manifest, args.image_manifest_sha256, "BigEarthNet manifest"
    )
    label_sha = checked_sha(
        args.label_index, args.label_index_sha256, "BigEarthNet label index"
    )
    text_sha = checked_sha(
        args.text_parquet, args.text_parquet_sha256, "BigEarthNet.txt parquet"
    )
    stage1_sha = checked_sha(
        args.stage1_checkpoint, args.stage1_checkpoint_sha256, "Stage 1 checkpoint"
    )
    dofa_sha = checked_sha(
        args.dofa_checkpoint, args.dofa_checkpoint_sha256, "DOFA checkpoint"
    )

    source_partitions = {}
    metadata = {}
    for partition in PARTITIONS:
        source_partitions[partition], metadata[partition] = select_sources(
            args, partition
        )
    calibration_pairs = {
        source.image.pair_id for source in source_partitions["calibration"]
    }
    formal_pairs = {source.image.pair_id for source in source_partitions["formal"]}
    if calibration_pairs & formal_pairs:
        raise ValueError("BigEarthNet Calibration and Formal patches overlap")

    all_sources = [
        source
        for partition in PARTITIONS
        for source in source_partitions[partition]
    ]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("BigEarthNet R4 cache preparation requires CUDA")
    question_embeddings = encode_qwen_questions(
        [source.question for source in all_sources], args.qwen_model, device
    )
    visual_tokenizer = build_visual_tokenizer(args, device)

    payload: dict[str, Any] = {"format_version": 1, "metadata": metadata}
    offset = 0
    partition_audits = {}
    for partition in PARTITIONS:
        sources = source_partitions[partition]
        embeddings = question_embeddings[offset : offset + len(sources)]
        offset += len(sources)
        rgb_sources, msi_sources = paired_views(sources)
        # Reuse exactly the same question embedding for both counterfactual views.
        rgb = encode_samples(rgb_sources, visual_tokenizer, embeddings, device)
        msi = encode_samples(msi_sources, visual_tokenizer, embeddings, device)
        partition_audits[partition] = audit_partition(
            rgb, msi, args.pairs_per_task
        )
        payload[f"{partition}_rgb"] = rgb
        payload[f"{partition}_msi"] = msi

    del visual_tokenizer, question_embeddings, source_partitions, all_sources
    gc.collect()
    torch.cuda.empty_cache()
    provenance = {
        "namespace": "stage3-r4-bigearthnet-parallel-spectral-v1",
        "image_manifest": {"path": str(args.image_manifest.resolve()), "sha256": manifest_sha},
        "label_index": {"path": str(args.label_index.resolve()), "sha256": label_sha},
        "text_parquet": {"path": str(args.text_parquet.resolve()), "sha256": text_sha},
        "stage1_checkpoint": {
            "path": str(args.stage1_checkpoint.resolve()),
            "sha256": stage1_sha,
        },
        "dofa_checkpoint": {"path": str(args.dofa_checkpoint.resolve()), "sha256": dofa_sha},
        "qwen_model": str(args.qwen_model.resolve()),
        "pairs_per_task": args.pairs_per_task,
        "selection_seed": args.selection_seed,
        "r4_model_forward_count": 0,
    }
    payload["provenance"] = provenance
    payload["audit"] = {
        "partitions": partition_audits,
        "pair_overlap_count": len(calibration_pairs & formal_pairs),
        "passed": all(record["passed"] for record in partition_audits.values()),
    }
    if not payload["audit"]["passed"]:
        raise RuntimeError(f"BigEarthNet paired cache audit failed: {payload['audit']}")

    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output_cache)
    report = {
        "format_version": 1,
        "stage": "Stage3-R4 BigEarthNet paired spectral cache",
        "cache_path": str(args.output_cache.resolve()),
        "cache_sha256": sha256_file(args.output_cache),
        "provenance": provenance,
        "audit": payload["audit"],
        "metadata_counts": {
            partition: len(records) for partition, records in metadata.items()
        },
        "r4_model_forward_count": 0,
        "formal_r4_model_forward_count": 0,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
