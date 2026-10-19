#!/usr/bin/env python3
"""Build one frozen-DOFA UFT cache family from leakage-audited raw identities."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
from PIL import Image
from torchvision.transforms import functional as vision_functional

from agrimoe.data import AgriculturalSemantics, UnifiedAgriSample
from agrimoe.data.bigearthnet import BIGEARTHNET_V2_CLASSES, BigEarthNetMSIPatchDataset
from agrimoe.data.envi import WHUHiPatchDataset
from agrimoe.data.sickle import SickleTemporalDataset
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts.train_stage2_vlm_acceptance import (
    build_visual_tokenizer,
    encode_qwen_questions,
    encode_samples,
)


@dataclass(frozen=True)
class SourceSample:
    sample_id: str
    image: UnifiedAgriSample
    semantics: AgriculturalSemantics
    question: str
    answer: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=("agvision", "bigearthnet", "sickle_whu"), required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    return parser.parse_args()


def rank(identity: str) -> str:
    return hashlib.sha256(f"uft-family-cache-v1:{identity}".encode()).hexdigest()


def rgb_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image = vision_functional.resize(image.convert("RGB"), [224, 224])
        return vision_functional.pil_to_tensor(image).float().div_(255.0)


def gray_tensor(path: Path) -> torch.Tensor:
    with Image.open(path) as image:
        image = vision_functional.resize(image.convert("L"), [224, 224])
        return vision_functional.pil_to_tensor(image).float().div_(255.0)


def agvision_sources(root: Path) -> list[SourceSample]:
    path = root / "AgriMoE/outputs/uft_data_finalization_v1/agriculture_vision_train.jsonl"
    buckets: dict[str, list[dict[str, Any]]] = {}
    with path.open() as handle:
        for line in handle:
            record = json.loads(line)
            buckets.setdefault(record["task"], []).append(record)
    task_ids = {
        "anomaly_presence": 2,
        "anomaly_multilabel_identification": 3,
        "anomaly_region_description": 8,
        "anomaly_area_bin": 7,
    }
    selected = []
    for task, records in sorted(buckets.items()):
        selected.extend(sorted(records, key=lambda item: rank(item["sample_id"]))[:900])
    sources = []
    for record in selected:
        rgb_path, nir_path = Path(record["rgb_path"]), Path(record["nir_path"])
        image = UnifiedAgriSample(
            sample_id=record["group_id"],
            rgb=rgb_tensor(rgb_path),
            msi=gray_tensor(nir_path),
            wavelengths={"msi": torch.tensor([800.0])},
            sensor_id="Agriculture-Vision-RGB-NIR",
            pair_id=record["group_id"],
        )
        sources.append(
            SourceSample(
                record["sample_id"], image,
                AgriculturalSemantics(task_ids[record["task"]], record["task"].replace("_", " ")),
                record["question"], record["answer"],
            )
        )
    return sources


def bigearthnet_sources(root: Path) -> list[SourceSample]:
    dataset = BigEarthNetMSIPatchDataset(
        root / "datasets/BigEarthNet-S2/manifests/stage1_formal_v1.json",
        "train",
        label_index_path=root / "datasets/BigEarthNet-S2/manifests/stage1_formal_v1_labels.json",
    )
    indices = sorted(range(len(dataset)), key=lambda index: rank(dataset.records[index]["patch_id"]))[:2400]
    sources = []
    for position, index in enumerate(indices):
        image = dataset[index]
        labels = [name for name, value in zip(BIGEARTHNET_V2_CLASSES, image.target) if value > 0]
        if position % 2 == 0:
            question = "Which land-cover classes are present in this multispectral patch?"
            answer = ", ".join(labels)
            task_id, description = 6, "multispectral land-cover description"
        else:
            queried = labels[0]
            question = f"Is {queried.lower()} present in this multispectral patch?"
            answer = "yes"
            task_id, description = 7, "multispectral land-cover presence"
        sources.append(
            SourceSample(
                f"uft-ben:{image.sample_id}", image,
                AgriculturalSemantics(task_id, description), question, answer,
            )
        )
    return sources


def sickle_whu_sources(root: Path) -> list[SourceSample]:
    sources = []
    sickle = SickleTemporalDataset(
        root / "datasets/SICKLE/selected", "train", sensors=("S2",), max_acquisitions=1
    )
    for index in range(len(sickle)):
        temporal = sickle[index]
        image = temporal.to_unified("S2")
        crop = temporal.target.get("crop") or "unknown"
        if index % 2 == 0:
            question, answer, task_id = "Which crop is recorded for this temporal multispectral plot?", str(crop), 10
        else:
            value = temporal.target.get("yield")
            question, answer, task_id = "What yield value is recorded for this temporal plot?", str(value if value is not None else "unknown"), 11
        sources.append(SourceSample(f"uft-sickle:{temporal.sample_id}", image, AgriculturalSemantics(task_id, "temporal crop reasoning"), question, answer))
    whu = WHUHiPatchDataset(
        root / "datasets/whu_hi/manifests/longkou_stage1_formal_train_v1.json", "train"
    )
    for index in range(len(whu)):
        image = whu[index]
        label = int(image.metadata["dominant_label"])
        sources.append(
            SourceSample(
                f"uft-whu:{image.sample_id}", image,
                AgriculturalSemantics(12, "hyperspectral land-cover classification"),
                "Which reference land-cover class ID dominates this hyperspectral patch?",
                str(label),
            )
        )
    return sources


def main() -> None:
    args = parse_args()
    if args.output.exists() or args.report.exists():
        raise FileExistsError("refusing to overwrite UFT family cache")
    root = args.project_root.resolve()
    builders = {
        "agvision": agvision_sources,
        "bigearthnet": bigearthnet_sources,
        "sickle_whu": sickle_whu_sources,
    }
    sources = builders[args.family](root)
    device = torch.device("cuda")
    embeddings = encode_qwen_questions([sample.question for sample in sources], args.qwen_model, device)
    tokenizer = build_visual_tokenizer(
        SimpleNamespace(
            stage1_checkpoint=args.stage1_checkpoint,
            dofa_checkpoint=args.dofa_checkpoint,
            dofa_source_root=args.dofa_source_root,
        ),
        device,
    )
    samples = encode_samples(sources, tokenizer, embeddings, device)
    payload = {
        "format_version": 1,
        "family": args.family,
        "sample_count": len(samples),
        "samples": samples,
        "stage1_checkpoint_sha256": sha256_file(args.stage1_checkpoint),
    }
    atomic_torch_save(args.output, payload)
    report = {
        "format_version": 1,
        "family": args.family,
        "sample_count": len(samples),
        "cache": str(args.output.resolve()),
        "cache_sha256": sha256_file(args.output),
        "task_counts": dict(sorted(__import__("collections").Counter(int(sample.stage2.semantics.task_id) for sample in samples).items())),
        "passed": len(samples) == len(sources) and len(samples) > 0,
    }
    atomic_write_json(args.report, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
