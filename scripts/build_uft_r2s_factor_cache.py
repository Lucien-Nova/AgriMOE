#!/usr/bin/env python3
"""Build the immutable shared RGB cache for the UFT-R2-S C0-C3 factor screen."""

from __future__ import annotations

import argparse
import gc
import hashlib
import html
import json
import re
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision.transforms import functional as VF

from agrimoe.data import MultimodalCollator, UnifiedAgriSample
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.revision3_transfer import (
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from scripts.train_stage2_vlm_acceptance import (
    TASK_TO_ID,
    build_visual_tokenizer,
    encode_qwen_questions,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--plant-train-manifest", type=Path, required=True)
    parser.add_argument("--plant-calibration-manifest", type=Path, required=True)
    parser.add_argument("--plant-parquet", type=Path, required=True)
    parser.add_argument("--stage4-resolved-train", type=Path, required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--smoke-per-task", type=int, default=0)
    return parser.parse_args()


def normalized_text(value: Any) -> str:
    """Normalize source text exactly as the frozen R2 manifests do."""

    text = unicodedata.normalize("NFKC", html.unescape(str(value or "")))
    text = re.sub(r"<img>.*?</img>|<image>", " ", text, flags=re.DOTALL)
    return " ".join(text.split()).strip()


def normalized_label(value: Any) -> str:
    return re.sub(r"[^a-z0-9]+", "_", str(value or "").strip().lower()).strip("_")


def text_sha256(value: Any) -> str:
    normalized = normalized_text(value).lower()
    return hashlib.sha256(normalized.encode()).hexdigest() if normalized else ""


def select_by_hash(records: list[dict[str, Any]], count: int, seed: int) -> list[dict[str, Any]]:
    """Select source-backed CDDM rows without using labels or model scores for ranking."""

    def rank(record: dict[str, Any]) -> str:
        payload = f"uft-r2s-factor-v1\0{record['question_id']}\0{seed}".encode()
        return hashlib.sha256(payload).hexdigest()

    ordered = sorted(records, key=lambda record: (rank(record), record["question_id"]))
    return ordered[:count]


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    if args.output.exists() or args.report.exists():
        raise FileExistsError("refusing to overwrite the R2-S shared cache or report")
    if args.batch_size <= 0 or args.smoke_per_task < 0:
        raise ValueError("invalid cache build batch or smoke budget")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("R2-S cache protocol SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "CACHE_BUILD_ONLY_NO_TRAIN_NO_CALIBRATION_NO_TEST":
        raise ValueError("protocol does not authorize R2-S cache construction")
    paths = {
        "plant_train_manifest": args.plant_train_manifest,
        "plant_calibration_manifest": args.plant_calibration_manifest,
        "plant_parquet": args.plant_parquet,
        "stage4_resolved_train": args.stage4_resolved_train,
        "u2_checkpoint": args.u2_checkpoint,
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "stage1_checkpoint": args.stage1_checkpoint,
        "dofa_checkpoint": args.dofa_checkpoint,
    }
    for name, path in paths.items():
        observed = sha256_file(path)
        expected = protocol["inputs"][name]["sha256"]
        if observed != expected:
            raise ValueError(f"{name} SHA-256 mismatch: {observed} != {expected}")
    return protocol


def load_plant_rows(path: Path, question_ids: set[str]) -> dict[str, dict[str, Any]]:
    columns = [
        "qa_id",
        "crop",
        "disease",
        "question_text",
        "answer",
        "question_category",
    ]
    frame = pd.read_parquet(path, columns=columns)
    frame["qa_id"] = frame["qa_id"].astype(str)
    selected = frame[frame["qa_id"].isin(question_ids)]
    rows = {str(row["qa_id"]): row for row in selected.to_dict("records")}
    missing = sorted(question_ids.difference(rows))
    if missing:
        raise ValueError(f"Plant source rows are missing: {missing[:4]}")
    return rows


def plant_records(
    manifest_path: Path,
    partition: str,
    per_task: int,
    rows: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("partition") != partition:
        raise ValueError(f"unexpected Plant partition: {manifest.get('partition')}")
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for record in manifest["records"]:
        grouped[record["unified_task"]].append(record)
    selected = []
    for task in manifest["selection"]["task_order"]:
        ordered = sorted(
            grouped[task], key=lambda record: (record["selection_rank"], record["question_id"])
        )
        if len(ordered) < per_task:
            raise ValueError(f"Plant {partition} lacks {task} records")
        for record in ordered[:per_task]:
            row = rows[record["question_id"]]
            if text_sha256(row["question_text"]) != record["question_sha256"]:
                raise ValueError(f"Plant question hash mismatch: {record['question_id']}")
            if text_sha256(row["answer"]) != record["answer_sha256"]:
                raise ValueError(f"Plant answer hash mismatch: {record['question_id']}")
            selected.append(
                {
                    "sample_id": f"r2s-plant:{record['question_id']}",
                    "question_id": record["question_id"],
                    "dataset": "PlantExpertVQA-R2",
                    "partition": partition,
                    "task": task,
                    "task_id": TASK_TO_ID[task],
                    "question": normalized_text(row["question_text"]),
                    "answer": normalized_text(row["answer"]),
                    "image_path": str(Path(record["image_path"]).resolve()),
                    "image_sha256": record["image_sha256"],
                    "pair_id": f"r2s-plant-image:{record['image_sha256']}",
                    "crop": normalized_label(row["crop"]),
                    "disease": normalized_label(row["disease"]),
                }
            )
    return selected


def cddm_records(path: Path, per_task: int, seed: int) -> list[dict[str, Any]]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    with path.open() as stream:
        for line in stream:
            record = json.loads(line)
            if record.get("dataset") == "CDDM" and record.get("partition") == "train":
                grouped[record["task"]].append(record)
    selected = []
    for task in TASK_TO_ID:
        task_records = select_by_hash(grouped[task], per_task, seed)
        if len(task_records) != per_task:
            raise ValueError(f"CDDM Train lacks {task} records")
        for record in task_records:
            selected.append(
                {
                    "sample_id": f"r2s-cddm:{record['question_id']}",
                    "question_id": record["question_id"],
                    "dataset": "CDDM",
                    "partition": "R2-Train-FactorPool",
                    "task": task,
                    "task_id": TASK_TO_ID[task],
                    "question": normalized_text(record["question"]),
                    "answer": normalized_text(record["answer"]),
                    "image_path": str(Path(record["image_reference"]).resolve()),
                    "image_sha256": sha256_file(Path(record["image_reference"])),
                    "pair_id": record["pair_id"],
                    "crop": tuple(record.get("crop") or ("unknown",))[0],
                    "disease": tuple(record.get("disease") or ("unknown",))[0],
                }
            )
    return selected


class RGBRecordDataset(Dataset[tuple[int, UnifiedAgriSample]]):
    def __init__(self, records: list[dict[str, Any]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> tuple[int, UnifiedAgriSample]:
        record = self.records[index]
        path = Path(record["image_path"])
        if not path.is_file() or sha256_file(path) != record["image_sha256"]:
            raise ValueError(f"R2-S image identity mismatch: {path}")
        with Image.open(path) as image:
            rgb = VF.pil_to_tensor(VF.resize(image.convert("RGB"), [224, 224])).float().div_(255)
        return index, UnifiedAgriSample(
            sample_id=record["sample_id"],
            rgb=rgb,
            sensor_id=f"{record['dataset']}-RGB",
            scale_id="plant-closeup",
            pair_id=record["pair_id"],
        )


def collate_rgb(items: list[tuple[int, UnifiedAgriSample]]) -> tuple[list[int], Any]:
    indices, images = zip(*items)
    return list(indices), MultimodalCollator(variable_bands="pad")(list(images))


def load_final_visual_tokenizer(
    args: argparse.Namespace, device: torch.device
) -> tuple[Any, Any, dict[str, Any]]:
    visual = build_visual_tokenizer(
        SimpleNamespace(
            stage1_checkpoint=args.stage1_checkpoint,
            dofa_checkpoint=args.dofa_checkpoint,
            dofa_source_root=args.dofa_source_root,
        ),
        device,
    )
    payload = torch.load(args.u2_checkpoint, map_location="cpu", weights_only=False)
    u2_visual = {
        name.removeprefix("visual_tokenizer."): value
        for name, value in payload["trainable_model"].items()
        if name.startswith("visual_tokenizer.")
    }
    target = visual.state_dict()
    invalid = [
        name
        for name, value in u2_visual.items()
        if name not in target or target[name].shape != value.shape
    ]
    if invalid:
        raise ValueError(f"U2 visual state mismatch: {invalid[:4]}")
    visual.load_state_dict(u2_visual, strict=False)
    run = json.loads((args.r6_run_dir / "run_config.json").read_text())
    stage2_info = run["run"]["parent_load"]["stage2"]
    stage2 = load_revision3_checkpoint_state(
        Path(stage2_info["path"]), expected_sha256=stage2_info["sha256"]
    )
    adapter = build_frozen_revision3_rgb_adapter(stage2, bottleneck_dim=128).to(device)
    visual.requires_grad_(False).eval()
    return visual, adapter, {
        "u2_visual_tensor_count": len(u2_visual),
        "stage2_rgb_adapter_sha256": stage2_info["sha256"],
    }


@torch.no_grad()
def encode_visuals(
    records: list[dict[str, Any]],
    visual: Any,
    adapter: Any,
    device: torch.device,
    batch_size: int,
) -> dict[str, torch.Tensor]:
    loader = DataLoader(
        RGBRecordDataset(records),
        batch_size=batch_size,
        shuffle=False,
        num_workers=4,
        collate_fn=collate_rgb,
    )
    encoded: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for batch_index, (indices, images) in enumerate(loader):
        output = visual(images.to(device))
        rgb_mask = output.mask & (output.modality_ids == 0)
        tokens = adapter(output.tokens, rgb_mask)
        for offset, index in enumerate(indices):
            valid = output.mask[offset]
            encoded[index] = (
                tokens[offset][valid].float().cpu(),
                output.modality_ids[offset][valid].long().cpu(),
                output.token_type_ids[offset][valid].long().cpu(),
                output.wavelengths[offset][valid].float().cpu(),
            )
        if (batch_index + 1) % 25 == 0:
            print(f"visual batches={batch_index + 1}/{len(loader)}", flush=True)
    if len(encoded) != len(records):
        raise RuntimeError("R2-S visual encoder did not return every record")
    max_tokens = max(len(encoded[index][0]) for index in encoded)
    feature_dim = encoded[0][0].shape[1]
    visual_tokens = torch.zeros((len(records), max_tokens, feature_dim))
    visual_mask = torch.zeros((len(records), max_tokens), dtype=torch.bool)
    modality_ids = torch.full((len(records), max_tokens), -1, dtype=torch.long)
    token_type_ids = torch.full((len(records), max_tokens), -1, dtype=torch.long)
    wavelengths = torch.full((len(records), max_tokens), float("nan"))
    for index in range(len(records)):
        tokens, modalities, types, waves = encoded[index]
        count = len(tokens)
        visual_tokens[index, :count] = tokens
        visual_mask[index, :count] = True
        modality_ids[index, :count] = modalities
        token_type_ids[index, :count] = types
        wavelengths[index, :count] = waves
    return {
        "visual_tokens": visual_tokens,
        "visual_mask": visual_mask,
        "modality_ids": modality_ids,
        "token_type_ids": token_type_ids,
        "token_wavelengths": wavelengths,
    }


@torch.no_grad()
def encode_blank_visual(
    visual: Any, adapter: Any, device: torch.device
) -> dict[str, torch.Tensor]:
    """Encode an actual black RGB image through the same frozen visual path."""

    blank = UnifiedAgriSample(
        sample_id="r2s-blank-rgb",
        rgb=torch.zeros((3, 224, 224), dtype=torch.float32),
        sensor_id="R2S-Blank-RGB",
        scale_id="plant-closeup",
        pair_id="r2s-blank-rgb",
    )
    images = MultimodalCollator(variable_bands="pad")([blank]).to(device)
    output = visual(images)
    rgb_mask = output.mask & (output.modality_ids == 0)
    tokens = adapter(output.tokens, rgb_mask)
    valid = output.mask[0]
    return {
        "visual_tokens": tokens[0][valid].float().cpu(),
        "visual_mask": torch.ones(int(valid.sum()), dtype=torch.bool),
        "modality_ids": output.modality_ids[0][valid].long().cpu(),
        "token_type_ids": output.token_type_ids[0][valid].long().cpu(),
        "token_wavelengths": output.wavelengths[0][valid].float().cpu(),
    }


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    seed = int(protocol["seed"])
    cache_per_task = int(protocol["selection"]["cache_train_samples_per_dataset_task"])
    calibration_per_task = int(protocol["selection"]["calibration_samples_per_task"])
    if args.smoke_per_task:
        if "smoke" not in args.output.name or "smoke" not in args.report.name:
            raise ValueError("bounded cache build is restricted to smoke outputs")
        cache_per_task = min(cache_per_task, args.smoke_per_task)
        calibration_per_task = min(calibration_per_task, args.smoke_per_task)
    train_manifest = json.loads(args.plant_train_manifest.read_text())
    calibration_manifest = json.loads(args.plant_calibration_manifest.read_text())
    question_ids = {
        record["question_id"]
        for manifest in (train_manifest, calibration_manifest)
        for record in manifest["records"]
    }
    rows = load_plant_rows(args.plant_parquet, question_ids)
    train = cddm_records(args.stage4_resolved_train, cache_per_task, seed)
    train += plant_records(
        args.plant_train_manifest,
        "R2-Train-Expansion",
        cache_per_task,
        rows,
    )
    calibration = plant_records(
        args.plant_calibration_manifest,
        "R2-Calibration",
        calibration_per_task,
        rows,
    )
    records = train + calibration
    if len({record["sample_id"] for record in records}) != len(records):
        raise ValueError("R2-S cache contains duplicate sample identities")
    train_images = {record["image_sha256"] for record in train}
    calibration_images = {record["image_sha256"] for record in calibration}
    if train_images & calibration_images:
        raise ValueError("R2-S Train and Calibration share image content")
    device = torch.device("cuda")
    question_embeddings = encode_qwen_questions(
        [record["question"] for record in records], args.qwen_model, device
    )
    gc.collect()
    torch.cuda.empty_cache()
    visual, adapter, visual_audit = load_final_visual_tokenizer(args, device)
    tensors = encode_visuals(records, visual, adapter, device, args.batch_size)
    blank_visual = encode_blank_visual(visual, adapter, device)
    del visual, adapter
    gc.collect()
    torch.cuda.empty_cache()
    payload = {
        "format_version": 1,
        "scope": "UFT-R2-S shared C0-C3 RGB factor cache",
        "protocol_sha256": args.protocol_sha256,
        "records": records,
        "partitions": {
            "train": list(range(len(train))),
            "calibration": list(range(len(train), len(records))),
        },
        "text_embeddings": question_embeddings.float(),
        "blank_visual": blank_visual,
        **tensors,
    }
    atomic_torch_save(args.output, payload)
    report = {
        "format_version": 1,
        "status": "SMOKE_CACHE_BUILT" if args.smoke_per_task else "FORMAL_FACTOR_CACHE_BUILT",
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "cache": str(args.output.resolve()),
        "cache_sha256": sha256_file(args.output),
        "train_count": len(train),
        "calibration_count": len(calibration),
        "task_counts": {
            partition: dict(Counter(records[index]["task"] for index in indices))
            for partition, indices in payload["partitions"].items()
        },
        "dataset_counts": dict(Counter(record["dataset"] for record in records)),
        "visual_shape": list(tensors["visual_tokens"].shape),
        "blank_visual_shape": list(blank_visual["visual_tokens"].shape),
        "text_shape": list(question_embeddings.shape),
        "visual_load": visual_audit,
        "model_parameter_updates": 0,
        "formal_test_or_holdout_forwards": 0,
    }
    atomic_write_json(args.report, report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
