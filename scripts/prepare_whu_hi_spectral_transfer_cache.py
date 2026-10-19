#!/usr/bin/env python3
"""Encode only the HongHu development splits for spectral-transfer training."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import EnviRaster

try:
    from scripts.prepare_sickle_temporal_vlm_cache import build_visual_tokenizer
    from scripts.prepare_whu_hi_external_vlm_cache import build_pair, encode_question
except ModuleNotFoundError:
    from prepare_sickle_temporal_vlm_cache import build_visual_tokenizer
    from prepare_whu_hi_external_vlm_cache import build_pair, encode_question


LOCKED_PROTOCOL = "whu-honghu-spectral-transfer-development-v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--audit-path", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def audit_split(
    rgb_samples: list[Any], hsi_samples: list[Any], records: list[dict[str, Any]]
) -> dict[str, bool]:
    checks = {
        "paired_lengths_match": len(rgb_samples) == len(hsi_samples) == len(records),
        "pair_text_and_answers_match": True,
        "task_id_is_12": True,
        "rgb_has_only_spatial_tokens": True,
        "hsi_has_270_band_tokens": True,
    }
    for rgb, hsi, record in zip(rgb_samples, hsi_samples, records):
        checks["pair_text_and_answers_match"] &= (
            rgb.stage2.pair_id == hsi.stage2.pair_id == record["pair_id"]
            and rgb.question == hsi.question
            and rgb.answer == hsi.answer == record["answer"]
            and torch.equal(rgb.stage2.text_embedding, hsi.stage2.text_embedding)
        )
        checks["task_id_is_12"] &= (
            rgb.stage2.semantics.task_id == hsi.stage2.semantics.task_id == 12
        )
        checks["rgb_has_only_spatial_tokens"] &= bool(
            (rgb.stage2.modality_ids == 0).all()
            and (rgb.stage2.token_type_ids == 0).all()
            and torch.isnan(rgb.stage2.token_wavelengths).all()
        )
        band_mask = hsi.stage2.token_type_ids == 1
        checks["hsi_has_270_band_tokens"] &= bool(
            (hsi.stage2.modality_ids == 2).all()
            and int(band_mask.sum()) == 270
            and int(torch.isfinite(hsi.stage2.token_wavelengths).sum()) == 270
        )
    return checks


def main() -> None:
    args = parse_args()
    if args.cache_path.exists() or args.audit_path.exists():
        raise FileExistsError("spectral-transfer development cache is immutable")
    manifest = json.loads(args.manifest.read_text())
    if manifest.get("protocol") != LOCKED_PROTOCOL:
        raise ValueError("development cache requires the locked HongHu transfer manifest")
    if set(manifest["splits"]) != {"train", "calibration"}:
        raise ValueError("development manifest must contain only train and calibration")
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    raster = EnviRaster(Path(manifest["source_files"][0]["path"]))
    question_embedding = encode_question(manifest["question"], args.qwen_model, device)
    visual_tokenizer = build_visual_tokenizer(args, device)
    payload: dict[str, Any] = {
        "format_version": 1,
        "protocol": LOCKED_PROTOCOL,
        "audit": {"manifest": str(args.manifest), "records": {}},
    }
    all_checks = {}
    for split in ("train", "calibration"):
        rgb_samples, hsi_samples, audit_records = [], [], []
        for index, record in enumerate(manifest["splits"][split], start=1):
            rgb, hsi, audit = build_pair(
                record, manifest, raster, visual_tokenizer, question_embedding, device
            )
            rgb_samples.append(rgb)
            hsi_samples.append(hsi)
            audit_records.append(audit)
            print(
                f"encoded HongHu {split} pair {index}/{len(manifest['splits'][split])}",
                flush=True,
            )
        payload[f"{split}_rgb"] = rgb_samples
        payload[f"{split}_hsi"] = hsi_samples
        payload["audit"]["records"][split] = audit_records
        all_checks[split] = audit_split(rgb_samples, hsi_samples, audit_records)
    train_ids = {sample.stage2.pair_id for sample in payload["train_rgb"]}
    calibration_ids = {sample.stage2.pair_id for sample in payload["calibration_rgb"]}
    global_checks = {
        "train_count_is_96": len(payload["train_rgb"]) == 96,
        "calibration_count_is_32": len(payload["calibration_rgb"]) == 32,
        "train_calibration_pairs_disjoint": not train_ids.intersection(calibration_ids),
    }
    split_check_values = [
        value for checks in all_checks.values() for value in checks.values()
    ]
    passed = all([*global_checks.values(), *split_check_values])
    audit = {"checks": {**global_checks, **all_checks}, "passed": passed}
    payload["audit"].update(audit)
    if not passed:
        raise ValueError(f"spectral-transfer cache audit failed: {audit}")
    args.cache_path.parent.mkdir(parents=True, exist_ok=True)
    args.audit_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.cache_path)
    args.audit_path.write_text(json.dumps(audit, indent=2) + "\n")
    print(json.dumps(audit, indent=2))


if __name__ == "__main__":
    main()
