#!/usr/bin/env python3
"""Assemble disjoint HongHu Calibration/Formal pairs for frozen R4 diagnostics."""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

import torch

from agrimoe.data import VisionLanguageSample
from agrimoe.data.stage4_cache import sha256_file


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--development-cache", type=Path, required=True)
    parser.add_argument("--development-cache-sha256", required=True)
    parser.add_argument("--formal-cache", type=Path, required=True)
    parser.add_argument("--formal-cache-sha256", required=True)
    parser.add_argument("--output-cache", type=Path, required=True)
    parser.add_argument("--output-report", type=Path, required=True)
    return parser.parse_args()


def checked_load(path: Path, expected_sha256: str, label: str) -> dict[str, Any]:
    if sha256_file(path) != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("audit", {}).get("passed") is not True:
        raise ValueError(f"{label} source audit did not pass")
    return payload


def remap_task(
    samples: list[VisionLanguageSample], task_id: int, description: str
) -> list[VisionLanguageSample]:
    """Map a native WHU task onto one existing six-task R4 embedding row."""

    return [
        replace(
            sample,
            stage2=replace(
                sample.stage2,
                semantics=replace(
                    sample.stage2.semantics,
                    task_id=task_id,
                    task_description=description,
                ),
            ),
        )
        for sample in samples
    ]


def audit_pairs(
    rgb: list[VisionLanguageSample], hsi: list[VisionLanguageSample], task_id: int
) -> dict[str, Any]:
    rgb.sort(key=lambda sample: sample.stage2.pair_id or "")
    hsi.sort(key=lambda sample: sample.stage2.pair_id or "")
    checks = {
        "paired_lengths_match": len(rgb) == len(hsi),
        "pair_text_task_identity": all(
            rgb_sample.stage2.pair_id == hsi_sample.stage2.pair_id
            and rgb_sample.question == hsi_sample.question
            and rgb_sample.answer == hsi_sample.answer
            and rgb_sample.stage2.semantics.task_id
            == hsi_sample.stage2.semantics.task_id
            == task_id
            and torch.equal(
                rgb_sample.stage2.text_embedding,
                hsi_sample.stage2.text_embedding,
            )
            for rgb_sample, hsi_sample in zip(rgb, hsi)
        ),
        "rgb_tokens_are_rgb_only": all(
            bool((sample.stage2.modality_ids == 0).all()) for sample in rgb
        ),
        "hsi_tokens_are_hsi_only": all(
            bool((sample.stage2.modality_ids == 2).all()) for sample in hsi
        ),
        "hsi_has_270_wavelength_tokens": all(
            int(torch.isfinite(sample.stage2.token_wavelengths).sum()) == 270
            for sample in hsi
        ),
    }
    return {
        "pair_count": len(rgb),
        "unique_pair_count": len({sample.stage2.pair_id for sample in rgb}),
        "task_id": task_id,
        "checks": checks,
        "passed": all(checks.values()),
    }


def main() -> None:
    args = parse_args()
    if args.output_cache.exists() or args.output_report.exists():
        raise FileExistsError("refusing to overwrite frozen WHU-Hi cache outputs")
    development = checked_load(
        args.development_cache,
        args.development_cache_sha256,
        "WHU development cache",
    )
    formal = checked_load(
        args.formal_cache,
        args.formal_cache_sha256,
        "WHU formal cache",
    )
    if development.get("protocol") != "whu-honghu-spectral-transfer-development-v1":
        raise ValueError("unexpected WHU development cache protocol")
    if formal.get("protocol") != "whu-hi-honghu-independent-hsi-rgb-causal-gate-v1":
        raise ValueError("unexpected WHU formal cache protocol")

    calibration_rgb = remap_task(
        development["calibration_rgb"], 2, "health assessment"
    )
    calibration_hsi = remap_task(
        development["calibration_hsi"], 2, "health assessment"
    )
    formal_rgb = remap_task(formal["rgb"], 1, "plant identification")
    formal_hsi = remap_task(formal["hsi"], 1, "plant identification")
    calibration_audit = audit_pairs(calibration_rgb, calibration_hsi, 2)
    formal_audit = audit_pairs(formal_rgb, formal_hsi, 1)
    calibration_pairs = {sample.stage2.pair_id for sample in calibration_rgb}
    formal_pairs = {sample.stage2.pair_id for sample in formal_rgb}
    global_checks = {
        "calibration_count_is_32": len(calibration_rgb) == 32,
        "formal_count_is_48": len(formal_rgb) == 48,
        "calibration_formal_pairs_disjoint": not calibration_pairs & formal_pairs,
        "source_training_rows_excluded": all(
            sample.stage2.pair_id
            not in {item.stage2.pair_id for item in development["train_rgb"]}
            for sample in calibration_rgb
        ),
    }
    passed = (
        calibration_audit["passed"]
        and formal_audit["passed"]
        and all(global_checks.values())
    )
    provenance = {
        "namespace": "stage3-r4-whu-hi-parallel-spectral-v1",
        "development_cache": {
            "path": str(args.development_cache.resolve()),
            "sha256": args.development_cache_sha256,
            "read_partition": "calibration_only",
        },
        "formal_cache": {
            "path": str(args.formal_cache.resolve()),
            "sha256": args.formal_cache_sha256,
            "read_partition": "independent_48_pairs",
        },
        "r4_model_forward_count": 0,
    }
    audit = {
        "partitions": {
            "calibration": calibration_audit,
            "formal": formal_audit,
        },
        "global_checks": global_checks,
        "pair_overlap_count": len(calibration_pairs & formal_pairs),
        "passed": passed,
    }
    if not passed:
        raise RuntimeError(f"WHU-Hi paired cache audit failed: {audit}")
    payload = {
        "format_version": 1,
        "provenance": provenance,
        "audit": audit,
        "calibration_rgb": calibration_rgb,
        "calibration_hsi": calibration_hsi,
        "formal_rgb": formal_rgb,
        "formal_hsi": formal_hsi,
    }
    args.output_cache.parent.mkdir(parents=True, exist_ok=True)
    torch.save(payload, args.output_cache)
    report = {
        "format_version": 1,
        "stage": "Stage3-R4 WHU-Hi paired spectral cache",
        "cache_path": str(args.output_cache.resolve()),
        "cache_sha256": sha256_file(args.output_cache),
        "provenance": provenance,
        "audit": audit,
        "r4_model_forward_count": 0,
        "formal_r4_model_forward_count": 0,
    }
    args.output_report.parent.mkdir(parents=True, exist_ok=True)
    args.output_report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
