#!/usr/bin/env python3
"""Audit Revision 3 RGB isolation on non-sealed MSI/HSI Development data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Subset
from evaluate_stage2b_spectral_retention import (
    HongHuCalibrationDataset,
    build_tokenizer,
    compare_loader,
    retention_checks,
)

from agrimoe.data import BigEarthNetMSIPatchDataset, MultimodalCollator
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.language.modality_isolated_bridge import (
    ModalityIsolatedVisualTokenizer,
    RGBResidualTokenAdapter,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage1-sha256", required=True)
    parser.add_argument("--stage2b-checkpoint", type=Path, required=True)
    parser.add_argument("--expected-stage2b-sha256")
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--bigearthnet-manifest", type=Path, required=True)
    parser.add_argument("--honghu-manifest", type=Path, required=True)
    parser.add_argument("--adapter-bottleneck", type=int, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bigearthnet-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--minimum-spectral-cosine", type=float, default=0.99999)
    parser.add_argument("--maximum-alignment-cosine-drop", type=float, default=0.05)
    return parser.parse_args()


def load_adapter(
    wrapper: ModalityIsolatedVisualTokenizer,
    checkpoint_path: Path,
) -> dict[str, Any]:
    """Load only the registered RGB adapter and reject shared visual overlays."""

    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = payload["trainable_model"]
    shared_keys = [
        name
        for name in source
        if name.startswith("visual_tokenizer.shared_tokenizer.")
    ]
    if shared_keys:
        raise ValueError(f"Revision 3 checkpoint modified shared visual state: {shared_keys[:4]}")
    prefix = "visual_tokenizer.rgb_adapter."
    adapter_state = {
        name[len(prefix) :]: value
        for name, value in source.items()
        if name.startswith(prefix)
    }
    if not adapter_state:
        raise ValueError("Revision 3 Isolated checkpoint contains no RGB adapter state")
    wrapper.rgb_adapter.load_state_dict(adapter_state, strict=True)
    return {
        "adapter_tensor_count": len(adapter_state),
        "shared_visual_tensor_count": 0,
        "checkpoint_next_epoch": int(payload.get("next_epoch", -1)),
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("Revision 3 retention report already exists")
    if min(args.adapter_bottleneck, args.bigearthnet_samples, args.batch_size) <= 0:
        raise ValueError("Revision 3 evaluation budgets must be positive")
    if args.workers < 0:
        raise ValueError("Revision 3 evaluation workers must be non-negative")
    stage1_sha = sha256_file(args.stage1_checkpoint)
    if stage1_sha != args.expected_stage1_sha256:
        raise ValueError("Stage 1 retention checkpoint SHA mismatch")
    stage2b_sha = sha256_file(args.stage2b_checkpoint)
    if args.expected_stage2b_sha256 and stage2b_sha != args.expected_stage2b_sha256:
        raise ValueError("Stage 2B Revision 3 checkpoint SHA mismatch")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline = build_tokenizer(args).to(device).eval()
    adapted = ModalityIsolatedVisualTokenizer(
        build_tokenizer(args),
        RGBResidualTokenAdapter(256, args.adapter_bottleneck),
        adapter_trainable=False,
    )
    overlay_audit = load_adapter(adapted, args.stage2b_checkpoint)
    adapted = adapted.to(device).eval()

    bigearthnet_dataset = BigEarthNetMSIPatchDataset(
        args.bigearthnet_manifest, "val", include_derived_rgb=True
    )
    bigearthnet_loader = DataLoader(
        Subset(
            bigearthnet_dataset,
            range(min(args.bigearthnet_samples, len(bigearthnet_dataset))),
        ),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=MultimodalCollator(variable_bands="pad"),
    )
    honghu_loader = DataLoader(
        HongHuCalibrationDataset(args.honghu_manifest),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=MultimodalCollator(variable_bands="pad"),
    )
    bigearthnet = compare_loader(baseline, adapted, bigearthnet_loader, device, (0, 1))
    honghu = compare_loader(baseline, adapted, honghu_loader, device, (2,))
    checks = retention_checks(
        bigearthnet,
        honghu,
        args.minimum_spectral_cosine,
        args.maximum_alignment_cosine_drop,
    )
    report = {
        "format_version": 2,
        "scope": "Stage 2B Revision 3 modality-isolation Development gate",
        "inputs": {
            "stage1_checkpoint_sha256": stage1_sha,
            "stage2b_checkpoint_sha256": stage2b_sha,
            "bigearthnet_manifest_sha256": sha256_file(args.bigearthnet_manifest),
            "honghu_manifest_sha256": sha256_file(args.honghu_manifest),
        },
        "adapter_bottleneck": args.adapter_bottleneck,
        "overlay_audit": overlay_audit,
        "thresholds": {
            "minimum_mean_msi_hsi_representation_cosine": args.minimum_spectral_cosine,
            "maximum_rgb_msi_alignment_cosine_drop": args.maximum_alignment_cosine_drop,
        },
        "bigearthnet_development": bigearthnet,
        "honghu_calibration": honghu,
        "checks": checks,
        "passed": all(checks.values()),
        "sealed_test_consumed": False,
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
