#!/usr/bin/env python3
"""Strictly load every P0 external Track A encoder and run one deterministic forward pass."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
from typing import Any

import torch

from agrimoe.models.backbones import (
    HyperSIGMATrackAEncoderAdapter,
    MAETrackAEncoderAdapter,
    SatMAETrackAEncoderAdapter,
    SpectralGPTTrackAEncoderAdapter,
)
from agrimoe.models.backbones.external_track_a import SENTINEL2_12_WAVELENGTHS_NM


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("outputs/formal_comparisons_v1/track_a/adapter_audit.json"),
    )
    return parser.parse_args()


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def report_output(
    adapter: torch.nn.Module,
    output: dict[str, torch.Tensor | tuple[int, int]],
    weights: list[Path],
) -> dict[str, Any]:
    tokens = output["tokens"]
    pooled = output["pooled"]
    token_mask = output["token_mask"]
    if not all(isinstance(value, torch.Tensor) for value in (tokens, pooled, token_mask)):
        raise TypeError("adapter output tensors are malformed")
    if not torch.isfinite(tokens).all() or not torch.isfinite(pooled).all():
        raise RuntimeError("adapter emitted non-finite features")
    adapter.assert_frozen()
    return {
        "model_id": adapter.model_id,
        "weights": [
            {"path": str(path.resolve()), "bytes": path.stat().st_size, "sha256": sha256(path)}
            for path in weights
        ],
        "tokens_shape": list(tokens.shape),
        "pooled_shape": list(pooled.shape),
        "spatial_shape": list(output["spatial_shape"]),
        "all_tokens_valid": bool(token_mask.all().item()),
        "finite": True,
        "frozen": True,
    }


def main() -> None:
    args = parse_args()
    workspace = args.workspace.expanduser().resolve()
    project = workspace / "AgriMoE"
    device = torch.device(args.device)
    torch.manual_seed(20260801)
    results = []

    mae_weight = workspace / "models/baselines/stage1_visual/mae_vit_base/mae_pretrain_vit_base.pth"
    adapter = MAETrackAEncoderAdapter(
        mae_weight,
        source_root=workspace / "third_party/baselines/stage1_visual/mae",
    ).to(device)
    with torch.inference_mode():
        output = adapter(torch.rand(1, 3, 224, 224, device=device), modality="rgb")
    results.append(report_output(adapter, output, [mae_weight]))
    del adapter, output
    gc.collect()
    torch.cuda.empty_cache()

    satmae_root = workspace / "models/baselines/stage1_visual/satmae_vit_base_multispec"
    wavelengths = torch.tensor([SENTINEL2_12_WAVELENGTHS_NM], device=device)
    adapter = SatMAETrackAEncoderAdapter(
        satmae_root,
        source_root=workspace / "third_party/baselines/stage1_visual/satmae",
    ).to(device)
    with torch.inference_mode():
        output = adapter(
            torch.rand(1, 12, 96, 96, device=device),
            modality="msi",
            wavelengths=wavelengths,
        )
    results.append(report_output(adapter, output, [satmae_root / "model.safetensors"]))
    del adapter, output
    gc.collect()
    torch.cuda.empty_cache()

    spectralgpt_weight = workspace / "models/baselines/stage1_visual/spectralgpt/SpectralGPT+.pth"
    adapter = SpectralGPTTrackAEncoderAdapter(
        spectralgpt_weight,
        source_root=workspace / "third_party/baselines/stage1_visual/spectralgpt",
    ).to(device)
    with torch.inference_mode():
        output = adapter(
            torch.rand(1, 12, 128, 128, device=device),
            modality="msi",
            wavelengths=wavelengths,
        )
    results.append(report_output(adapter, output, [spectralgpt_weight]))
    del adapter, output
    gc.collect()
    torch.cuda.empty_cache()

    hypersigma_root = workspace / "models/baselines/stage1_visual/hypersigma_base"
    spatial_weight = hypersigma_root / "spat-vit-base-ultra-checkpoint-1599.pth"
    spectral_weight = hypersigma_root / "spec-vit-base-ultra-checkpoint-1599.pth"
    adapter = HyperSIGMATrackAEncoderAdapter(
        spatial_weight,
        spectral_weight,
        source_root=workspace / "third_party/baselines/stage1_visual/hypersigma",
    ).to(device)
    hsi_wavelengths = torch.linspace(400.0, 2500.0, 204, device=device)[None]
    with torch.inference_mode():
        output = adapter(
            torch.rand(1, 204, 64, 64, device=device),
            modality="hsi",
            wavelengths=hsi_wavelengths,
        )
    results.append(report_output(adapter, output, [spatial_weight, spectral_weight]))

    report = {
        "schema_version": 1,
        "device": str(device),
        "torch_version": torch.__version__,
        "all_passed": len(results) == 4,
        "models": results,
    }
    output_path = args.output if args.output.is_absolute() else project / args.output
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary = output_path.with_suffix(output_path.suffix + f".tmp-{os.getpid()}")
    temporary.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, output_path)
    print(json.dumps(report, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
