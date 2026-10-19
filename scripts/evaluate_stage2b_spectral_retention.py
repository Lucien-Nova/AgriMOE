#!/usr/bin/env python3
"""Measure Stage 2B MSI/HSI representation retention without accessing sealed Test data."""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

import torch
from torch import nn
from torch.nn import functional
from torch.utils.data import DataLoader, Dataset, Subset

from agrimoe.data import (
    BigEarthNetMSIPatchDataset,
    EnviRaster,
    MultimodalCollator,
    UnifiedAgriSample,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.models.backbones import DOFABackboneAdapter
from agrimoe.models.encoders import WavelengthAwareBandTokenizer
from agrimoe.models.fusion import DOFAStage1VisualTokenizer


class HongHuCalibrationDataset(Dataset[UnifiedAgriSample]):
    """Read only the locked HongHu calibration coordinates used during development."""

    def __init__(self, manifest_path: Path) -> None:
        self.manifest_path = manifest_path
        self.manifest = json.loads(manifest_path.read_text())
        if self.manifest.get("protocol") != "whu-honghu-spectral-transfer-development-v1":
            raise ValueError("unexpected HongHu development protocol")
        if set(self.manifest["splits"]) != {"train", "calibration"}:
            raise ValueError("HongHu retention must not expose a sealed split")
        self.records = self.manifest["splits"]["calibration"]
        self.raster = EnviRaster(Path(self.manifest["source_files"][0]["path"]))
        self.wavelengths = torch.tensor(
            self.raster.header.wavelengths, dtype=torch.float32
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, index: int) -> UnifiedAgriSample:
        record = self.records[index]
        cube = self.raster.read_window(
            int(record["row"]),
            int(record["column"]),
            int(record["height"]),
            int(record["width"]),
        )
        hsi = torch.from_numpy(cube).permute(2, 0, 1).float()
        hsi = (hsi / float(self.manifest["radiance_scale_p995"])).clamp_(0.0, 1.0)
        return UnifiedAgriSample(
            sample_id=record["sample_id"],
            hsi=hsi,
            wavelengths={"hsi": self.wavelengths},
            sensor_id="WHU-Hi-HongHu",
            scale_id="field-hsi-calibration",
            pair_id=record["pair_id"],
            metadata={"split": "calibration", "class_id": int(record["class_id"])},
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
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--bigearthnet-samples", type=int, default=256)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--minimum-spectral-cosine", type=float, default=0.98)
    parser.add_argument("--maximum-alignment-cosine-drop", type=float, default=0.05)
    return parser.parse_args()


def build_tokenizer(args: argparse.Namespace) -> DOFAStage1VisualTokenizer:
    encoder = DOFABackboneAdapter(
        str(args.dofa_checkpoint),
        source_root=str(args.dofa_source_root),
        image_size=224,
        frozen=True,
    )
    tokenizer = DOFAStage1VisualTokenizer(
        encoder,
        WavelengthAwareBandTokenizer(256),
        nn.Sequential(
            nn.LayerNorm(encoder.feature_dim),
            nn.Linear(encoder.feature_dim, 256),
        ),
        feature_dim=256,
        freeze=True,
    )
    tokenizer.load_stage1_checkpoint(args.stage1_checkpoint)
    return tokenizer


def overlay_stage2b_visual_weights(
    tokenizer: DOFAStage1VisualTokenizer, checkpoint_path: Path
) -> dict[str, Any]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    source = payload["trainable_model"]
    prefix = "visual_tokenizer."
    visual_state = {
        name[len(prefix) :]: value for name, value in source.items() if name.startswith(prefix)
    }
    if not visual_state:
        return {"overlaid_tensor_count": 0, "frozen_control_identity": True}
    incompatible = tokenizer.load_state_dict(visual_state, strict=False)
    if incompatible.unexpected_keys:
        raise ValueError(f"unexpected Stage 2B visual tensors: {incompatible.unexpected_keys[:8]}")
    return {
        "overlaid_tensor_count": len(visual_state),
        "frozen_control_identity": False,
    }


def pooled_spatial_features(tokens: Any, modality_id: int) -> torch.Tensor:
    type_ids = tokens.token_type_ids
    if type_ids is None:
        raise ValueError("DOFA retention tokens require token-type metadata")
    selected = tokens.mask & (tokens.modality_ids == modality_id) & (type_ids == 0)
    if not selected.any(dim=1).all():
        raise ValueError(f"retention batch has no spatial modality {modality_id} tokens")
    weights = selected.to(tokens.tokens.dtype)
    return (tokens.tokens * weights[:, :, None]).sum(dim=1) / weights.sum(
        dim=1, keepdim=True
    )


@torch.no_grad()
def compare_loader(
    baseline: DOFAStage1VisualTokenizer,
    adapted: DOFAStage1VisualTokenizer,
    loader: DataLoader,
    device: torch.device,
    modality_ids: tuple[int, ...],
) -> dict[str, Any]:
    cosine_rows: dict[int, list[float]] = {modality_id: [] for modality_id in modality_ids}
    baseline_alignment = []
    adapted_alignment = []
    for batch in loader:
        batch = batch.to(device)
        baseline_tokens = baseline(batch)
        adapted_tokens = adapted(batch)
        baseline_features = {}
        adapted_features = {}
        for modality_id in modality_ids:
            baseline_features[modality_id] = pooled_spatial_features(
                baseline_tokens, modality_id
            ).float()
            adapted_features[modality_id] = pooled_spatial_features(
                adapted_tokens, modality_id
            ).float()
            values = functional.cosine_similarity(
                baseline_features[modality_id], adapted_features[modality_id], dim=1
            )
            cosine_rows[modality_id].extend(values.cpu().tolist())
        if modality_ids == (0, 1):
            baseline_alignment.extend(
                functional.cosine_similarity(
                    baseline_features[0], baseline_features[1], dim=1
                )
                .cpu()
                .tolist()
            )
            adapted_alignment.extend(
                functional.cosine_similarity(adapted_features[0], adapted_features[1], dim=1)
                .cpu()
                .tolist()
            )
    report = {
        "representation_cosine": {
            str(modality_id): {
                "sample_count": len(values),
                "mean": statistics.mean(values),
                "minimum": min(values),
            }
            for modality_id, values in cosine_rows.items()
        }
    }
    if baseline_alignment:
        report["paired_rgb_msi_alignment"] = {
            "baseline_mean_cosine": statistics.mean(baseline_alignment),
            "adapted_mean_cosine": statistics.mean(adapted_alignment),
            "adapted_minus_baseline": statistics.mean(adapted_alignment)
            - statistics.mean(baseline_alignment),
        }
    return report


def retention_checks(
    bigearthnet: dict[str, Any],
    honghu: dict[str, Any],
    minimum_cosine: float,
    maximum_alignment_drop: float,
) -> dict[str, bool]:
    return {
        "msi_representation_retained": bigearthnet["representation_cosine"]["1"]["mean"]
        >= minimum_cosine,
        "hsi_representation_retained": honghu["representation_cosine"]["2"]["mean"]
        >= minimum_cosine,
        "rgb_msi_alignment_not_materially_degraded": bigearthnet[
            "paired_rgb_msi_alignment"
        ]["adapted_minus_baseline"]
        >= -maximum_alignment_drop,
    }


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError("spectral retention report already exists")
    if min(args.bigearthnet_samples, args.batch_size) <= 0 or args.workers < 0:
        raise ValueError("retention sample and worker settings are invalid")
    stage1_sha = sha256_file(args.stage1_checkpoint)
    if stage1_sha != args.expected_stage1_sha256:
        raise ValueError("Stage 1 retention checkpoint SHA mismatch")
    stage2b_sha = sha256_file(args.stage2b_checkpoint)
    if args.expected_stage2b_sha256 and stage2b_sha != args.expected_stage2b_sha256:
        raise ValueError("Stage 2B retention checkpoint SHA mismatch")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    baseline = build_tokenizer(args).to(device).eval()
    adapted = build_tokenizer(args)
    overlay_audit = overlay_stage2b_visual_weights(adapted, args.stage2b_checkpoint)
    adapted = adapted.to(device).eval()

    bigearthnet_dataset = BigEarthNetMSIPatchDataset(
        args.bigearthnet_manifest, "val", include_derived_rgb=True
    )
    sample_count = min(args.bigearthnet_samples, len(bigearthnet_dataset))
    bigearthnet_loader = DataLoader(
        Subset(bigearthnet_dataset, range(sample_count)),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        collate_fn=MultimodalCollator(variable_bands="pad"),
    )
    honghu_dataset = HongHuCalibrationDataset(args.honghu_manifest)
    honghu_loader = DataLoader(
        honghu_dataset,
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
        "format_version": 1,
        "scope": "Stage 2B non-sealed Development spectral-retention gate",
        "inputs": {
            "stage1_checkpoint_sha256": stage1_sha,
            "stage2b_checkpoint_sha256": stage2b_sha,
            "bigearthnet_manifest_sha256": sha256_file(args.bigearthnet_manifest),
            "honghu_manifest_sha256": sha256_file(args.honghu_manifest),
        },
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
