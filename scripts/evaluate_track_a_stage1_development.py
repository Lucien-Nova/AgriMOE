#!/usr/bin/env python3
"""Run a non-sealed Track A smoke test with the frozen AgriMoE Stage 1 candidate."""

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

import agrimoe.evaluation.retrieval as retrieval_module
import agrimoe.evaluation.track_a as track_a_module
from agrimoe.data import BigEarthNetMSIPatchDataset, MultimodalCollator, WHUHiPatchDataset
from agrimoe.evaluation import (
    LockedOutputDirectory,
    aggregate_sample_metrics,
    audit_disjoint_sample_ids,
    bidirectional_retrieval_metrics,
    file_sha256,
    reconstruction_sample_metrics,
    require_development_split,
    require_file_sha256,
    verify_stage1_formal_lock,
)
from agrimoe.models.pretraining import DOFAUnifiedStage1Model

BIGEARTHNET_MANIFEST_KEY = "bigearthnet_stage1_formal_v1"
LONGKOU_MANIFEST_KEY = "longkou_stage1_formal_train_v1"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage1-lock", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--bigearthnet-manifest", type=Path, required=True)
    parser.add_argument("--longkou-manifest", type=Path, required=True)
    parser.add_argument("--dofa-checkpoint", type=Path, required=True)
    parser.add_argument("--dofa-source-root", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--max-samples", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--bootstrap-resamples", type=int, default=2_000)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def load_manifest_audit(manifest_path: Path) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest = json.loads(manifest_path.read_text())
    split_ids: dict[str, list[str]] = defaultdict(list)
    for record in manifest.get("patches", []):
        split_ids[str(record["split"])].append(str(record["patch_id"]))
    expected_splits = {"train", "val", "test"}
    if set(split_ids) != expected_splits:
        raise ValueError(f"BigEarthNet manifest splits differ from {sorted(expected_splits)}")
    disjoint_audit = audit_disjoint_sample_ids(split_ids)
    if not disjoint_audit["passed"]:
        raise RuntimeError(f"BigEarthNet split-ID audit failed: {disjoint_audit}")
    data_root = Path(manifest["data_root"])
    # Development smoke must leave every registered sealed patch unextracted.
    extracted_sealed_count = sum(
        (data_root / patch_id).is_dir() for patch_id in split_ids["test"]
    )
    if extracted_sealed_count:
        raise PermissionError(
            f"development smoke found {extracted_sealed_count} extracted sealed patches"
        )
    return manifest, {
        "split_id_audit": disjoint_audit,
        "sealed_patch_count": len(split_ids["test"]),
        "extracted_sealed_directory_count": extracted_sealed_count,
    }


def pair_retrieval_rows(
    rows: list[dict[str, float | int | str]],
    k_values: tuple[int, ...],
) -> list[dict[str, float | str]]:
    """Average both registered retrieval directions before paired bootstrap sampling."""

    grouped: dict[str, list[dict[str, float | int | str]]] = defaultdict(list)
    for row in rows:
        grouped[str(row["pair_id"])].append(row)
    paired_rows = []
    for pair_id, pair_rows in sorted(grouped.items()):
        directions = {str(row["direction"]) for row in pair_rows}
        if directions != {"first_to_second", "second_to_first"} or len(pair_rows) != 2:
            raise ValueError(f"retrieval pair lacks exactly two directions: {pair_id}")
        paired: dict[str, float | str] = {
            "sample_id": pair_id,
            "reciprocal_rank": sum(float(row["reciprocal_rank"]) for row in pair_rows) / 2,
        }
        for k in k_values:
            paired[f"r@{k}"] = sum(float(row[f"r@{k}"]) for row in pair_rows) / 2
        paired_rows.append(paired)
    return paired_rows


def write_json(path: Path, payload: Any) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def main() -> None:
    args = parse_args()
    if min(args.max_samples, args.batch_size, args.bootstrap_resamples) <= 0 or args.workers < 0:
        raise ValueError("sample, batch, bootstrap, and worker settings are invalid")
    if args.output_dir.exists():
        raise FileExistsError(f"evaluation output already exists: {args.output_dir.resolve()}")
    require_development_split("validation")
    set_seed(args.seed)

    checkpoint_audit = verify_stage1_formal_lock(
        args.stage1_lock,
        args.checkpoint,
        manifest_path=args.bigearthnet_manifest,
        manifest_key=BIGEARTHNET_MANIFEST_KEY,
    )
    lock_payload = json.loads(args.stage1_lock.read_text())
    longkou_sha256 = require_file_sha256(
        args.longkou_manifest,
        str(lock_payload["manifests"][LONGKOU_MANIFEST_KEY]),
        label="LongKou Stage 1 manifest",
    )
    _, data_audit = load_manifest_audit(args.bigearthnet_manifest)

    development_dataset = BigEarthNetMSIPatchDataset(
        args.bigearthnet_manifest,
        "val",
        include_derived_rgb=True,
    )
    selected_count = min(args.max_samples, len(development_dataset))
    development_subset = Subset(development_dataset, range(selected_count))
    longkou_dataset = WHUHiPatchDataset(args.longkou_manifest, "train")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available")

    model = DOFAUnifiedStage1Model(
        msi_channels=len(development_dataset.bands),
        hsi_channels=longkou_dataset.raster.header.bands,
        checkpoint_path=str(args.dofa_checkpoint),
        source_root=str(args.dofa_source_root),
        frozen_backbone=True,
    )
    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint["model"], strict=True)
    model = model.to(device).eval()
    loader = DataLoader(
        development_subset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=MultimodalCollator(variable_bands="pad"),
    )

    modality_rows: dict[str, list[dict[str, Any]]] = {"rgb": [], "msi": []}
    rgb_features = []
    msi_features = []
    pair_ids: list[str] = []
    mask_generators = {
        "rgb": torch.Generator(device="cpu").manual_seed(args.seed + 101),
        "msi": torch.Generator(device="cpu").manual_seed(args.seed + 202),
    }
    with torch.inference_mode():
        for batch in loader:
            batch = batch.to(device, non_blocking=device.type == "cuda")
            for modality in ("rgb", "msi"):
                artifact = model.reconstruct_modality(
                    batch,
                    modality,
                    generator=mask_generators[modality],
                )
                rows = reconstruction_sample_metrics(
                    artifact["prediction"],
                    artifact["target"],
                    artifact["mask"],
                    artifact["sample_ids"],
                    include_spectral=modality == "msi",
                    band_padding_mask=artifact["band_padding_mask"],
                )
                for row in rows:
                    row.update({"task": "native_reconstruction", "modality": modality})
                modality_rows[modality].extend(rows)

            clean_rgb = model.encode_clean_modality(batch, "rgb")
            clean_msi = model.encode_clean_modality(batch, "msi")
            rgb_features.append(model.alignment_projector(clean_rgb["pooled"]).float().cpu())
            msi_features.append(model.alignment_projector(clean_msi["pooled"]).float().cpu())
            for pair_id in batch.pair_ids:
                if pair_id is None:
                    raise ValueError("BigEarthNet paired view has a null pair ID")
                pair_ids.append(pair_id)

    k_values = (1, 5, 10)
    retrieval = bidirectional_retrieval_metrics(
        torch.cat(rgb_features),
        torch.cat(msi_features),
        pair_ids,
        pair_ids,
        k_values,
    )
    paired_retrieval = pair_retrieval_rows(retrieval["per_query"], k_values)
    metric_report = {
        "rgb_reconstruction": aggregate_sample_metrics(
            modality_rows["rgb"],
            ("mse", "psnr", "ssim"),
            resamples=args.bootstrap_resamples,
            seed=args.seed,
        ),
        "msi_reconstruction": aggregate_sample_metrics(
            modality_rows["msi"],
            ("mse", "psnr", "ssim", "sam", "sid"),
            resamples=args.bootstrap_resamples,
            seed=args.seed,
        ),
        "rgb_msi_retrieval": {
            "point_estimates": retrieval["metrics"],
            "paired_bootstrap": aggregate_sample_metrics(
                paired_retrieval,
                ("r@1", "r@5", "r@10", "reciprocal_rank"),
                resamples=args.bootstrap_resamples,
                seed=args.seed,
            ),
        },
    }
    script_path = Path(__file__).resolve()
    scorer_paths = {
        "track_a": Path(track_a_module.__file__).resolve(),
        "retrieval": Path(retrieval_module.__file__).resolve(),
        "entrypoint": script_path,
    }
    report = {
        "format_version": 1,
        "protocol": "track-a-stage1-development-smoke-v1",
        "evidence_level": "C",
        "formal_result": False,
        "split": "validation",
        "sample_count": selected_count,
        "seed": args.seed,
        "checkpoint_audit": checkpoint_audit,
        "data_audit": {
            **data_audit,
            "longkou_manifest_path": str(args.longkou_manifest.resolve()),
            "longkou_manifest_sha256": longkou_sha256,
        },
        "scorer_sha256": {
            name: file_sha256(path) for name, path in scorer_paths.items()
        },
        "mask_protocol": {
            "rgb_seed": args.seed + 101,
            "msi_seed": args.seed + 202,
            "spatial_mask_ratio": model.spatial_mask.mask_ratio,
            "msi_band_mask_ratio": model.msi_band_mask.mask_ratio,
            "ssim_unscored_value_policy": "replace_with_target_before_local_windows",
            "sid_negative_prediction_policy": "clamp_to_1e-8_before_normalization",
        },
        "bootstrap": {
            "confidence": 0.95,
            "resamples": args.bootstrap_resamples,
            "seed": args.seed,
            "retrieval_sampling_unit": "paired sample averaged over both directions",
        },
        "metrics": metric_report,
    }
    all_rows = [
        {**row, "split": "validation"}
        for modality in ("rgb", "msi")
        for row in modality_rows[modality]
    ]
    all_rows.extend(
        {**row, "task": "rgb_msi_retrieval", "split": "validation"}
        for row in retrieval["per_query"]
    )

    with LockedOutputDirectory(args.output_dir) as temporary_dir:
        write_json(temporary_dir / "report.json", report)
        with (temporary_dir / "per_sample.jsonl").open("w") as stream:
            for row in all_rows:
                stream.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
        write_json(
            temporary_dir / "run_config.json",
            {
                **vars(args),
                "stage1_lock": str(args.stage1_lock.resolve()),
                "checkpoint": str(args.checkpoint.resolve()),
                "bigearthnet_manifest": str(args.bigearthnet_manifest.resolve()),
                "longkou_manifest": str(args.longkou_manifest.resolve()),
                "dofa_checkpoint": str(args.dofa_checkpoint.resolve()),
                "dofa_source_root": str(args.dofa_source_root.resolve()),
                "output_dir": str(args.output_dir.resolve()),
            },
        )
        write_json(
            temporary_dir / "artifact_sha256.json",
            {
                "report.json": file_sha256(temporary_dir / "report.json"),
                "per_sample.jsonl": file_sha256(temporary_dir / "per_sample.jsonl"),
                "run_config.json": file_sha256(temporary_dir / "run_config.json"),
            },
        )
    print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
