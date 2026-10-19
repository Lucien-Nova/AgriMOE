#!/usr/bin/env python3
"""Train one preregistered frozen-encoder Track A Common Decoder run."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import subprocess
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

from agrimoe.data import (
    BigEarthNetMSIPatchDataset,
    EpochSeededSampler,
    ExternalHSISpatialDataset,
    TrackAReconstructionDataset,
    collate_track_a_reconstruction,
)
from agrimoe.models.backbones import (
    DOFATrackAEncoderAdapter,
    GFMTrackAEncoderAdapter,
    HyperSIGMATrackAEncoderAdapter,
    MAETrackAEncoderAdapter,
    SatMAETrackAEncoderAdapter,
    SpectralGPTTrackAEncoderAdapter,
    TrackAEncoderAdapter,
)
from agrimoe.models.pretraining import TrackACommonDecoderProbe
from agrimoe.trainers import (
    TrackACommonDecoderTrainer,
    TrackACommonDecoderTrainerConfig,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        choices=("V0", "V1", "V2", "V3", "V4", "V5", "V7"),
        required=True,
    )
    parser.add_argument(
        "--dataset",
        choices=("bigearthnet", "salinas", "indian_pines"),
        required=True,
    )
    parser.add_argument("--modality", choices=("rgb", "msi", "hsi"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument(
        "--protocol",
        type=Path,
        default=Path("configs/formal_comparisons/stage1/track_a_common_decoder_v1.json"),
    )
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument(
        "--registry",
        type=Path,
        default=Path("configs/formal_comparisons/stage1/model_registry_draft.json"),
    )
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-development-samples", type=int, default=0)
    parser.add_argument("--epochs-override", type=int, default=0)
    parser.add_argument("--batch-size-override", type=int, default=0)
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def require_sha256(path: Path, expected: str, label: str) -> str:
    if not path.is_file():
        raise FileNotFoundError(f"{label} was not found: {path}")
    observed = file_sha256(path)
    if observed != expected:
        raise RuntimeError(f"{label} SHA-256 changed: {observed} != {expected}")
    return observed


def resolve_project_path(path: Path, project: Path) -> Path:
    return path.expanduser().resolve() if path.is_absolute() else (project / path).resolve()


def resolve_workspace_path(path: str, workspace: Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()


def set_seed(seed: int) -> None:
    """Fix decoder initialization and epoch-level optimization randomness."""

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def verify_source_revision(source_root: Path, expected: str, model_code: str) -> None:
    result = subprocess.run(
        ("git", "-C", str(source_root), "rev-parse", "HEAD"),
        check=True,
        capture_output=True,
        text=True,
    )
    observed = result.stdout.strip()
    if observed != expected:
        raise RuntimeError(f"{model_code} source revision changed: {observed} != {expected}")


def registered_weight_paths(
    entry: dict[str, Any],
    workspace: Path,
    model_code: str,
) -> list[Path]:
    registered = entry["weights"]
    records = registered if isinstance(registered, list) else [registered]
    paths = []
    for index, record in enumerate(records):
        path = resolve_workspace_path(str(record["path"]), workspace)
        require_sha256(path, str(record["sha256"]), f"{model_code} weight {index}")
        paths.append(path)
    return paths


def build_encoder(
    model_code: str,
    registry: dict[str, Any],
    workspace: Path,
) -> tuple[TrackAEncoderAdapter, list[Path]]:
    entry = registry["models"][model_code]
    weights = registered_weight_paths(entry, workspace, model_code)
    source_roots = {
        "V0": workspace / "third_party/baselines/stage1_visual/mae",
        "V1": workspace / "Geospatial_Foundation_Models",
        "V2": workspace / "DOFA",
        "V3": workspace / "third_party/baselines/stage1_visual/satmae",
        "V4": workspace / "third_party/baselines/stage1_visual/spectralgpt",
        "V5": workspace / "third_party/baselines/stage1_visual/hypersigma",
        "V7": workspace / "DOFA",
    }
    source_root = source_roots[model_code].resolve()
    if "source_revision" in entry:
        verify_source_revision(source_root, str(entry["source_revision"]), model_code)

    if model_code == "V0":
        encoder = MAETrackAEncoderAdapter(weights[0], source_root=source_root)
    elif model_code == "V1":
        encoder = GFMTrackAEncoderAdapter(weights[0], source_root=source_root)
    elif model_code == "V2":
        encoder = DOFATrackAEncoderAdapter(weights[0], source_root=source_root)
    elif model_code == "V3":
        encoder = SatMAETrackAEncoderAdapter(weights[0].parent, source_root=source_root)
    elif model_code == "V4":
        encoder = SpectralGPTTrackAEncoderAdapter(weights[0], source_root=source_root)
    elif model_code == "V5":
        encoder = HyperSIGMATrackAEncoderAdapter(
            weights[0],
            weights[1],
            source_root=source_root,
        )
    else:
        # V7 reuses the registered official DOFA base before applying frozen AgriMoE weights.
        dofa_weights = registered_weight_paths(registry["models"]["V2"], workspace, "V2")
        weights.extend(dofa_weights)
        encoder = DOFATrackAEncoderAdapter(
            dofa_weights[0],
            source_root=source_root,
            model_id=str(entry["model_id"]),
            stage1_checkpoint_path=weights[0],
        )
    if encoder.model_id != entry["model_id"]:
        raise RuntimeError(f"adapter model ID differs from registry: {encoder.model_id}")
    encoder.assert_frozen()
    return encoder, weights


def audit_bigearthnet_manifest(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    split_ids = {
        split: [
            str(record["patch_id"])
            for record in manifest["patches"]
            if record["split"] == split
        ]
        for split in ("train", "val", "test")
    }
    flattened = [sample_id for ids in split_ids.values() for sample_id in ids]
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("BigEarthNet manifest contains cross-split patch overlap")
    data_root = Path(manifest["data_root"]).expanduser().resolve()
    extracted_sealed = sum((data_root / sample_id).is_dir() for sample_id in split_ids["test"])
    if extracted_sealed:
        raise PermissionError(f"found {extracted_sealed} extracted sealed test patches")
    return {
        "split_counts": {split: len(ids) for split, ids in split_ids.items()},
        "sealed_patch_count": len(split_ids["test"]),
        "extracted_sealed_directory_count": extracted_sealed,
    }


def audit_hsi_sources(manifest_path: Path) -> dict[str, Any]:
    manifest = json.loads(manifest_path.read_text())
    source_audit = {}
    for name, record in manifest["sources"].items():
        path = Path(record["path"]).expanduser().resolve()
        observed = require_sha256(path, str(record["sha256"]), f"HSI {name} source")
        if path.stat().st_size != int(record["size_bytes"]):
            raise RuntimeError(f"HSI {name} source size differs from its manifest")
        source_audit[name] = {"path": str(path), "sha256": observed}
    return {
        "split_counts": {
            split: len(records) for split, records in manifest["splits"].items()
        },
        "sources": source_audit,
        "formal_test_forward_count": 0,
    }


def build_datasets(
    dataset_name: str,
    modality: str,
    data_config: dict[str, Any],
    workspace: Path,
) -> tuple[TrackAReconstructionDataset, TrackAReconstructionDataset, int, dict[str, Any]]:
    manifest_path = resolve_workspace_path(str(data_config["manifest"]), workspace)
    manifest_sha256 = require_sha256(
        manifest_path,
        str(data_config["manifest_sha256"]),
        f"{dataset_name} protocol manifest",
    )
    if dataset_name == "bigearthnet":
        if modality not in {"rgb", "msi"}:
            raise ValueError("BigEarthNet Track A supports only RGB or MSI")
        include_rgb = modality == "rgb"
        train_source = BigEarthNetMSIPatchDataset(
            manifest_path,
            "train",
            include_derived_rgb=include_rgb,
        )
        development_source = BigEarthNetMSIPatchDataset(
            manifest_path,
            "val",
            include_derived_rgb=include_rgb,
        )
        hsi_channels = 204
        audit = audit_bigearthnet_manifest(manifest_path)
    else:
        if modality != "hsi":
            raise ValueError("external AVIRIS Track A datasets support only HSI")
        train_source = ExternalHSISpatialDataset(str(manifest_path), "train")
        development_source = ExternalHSISpatialDataset(str(manifest_path), "development")
        hsi_channels = train_source.band_count
        audit = audit_hsi_sources(manifest_path)
    audit.update({"manifest_path": str(manifest_path), "manifest_sha256": manifest_sha256})
    return (
        TrackAReconstructionDataset(train_source, modality),
        TrackAReconstructionDataset(development_source, modality),
        hsi_channels,
        audit,
    )


def limit_dataset(dataset: TrackAReconstructionDataset, maximum: int) -> Any:
    if maximum <= 0 or maximum >= len(dataset):
        return dataset
    return Subset(dataset, range(maximum))


def report_load_state(encoder: TrackAEncoderAdapter) -> dict[str, Any]:
    reports = {}
    for name in ("load_report", "spatial_load_report", "spectral_load_report"):
        value = getattr(encoder, name, None)
        if value is not None:
            reports[name] = asdict(value) if is_dataclass(value) else str(value)
    return reports


def audit_registered_code(
    registered_hashes: dict[str, str],
    project: Path,
) -> dict[str, dict[str, str]]:
    code_paths = {
        "track_a_data": project / "agrimoe/data/track_a.py",
        "common_decoder_probe": project / "agrimoe/models/pretraining/common_decoder_probe.py",
        "common_decoder_trainer": project / "agrimoe/trainers/track_a_common_decoder.py",
        "training_entrypoint": project / "scripts/train_track_a_common_decoder.py",
    }
    if set(registered_hashes) != set(code_paths):
        raise RuntimeError("protocol code hash registry is incomplete or contains unknown files")
    return {
        name: {
            "path": str(path.resolve()),
            "sha256": require_sha256(path, registered_hashes[name], name),
        }
        for name, path in code_paths.items()
    }


def main() -> None:
    args = parse_args()
    if args.workers < 0:
        raise ValueError("workers cannot be negative")
    overrides = (
        args.max_train_samples,
        args.max_development_samples,
        args.epochs_override,
        args.batch_size_override,
    )
    if any(value < 0 for value in overrides):
        raise ValueError("smoke overrides cannot be negative")
    if any(overrides) and not args.smoke:
        raise PermissionError("sample, epoch, and batch overrides require --smoke")

    workspace = args.workspace.expanduser().resolve()
    project = workspace / "AgriMoE"
    protocol_path = resolve_project_path(args.protocol, project)
    protocol_sha256 = require_sha256(
        protocol_path,
        args.protocol_sha256,
        "Track A Common Decoder protocol",
    )
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("sealed_test_allowed") is not False:
        raise PermissionError("training protocol unexpectedly allows sealed test access")
    if args.seed not in protocol["seeds"] and not args.smoke:
        raise ValueError("formal run seed is not preregistered")
    code_audit = audit_registered_code(protocol["code_sha256"], project)

    registry_path = resolve_project_path(args.registry, project)
    registry_sha256 = require_sha256(
        registry_path,
        str(protocol["model_registry_sha256"]),
        "Track A model registry",
    )
    registry = json.loads(registry_path.read_text())
    if registry.get("sealed_test_allowed") is not False:
        raise PermissionError("model registry unexpectedly allows sealed test access")
    entry = registry["models"][args.model]
    if args.modality not in entry["supported_modalities"]:
        raise ValueError(f"{args.model} does not support {args.modality}")
    if args.modality == "hsi" and args.model in {"V2", "V7"}:
        raise PermissionError("DOFA HSI is N/A until authoritative AVIRIS wavelengths are hashed")

    data_config = protocol["data"][args.dataset]
    train_dataset, development_dataset, hsi_channels, data_audit = build_datasets(
        args.dataset,
        args.modality,
        data_config,
        workspace,
    )
    expected_train = int(data_config["train_count"])
    expected_development = int(data_config["development_count"])
    if len(train_dataset) != expected_train or len(development_dataset) != expected_development:
        raise RuntimeError("Development dataset counts differ from the preregistered protocol")
    train_dataset = limit_dataset(train_dataset, args.max_train_samples)
    development_dataset = limit_dataset(
        development_dataset,
        args.max_development_samples,
    )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    set_seed(args.seed)
    encoder, weight_paths = build_encoder(args.model, registry, workspace)
    architecture = protocol["architecture"]
    model = TrackACommonDecoderProbe(
        encoder,
        {"rgb": 3, "msi": 12, "hsi": hsi_channels},
        image_size=int(architecture["image_size"]),
        common_grid_size=tuple(architecture["common_grid_size"]),
        decoder_dim=int(architecture["decoder_dim"]),
        decoder_layers=int(architecture["decoder_layers"]),
    )
    model.initialize_decoder(args.seed)

    batch_size = args.batch_size_override or int(protocol["batch_size"][args.modality])
    sampler = EpochSeededSampler(train_dataset, args.seed)
    loader_options = {
        "num_workers": args.workers,
        "pin_memory": device.type == "cuda",
        "collate_fn": collate_track_a_reconstruction,
    }
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        sampler=sampler,
        **loader_options,
    )
    development_loader = DataLoader(
        development_dataset,
        batch_size=batch_size,
        shuffle=False,
        **loader_options,
    )
    optimization = protocol["optimization"]
    masking = protocol["masking"]
    epochs = args.epochs_override or int(optimization["epochs"])
    trainer_config = TrackACommonDecoderTrainerConfig(
        output_dir=str(args.output_dir.expanduser().resolve()),
        epochs=epochs,
        train_mask_seed=int(masking["train_mask_seed"]),
        development_mask_seed=int(masking["development_mask_seed"]),
        learning_rate=float(optimization["learning_rate"]),
        weight_decay=float(optimization["weight_decay"]),
        beta1=float(optimization["betas"][0]),
        beta2=float(optimization["betas"][1]),
        warmup_fraction=float(optimization["warmup_fraction"]),
        minimum_learning_rate=float(optimization["minimum_learning_rate"]),
        max_grad_norm=float(optimization["max_grad_norm"]),
        spatial_mask_ratio=float(masking["spatial_mask_ratio"]),
        amp_dtype=str(optimization["precision"]),
    )
    run_config = {
        "evidence_level": "C" if args.smoke else "B-development",
        "formal_result": False,
        "smoke": args.smoke,
        "model_code": args.model,
        "model_id": encoder.model_id,
        "dataset": args.dataset,
        "modality": args.modality,
        "seed": args.seed,
        "batch_size": batch_size,
        "train_sample_count": len(train_dataset),
        "development_sample_count": len(development_dataset),
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "registry_path": str(registry_path),
        "registry_sha256": registry_sha256,
        "weights": [
            {"path": str(path), "sha256": file_sha256(path)} for path in weight_paths
        ],
        "adapter_load_reports": report_load_state(encoder),
        "code_audit": code_audit,
        "data_audit": data_audit,
        "sealed_test_forward_count": 0,
        "torch_version": torch.__version__,
        "device": str(device),
    }
    trainer = TrackACommonDecoderTrainer(
        model,
        trainer_config,
        device,
        modality=args.modality,
        total_train_batches=len(train_loader),
        run_config=run_config,
        resume_checkpoint=args.resume,
    )
    history = trainer.fit(train_loader, development_loader)
    summary = {
        "model_id": encoder.model_id,
        "dataset": args.dataset,
        "modality": args.modality,
        "seed": args.seed,
        "epochs_completed_this_invocation": len(history),
        "best_epoch": trainer.best_epoch,
        "best_development_masked_mse": trainer.best_development_mse,
        "sealed_test_forward_count": 0,
    }
    (trainer.output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    print(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
