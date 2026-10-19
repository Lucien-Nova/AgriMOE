#!/usr/bin/env python3
"""Run one authorized Common Decoder evaluation on the immutable formal-test split."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

from agrimoe.data import (
    BigEarthNetMSIPatchDataset,
    ExternalHSISpatialDataset,
    TrackAReconstructionDataset,
    collate_track_a_reconstruction,
    deterministic_reconstruction_mask,
)
from agrimoe.evaluation import (
    LockedOutputDirectory,
    aggregate_sample_metrics,
    file_sha256,
    reconstruction_sample_metrics,
    require_file_sha256,
)
from agrimoe.models.pretraining import TrackACommonDecoderProbe

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from scripts.train_track_a_common_decoder import (  # noqa: E402
    audit_hsi_sources,
    build_encoder,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset",
        choices=("bigearthnet", "salinas", "indian_pines"),
        required=True,
    )
    parser.add_argument("--modality", choices=("rgb", "msi", "hsi"), required=True)
    parser.add_argument(
        "--model",
        choices=("V0", "V1", "V2", "V3", "V4", "V5", "V7"),
        required=True,
    )
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--comparison-lock", type=Path, required=True)
    parser.add_argument("--comparison-lock-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=PROJECT.parent)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def ordered_id_sha256(sample_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        digest.update(sample_id.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def verify_comparison_lock(
    lock_path: Path,
    lock_sha256: str,
    protocol_sha256: str,
) -> tuple[dict[str, Any], dict[str, str]]:
    observed_lock_sha256 = require_file_sha256(
        lock_path,
        lock_sha256,
        label="Stage 1 comparison lock",
    )
    lock = load_json(lock_path)
    if lock.get("status") != "frozen-sealed-test-authorized" or not lock.get(
        "sealed_test_allowed"
    ):
        raise PermissionError("comparison lock does not authorize sealed Common Decoder")
    if lock.get("common_decoder_sealed_protocol_sha256") != protocol_sha256:
        raise RuntimeError("comparison lock and Common Decoder sealed protocol differ")
    require_file_sha256(
        Path(__file__),
        str(lock.get("code_sha256", {}).get("common_decoder_sealed_evaluator", "")),
        label="sealed Common Decoder evaluator",
    )
    return lock, {"path": str(lock_path), "sha256": observed_lock_sha256}


def verify_bigearthnet_sealed_data(
    manifest_path: Path,
    *,
    expected_count: int,
) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    split_ids = {
        split: [
            str(record["patch_id"])
            for record in manifest["patches"]
            if record["split"] == split
        ]
        for split in ("train", "val", "test")
    }
    flattened = [sample_id for values in split_ids.values() for sample_id in values]
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("BigEarthNet manifest contains cross-split overlap")
    if len(split_ids["test"]) != expected_count:
        raise RuntimeError("BigEarthNet formal-test manifest count changed")
    data_root = Path(str(manifest["data_root"])).expanduser().resolve()
    extracted = [sample_id for sample_id in split_ids["test"] if (data_root / sample_id).is_dir()]
    if len(extracted) != expected_count:
        raise RuntimeError("BigEarthNet formal-test extraction is incomplete")
    return {
        "split_counts": {split: len(values) for split, values in split_ids.items()},
        "data_root": str(data_root),
        "extracted_formal_test_directory_count": len(extracted),
        "ordered_formal_test_ids_sha256": ordered_id_sha256(split_ids["test"]),
    }


def build_formal_test_dataset(
    dataset_name: str,
    modality: str,
    data_config: dict[str, Any],
    workspace: Path,
) -> tuple[TrackAReconstructionDataset, int, dict[str, Any]]:
    manifest_path = (workspace / str(data_config["manifest"])).resolve()
    manifest_sha256 = require_file_sha256(
        manifest_path,
        str(data_config["manifest_sha256"]),
        label=f"{dataset_name} formal-test manifest",
    )
    expected_count = int(data_config["sealed_test_count"])
    if dataset_name == "bigearthnet":
        if modality not in {"rgb", "msi"}:
            raise ValueError("BigEarthNet formal test supports only RGB or MSI")
        audit = verify_bigearthnet_sealed_data(
            manifest_path,
            expected_count=expected_count,
        )
        source = BigEarthNetMSIPatchDataset(
            manifest_path,
            "test",
            include_derived_rgb=modality == "rgb",
        )
        hsi_channels = 204
    else:
        if modality != "hsi":
            raise ValueError("external AVIRIS formal test supports only HSI")
        audit = audit_hsi_sources(manifest_path)
        source = ExternalHSISpatialDataset(str(manifest_path), "formal_test")
        hsi_channels = source.band_count
    dataset = TrackAReconstructionDataset(source, modality)
    if len(dataset) != expected_count:
        raise RuntimeError("formal-test dataset count differs from sealed protocol")
    audit.update(
        {
            "manifest_path": str(manifest_path),
            "manifest_sha256": manifest_sha256,
            "formal_test_sample_count": len(dataset),
        }
    )
    return dataset, hsi_channels, audit


def registry_records_for_group(
    registry: dict[str, Any],
    dataset: str,
    modality: str,
    model_code: str,
) -> list[dict[str, Any]]:
    records = [
        record
        for record in registry["records"]
        if (record["dataset"], record["modality"], record["model_code"])
        == (dataset, modality, model_code)
    ]
    records.sort(key=lambda record: int(record["seed"]))
    if [int(record["seed"]) for record in records] != [
        int(seed) for seed in registry["seeds"]
    ]:
        raise RuntimeError("checkpoint registry lacks the exact three fixed seeds")
    return records


def evaluate_seed(
    model: TrackACommonDecoderProbe,
    loader: DataLoader[Any],
    record: dict[str, Any],
    *,
    modality: str,
    device: torch.device,
    protocol: dict[str, Any],
    protocol_sha256: str,
    lock: dict[str, Any],
    lock_audit: dict[str, str],
    data_audit: dict[str, Any],
    output_dir: Path,
) -> None:
    checkpoint_record = record["artifacts"]["checkpoint_best.pt"]
    checkpoint_path = (PROJECT / str(checkpoint_record["path"])).resolve()
    checkpoint_sha256 = require_file_sha256(
        checkpoint_path,
        str(checkpoint_record["sha256"]),
        label="frozen Common Decoder checkpoint",
    )
    checkpoint_key = (
        f"{record['dataset']}/{record['modality']}/{record['model_code']}"
        f"/seed_{record['seed']}"
    )
    locked_checkpoint = lock["common_decoder_checkpoints"].get(checkpoint_key)
    if locked_checkpoint is None or str(locked_checkpoint["sha256"]) != checkpoint_sha256:
        raise RuntimeError(f"comparison lock contains no matching checkpoint: {checkpoint_key}")

    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("encoder_model_id") != record["model_id"]:
        raise RuntimeError("Common Decoder checkpoint encoder model ID changed")
    if checkpoint.get("modality") != modality or checkpoint.get("epoch") != record["best_epoch"]:
        raise RuntimeError("Common Decoder checkpoint identity changed")
    model.decoder.load_state_dict(checkpoint["decoder"], strict=True)
    model.eval()
    rows: list[dict[str, float | int | str]] = []
    ordered_ids: list[str] = []
    precision = protocol["precision"]
    amp_dtype = torch.bfloat16 if precision == "bfloat16" else torch.float16
    mask_config = protocol["masking"]
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device, non_blocking=device.type == "cuda")
            mask = deterministic_reconstruction_mask(
                batch.sample_ids,
                split="formal_test",
                mask_seed=int(mask_config["formal_test_mask_seed"]),
                grid_size=model.common_grid_size,
                patch_size=model.image_size // model.common_grid_size[0],
                mask_ratio=float(mask_config["spatial_mask_ratio"]),
            ).to(device, non_blocking=device.type == "cuda")
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=device.type == "cuda",
            ):
                output = model(
                    batch.images,
                    mask,
                    modality=modality,
                    wavelengths=batch.wavelengths,
                )
            rows.extend(
                reconstruction_sample_metrics(
                    output["prediction"],
                    output["target"],
                    output["mask"],
                    batch.sample_ids,
                    include_spectral=modality in {"msi", "hsi"},
                )
            )
            ordered_ids.extend(batch.sample_ids)
            if (batch_index + 1) % int(protocol["log_every_batches"]) == 0:
                print(
                    f"seed={record['seed']} batch={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
    expected_count = int(protocol["data"][record["dataset"]]["sealed_test_count"])
    if len(rows) != expected_count or len(set(ordered_ids)) != expected_count:
        raise RuntimeError("sealed evaluator did not score every sample exactly once")
    metric_names = tuple(protocol["metrics"][modality])
    metrics = aggregate_sample_metrics(
        rows,
        metric_names,
        confidence=float(protocol["bootstrap"]["confidence"]),
        resamples=int(protocol["bootstrap"]["resamples"]),
        seed=int(protocol["bootstrap"]["seed"]),
    )
    report = {
        "schema_version": 1,
        "scope": "Stage 1 Track A Common Decoder one-shot sealed evaluation",
        "evidence_level": "A-sealed",
        "formal_result": True,
        "split": "formal_test",
        "dataset": record["dataset"],
        "modality": modality,
        "model_code": record["model_code"],
        "model_id": record["model_id"],
        "seed": record["seed"],
        "sample_count": len(rows),
        "ordered_sample_ids_sha256": ordered_id_sha256(ordered_ids),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "selected_development_epoch": record["best_epoch"],
        "metrics": metrics,
        "protocol_sha256": protocol_sha256,
        "comparison_lock": lock_audit,
        "data_audit": data_audit,
        "sealed_test_forward_count": len(rows),
    }
    with LockedOutputDirectory(output_dir) as temporary:
        report_path = temporary / "report.json"
        rows_path = temporary / "per_sample.jsonl"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        with rows_path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {
                    "report.json": file_sha256(report_path),
                    "per_sample.jsonl": file_sha256(rows_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps({"output": str(output_dir), "metrics": metrics}, indent=2), flush=True)


def main() -> None:
    args = parse_args()
    if args.workers < 0 or args.torch_threads <= 0:
        raise ValueError("worker count or torch thread count is invalid")
    torch.set_num_threads(args.torch_threads)
    workspace = args.workspace.expanduser().resolve()
    protocol_path = args.protocol.expanduser().resolve()
    protocol_sha256 = require_file_sha256(
        protocol_path,
        args.protocol_sha256,
        label="Common Decoder sealed protocol",
    )
    protocol = load_json(protocol_path)
    task = [args.dataset, args.modality, args.model]
    if protocol.get("sealed_test_allowed") is not True or task not in protocol["task_groups"]:
        raise PermissionError("Common Decoder task is not authorized by sealed protocol")
    require_file_sha256(
        Path(__file__),
        str(protocol["code_sha256"]["evaluation_entrypoint"]),
        label="Common Decoder sealed evaluator",
    )
    require_file_sha256(
        PROJECT / "agrimoe/evaluation/track_a.py",
        str(protocol["code_sha256"]["scorer"]),
        label="Common Decoder sealed scorer",
    )
    lock_path = args.comparison_lock.expanduser().resolve()
    lock, lock_audit = verify_comparison_lock(
        lock_path,
        args.comparison_lock_sha256,
        protocol_sha256,
    )

    training_protocol_path = (PROJECT / str(protocol["training_protocol"])).resolve()
    require_file_sha256(
        training_protocol_path,
        str(protocol["training_protocol_sha256"]),
        label="Common Decoder training protocol",
    )
    training_protocol = load_json(training_protocol_path)
    checkpoint_registry_path = (PROJECT / str(protocol["checkpoint_registry"])).resolve()
    require_file_sha256(
        checkpoint_registry_path,
        str(protocol["checkpoint_registry_sha256"]),
        label="Common Decoder checkpoint registry",
    )
    checkpoint_registry = load_json(checkpoint_registry_path)
    records = registry_records_for_group(
        checkpoint_registry,
        args.dataset,
        args.modality,
        args.model,
    )
    model_registry_path = (workspace / str(training_protocol["model_registry"])).resolve()
    require_file_sha256(
        model_registry_path,
        str(training_protocol["model_registry_sha256"]),
        label="Common Decoder model registry",
    )
    model_registry = load_json(model_registry_path)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    encoder, _ = build_encoder(args.model, model_registry, workspace)
    dataset, hsi_channels, data_audit = build_formal_test_dataset(
        args.dataset,
        args.modality,
        protocol["data"][args.dataset],
        workspace,
    )
    architecture = training_protocol["architecture"]
    model = TrackACommonDecoderProbe(
        encoder,
        {"rgb": 3, "msi": 12, "hsi": hsi_channels},
        image_size=int(architecture["image_size"]),
        common_grid_size=tuple(architecture["common_grid_size"]),
        decoder_dim=int(architecture["decoder_dim"]),
        decoder_layers=int(architecture["decoder_layers"]),
    ).to(device)
    loader = DataLoader(
        dataset,
        batch_size=int(protocol["batch_size"][args.modality]),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_track_a_reconstruction,
    )
    output_root = args.output_root.expanduser().resolve()
    for record in records:
        evaluate_seed(
            model,
            loader,
            record,
            modality=args.modality,
            device=device,
            protocol=protocol,
            protocol_sha256=protocol_sha256,
            lock=lock,
            lock_audit=lock_audit,
            data_audit=data_audit,
            output_dir=output_root / f"seed_{record['seed']}",
        )


if __name__ == "__main__":
    main()
