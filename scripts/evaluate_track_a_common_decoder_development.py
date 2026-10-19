#!/usr/bin/env python3
"""Evaluate three frozen Common Decoder seeds on the complete Development split."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader

import agrimoe.evaluation.track_a as scorer_module
from agrimoe.data import collate_track_a_reconstruction, deterministic_reconstruction_mask
from agrimoe.evaluation import (
    LockedOutputDirectory,
    aggregate_sample_metrics,
    file_sha256,
    reconstruction_sample_metrics,
    require_development_split,
    require_file_sha256,
)
from agrimoe.models.pretraining import TrackACommonDecoderProbe

# The frozen training entrypoint owns adapter construction and manifest audits. Importing it keeps
# evaluation semantics identical without modifying the already-hashed training implementation.
PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from scripts.train_track_a_common_decoder import build_datasets, build_encoder  # noqa: E402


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
    parser.add_argument("--evaluation-protocol", type=Path, required=True)
    parser.add_argument("--evaluation-protocol-sha256", required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=PROJECT.parent)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def ordered_id_sha256(sample_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        digest.update(sample_id.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def verify_completed_output(output_dir: Path, checkpoint_sha256: str) -> bool:
    if not output_dir.exists():
        return False
    artifact_path = output_dir / "artifact_sha256.json"
    if not artifact_path.is_file():
        raise RuntimeError(f"partial evaluation output must be removed: {output_dir}")
    artifacts = load_json(artifact_path)
    for name, expected in artifacts.items():
        require_file_sha256(output_dir / name, str(expected), label=f"completed {name}")
    report = load_json(output_dir / "report.json")
    if report.get("checkpoint_sha256") != checkpoint_sha256:
        raise RuntimeError(f"existing evaluation used another checkpoint: {output_dir}")
    return True


def audit_code(evaluation_protocol: dict[str, Any], project: Path) -> dict[str, Any]:
    code_paths = {
        "scorer": Path(scorer_module.__file__).resolve(),
        "evaluation_entrypoint": Path(__file__).resolve(),
    }
    audit = {}
    for name, path in code_paths.items():
        expected = str(evaluation_protocol["code_sha256"][name])
        audit[name] = {
            "path": str(path),
            "sha256": require_file_sha256(path, expected, label=name),
        }
    return audit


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
    if [record["seed"] for record in records] != registry["seeds"]:
        raise RuntimeError("checkpoint registry does not contain the exact three formal seeds")
    return records


def evaluate_seed(
    model: TrackACommonDecoderProbe,
    loader: DataLoader[Any],
    record: dict[str, Any],
    *,
    modality: str,
    device: torch.device,
    masking: dict[str, Any],
    metric_names: tuple[str, ...],
    evaluation_protocol: dict[str, Any],
    protocol_audit: dict[str, Any],
    output_dir: Path,
    project: Path,
) -> None:
    checkpoint_record = record["artifacts"]["checkpoint_best.pt"]
    checkpoint_path = (project / checkpoint_record["path"]).resolve()
    checkpoint_sha256 = require_file_sha256(
        checkpoint_path,
        str(checkpoint_record["sha256"]),
        label="frozen Development best checkpoint",
    )
    if verify_completed_output(output_dir, checkpoint_sha256):
        print(f"already complete: {output_dir}", flush=True)
        return
    for artifact_name in ("run_config.json", "history.jsonl", "summary.json"):
        artifact = record["artifacts"][artifact_name]
        require_file_sha256(
            project / artifact["path"],
            str(artifact["sha256"]),
            label=f"frozen training {artifact_name}",
        )
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    if checkpoint.get("encoder_model_id") != record["model_id"]:
        raise RuntimeError("checkpoint encoder model ID differs from frozen registry")
    if checkpoint.get("modality") != modality or checkpoint.get("epoch") != record["best_epoch"]:
        raise RuntimeError("checkpoint modality or selected epoch differs from frozen registry")
    model.decoder.load_state_dict(checkpoint["decoder"], strict=True)
    model.eval()

    rows: list[dict[str, float | int | str]] = []
    ordered_ids: list[str] = []
    amp_dtype = torch.bfloat16 if evaluation_protocol["precision"] == "bfloat16" else torch.float16
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device, non_blocking=device.type == "cuda")
            mask = deterministic_reconstruction_mask(
                batch.sample_ids,
                split="development",
                mask_seed=int(masking["development_mask_seed"]),
                grid_size=model.common_grid_size,
                patch_size=model.image_size // model.common_grid_size[0],
                mask_ratio=float(masking["spatial_mask_ratio"]),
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
            batch_rows = reconstruction_sample_metrics(
                output["prediction"],
                output["target"],
                output["mask"],
                batch.sample_ids,
                include_spectral=modality in {"msi", "hsi"},
            )
            rows.extend(batch_rows)
            ordered_ids.extend(batch.sample_ids)
            if (batch_index + 1) % int(evaluation_protocol["log_every_batches"]) == 0:
                print(
                    f"seed={record['seed']} batch={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
    if len(rows) != record["development_sample_count"] or len(set(ordered_ids)) != len(rows):
        raise RuntimeError("Development evaluator did not score every sample exactly once")
    metrics = aggregate_sample_metrics(
        rows,
        metric_names,
        confidence=float(evaluation_protocol["bootstrap"]["confidence"]),
        resamples=int(evaluation_protocol["bootstrap"]["resamples"]),
        seed=int(evaluation_protocol["bootstrap"]["seed"]),
    )
    trainer_mse = float(record["best_development_masked_mse"])
    scorer_mse = float(metrics["mse"]["mean"])
    if abs(trainer_mse - scorer_mse) > float(evaluation_protocol["mse_audit_tolerance"]):
        raise RuntimeError(
            f"scorer MSE differs from checkpoint-selection MSE: {scorer_mse} vs {trainer_mse}"
        )
    report = {
        "schema_version": 1,
        "scope": "Track A Common Decoder complete-Development evaluation",
        "evidence_level": "B-development",
        "formal_result": False,
        "split": require_development_split("development"),
        "dataset": record["dataset"],
        "modality": modality,
        "model_code": record["model_code"],
        "model_id": record["model_id"],
        "seed": record["seed"],
        "sample_count": len(rows),
        "ordered_sample_ids_sha256": ordered_id_sha256(ordered_ids),
        "checkpoint_path": str(checkpoint_path),
        "checkpoint_sha256": checkpoint_sha256,
        "best_epoch": record["best_epoch"],
        "trainer_masked_mse": trainer_mse,
        "scorer_mse_difference": scorer_mse - trainer_mse,
        "metrics": metrics,
        "protocol_audit": protocol_audit,
        "sealed_test_forward_count": 0,
    }
    with LockedOutputDirectory(output_dir) as temporary:
        report_path = temporary / "report.json"
        rows_path = temporary / "per_sample.jsonl"
        config_path = temporary / "evaluation_config.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n")
        with rows_path.open("w") as stream:
            for row in rows:
                stream.write(json.dumps(row, sort_keys=True, allow_nan=False) + "\n")
        config_path.write_text(
            json.dumps(
                {
                    "evaluation_protocol": evaluation_protocol,
                    "record": record,
                    "device": str(device),
                },
                indent=2,
                sort_keys=True,
                allow_nan=False,
            )
            + "\n"
        )
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {
                    path.name: file_sha256(path)
                    for path in (report_path, rows_path, config_path)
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
    project = workspace / "AgriMoE"
    evaluation_protocol_path = (
        args.evaluation_protocol.expanduser().resolve()
        if args.evaluation_protocol.is_absolute()
        else (project / args.evaluation_protocol).resolve()
    )
    evaluation_protocol_sha256 = require_file_sha256(
        evaluation_protocol_path,
        args.evaluation_protocol_sha256,
        label="Development evaluation protocol",
    )
    evaluation_protocol = load_json(evaluation_protocol_path)
    if evaluation_protocol.get("sealed_test_allowed") is not False:
        raise PermissionError("Development evaluation protocol unexpectedly allows sealed test")
    task = [args.dataset, args.modality, args.model]
    if task not in evaluation_protocol["task_groups"]:
        raise ValueError(f"model/dataset/modality group is not preregistered: {task}")
    code_audit = audit_code(evaluation_protocol, project)

    training_protocol_path = (project / evaluation_protocol["training_protocol"]).resolve()
    training_protocol_sha256 = require_file_sha256(
        training_protocol_path,
        str(evaluation_protocol["training_protocol_sha256"]),
        label="Common Decoder training protocol",
    )
    training_protocol = load_json(training_protocol_path)
    checkpoint_registry_path = (project / evaluation_protocol["checkpoint_registry"]).resolve()
    checkpoint_registry_sha256 = require_file_sha256(
        checkpoint_registry_path,
        str(evaluation_protocol["checkpoint_registry_sha256"]),
        label="frozen Development checkpoint registry",
    )
    checkpoint_registry = load_json(checkpoint_registry_path)
    if checkpoint_registry["training_protocol_sha256"] != training_protocol_sha256:
        raise RuntimeError("checkpoint registry and training protocol hashes differ")
    records = registry_records_for_group(
        checkpoint_registry,
        args.dataset,
        args.modality,
        args.model,
    )
    model_registry_path = (workspace / training_protocol["model_registry"]).resolve()
    model_registry = load_json(model_registry_path)
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    encoder, _ = build_encoder(args.model, model_registry, workspace)
    train_dataset, development_dataset, hsi_channels, data_audit = build_datasets(
        args.dataset,
        args.modality,
        training_protocol["data"][args.dataset],
        workspace,
    )
    del train_dataset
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
        development_dataset,
        batch_size=int(evaluation_protocol["batch_size"][args.modality]),
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_track_a_reconstruction,
    )
    if len(development_dataset) != records[0]["development_sample_count"]:
        raise RuntimeError("Development dataset count differs from checkpoint registry")
    metric_names = tuple(evaluation_protocol["metrics"][args.modality])
    output_root = args.output_root.expanduser().resolve()
    protocol_audit = {
        "evaluation_protocol_path": str(evaluation_protocol_path),
        "evaluation_protocol_sha256": evaluation_protocol_sha256,
        "training_protocol_path": str(training_protocol_path),
        "training_protocol_sha256": training_protocol_sha256,
        "checkpoint_registry_path": str(checkpoint_registry_path),
        "checkpoint_registry_sha256": checkpoint_registry_sha256,
        "code": code_audit,
        "data": data_audit,
    }
    for record in records:
        evaluate_seed(
            model,
            loader,
            record,
            modality=args.modality,
            device=device,
            masking=training_protocol["masking"],
            metric_names=metric_names,
            evaluation_protocol=evaluation_protocol,
            protocol_audit=protocol_audit,
            output_dir=output_root / f"seed_{record['seed']}",
            project=project,
        )


if __name__ == "__main__":
    main()
