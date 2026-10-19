#!/usr/bin/env python3
"""Extract immutable frozen-encoder features for Stage 1 Track V probes."""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.utils.data import DataLoader, Dataset

from agrimoe.data import (
    BigEarthNetMSIPatchDataset,
    ExternalHSISpatialDataset,
    TrackAReconstructionBatch,
    TrackAReconstructionSample,
    collate_track_a_reconstruction,
)
from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256
from agrimoe.evaluation.linear_probe import majority_patch_label, ordered_ids_sha256

PROJECT = Path(__file__).resolve().parents[1]
if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))
from scripts.train_track_a_common_decoder import build_encoder  # noqa: E402


@dataclass(frozen=True)
class ProbeExample:
    """One frozen-feature input and its registered classification target."""

    reconstruction: TrackAReconstructionSample
    target: torch.Tensor


@dataclass(frozen=True)
class ProbeBatch:
    """Batched image tensors and labels used only during feature extraction."""

    reconstruction: TrackAReconstructionBatch
    targets: torch.Tensor

    def to(self, device: torch.device, *, non_blocking: bool) -> ProbeBatch:
        return ProbeBatch(
            self.reconstruction.to(device, non_blocking=non_blocking),
            self.targets.to(device, non_blocking=non_blocking),
        )


class RegisteredProbeDataset(Dataset[ProbeExample]):
    """Attach immutable BigEarthNet or HSI majority-patch targets to images."""

    def __init__(self, source: Dataset[Any], modality: str, indices: list[int]) -> None:
        self.source = source
        self.modality = modality
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> ProbeExample:
        sample = self.source[self.indices[index]]
        image = getattr(sample, self.modality)
        if image is None:
            raise ValueError(f"sample {sample.sample_id} has no {self.modality} input")
        target = sample.target
        if not isinstance(target, torch.Tensor):
            raise TypeError(f"sample {sample.sample_id} has no tensor probe target")
        return ProbeExample(
            TrackAReconstructionSample(
                sample_id=sample.sample_id,
                image=image,
                wavelengths=sample.wavelengths.get(self.modality),
            ),
            target,
        )


def collate_probe_examples(examples: list[ProbeExample]) -> ProbeBatch:
    """Collate fixed-band inputs while retaining exact target order."""

    reconstruction = collate_track_a_reconstruction(
        [example.reconstruction for example in examples]
    )
    try:
        targets = torch.stack([example.target for example in examples])
    except RuntimeError as error:
        raise ValueError("probe targets must share one fixed shape") from error
    return ProbeBatch(reconstruction, targets)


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
    parser.add_argument("--split", choices=("train", "development", "formal_test"), required=True)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=PROJECT.parent)
    parser.add_argument("--comparison-lock", type=Path)
    parser.add_argument("--comparison-lock-sha256")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--torch-threads", type=int, default=4)
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def resolve_from_workspace(path: str, workspace: Path) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (workspace / candidate).resolve()


def verify_sealed_permission(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    protocol_sha256: str,
) -> dict[str, str] | None:
    """Require the final immutable lock before opening any formal-test split."""

    if args.split != "formal_test":
        if args.comparison_lock is not None or args.comparison_lock_sha256 is not None:
            raise ValueError("Development feature extraction must not receive a sealed lock")
        if protocol.get("sealed_test_allowed") is not False:
            raise PermissionError("Development protocol unexpectedly allows sealed test")
        return None
    if args.comparison_lock is None or args.comparison_lock_sha256 is None:
        raise PermissionError("formal-test extraction requires the final comparison lock")
    lock_path = args.comparison_lock.expanduser().resolve()
    lock_sha256 = require_file_sha256(
        lock_path,
        args.comparison_lock_sha256,
        label="Stage 1 comparison lock",
    )
    lock = load_json(lock_path)
    if lock.get("status") != "frozen-sealed-test-authorized" or not lock.get(
        "sealed_test_allowed"
    ):
        raise PermissionError("Stage 1 comparison lock does not authorize sealed test")
    if lock.get("track_v_protocol_sha256") != protocol_sha256:
        raise RuntimeError("comparison lock and Track V protocol hashes differ")
    expected_code = lock.get("code_sha256", {}).get("feature_extractor")
    require_file_sha256(Path(__file__), str(expected_code), label="sealed feature extractor")
    return {"path": str(lock_path), "sha256": lock_sha256}


def build_bigearthnet_dataset(
    data_config: dict[str, Any],
    modality: str,
    split: str,
    workspace: Path,
) -> tuple[RegisteredProbeDataset, dict[str, Any]]:
    manifest_path = resolve_from_workspace(str(data_config["manifest"]), workspace)
    labels_path = resolve_from_workspace(str(data_config["labels"]), workspace)
    manifest_sha256 = require_file_sha256(
        manifest_path,
        str(data_config["manifest_sha256"]),
        label="BigEarthNet Track V manifest",
    )
    labels_sha256 = require_file_sha256(
        labels_path,
        str(data_config["labels_sha256"]),
        label="BigEarthNet Track V labels",
    )
    source_split = {"train": "train", "development": "val", "formal_test": "test"}[split]
    source = BigEarthNetMSIPatchDataset(
        manifest_path,
        source_split,
        include_derived_rgb=modality == "rgb",
        label_index_path=labels_path,
    )
    manifest = load_json(manifest_path)
    split_ids = {
        name: [str(record["patch_id"]) for record in manifest["patches"] if record["split"] == name]
        for name in ("train", "val", "test")
    }
    flattened = [sample_id for values in split_ids.values() for sample_id in values]
    if len(flattened) != len(set(flattened)):
        raise RuntimeError("BigEarthNet Track V manifest has cross-split overlap")
    data_root = Path(manifest["data_root"]).expanduser().resolve()
    extracted_sealed = sum((data_root / sample_id).is_dir() for sample_id in split_ids["test"])
    if split != "formal_test" and extracted_sealed:
        raise PermissionError(f"found {extracted_sealed} extracted sealed BigEarthNet patches")
    if split == "formal_test" and extracted_sealed != len(split_ids["test"]):
        raise RuntimeError("sealed BigEarthNet extraction is incomplete")
    dataset = RegisteredProbeDataset(source, modality, list(range(len(source))))
    return dataset, {
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "labels_path": str(labels_path),
        "labels_sha256": labels_sha256,
        "registered_split_counts": {name: len(values) for name, values in split_ids.items()},
        "extracted_sealed_directory_count": extracted_sealed,
        "excluded_unlabeled_patch_count": 0,
    }


def build_hsi_dataset(
    data_config: dict[str, Any],
    modality: str,
    split: str,
    workspace: Path,
) -> tuple[RegisteredProbeDataset, dict[str, Any]]:
    if modality != "hsi":
        raise ValueError("external HSI probe datasets support only HSI")
    manifest_path = resolve_from_workspace(str(data_config["manifest"]), workspace)
    manifest_sha256 = require_file_sha256(
        manifest_path,
        str(data_config["manifest_sha256"]),
        label="external HSI Track V manifest",
    )
    manifest = load_json(manifest_path)
    source = ExternalHSISpatialDataset(str(manifest_path), split)
    records = manifest["splits"][split]
    included_indices = []
    majority_targets: dict[str, torch.Tensor] = {}
    for index, record in enumerate(records):
        majority = majority_patch_label(record["label_histogram"])
        if majority is None:
            continue
        included_indices.append(index)
        majority_targets[str(record["sample_id"])] = torch.tensor(majority - 1, dtype=torch.long)

    class TargetAttachedHSIDataset(Dataset[Any]):
        """Attach majority labels without changing the audited HSI image loader."""

        def __len__(self) -> int:
            return len(source)

        def __getitem__(self, index: int) -> Any:
            sample = source[index]
            sample.target = majority_targets.get(sample.sample_id)
            return sample

    dataset = RegisteredProbeDataset(TargetAttachedHSIDataset(), modality, included_indices)
    expected_labeled = int(data_config["labeled_counts"][split])
    if len(dataset) != expected_labeled:
        raise RuntimeError(
            f"HSI labeled-patch count changed: observed={len(dataset)} expected={expected_labeled}"
        )
    source_audit = {}
    for name, record in manifest["sources"].items():
        source_path = Path(record["path"]).expanduser().resolve()
        source_audit[name] = {
            "path": str(source_path),
            "sha256": require_file_sha256(
                source_path,
                str(record["sha256"]),
                label=f"external HSI {name}",
            ),
        }
    return dataset, {
        "manifest_path": str(manifest_path),
        "manifest_sha256": manifest_sha256,
        "registered_split_counts": {
            name: len(values) for name, values in manifest["splits"].items()
        },
        "labeled_sample_count": len(dataset),
        "excluded_unlabeled_patch_count": len(records) - len(dataset),
        "target_definition": "majority labeled pixel; exact ties use lowest one-based class ID",
        "sources": source_audit,
    }


def main() -> None:
    args = parse_args()
    if args.workers < 0 or args.torch_threads <= 0:
        raise ValueError("worker and torch-thread settings are invalid")
    torch.set_num_threads(args.torch_threads)
    workspace = args.workspace.expanduser().resolve()
    project = workspace / "AgriMoE"
    protocol_path = (
        args.protocol.expanduser().resolve()
        if args.protocol.is_absolute()
        else (project / args.protocol).resolve()
    )
    protocol_sha256 = require_file_sha256(
        protocol_path,
        args.protocol_sha256,
        label="Track V linear-probe protocol",
    )
    protocol = load_json(protocol_path)
    sealed_lock = verify_sealed_permission(args, protocol, protocol_sha256)
    task = [args.dataset, args.modality, args.model]
    if task not in protocol["task_groups"]:
        raise ValueError(f"unregistered Track V feature group: {task}")
    code_paths = {
        "feature_extractor": Path(__file__).resolve(),
        "encoder_builder": project / "scripts/train_track_a_common_decoder.py",
        "probe_metrics": project / "agrimoe/evaluation/linear_probe.py",
    }
    code_audit = {
        name: {
            "path": str(path),
            "sha256": require_file_sha256(
                path,
                str(protocol["code_sha256"][name]),
                label=f"Track V {name}",
            ),
        }
        for name, path in code_paths.items()
    }
    registry_path = resolve_from_workspace(str(protocol["model_registry"]), workspace)
    registry_sha256 = require_file_sha256(
        registry_path,
        str(protocol["model_registry_sha256"]),
        label="Track V model registry",
    )
    registry = load_json(registry_path)
    data_config = protocol["data"][args.dataset]
    if args.dataset == "bigearthnet":
        dataset, data_audit = build_bigearthnet_dataset(
            data_config, args.modality, args.split, workspace
        )
    else:
        dataset, data_audit = build_hsi_dataset(
            data_config, args.modality, args.split, workspace
        )
    expected_count = int(data_config["probe_counts"][args.split])
    if len(dataset) != expected_count:
        raise RuntimeError(
            f"Track V probe count changed: observed={len(dataset)} expected={expected_count}"
        )

    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable")
    encoder, weight_paths = build_encoder(args.model, registry, workspace)
    encoder = encoder.to(device).eval()
    encoder.assert_frozen()
    batch_size = int(protocol["feature_extraction"]["batch_size"][args.modality])
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate_probe_examples,
    )
    amp_dtype = torch.bfloat16
    features = []
    targets = []
    sample_ids: list[str] = []
    with torch.inference_mode():
        for batch_index, batch in enumerate(loader):
            batch = batch.to(device, non_blocking=device.type == "cuda")
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype,
                enabled=device.type == "cuda",
            ):
                encoded = encoder(
                    batch.reconstruction.images,
                    modality=args.modality,
                    wavelengths=batch.reconstruction.wavelengths,
                )
            pooled = encoded.get("pooled")
            if not isinstance(pooled, torch.Tensor) or pooled.ndim != 2:
                raise TypeError("Track V encoder did not return pooled features [N, D]")
            features.append(pooled.float().cpu())
            targets.append(batch.targets.cpu())
            sample_ids.extend(batch.reconstruction.sample_ids)
            if (batch_index + 1) % int(protocol["feature_extraction"]["log_every_batches"]) == 0:
                print(
                    f"{args.model}/{args.modality}/{args.split} "
                    f"batch={batch_index + 1}/{len(loader)}",
                    flush=True,
                )
    feature_tensor = torch.cat(features)
    target_tensor = torch.cat(targets)
    if len(sample_ids) != len(dataset) or feature_tensor.shape[0] != len(dataset):
        raise RuntimeError("Track V feature extractor did not preserve every registered sample")
    if not torch.isfinite(feature_tensor).all():
        raise RuntimeError("Track V frozen features contain NaN or Inf")
    id_sha256 = ordered_ids_sha256(sample_ids)
    output_dir = args.output_dir.expanduser().resolve()
    report = {
        "schema_version": 1,
        "scope": "Stage 1 Track V frozen feature cache",
        "evidence_level": "A-sealed" if args.split == "formal_test" else "B-development",
        "formal_result": args.split == "formal_test",
        "dataset": args.dataset,
        "modality": args.modality,
        "model_code": args.model,
        "model_id": encoder.model_id,
        "split": args.split,
        "sample_count": len(sample_ids),
        "feature_dim": int(feature_tensor.shape[1]),
        "ordered_sample_ids_sha256": id_sha256,
        "protocol_path": str(protocol_path),
        "protocol_sha256": protocol_sha256,
        "model_registry": {"path": str(registry_path), "sha256": registry_sha256},
        "weights": [
            {"path": str(path), "sha256": file_sha256(path)} for path in weight_paths
        ],
        "code_audit": code_audit,
        "data_audit": data_audit,
        "sealed_lock": sealed_lock,
        "sealed_test_forward_count": len(sample_ids) if args.split == "formal_test" else 0,
    }
    with LockedOutputDirectory(output_dir) as temporary:
        cache_path = temporary / "features.pt"
        torch.save(
            {
                "schema_version": 1,
                "dataset": args.dataset,
                "modality": args.modality,
                "model_code": args.model,
                "model_id": encoder.model_id,
                "split": args.split,
                "sample_ids": sample_ids,
                "ordered_sample_ids_sha256": id_sha256,
                "features": feature_tensor,
                "targets": target_tensor,
            },
            cache_path,
        )
        report_path = temporary / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {
                    "features.pt": file_sha256(cache_path),
                    "report.json": file_sha256(report_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
