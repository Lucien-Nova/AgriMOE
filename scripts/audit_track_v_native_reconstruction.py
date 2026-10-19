#!/usr/bin/env python3
"""Audit whether each Track V release contains usable native decoder weights."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256

PROJECT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--registry-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--workspace", type=Path, default=PROJECT.parent)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def checkpoint_keys(path: Path) -> tuple[set[str], str]:
    """Read only checkpoint key names while retaining the exact container type."""

    if path.suffix == ".safetensors":
        from safetensors import safe_open

        with safe_open(path, framework="pt", device="cpu") as stream:
            return set(stream.keys()), "safetensors-root"
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
    if not isinstance(checkpoint, dict):
        raise TypeError(f"checkpoint is not a dictionary: {path}")
    for container in ("model", "state_dict", "module"):
        state = checkpoint.get(container)
        if isinstance(state, dict):
            return {str(key) for key in state}, container
    return {str(key) for key in checkpoint}, "root"


def registered_weight_records(entry: dict[str, Any]) -> list[dict[str, str]]:
    weights = entry["weights"]
    return weights if isinstance(weights, list) else [weights]


def main() -> None:
    args = parse_args()
    workspace = args.workspace.expanduser().resolve()
    registry_path = (
        args.registry.expanduser().resolve()
        if args.registry.is_absolute()
        else (PROJECT / args.registry).resolve()
    )
    registry_sha256 = require_file_sha256(
        registry_path,
        args.registry_sha256,
        label="Track V model registry",
    )
    registry = load_json(registry_path)
    decoder_rules = {
        "V0": {"prefixes": ("decoder_",), "minimum": 1},
        "V1": {"prefixes": ("decoder.", "encoder.mask_token"), "minimum": 3},
        "V2": {"prefixes": ("decoder_", "decoder."), "minimum": 1},
        "V3": {"prefixes": ("decoder_", "mask_token"), "minimum": 10},
        "V4": {"prefixes": ("decoder_", "mask_token"), "minimum": 10},
        "V5": {"prefixes": ("decoder_", "mask_token"), "minimum": 10},
        "V7": {"prefixes": ("reconstruction_decoder.",), "minimum": 10},
    }
    native_tasks = {
        "V0": [],
        "V1": ["bigearthnet/rgb"],
        "V2": [],
        "V3": ["bigearthnet/msi-10-band-native"],
        "V4": ["bigearthnet/msi-12-band-native"],
        "V5": ["salinas/hsi-100-band-spatial-mae", "indian_pines/hsi-100-band-spatial-mae"],
        "V7": ["bigearthnet/rgb", "bigearthnet/msi"],
    }
    records = {}
    for model_code, rule in decoder_rules.items():
        entry = registry["models"][model_code]
        weight_audits = []
        combined_keys: set[str] = set()
        for weight in registered_weight_records(entry):
            path = (workspace / weight["path"]).resolve()
            observed_sha256 = require_file_sha256(
                path,
                str(weight["sha256"]),
                label=f"{model_code} native-reconstruction weight",
            )
            keys, container = checkpoint_keys(path)
            combined_keys.update(keys)
            weight_audits.append(
                {
                    "path": str(path),
                    "sha256": observed_sha256,
                    "container": container,
                    "state_key_count": len(keys),
                }
            )
        matching = sorted(
            key for key in combined_keys if key.startswith(tuple(rule["prefixes"]))
        )
        decoder_available = len(matching) >= int(rule["minimum"])
        tasks = native_tasks[model_code] if decoder_available else []
        status = "READY_NATIVE_DEVELOPMENT" if tasks else "UNAVAILABLE_PUBLIC_NATIVE_DECODER"
        limitation = None
        if model_code == "V0" and not decoder_available:
            limitation = "uploaded official MAE checkpoint is encoder-only"
        elif model_code == "V2" and not decoder_available:
            limitation = "uploaded DOFA checkpoint contains encoder and mask token but no decoder"
        elif model_code == "V5" and decoder_available:
            limitation = (
                "public release has separate Spatial-MAE/Spectral-MAE decoders and no pretrained "
                "HyperSIGMA fusion decoder; native reference uses Spatial-MAE at 100 bands"
            )
        elif model_code == "V7" and decoder_available:
            limitation = "HSI head is LongKou-specific and AVIRIS wavelength gate remains closed"
        records[model_code] = {
            "model_id": entry["model_id"],
            "status": status,
            "decoder_key_count": len(matching),
            "decoder_key_examples": matching[:10],
            "eligible_native_tasks": tasks,
            "limitation": limitation,
            "weights": weight_audits,
        }
    ready = [
        model_code
        for model_code, record in records.items()
        if record["eligible_native_tasks"]
    ]
    unavailable = [model_code for model_code in records if model_code not in ready]
    report = {
        "schema_version": 1,
        "scope": "Stage 1 Track V native-reconstruction checkpoint qualification",
        "registry": {"path": str(registry_path), "sha256": registry_sha256},
        "rule": (
            "READY requires registered public weights to contain the model's released decoder "
            "parameters; an added Common Decoder never qualifies as native"
        ),
        "ready_models": ready,
        "unavailable_models": unavailable,
        "records": records,
        "sealed_test_forward_count": 0,
    }
    output_dir = args.output_dir.expanduser().resolve()
    with LockedOutputDirectory(output_dir) as temporary:
        report_path = temporary / "report.json"
        report_path.write_text(
            json.dumps(report, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {"report.json": file_sha256(report_path)},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
