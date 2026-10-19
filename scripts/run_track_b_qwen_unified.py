#!/usr/bin/env python3
"""Train or Calibration-evaluate the frozen Qwen unified Track B tuning seed."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from agrimoe.data.track_b import load_track_b_manifest
from agrimoe.evaluation.formal_runner import from_track_b_sample, run_calibration
from agrimoe.models.formal_vlm import Qwen25VLFormalAdapter
from agrimoe.trainers.track_b_runner import (
    audit_qwen_answer_tokens,
    load_qwen_unified_track_b_model,
    smoke_qwen_unified_track_b,
    train_qwen_unified_track_b,
)

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def checked_json(entry: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    path = resolve(str(entry["path"]))
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"frozen Track B artifact drifted: {path}")
    return path, json.loads(path.read_text())


def checked_file(entry: dict[str, Any]) -> Path:
    path = resolve(str(entry["path"]))
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"frozen Track B implementation drifted: {path}")
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument(
        "--mode", choices=("smoke", "train", "calibration"), required=True
    )
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--adapter", type=Path)
    return parser.parse_args()


def verify_model_identity(config: dict[str, Any]) -> Path:
    model = config["model"]
    model_root = resolve(model["path"])
    _, identity = checked_json(model["identity_manifest"])
    if Path(identity["root"]).resolve() != model_root:
        raise ValueError("Qwen model identity manifest resolves to a different root")
    for name, entry in identity["files"].items():
        path = model_root / name
        if file_sha256(path) != entry["sha256"] or path.stat().st_size != int(
            entry["bytes"]
        ):
            raise ValueError(f"Qwen model file identity drifted: {path}")
    return model_root


def verify_implementation(config: dict[str, Any]) -> None:
    for entry in config["implementation"].values():
        checked_file(entry)
    smoke_entry = config["engineering_smoke"]
    _, smoke = checked_json(smoke_entry)
    if smoke.get("status") != "PASS" or smoke.get("sealed_test_forward_count") != 0:
        raise ValueError("Qwen unified Track B engineering smoke is not qualified")


def load_contract(config: dict[str, Any]) -> dict[str, Any]:
    _, prelock = checked_json(config["prelock"])
    if prelock["authorization"]["sealed_test_forward_allowed"] is not False:
        raise PermissionError("Track B tuning runner refuses a Test-authorizing prelock")
    _, contract = checked_json(config["data_contract"])
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("Track B data contract is not frozen")
    return contract


def load_partition(
    entries: list[dict[str, Any]], *, limit: int | None = None
) -> dict[str, list[Any]]:
    samples = {}
    for entry in entries:
        path = resolve(entry["path"])
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"Track B manifest drifted: {path}")
        values = load_track_b_manifest(path, dataset=entry["dataset"], limit=limit)
        if limit is None and len(values) != int(entry["records"]):
            raise ValueError(f"Track B manifest count drifted: {path}")
        samples[entry["dataset"]] = values
    return samples


def train(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    model_root: Path,
) -> dict[str, Any]:
    if args.adapter is not None and not args.adapter.is_dir():
        raise FileNotFoundError(args.adapter)
    training = config["training"]
    frozen = contract["training"]
    optimizer = frozen["common_optimizer"]
    if int(training["effective_batch_size"]) != int(
        training["per_device_batch_size"]
    ) * int(training["gradient_accumulation_steps"]):
        raise ValueError("Qwen Track B effective batch size drifted")
    if int(training["effective_batch_size"]) != int(
        frozen["optimizer_budget"]["effective_batch_size"]
    ):
        raise ValueError("Qwen Track B batch size differs from the common contract")
    if int(training["max_length"]) != int(
        frozen["sequence_policy"]["maximum_total_tokens"]
    ):
        raise ValueError("Qwen Track B total-token cap differs from the common contract")
    if int(training["max_answer_tokens"]) != int(
        frozen["sequence_policy"]["maximum_answer_tokens"]
    ):
        raise ValueError("Qwen Track B answer-token cap differs from the common contract")
    samples = load_partition(frozen["manifests"])
    model, processor = load_qwen_unified_track_b_model(
        model_root,
        lora_rank=int(training["lora_rank"]),
        lora_alpha=int(training["lora_alpha"]),
        adapter_path=args.adapter,
        min_pixels=int(config["model"]["min_pixels"]),
        max_pixels=int(config["model"]["max_pixels"]),
    )
    sequence_audit = audit_qwen_answer_tokens(
        processor,
        samples,
        maximum_answer_tokens=int(training["max_answer_tokens"]),
    )
    return train_qwen_unified_track_b(
        model,
        processor,
        samples,
        output_dir=args.output_dir,
        seed=int(config["seed"]),
        epochs=int(frozen["epochs"]),
        batch_size=int(training["per_device_batch_size"]),
        accumulation_steps=int(training["gradient_accumulation_steps"]),
        max_length=int(training["max_length"]),
        max_answer_tokens=int(training["max_answer_tokens"]),
        updates_per_epoch=int(frozen["optimizer_budget"]["updates_per_epoch"]),
        total_updates=int(frozen["optimizer_budget"]["total_updates"]),
        warmup_updates=int(optimizer["warmup_updates"]),
        warmup_bridge_learning_rate=float(optimizer["warmup_bridge_learning_rate"]),
        adaptation_learning_rate=float(optimizer["bridge_learning_rate"]),
        weight_decay=float(optimizer["weight_decay"]),
        max_grad_norm=float(optimizer["max_grad_norm"]),
        checkpoint_interval_updates=int(training["checkpoint_interval_updates"]),
        sequence_audit=sequence_audit,
        resume_adapter=args.adapter,
    )


def calibration(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    model_root: Path,
) -> dict[str, Any]:
    if args.adapter is None or not args.adapter.is_dir():
        raise FileNotFoundError("Calibration requires one immutable adapter directory")
    groups = load_partition(contract["calibration"]["manifests"])
    samples = [
        from_track_b_sample(sample, split="calibration")
        for dataset in sorted(groups)
        for sample in groups[dataset]
    ]
    adapter = Qwen25VLFormalAdapter(
        model_root,
        adapter_path=args.adapter,
        min_pixels=int(config["model"]["min_pixels"]),
        max_pixels=int(config["model"]["max_pixels"]),
    )
    return run_calibration(
        adapter,
        samples,
        output_dir=args.output_dir,
        bertscore_model=resolve(
            "../models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
        ),
        nltk_data_root=resolve("../models/baselines/runtime_dependencies/nltk_data"),
        metadata={
            "track": "B",
            "seed": int(config["seed"]),
            "checkpoint": str(args.adapter.resolve()),
            "checkpoint_adapter_sha256": file_sha256(
                args.adapter / "adapter_model.safetensors"
            ),
            "sealed_test_used": False,
        },
    )


def smoke(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    model_root: Path,
) -> dict[str, Any]:
    if args.adapter is not None:
        raise ValueError("engineering smoke starts from the registered base model")
    training = config["training"]
    optimizer = contract["training"]["common_optimizer"]
    train_groups = load_partition(contract["training"]["manifests"], limit=16)
    model, processor = load_qwen_unified_track_b_model(
        model_root,
        lora_rank=int(training["lora_rank"]),
        lora_alpha=int(training["lora_alpha"]),
        min_pixels=int(config["model"]["min_pixels"]),
        max_pixels=int(config["model"]["max_pixels"]),
    )
    training_report = smoke_qwen_unified_track_b(
        model,
        processor,
        train_groups,
        output_dir=args.output_dir,
        seed=int(config["seed"]),
        batch_size=int(training["per_device_batch_size"]),
        max_length=int(training["max_length"]),
        max_answer_tokens=int(training["max_answer_tokens"]),
        weight_decay=float(optimizer["weight_decay"]),
        max_grad_norm=float(optimizer["max_grad_norm"]),
    )
    checkpoint = Path(training_report["checkpoint"])
    del model, processor
    gc.collect()
    import torch

    torch.cuda.empty_cache()
    calibration_groups = load_partition(contract["calibration"]["manifests"], limit=1)
    samples = [
        from_track_b_sample(sample, split="calibration")
        for dataset in sorted(calibration_groups)
        for sample in calibration_groups[dataset]
    ]
    adapter = Qwen25VLFormalAdapter(
        model_root,
        adapter_path=checkpoint,
        min_pixels=int(config["model"]["min_pixels"]),
        max_pixels=int(config["model"]["max_pixels"]),
    )
    inference_report = run_calibration(
        adapter,
        samples,
        output_dir=args.output_dir / "calibration_smoke",
        bertscore_model=resolve(
            "../models/baselines/runtime_dependencies/google-bert--bert-base-uncased"
        ),
        nltk_data_root=resolve("../models/baselines/runtime_dependencies/nltk_data"),
        metadata={
            "engineering_smoke": True,
            "eligible_for_formal_result": False,
            "sealed_test_used": False,
        },
    )
    report = {
        "schema_version": 1,
        "status": "PASS",
        "scope": "Qwen unified Track B train-and-Calibration engineering smoke",
        "training": training_report,
        "calibration": {
            "sample_count": inference_report["sample_count"],
            "metrics": inference_report["metrics"],
        },
        "sealed_test_forward_count": 0,
        "eligible_for_formal_result": False,
    }
    (args.output_dir / "smoke_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    return report


def main() -> None:
    args = parse_args()
    if file_sha256(args.config) != args.config_sha256:
        raise ValueError("Qwen unified Track B config SHA-256 mismatch")
    config = json.loads(args.config.read_text())
    if config.get("state") != "FROZEN_TUNING_SEED_TEST_SEALED":
        raise PermissionError("config does not authorize frozen single-seed tuning")
    if config.get("sealed_test_allowed") is not False:
        raise PermissionError("Qwen unified Track B runner refuses sealed Test")
    contract = load_contract(config)
    model_root = verify_model_identity(config)
    verify_implementation(config)
    if args.mode == "smoke":
        result = smoke(args, config, contract, model_root)
    elif args.mode == "train":
        result = train(args, config, contract, model_root)
    else:
        result = calibration(args, config, contract, model_root)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
