#!/usr/bin/env python3
"""Train or Calibration-evaluate the frozen LLaVA unified Track B tuning seed."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
from typing import Any

from agrimoe.data.track_b import load_track_b_manifest
from agrimoe.evaluation.formal_runner import from_track_b_sample, run_calibration
from agrimoe.models.formal_vlm.llava import Llava15FormalAdapter
from agrimoe.trainers.track_b_llava import (
    LlavaTrackBSequenceBuilder,
    audit_llava_sequences,
    load_llava_unified_track_b_model,
    smoke_llava_unified_track_b,
    train_llava_unified_track_b,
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
        raise ValueError(f"frozen LLaVA Track B artifact drifted: {path}")
    return path, json.loads(path.read_text())


def checked_file(entry: dict[str, Any]) -> Path:
    path = resolve(str(entry["path"]))
    if file_sha256(path) != entry["sha256"]:
        raise ValueError(f"frozen LLaVA Track B implementation drifted: {path}")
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


def verify_files(root: Path, files: dict[str, Any], *, label: str) -> None:
    for name, entry in files.items():
        path = root / name
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != int(entry["bytes"]):
            raise ValueError(f"{label} file size drifted: {path}")
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"{label} file identity drifted: {path}")


def verify_model_identity(config: dict[str, Any]) -> tuple[Path, Path, Path]:
    model_entry = config["model"]
    _, identity = checked_json(model_entry["identity_manifest"])
    model_root = resolve(model_entry["path"])
    vision_root = resolve(model_entry["vision_tower_path"])
    source_root = resolve(model_entry["source_root"])
    expected_roots = (
        Path(identity["model_root"]).resolve(),
        Path(identity["vision_tower"]["root"]).resolve(),
        Path(identity["source"]["root"]).resolve(),
    )
    if (model_root, vision_root, source_root) != expected_roots:
        raise ValueError("LLaVA identity manifest resolves to different roots")
    verify_files(model_root, identity["model_files"], label="LLaVA model")
    verify_files(
        vision_root, identity["vision_tower"]["files"], label="CLIP vision tower"
    )
    verify_files(source_root, identity["source"]["files"], label="LLaVA source")
    return model_root, source_root, vision_root


def verify_implementation(config: dict[str, Any]) -> None:
    for entry in config["implementation"].values():
        checked_file(entry)
    _, smoke = checked_json(config["engineering_smoke"])
    if smoke.get("status") != "PASS" or smoke.get("sealed_test_forward_count") != 0:
        raise ValueError("LLaVA unified Track B engineering smoke is not qualified")
    if smoke.get("adapter_key_audit", {}).get("vision_tower_lora") != 0:
        raise ValueError("LLaVA smoke contains forbidden vision-tower LoRA parameters")
    for path_key, sha_key in (
        ("training_report", "training_report_sha256"),
        (
            "adapter_reload_calibration_report",
            "adapter_reload_calibration_report_sha256",
        ),
        ("native_wrapper_probe_report", "native_wrapper_probe_report_sha256"),
    ):
        evidence = resolve(smoke[path_key])
        if file_sha256(evidence) != smoke[sha_key]:
            raise ValueError(f"LLaVA engineering-smoke evidence drifted: {evidence}")


def load_contract(config: dict[str, Any]) -> dict[str, Any]:
    _, prelock = checked_json(config["prelock"])
    if prelock["authorization"]["sealed_test_forward_allowed"] is not False:
        raise PermissionError("LLaVA runner refuses a Test-authorizing prelock")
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


def load_components(
    config: dict[str, Any],
    model_root: Path,
    source_root: Path,
    vision_root: Path,
    *,
    adapter: Path | None,
) -> Any:
    training = config["training"]
    return load_llava_unified_track_b_model(
        model_root,
        source_root=source_root,
        vision_tower_path=vision_root,
        lora_rank=int(training["lora_rank"]),
        lora_alpha=int(training["lora_alpha"]),
        adapter_path=adapter,
    )


def sequence_state(
    components: Any,
    groups: dict[str, list[Any]],
    training: dict[str, Any],
) -> tuple[dict[str, dict[str, int | float]], dict[str, str]]:
    builder = LlavaTrackBSequenceBuilder(
        components,
        max_length=int(training["max_length"]),
        max_answer_tokens=int(training["max_answer_tokens"]),
    )
    return audit_llava_sequences(builder, groups)


def train(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    model_root: Path,
    source_root: Path,
    vision_root: Path,
) -> dict[str, Any]:
    if args.adapter is not None and not args.adapter.is_dir():
        raise FileNotFoundError(args.adapter)
    training = config["training"]
    frozen = contract["training"]
    optimizer = frozen["common_optimizer"]
    if int(training["effective_batch_size"]) != int(
        training["per_device_batch_size"]
    ) * int(training["gradient_accumulation_steps"]):
        raise ValueError("LLaVA effective batch size drifted")
    if int(training["effective_batch_size"]) != int(
        frozen["optimizer_budget"]["effective_batch_size"]
    ):
        raise ValueError("LLaVA batch size differs from the common contract")
    if int(training["max_length"]) != int(
        frozen["sequence_policy"]["maximum_total_tokens"]
    ):
        raise ValueError("LLaVA token cap differs from the common contract")
    if int(training["max_answer_tokens"]) != int(
        frozen["sequence_policy"]["maximum_answer_tokens"]
    ):
        raise ValueError("LLaVA answer cap differs from the common contract")
    groups = load_partition(frozen["manifests"])
    components = load_components(
        config,
        model_root,
        source_root,
        vision_root,
        adapter=args.adapter,
    )
    audit, fitted_answers = sequence_state(components, groups, training)
    return train_llava_unified_track_b(
        components,
        groups,
        fitted_answers,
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
        sequence_audit=audit,
        resume_adapter=args.adapter,
    )


def calibration(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    model_root: Path,
    source_root: Path,
    vision_root: Path,
) -> dict[str, Any]:
    if args.adapter is None or not args.adapter.is_dir():
        raise FileNotFoundError("Calibration requires one immutable adapter directory")
    groups = load_partition(contract["calibration"]["manifests"])
    samples = [
        from_track_b_sample(sample, split="calibration")
        for dataset in sorted(groups)
        for sample in groups[dataset]
    ]
    adapter = Llava15FormalAdapter(
        model_root,
        source_root=source_root,
        vision_tower_path=vision_root,
        adapter_path=args.adapter,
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
            "native_multi_image": False,
            "sealed_test_used": False,
        },
    )


def smoke(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    model_root: Path,
    source_root: Path,
    vision_root: Path,
) -> dict[str, Any]:
    if args.adapter is not None:
        raise ValueError("engineering smoke starts from the registered base model")
    training = config["training"]
    optimizer = contract["training"]["common_optimizer"]
    groups = load_partition(contract["training"]["manifests"], limit=8)
    components = load_components(
        config, model_root, source_root, vision_root, adapter=None
    )
    audit, fitted_answers = sequence_state(components, groups, training)
    report = smoke_llava_unified_track_b(
        components,
        groups,
        fitted_answers,
        output_dir=args.output_dir,
        seed=int(config["seed"]),
        batch_size=min(int(training["per_device_batch_size"]), 2),
        max_length=int(training["max_length"]),
        max_answer_tokens=int(training["max_answer_tokens"]),
        weight_decay=float(optimizer["weight_decay"]),
        max_grad_norm=float(optimizer["max_grad_norm"]),
    )
    report["sequence_audit"] = audit
    (args.output_dir / "training_smoke_report.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    del components
    gc.collect()
    return report


def main() -> None:
    args = parse_args()
    if file_sha256(args.config) != args.config_sha256:
        raise ValueError("LLaVA unified Track B config SHA-256 mismatch")
    config = json.loads(args.config.read_text())
    if config.get("state") != "FROZEN_TUNING_SEED_TEST_SEALED":
        raise PermissionError("config does not authorize frozen single-seed tuning")
    if config.get("sealed_test_allowed") is not False:
        raise PermissionError("LLaVA unified Track B runner refuses sealed Test")
    contract = load_contract(config)
    model_root, source_root, vision_root = verify_model_identity(config)
    verify_implementation(config)
    if args.mode == "smoke":
        result = smoke(
            args, config, contract, model_root, source_root, vision_root
        )
    elif args.mode == "train":
        result = train(
            args, config, contract, model_root, source_root, vision_root
        )
    else:
        result = calibration(
            args, config, contract, model_root, source_root, vision_root
        )
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
