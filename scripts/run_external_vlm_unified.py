#!/usr/bin/env python3
"""Run one protocol-registered external VLM smoke, training, Calibration, or selection."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from agrimoe.data.track_b import load_track_b_manifest
from agrimoe.evaluation.formal_runner import from_track_b_sample, run_calibration
from agrimoe.models.formal_vlm.domain_llava import (
    DomainLlavaFormalAdapter,
    load_domain_llava_adaptation_components,
)
from agrimoe.models.formal_vlm.geochat import (
    GeoChatFormalAdapter,
    load_geochat_adaptation_components,
)
from agrimoe.models.formal_vlm.llava import Llava15FormalAdapter
from agrimoe.models.formal_vlm.qwen import Qwen25VLFormalAdapter
from agrimoe.trainers.external_upper import (
    smoke_llava_upper_continuation,
    smoke_qwen_upper_continuation,
    train_llava_upper_continuation,
    train_qwen_upper_continuation,
)
from agrimoe.trainers.track_b_llava import (
    LlavaTrackBSequenceBuilder,
    audit_llava_sequences,
    load_llava_unified_track_b_model,
    smoke_llava_unified_track_b,
    train_llava_unified_track_b,
)
from agrimoe.trainers.track_b_runner import (
    audit_qwen_answer_tokens,
    load_qwen_unified_track_b_model,
)
from scripts.run_track_b_llava_unified import (
    verify_model_identity as verify_llava_identity,
)
from scripts.run_track_b_qwen_unified import (
    verify_model_identity as verify_qwen_identity,
)

ROOT = Path(__file__).resolve().parents[1]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve(path: str | Path) -> Path:
    candidate = Path(path)
    return candidate if candidate.is_absolute() else (ROOT / candidate).resolve()


def checked_json(entry: dict[str, Any]) -> tuple[Path, dict[str, Any]]:
    path = resolve(str(entry["path"]))
    if file_sha256(path) != str(entry["sha256"]):
        raise ValueError(f"registered external artifact drifted: {path}")
    return path, json.loads(path.read_text())


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument(
        "--mode", choices=("preflight", "smoke", "train", "calibration", "select"), required=True
    )
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--adapter", type=Path)
    return parser.parse_args()


def load_config(args: argparse.Namespace) -> dict[str, Any]:
    config_path = args.config.resolve()
    if file_sha256(config_path) != args.config_sha256:
        raise ValueError("external VLM config SHA-256 mismatch")
    config = json.loads(config_path.read_text())
    if config.get("sealed_test_allowed") is not False:
        raise PermissionError("external VLM runner refuses Test-authorizing configs")
    if config.get("experiment_role") not in {
        "compute_bounded_upper_bound",
        "track_b_extension_upper_bound",
        "track_c_target_adaptation_upper_bound",
    }:
        raise ValueError("external VLM experiment role is not registered")
    return config


def verify_prompt_contract(config: dict[str, Any]) -> None:
    _, contract = checked_json(config["prompt_contract"])
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("prompt contract is not frozen with Test sealed")
    implementation = resolve(contract["implementation"]["path"])
    if file_sha256(implementation) != contract["implementation"]["sha256"]:
        raise ValueError("shared task-specific prompt implementation drifted")
    required = {
        "choice",
        "multi_choice",
        "numeric",
        "numeric_range",
        "bbox",
        "short",
        "generation",
    }
    if set(contract.get("answer_modes", {})) != required:
        raise ValueError("prompt contract no longer covers all registered answer modes")


def verify_implementation(config: dict[str, Any]) -> None:
    """Pin the unified dispatcher and every model-family plugin before execution."""

    for entry in config.get("implementation", {}).values():
        path = resolve(entry["path"])
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"external VLM implementation drifted: {path}")
    continuation = config.get("continuation")
    if continuation:
        parent_state = resolve(continuation["parent_trainer_state"])
        if file_sha256(parent_state) != continuation["parent_trainer_state_sha256"]:
            raise ValueError("external continuation parent trainer state drifted")
        parent_adapter = resolve(continuation["parent_adapter"])
        adapter_file = parent_adapter / "adapter_model.safetensors"
        if file_sha256(adapter_file) != continuation["parent_adapter_sha256"]:
            raise ValueError("external continuation parent adapter drifted")


def load_contract(config: dict[str, Any]) -> dict[str, Any]:
    _, contract = checked_json(config["data_contract"])
    if contract.get("state") != "FROZEN_TEST_SEALED":
        raise PermissionError("external training data contract is not frozen")
    return contract


def load_partition(
    entries: list[dict[str, Any]], *, limit: int | None = None
) -> dict[str, list[Any]]:
    groups = {}
    for entry in entries:
        path = resolve(entry["path"])
        if file_sha256(path) != entry["sha256"]:
            raise ValueError(f"external training manifest drifted: {path}")
        samples = load_track_b_manifest(path, dataset=entry["dataset"], limit=limit)
        if limit is None and len(samples) != int(entry["records"]):
            raise ValueError(f"external training manifest count drifted: {path}")
        groups[entry["dataset"]] = samples
    return groups


def verify_family_identity(config: dict[str, Any]) -> dict[str, Any] | None:
    family = config["model"]["family"]
    if family in {"qwen2_5_vl", "llava_1_5"}:
        _, parent_config = checked_json(config["parent_track_b_config"])
        if family == "qwen2_5_vl":
            model_root = verify_qwen_identity(parent_config)
            if model_root != resolve(config["model"]["path"]):
                raise ValueError("Qwen upper-bound model root differs from its parent")
        else:
            roots = verify_llava_identity(parent_config)
            expected = (
                resolve(config["model"]["path"]),
                resolve(config["model"]["source_root"]),
                resolve(config["model"]["vision_tower_path"]),
            )
            if roots != expected:
                raise ValueError("LLaVA upper-bound roots differ from their parent")
        return parent_config
    if family == "geochat_family":
        _, registry = checked_json(config["model_registry"])
        rows = [
            row for row in registry["models"] if row.get("model_id") == config["model"]["model_id"]
        ]
        if len(rows) != 1 or rows[0].get("status") != "READY_GPU_SMOKE_PASS":
            raise ValueError("GeoChat-family model is not qualified in the execution registry")
        if resolve(rows[0]["model_path"]) != resolve(config["model"]["path"]):
            raise ValueError("GeoChat-family model path differs from its registry")
        return None
    if family == "domain_llava":
        # Domain models do not share a single public registry layout. Pin every
        # identity-bearing file directly so a base or reproduction cannot drift.
        for artifact in config["model_identity"]["artifacts"]:
            path = resolve(artifact["path"])
            if file_sha256(path) != artifact["sha256"]:
                raise ValueError(f"domain LLaVA identity drifted: {path}")
        for key in ("path", "source_root", "vision_tower_path"):
            if not resolve(config["model"][key]).exists():
                raise FileNotFoundError(resolve(config["model"][key]))
        base_model_path = config["model"].get("base_model_path")
        if base_model_path and not resolve(base_model_path).is_dir():
            raise FileNotFoundError(resolve(base_model_path))
        return None
    raise ValueError(f"unsupported external model family: {family}")


def current_adapter(args: argparse.Namespace, config: dict[str, Any]) -> Path | None:
    if args.adapter is not None:
        return args.adapter.resolve()
    if args.output_dir is not None:
        state_path = args.output_dir / "trainer_state.json"
        if state_path.is_file():
            return resolve(json.loads(state_path.read_text())["last_checkpoint"])
    parent = config.get("continuation", {}).get("parent_adapter")
    return resolve(parent) if parent else None


def common_training_kwargs(config: dict[str, Any], contract: dict[str, Any]) -> dict[str, Any]:
    training = config["training"]
    optimizer = contract["training"]["common_optimizer"]
    effective = int(training["per_device_batch_size"]) * int(
        training["gradient_accumulation_steps"]
    )
    if effective != int(training["effective_batch_size"]):
        raise ValueError("external effective batch size is internally inconsistent")
    if effective != int(contract["training"]["optimizer_budget"]["effective_batch_size"]):
        raise ValueError("external effective batch differs from the common contract")
    return {
        "seed": int(config["seed"]),
        "batch_size": int(training["per_device_batch_size"]),
        "accumulation_steps": int(training["gradient_accumulation_steps"]),
        "max_length": int(training["max_length"]),
        "max_answer_tokens": int(training["max_answer_tokens"]),
        "updates_per_epoch": int(training["updates_per_epoch"]),
        "checkpoint_interval_updates": int(training["checkpoint_interval_updates"]),
        "weight_decay": float(optimizer["weight_decay"]),
        "max_grad_norm": float(optimizer["max_grad_norm"]),
    }


def run_smoke(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    parent_config: dict[str, Any] | None,
) -> dict[str, Any]:
    if args.output_dir is None:
        raise ValueError("smoke mode requires --output-dir")
    groups = load_partition(contract["training"]["manifests"], limit=16)
    family = config["model"]["family"]
    training = config["training"]
    adapter = current_adapter(args, config)
    if family == "qwen2_5_vl":
        assert parent_config is not None and adapter is not None
        model, processor = load_qwen_unified_track_b_model(
            resolve(config["model"]["path"]),
            lora_rank=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
            adapter_path=adapter,
            min_pixels=int(parent_config["model"]["min_pixels"]),
            max_pixels=int(parent_config["model"]["max_pixels"]),
        )
        return smoke_qwen_upper_continuation(
            model,
            processor,
            groups,
            output_dir=args.output_dir,
            parent_adapter=adapter,
            seed=int(config["seed"]),
            batch_size=int(training["per_device_batch_size"]),
            parent_updates=int(config["continuation"]["parent_updates"]),
            total_updates=int(training["total_updates"]),
            learning_rate=float(training["continuation_learning_rate"]),
            weight_decay=float(contract["training"]["common_optimizer"]["weight_decay"]),
            max_grad_norm=float(contract["training"]["common_optimizer"]["max_grad_norm"]),
            max_length=int(training["max_length"]),
            max_answer_tokens=int(training["max_answer_tokens"]),
        )
    if family == "llava_1_5":
        assert adapter is not None
        components = load_llava_unified_track_b_model(
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            lora_rank=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
            adapter_path=adapter,
        )
        builder = LlavaTrackBSequenceBuilder(
            components,
            max_length=int(training["max_length"]),
            max_answer_tokens=int(training["max_answer_tokens"]),
        )
        _, fitted = audit_llava_sequences(builder, groups)
        return smoke_llava_upper_continuation(
            components,
            groups,
            fitted,
            output_dir=args.output_dir,
            parent_adapter=adapter,
            seed=int(config["seed"]),
            batch_size=int(training["per_device_batch_size"]),
            parent_updates=int(config["continuation"]["parent_updates"]),
            total_updates=int(training["total_updates"]),
            learning_rate=float(training["continuation_learning_rate"]),
            weight_decay=float(contract["training"]["common_optimizer"]["weight_decay"]),
            max_grad_norm=float(contract["training"]["common_optimizer"]["max_grad_norm"]),
            max_length=int(training["max_length"]),
            max_answer_tokens=int(training["max_answer_tokens"]),
        )
    if family == "geochat_family":
        components = load_geochat_adaptation_components(
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            lora_rank=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
        )
    else:
        base_model_path = config["model"].get("base_model_path")
        components = load_domain_llava_adaptation_components(
            config["model"]["loader_kind"],
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            base_model_path=resolve(base_model_path) if base_model_path else None,
            lora_rank=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
        )
    builder = LlavaTrackBSequenceBuilder(
        components,
        max_length=int(training["max_length"]),
        max_answer_tokens=int(training["max_answer_tokens"]),
    )
    _, fitted = audit_llava_sequences(builder, groups)
    return smoke_llava_unified_track_b(
        components,
        groups,
        fitted,
        output_dir=args.output_dir,
        seed=int(config["seed"]),
        batch_size=int(training["per_device_batch_size"]),
        max_length=int(training["max_length"]),
        max_answer_tokens=int(training["max_answer_tokens"]),
        weight_decay=float(contract["training"]["common_optimizer"]["weight_decay"]),
        max_grad_norm=float(contract["training"]["common_optimizer"]["max_grad_norm"]),
    )


def run_train(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    parent_config: dict[str, Any] | None,
) -> dict[str, Any]:
    if args.output_dir is None:
        raise ValueError("train mode requires --output-dir")
    groups = load_partition(contract["training"]["manifests"])
    family = config["model"]["family"]
    training = config["training"]
    adapter = current_adapter(args, config)
    common = common_training_kwargs(config, contract)
    if family == "qwen2_5_vl":
        assert parent_config is not None and adapter is not None
        model, processor = load_qwen_unified_track_b_model(
            resolve(config["model"]["path"]),
            lora_rank=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
            adapter_path=adapter,
            min_pixels=int(parent_config["model"]["min_pixels"]),
            max_pixels=int(parent_config["model"]["max_pixels"]),
        )
        audit = audit_qwen_answer_tokens(
            processor, groups, maximum_answer_tokens=int(training["max_answer_tokens"])
        )
        return train_qwen_upper_continuation(
            model,
            processor,
            groups,
            output_dir=args.output_dir,
            parent_state_path=resolve(config["continuation"]["parent_trainer_state"]),
            parent_adapter=resolve(config["continuation"]["parent_adapter"]),
            recipe_id=config["recipe_id"],
            total_epochs=int(training["epochs"]),
            parent_epochs=int(config["continuation"]["parent_epochs"]),
            learning_rate=float(training["continuation_learning_rate"]),
            sequence_audit=audit,
            **common,
        )
    if family == "llava_1_5":
        assert adapter is not None
        components = load_llava_unified_track_b_model(
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            lora_rank=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
            adapter_path=adapter,
        )
        builder = LlavaTrackBSequenceBuilder(
            components,
            max_length=int(training["max_length"]),
            max_answer_tokens=int(training["max_answer_tokens"]),
        )
        audit, fitted = audit_llava_sequences(builder, groups)
        return train_llava_upper_continuation(
            components,
            groups,
            fitted,
            output_dir=args.output_dir,
            parent_state_path=resolve(config["continuation"]["parent_trainer_state"]),
            parent_adapter=resolve(config["continuation"]["parent_adapter"]),
            recipe_id=config["recipe_id"],
            total_epochs=int(training["epochs"]),
            parent_epochs=int(config["continuation"]["parent_epochs"]),
            learning_rate=float(training["continuation_learning_rate"]),
            sequence_audit=audit,
            **common,
        )
    if family == "geochat_family":
        components = load_geochat_adaptation_components(
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            lora_rank=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
            adapter_path=adapter,
        )
    else:
        base_model_path = config["model"].get("base_model_path")
        components = load_domain_llava_adaptation_components(
            config["model"]["loader_kind"],
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            base_model_path=resolve(base_model_path) if base_model_path else None,
            lora_rank=int(training["lora_rank"]),
            lora_alpha=int(training["lora_alpha"]),
            adapter_path=adapter,
        )
    builder = LlavaTrackBSequenceBuilder(
        components,
        max_length=int(training["max_length"]),
        max_answer_tokens=int(training["max_answer_tokens"]),
    )
    audit, fitted = audit_llava_sequences(builder, groups)
    optimizer = contract["training"]["common_optimizer"]
    return train_llava_unified_track_b(
        components,
        groups,
        fitted,
        output_dir=args.output_dir,
        seed=int(config["seed"]),
        epochs=int(training["epochs"]),
        batch_size=int(training["per_device_batch_size"]),
        accumulation_steps=int(training["gradient_accumulation_steps"]),
        max_length=int(training["max_length"]),
        max_answer_tokens=int(training["max_answer_tokens"]),
        updates_per_epoch=int(training["updates_per_epoch"]),
        total_updates=int(training["total_updates"]),
        warmup_updates=int(optimizer["warmup_updates"]),
        warmup_bridge_learning_rate=float(optimizer["warmup_bridge_learning_rate"]),
        adaptation_learning_rate=float(optimizer["bridge_learning_rate"]),
        weight_decay=float(optimizer["weight_decay"]),
        max_grad_norm=float(optimizer["max_grad_norm"]),
        checkpoint_interval_updates=int(training["checkpoint_interval_updates"]),
        sequence_audit=audit,
        resume_adapter=adapter,
    )


def run_calibration_mode(
    args: argparse.Namespace,
    config: dict[str, Any],
    contract: dict[str, Any],
    parent_config: dict[str, Any] | None,
) -> dict[str, Any]:
    if args.output_dir is None or args.adapter is None:
        raise ValueError("calibration mode requires --output-dir and --adapter")
    groups = load_partition(contract["calibration"]["manifests"])
    samples = [
        from_track_b_sample(sample, split="calibration")
        for dataset in sorted(groups)
        for sample in groups[dataset]
    ]
    family = config["model"]["family"]
    if family == "qwen2_5_vl":
        assert parent_config is not None
        adapter = Qwen25VLFormalAdapter(
            resolve(config["model"]["path"]),
            adapter_path=args.adapter,
            min_pixels=int(parent_config["model"]["min_pixels"]),
            max_pixels=int(parent_config["model"]["max_pixels"]),
        )
    elif family == "llava_1_5":
        adapter = Llava15FormalAdapter(
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            adapter_path=args.adapter,
        )
    elif family == "geochat_family":
        adapter = GeoChatFormalAdapter(
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            model_id=config["model"]["model_id"],
            adapter_path=args.adapter,
        )
    else:
        base_model_path = config["model"].get("base_model_path")
        adapter = DomainLlavaFormalAdapter(
            config["model"]["loader_kind"],
            resolve(config["model"]["path"]),
            source_root=resolve(config["model"]["source_root"]),
            vision_tower_path=resolve(config["model"]["vision_tower_path"]),
            base_model_path=resolve(base_model_path) if base_model_path else None,
            model_id=config["model"]["model_id"],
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
            "track": "external_upper",
            "recipe_id": config["recipe_id"],
            "seed": int(config["seed"]),
            "checkpoint": str(args.adapter.resolve()),
            "checkpoint_adapter_sha256": file_sha256(
                args.adapter / "adapter_model.safetensors"
            ),
            "answer_mode_prompt_contract": str(resolve(config["prompt_contract"]["path"])),
            "sealed_test_used": False,
        },
    )


def dataset_selection_metrics(report: dict[str, Any]) -> dict[str, dict[str, float]]:
    per_task = report["metrics"]["per_task"]
    result = {}
    for dataset in ("CDDM", "PlantExpertVQA"):
        rows = [value for key, value in per_task.items() if key.startswith(f"{dataset}::")]
        if len(rows) != 6:
            raise ValueError(f"unexpected {dataset} task count: {len(rows)}")
        result[dataset] = {
            "macro_task_token_f1": sum(row["token_f1"] for row in rows) / len(rows),
            "macro_task_rouge_l": sum(row["rouge_l"] for row in rows) / len(rows),
        }
    return result


def run_selection(config: dict[str, Any]) -> dict[str, Any]:
    rows = []
    for candidate in config["selection"]["candidates"]:
        report_path = resolve(candidate["report"])
        checkpoint = resolve(candidate["checkpoint"])
        report = json.loads(report_path.read_text())
        metrics = dataset_selection_metrics(report)
        rows.append(
            {
                "candidate_id": candidate["candidate_id"],
                "epoch": int(candidate["epoch"]),
                "dataset_metrics": metrics,
                "selection_token_f1": sum(
                    row["macro_task_token_f1"] for row in metrics.values()
                )
                / 2,
                "tie_break_rouge_l": sum(
                    row["macro_task_rouge_l"] for row in metrics.values()
                )
                / 2,
                "checkpoint": str(checkpoint),
                "checkpoint_adapter_sha256": file_sha256(
                    checkpoint / "adapter_model.safetensors"
                ),
                "calibration_report_sha256": file_sha256(report_path),
            }
        )
    winner = max(
        rows,
        key=lambda row: (
            row["selection_token_f1"],
            row["tie_break_rouge_l"],
            -row["epoch"],
        ),
    )
    result = {
        "schema_version": 1,
        "scope": "external VLM compute-bounded upper-bound Calibration selection",
        "recipe_id": config["recipe_id"],
        "model_id": config["model"]["model_id"],
        "seed": int(config["seed"]),
        "results": rows,
        "winner": winner,
        "sealed_test_forward_count": 0,
        "formal_three_seed_authorized": False,
    }
    output = resolve(config["selection"]["output"])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main() -> None:
    args = parse_args()
    config = load_config(args)
    verify_prompt_contract(config)
    verify_implementation(config)
    contract = load_contract(config)
    parent_config = verify_family_identity(config)
    if args.mode == "preflight":
        result = {
            "status": "PASS",
            "recipe_id": config["recipe_id"],
            "model_id": config["model"]["model_id"],
            "answer_modes": [
                "choice",
                "multi_choice",
                "numeric",
                "numeric_range",
                "bbox",
                "short",
                "generation",
            ],
            "sealed_test_forward_count": 0,
        }
    elif args.mode == "smoke":
        result = run_smoke(args, config, contract, parent_config)
    elif args.mode == "train":
        result = run_train(args, config, contract, parent_config)
    elif args.mode == "calibration":
        result = run_calibration_mode(args, config, contract, parent_config)
    else:
        result = run_selection(config)
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
