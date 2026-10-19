#!/usr/bin/env python3
"""Evaluate equal-exposure native Qwen and Dense Bridge on frozen Development."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from PIL import Image
from transformers import AutoProcessor

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_qwen25_vl7b_development as common
from scripts import train_qwen25_vl7b_rgb_pilot as pilot
from scripts.prepare_qwen25_vl7b_native_dense_development_protocol import (
    ARMS,
    EXPECTED_PILOT_STATUS,
    validate_training_result,
)
from scripts.prepare_qwen25_vl7b_native_dense_development_protocol import (
    STATUS as EXPECTED_STATUS,
)

CODE_ROOT = Path(__file__).resolve().parents[1]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--arm", choices=ARMS, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def checked_specification(specification: dict[str, Any], label: str) -> Path:
    path = common.resolve_path(specification["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return path


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    protocol_path = args.protocol.expanduser().resolve()
    observed_sha256 = sha256_file(protocol_path)
    if observed_sha256 != args.protocol_sha256:
        raise ValueError("native/dense Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    boundary = protocol.get("data_boundary", {})
    if (
        protocol.get("status") != EXPECTED_STATUS
        or boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("development_record_count", -1)) != 4_867
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("test_forwards", -1)) != 0
        or boundary.get("test_for_model_selection") is not False
    ):
        raise PermissionError("protocol does not authorize Development-only evaluation")
    expected_output = common.resolve_path(protocol["execution"]["outputs"][args.arm])
    if args.output_dir.expanduser().resolve() != expected_output:
        raise ValueError("Development output path differs from registration")
    for relative, expected in protocol["implementation_sha256"].items():
        observed = sha256_file(CODE_ROOT / relative)
        if observed != expected:
            raise ValueError(f"registered implementation changed: {relative} ({observed})")

    manifest_path = checked_specification(protocol["inputs"]["manifest"], "manifest")
    audit_path = checked_specification(
        protocol["inputs"]["manifest_audit"], "manifest audit"
    )
    audit = json.loads(audit_path.read_text())
    if (
        audit.get("status") != "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_MANIFEST_FROZEN"
        or not all(audit.get("checks", {}).values())
        or audit.get("manifest", {}).get("sha256")
        != protocol["inputs"]["manifest"]["sha256"]
        or audit.get("manifest", {}).get("ordered_identity_sha256")
        != protocol["inputs"]["manifest"]["ordered_identity_sha256"]
    ):
        raise ValueError("Development manifest audit is not frozen and passing")
    records = common.read_jsonl(manifest_path)
    sample_ids = [str(record["sample_id"]) for record in records]
    if (
        len(records) != 4_867
        or len(sample_ids) != len(set(sample_ids))
        or any(record.get("partition") != "development" for record in records)
    ):
        raise PermissionError("Development manifest identity or boundary differs")

    pilot_protocol_path = checked_specification(
        protocol["inputs"]["pilot_protocol"], "pilot protocol"
    )
    pilot_protocol = json.loads(pilot_protocol_path.read_text())
    if pilot_protocol.get("status") != EXPECTED_PILOT_STATUS:
        raise ValueError("wrong pilot protocol")
    for relative, expected in pilot_protocol.get("implementation", {}).items():
        if sha256_file(common.resolve_path(relative)) != expected:
            raise ValueError(f"pilot implementation changed: {relative}")

    candidate = protocol["candidates"][args.arm]
    checkpoint_path = checked_specification(
        candidate["checkpoint"], f"{args.arm} checkpoint"
    )
    result_path = checked_specification(
        candidate["training_result"], f"{args.arm} training result"
    )
    training_result = json.loads(result_path.read_text())
    validate_training_result(
        training_result,
        arm=args.arm,
        pilot_protocol_sha256=protocol["inputs"]["pilot_protocol"]["sha256"],
        checkpoint_sha256=candidate["checkpoint"]["sha256"],
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("scope")
        != "Qwen2.5-VL-7B RGB Train-only causal-control pilot; not final Test model"
        or checkpoint.get("protocol_sha256")
        != protocol["inputs"]["pilot_protocol"]["sha256"]
        or checkpoint.get("mode") != "pilot"
        or checkpoint.get("arm") != args.arm
        or int(checkpoint.get("optimizer_updates", -1)) != 96
        or int(checkpoint.get("train_exposures", -1)) != 768
        or int(checkpoint.get("development_forwards", -1)) != 0
        or int(checkpoint.get("test_forwards", -1)) != 0
    ):
        raise ValueError("candidate checkpoint lineage differs from registration")
    loaded = {
        "pilot_protocol": pilot_protocol,
        "checkpoint": checkpoint,
        "audit": {
            "protocol": {"path": str(protocol_path), "sha256": observed_sha256},
            "manifest": {**protocol["inputs"]["manifest"], "path": str(manifest_path)},
            "manifest_audit": {
                **protocol["inputs"]["manifest_audit"],
                "path": str(audit_path),
            },
            "pilot_protocol": {
                **protocol["inputs"]["pilot_protocol"],
                "path": str(pilot_protocol_path),
            },
            "checkpoint": {**candidate["checkpoint"], "path": str(checkpoint_path)},
            "training_result": {
                **candidate["training_result"],
                "path": str(result_path),
            },
        },
    }
    return protocol, loaded, records


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def build_model(
    pilot_protocol: dict[str, Any],
    checkpoint: dict[str, Any],
    arm: str,
    device: torch.device,
) -> tuple[torch.nn.Module, Any, Any, dict[str, Any]]:
    inputs = pilot_protocol["inputs"]
    paths = {
        name: pilot.checked_input(specification, name)
        for name, specification in inputs.items()
        if name != "qwen_model"
    }
    qwen_model = common.resolve_path(inputs["qwen_model"]["path"])
    qwen_config_sha256 = sha256_file(qwen_model / "config.json")
    if qwen_config_sha256 != inputs["qwen_model"]["config_sha256"]:
        raise ValueError("Qwen model config identity differs")
    paths["qwen_model"] = qwen_model
    paths["dofa_source_root"] = common.resolve_path(
        pilot_protocol["runtime"]["dofa_source_root"]
    )
    model = pilot.build_model(arm, pilot_protocol, paths, device)
    pilot.load_trainable_state(model, checkpoint["trainable_state"])
    adapter_parameters = sum(
        int(value.numel()) for value in checkpoint["trainable_state"].values()
    )
    model.requires_grad_(False).eval()
    language_model = model if arm == "a0_native" else model.language_model
    generation_config = language_model.generation_config
    generation_config.do_sample = False
    generation_config.temperature = None
    generation_config.top_p = None
    generation_config.top_k = None
    generation_config.repetition_penalty = 1.0
    processor = AutoProcessor.from_pretrained(
        qwen_model,
        local_files_only=True,
        trust_remote_code=False,
        min_pixels=224 * 224,
        max_pixels=224 * 224,
        use_fast=False,
    )
    processor.tokenizer.padding_side = "left"
    vocabulary = (
        None
        if arm == "a0_native"
        else common.ConceptVocabulary.load(paths["concept_vocabulary"])
    )
    model_audit = {
        "arm": arm,
        "native_qwen_only": arm == "a0_native",
        "agricultural_branch": arm == "a1_dense_bridge",
        "qwen_model": str(qwen_model),
        "qwen_config_sha256": qwen_config_sha256,
        "candidate_adapter_parameters": adapter_parameters,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "parameters_requiring_grad": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "native_dense_ffn_replacements": 0,
        "num_experts": 0 if arm == "a0_native" else 1,
        "top_k": 0 if arm == "a0_native" else 1,
        "runtime_versions": {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "cuda": torch.version.cuda,
        },
        "generation_config": {
            "do_sample": generation_config.do_sample,
            "temperature": generation_config.temperature,
            "top_p": generation_config.top_p,
            "top_k": generation_config.top_k,
            "repetition_penalty": generation_config.repetition_penalty,
        },
    }
    if model_audit["parameters_requiring_grad"] != 0:
        raise RuntimeError("Development model is not fully frozen")
    return model, vocabulary, processor, model_audit


def prepare_native_inputs(
    records: Sequence[dict[str, Any]], processor: Any, *, ablate: bool
) -> dict[str, torch.Tensor]:
    images = []
    messages = []
    for record in records:
        image_spec = record["qwen_image"]
        image_path = common.checked_asset(image_spec["path"], image_spec["sha256"])
        with Image.open(image_path) as source:
            image = source.convert("RGB").copy()
        if ablate:
            image = Image.new("RGB", image.size, color=(0, 0, 0))
        images.append(image)
        messages.append(
            [
                {"role": "system", "content": record["prompt"]["system"]},
                {
                    "role": "user",
                    "content": [
                        {"type": "image"},
                        {"type": "text", "text": record["prompt"]["user"]},
                    ],
                },
            ]
        )
    prompt_text = [
        processor.apply_chat_template(message, tokenize=False, add_generation_prompt=True)
        for message in messages
    ]
    inputs = processor(
        text=prompt_text,
        images=images,
        padding=True,
        return_tensors="pt",
    )
    if inputs["image_grid_thw"].shape[0] != len(records):
        raise RuntimeError("native runner expected exactly one Qwen image per sample")
    return {name: value for name, value in inputs.items()}


@torch.inference_mode()
def run_native_phase(
    *,
    phase: str,
    model: torch.nn.Module,
    records: Sequence[dict[str, Any]],
    positions: Sequence[int],
    processor: Any,
    device: torch.device,
    rgb_batch_size: int,
    spectral_batch_size: int,
    output_path: Path,
    resume: bool,
    ablate: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if output_path.exists() and not resume:
        raise FileExistsError(f"refusing to overwrite {phase} predictions: {output_path}")
    rows = common.read_jsonl(output_path) if output_path.exists() else []
    allowed_positions = set(positions)
    completed = common.validate_completed_rows(rows, records, allowed_positions, phase)
    pending = [position for position in positions if position not in completed]
    batches = common.evaluation_batches(
        records,
        pending,
        rgb_batch_size=rgb_batch_size,
        spectral_batch_size=spectral_batch_size,
    )
    latencies = []
    generated_tokens = 0
    for batch_index, batch_positions in enumerate(batches, start=1):
        selected = [records[position] for position in batch_positions]
        token_budgets = {int(record["prompt"]["max_new_tokens"]) for record in selected}
        if len(token_budgets) != 1:
            raise RuntimeError("one native generation batch contains multiple token budgets")
        qwen_inputs = {
            name: value.to(device)
            for name, value in prepare_native_inputs(
                selected, processor, ablate=ablate
            ).items()
        }
        prompt_width = int(qwen_inputs["input_ids"].shape[1])
        choice_constraint = common.choice_prefix_allowed_tokens(
            selected, processor.tokenizer, prompt_width
        )
        generation_arguments: dict[str, Any] = {
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "repetition_penalty": 1.0,
            "max_new_tokens": token_budgets.pop(),
            "pad_token_id": processor.tokenizer.pad_token_id,
            "eos_token_id": processor.tokenizer.eos_token_id,
        }
        if choice_constraint is not None:
            generation_arguments["prefix_allowed_tokens_fn"] = choice_constraint
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            sequences = model.generate(**qwen_inputs, **generation_arguments)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)
        generated, predictions = common.decode_new_tokens(
            sequences, prompt_width, processor
        )
        batch_rows = []
        for local, (position, record, prediction) in enumerate(
            zip(batch_positions, selected, predictions)
        ):
            token_count = int(
                generated[local].ne(processor.tokenizer.pad_token_id).sum().item()
            )
            generated_tokens += token_count
            batch_rows.append(
                {
                    "phase": phase,
                    "position": int(position),
                    "sample_id": str(record["sample_id"]),
                    "dataset": str(record["dataset"]),
                    "task_id": int(record["task_id"]),
                    "task_category": str(record["task_category"]),
                    "answer_mode": str(record["answer_mode"]),
                    "agricultural_modality": str(
                        record["agricultural_asset"].get("modality", "rgb")
                    ),
                    "prediction": str(prediction).strip(),
                    "reference": str(record["reference"]),
                    "options": list(record["options"]),
                    "valid_letters": list(record["valid_letters"]),
                    "generated_tokens": token_count,
                    "batch_latency_seconds": elapsed,
                    "batch_size": len(selected),
                }
            )
        append_jsonl(output_path, batch_rows)
        rows.extend(batch_rows)
        if batch_index % 10 == 0 or batch_index == len(batches):
            print(
                json.dumps(
                    {
                        "phase": phase,
                        "completed": len(rows),
                        "expected": len(positions),
                        "batch": batch_index,
                        "batches": len(batches),
                    }
                ),
                flush=True,
            )
    common.validate_completed_rows(rows, records, allowed_positions, phase)
    if len(rows) != len(positions):
        raise RuntimeError(f"{phase} did not complete every registered sample")
    rows.sort(key=lambda row: int(row["position"]))
    return rows, {
        "new_batch_count": len(batches),
        "new_sample_count": len(pending),
        "new_generated_tokens": generated_tokens,
        "mean_new_batch_latency_seconds": (
            float(np.mean(latencies)) if latencies else 0.0
        ),
        "total_new_latency_seconds": float(sum(latencies)),
    }


def native_replay_summary(
    full_rows: Sequence[dict[str, Any]], replay_rows: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {str(row["sample_id"]): row for row in full_rows}
    matches = [
        by_id[str(row["sample_id"])]["prediction"] == row["prediction"]
        for row in replay_rows
    ]
    return {
        "sample_count": len(replay_rows),
        "exact_prediction_replay_fraction": float(np.mean(matches)),
        "routing_applicable": False,
        "maximum_routing_probability_difference": None,
    }


def run_selected_phase(
    *,
    arm: str,
    phase: str,
    model: torch.nn.Module,
    records: Sequence[dict[str, Any]],
    positions: Sequence[int],
    vocabulary: Any,
    processor: Any,
    device: torch.device,
    rgb_batch_size: int,
    spectral_batch_size: int,
    output_path: Path,
    resume: bool,
    ablate: bool,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if arm == "a0_native":
        return run_native_phase(
            phase=phase,
            model=model,
            records=records,
            positions=positions,
            processor=processor,
            device=device,
            rgb_batch_size=rgb_batch_size,
            spectral_batch_size=spectral_batch_size,
            output_path=output_path,
            resume=resume,
            ablate=ablate,
        )
    return common.run_phase(
        phase=phase,
        model=model,
        records=records,
        positions=positions,
        vocabulary=vocabulary,
        processor=processor,
        device=device,
        rgb_batch_size=rgb_batch_size,
        spectral_batch_size=spectral_batch_size,
        output_path=output_path,
        resume=resume,
        ablate=ablate,
    )


def main() -> None:
    args = parse_args()
    protocol, loaded, records = load_protocol(args)
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("native/dense Development evaluation requires CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    set_determinism(int(protocol["execution"]["seed"]))
    torch.cuda.reset_peak_memory_stats(device)
    output_dir = args.output_dir.expanduser().resolve()
    result_path = output_dir / "result.json"
    if result_path.exists():
        raise FileExistsError(f"Development result already exists: {result_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    model, vocabulary, processor, model_audit = build_model(
        loaded["pilot_protocol"], loaded["checkpoint"], args.arm, device
    )
    parameter_versions = {
        name: int(parameter._version) for name, parameter in model.named_parameters()
    }
    execution = protocol["execution"]
    common_arguments = {
        "arm": args.arm,
        "model": model,
        "records": records,
        "vocabulary": vocabulary,
        "processor": processor,
        "device": device,
        "rgb_batch_size": int(execution["rgb_batch_size"]),
        "spectral_batch_size": int(execution["spectral_batch_size"]),
        "resume": args.resume,
    }
    started = time.time()
    full_rows, full_runtime = run_selected_phase(
        phase="full",
        positions=list(range(len(records))),
        output_path=output_dir / "predictions.jsonl",
        ablate=False,
        **common_arguments,
    )
    ablation_positions = common.positions_for_ids(
        records, protocol["visual_dependence"]["sample_ids"], "visual ablation"
    )
    ablated_rows, ablation_runtime = run_selected_phase(
        phase="visual_ablation",
        positions=ablation_positions,
        output_path=output_dir / "visual_ablation_predictions.jsonl",
        ablate=True,
        **common_arguments,
    )
    replay_positions = common.positions_for_ids(
        records, protocol["stability"]["sample_ids"], "deterministic replay"
    )
    replay_rows, replay_runtime = run_selected_phase(
        phase="deterministic_replay",
        positions=replay_positions,
        output_path=output_dir / "replay_predictions.jsonl",
        ablate=False,
        **common_arguments,
    )
    parameters_unchanged = parameter_versions == {
        name: int(parameter._version) for name, parameter in model.named_parameters()
    }
    metrics = common.metrics_summary(full_rows)
    visual_dependence = common.visual_dependence_summary(full_rows, ablated_rows)
    stability = (
        native_replay_summary(full_rows, replay_rows)
        if args.arm == "a0_native"
        else common.replay_summary(full_rows, replay_rows)
    )
    routing = None if args.arm == "a0_native" else common.routing_summary(full_rows)
    gates = protocol["arm_gates"]
    empty_fraction = float(
        np.mean([not str(row["prediction"]).strip() for row in full_rows])
    )
    checks = {
        "complete_4867": len(full_rows) == 4_867,
        "empty_prediction_fraction_acceptable": empty_fraction
        <= float(gates["maximum_empty_prediction_fraction"]),
        "parameters_unchanged": parameters_unchanged,
        "visual_dependence_drop": visual_dependence["macro_dataset_task_drop"]
        >= float(gates["minimum_visual_ablation_drop"]),
        "visual_prediction_change": visual_dependence["prediction_change_fraction"]
        >= float(gates["minimum_visual_prediction_change_fraction"]),
        "deterministic_predictions": stability["exact_prediction_replay_fraction"]
        == 1.0,
        "deterministic_routing_or_not_applicable": (
            stability["maximum_routing_probability_difference"] is None
            or stability["maximum_routing_probability_difference"] <= 1e-6
        ),
        "finite_primary": bool(np.isfinite(metrics["primary"]["macro_dataset_task"])),
    }
    result = {
        "format_version": 1,
        "status": "QWEN25_VL7B_NATIVE_DENSE_DEVELOPMENT_ARM_COMPLETED",
        "scope": "frozen equal-exposure arm; complete Development; no Test forwards",
        "arm": args.arm,
        "sample_count": len(full_rows),
        "dataset_counts": dict(Counter(row["dataset"] for row in full_rows)),
        "answer_mode_counts": dict(Counter(row["answer_mode"] for row in full_rows)),
        "audit": loaded["audit"],
        "model": model_audit,
        "metrics": metrics,
        "empty_prediction_fraction": empty_fraction,
        "routing": routing,
        "visual_dependence": visual_dependence,
        "stability": stability,
        "resources": {
            "peak_memory_mib": torch.cuda.max_memory_allocated(device) / (1024**2),
            "elapsed_seconds": time.time() - started,
            "full": full_runtime,
            "visual_ablation": ablation_runtime,
            "deterministic_replay": replay_runtime,
        },
        "checks": checks,
        "prediction_artifacts": {
            "full": {
                "path": str((output_dir / "predictions.jsonl").resolve()),
                "sha256": sha256_file(output_dir / "predictions.jsonl"),
            },
            "visual_ablation": {
                "path": str(
                    (output_dir / "visual_ablation_predictions.jsonl").resolve()
                ),
                "sha256": sha256_file(output_dir / "visual_ablation_predictions.jsonl"),
            },
            "replay": {
                "path": str((output_dir / "replay_predictions.jsonl").resolve()),
                "sha256": sha256_file(output_dir / "replay_predictions.jsonl"),
            },
        },
        "policy_audit": {
            "partition": "development",
            "development_forwards": len(full_rows) + len(ablated_rows) + len(replay_rows),
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "test_forwards": 0,
            "test_for_model_selection": False,
        },
    }
    atomic_write_json(result_path, result)
    print(
        json.dumps(
            {
                "status": result["status"],
                "arm": args.arm,
                "sample_count": len(full_rows),
                "primary": metrics["primary"],
                "visual_dependence": visual_dependence,
                "stability": stability,
                "checks": checks,
                "resources": result["resources"],
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
