#!/usr/bin/env python3
"""Evaluate one frozen Qwen2.5-VL AgriMoE arm on all 4,867 Development samples."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
import transformers
from PIL import Image
from torchvision.transforms import functional as vision_functional
from transformers import AutoProcessor

from agrimoe.data import (
    AgriculturalSemantics,
    ConceptVocabulary,
    MultimodalCollator,
    SemanticCollator,
    UnifiedAgriSample,
)
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation import group_expert_mutual_information
from agrimoe.evaluation.formal_vlm import score_prediction_rows
from agrimoe.models.language import Qwen25VLAgriMoEBatch
from scripts import train_qwen25_vl7b_rgb_pilot as pilot
from scripts import train_qwen25_vl7b_rgb_warmstart_screen as warmstart

CODE_ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STATUS = "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_PREREGISTERED"
ARM_TO_TRAINING_ARM = {
    "b0_dense_continue": "b0_dense_continue",
    "b1_warm_moe": "b1_warm_moe",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--arm", choices=tuple(ARM_TO_TRAINING_ARM), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (CODE_ROOT.parent / path).resolve()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def append_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def checked_specification(specification: dict[str, Any], label: str) -> Path:
    path = resolve_path(specification["path"])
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
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise PermissionError("protocol does not authorize Qwen2.5-VL Development")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("test_forwards", -1)) != 0
        or boundary.get("test_for_model_selection") is not False
    ):
        raise PermissionError("Development protocol crosses its registered data boundary")
    expected_output = resolve_path(protocol["execution"]["outputs"][args.arm])
    if args.output_dir.expanduser().resolve() != expected_output:
        raise ValueError("Development output path differs from registration")
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"registered implementation changed: {relative} ({observed})")

    manifest_path = checked_specification(protocol["inputs"]["manifest"], "manifest")
    audit_path = checked_specification(protocol["inputs"]["manifest_audit"], "manifest audit")
    manifest_audit = json.loads(audit_path.read_text())
    manifest_spec = manifest_audit.get("manifest", {})
    if (
        manifest_audit.get("status")
        != "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_MANIFEST_FROZEN"
        or not all(manifest_audit.get("checks", {}).values())
        or int(manifest_spec.get("record_count", -1)) != 4_867
        or manifest_spec.get("sha256") != protocol["inputs"]["manifest"]["sha256"]
    ):
        raise ValueError("Development manifest audit is not frozen and passing")
    records = read_jsonl(manifest_path)
    if len(records) != 4_867:
        raise ValueError("Development runner requires exactly 4,867 records")
    sample_ids = [str(row["sample_id"]) for row in records]
    if len(sample_ids) != len(set(sample_ids)):
        raise ValueError("Development manifest contains duplicate sample IDs")
    if any(row.get("partition") != "development" for row in records):
        raise PermissionError("Development manifest contains a forbidden partition")
    registered_identity = protocol["inputs"]["manifest"]["ordered_identity_sha256"]
    if registered_identity != manifest_spec.get("ordered_identity_sha256"):
        raise ValueError("Development ordered identity differs from its audit")

    warm_protocol_path = checked_specification(
        protocol["inputs"]["warmstart_protocol"], "warm-start protocol"
    )
    warm_protocol = json.loads(warm_protocol_path.read_text())
    if warm_protocol.get("status") != warmstart.EXPECTED_STATUS:
        raise ValueError("Development runner received the wrong warm-start protocol")
    candidate = protocol["candidates"][args.arm]
    checkpoint_path = checked_specification(candidate["checkpoint"], f"{args.arm} checkpoint")
    checked_specification(candidate["training_result"], f"{args.arm} training result")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("scope")
        != "A1-warm-started RGB Train-only screen; not final Test model"
        or checkpoint.get("protocol_sha256")
        != protocol["inputs"]["warmstart_protocol"]["sha256"]
        or checkpoint.get("arm") != ARM_TO_TRAINING_ARM[args.arm]
        or int(checkpoint.get("development_forwards", -1)) != 0
        or int(checkpoint.get("test_forwards", -1)) != 0
    ):
        raise ValueError("candidate checkpoint lineage differs from registration")
    audit = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "manifest": {**protocol["inputs"]["manifest"], "path": str(manifest_path)},
        "manifest_audit": {
            "path": str(audit_path),
            "sha256": protocol["inputs"]["manifest_audit"]["sha256"],
        },
        "warmstart_protocol": {
            "path": str(warm_protocol_path),
            "sha256": protocol["inputs"]["warmstart_protocol"]["sha256"],
        },
        "checkpoint": {**candidate["checkpoint"], "path": str(checkpoint_path)},
    }
    loaded = {
        "audit": audit,
        "warm_protocol": warm_protocol,
        "checkpoint": checkpoint,
    }
    return protocol, loaded, records


def set_determinism(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def build_model(
    protocol: dict[str, Any],
    warm_protocol: dict[str, Any],
    checkpoint: dict[str, Any],
    arm: str,
    device: torch.device,
) -> tuple[torch.nn.Module, ConceptVocabulary, Any, dict[str, Any]]:
    inputs = warm_protocol["inputs"]
    paths = {
        name: pilot.checked_input(specification, name)
        for name, specification in inputs.items()
        if name != "qwen_model"
    }
    qwen_model = warmstart.resolve_path(inputs["qwen_model"]["path"])
    qwen_config_sha = sha256_file(qwen_model / "config.json")
    if qwen_config_sha != inputs["qwen_model"]["config_sha256"]:
        raise ValueError("Qwen model config identity differs")
    paths["qwen_model"] = qwen_model
    paths["dofa_source_root"] = warmstart.resolve_path(
        warm_protocol["runtime"]["dofa_source_root"]
    )
    model, migration = warmstart.build_model(arm, warm_protocol, paths, device)
    pilot.load_trainable_state(model, checkpoint["trainable_state"])
    adapter_parameters = sum(value.numel() for value in checkpoint["trainable_state"].values())
    model.requires_grad_(False).eval()
    generation_config = model.language_model.generation_config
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
    vocabulary = ConceptVocabulary.load(paths["concept_vocabulary"])
    model_audit = {
        "qwen_model": str(qwen_model),
        "qwen_config_sha256": qwen_config_sha,
        "candidate_adapter_parameters": adapter_parameters,
        "total_parameters": sum(parameter.numel() for parameter in model.parameters()),
        "parameters_requiring_grad": sum(
            parameter.numel() for parameter in model.parameters() if parameter.requires_grad
        ),
        "native_dense_ffn_replacements": 0,
        "warmstart_migration": migration,
        "arm": arm,
        "num_experts": model.bridge.config.num_experts,
        "top_k": model.bridge.config.top_k,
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


def checked_asset(path_value: str, expected_sha256: str) -> Path:
    path = Path(path_value).resolve()
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"Development asset SHA-256 mismatch: {path}")
    return path


def load_visual_record(
    record: dict[str, Any], *, ablate: bool
) -> tuple[UnifiedAgriSample, Image.Image]:
    qwen_spec = record["qwen_image"]
    qwen_path = checked_asset(qwen_spec["path"], qwen_spec["sha256"])
    with Image.open(qwen_path) as source:
        qwen_image = source.convert("RGB").copy()
    asset = record["agricultural_asset"]
    if asset["kind"] == "rgb_image":
        image_path = checked_asset(asset["path"], asset["sha256"])
        if image_path != qwen_path:
            raise ValueError("RGB agricultural and Qwen image identities differ")
        resized = vision_functional.resize(qwen_image, [224, 224])
        rgb = vision_functional.pil_to_tensor(resized).float().div_(255.0)
        if ablate:
            rgb.zero_()
        sample = UnifiedAgriSample(
            sample_id=str(record["sample_id"]),
            rgb=rgb,
            sensor_id=f"{record['dataset']}-RGB",
            scale_id="frozen-development-rgb",
            pair_id=record["source"].get("pair_id"),
            metadata={"partition": "development", "dataset": record["dataset"]},
        )
    elif asset["kind"] == "tensor_asset":
        asset_path = checked_asset(asset["path"], asset["sha256"])
        payload = torch.load(asset_path, map_location="cpu", weights_only=False)
        if (
            payload.get("format_version") != 1
            or payload.get("sample_id") != record["sample_id"]
            or payload.get("modality") != asset["modality"]
        ):
            raise ValueError("materialized spectral asset identity differs")
        tensor = payload["tensor"].clone()
        if ablate:
            tensor.zero_()
        modality = str(payload["modality"])
        wavelengths = payload["wavelengths_um"]
        sample = UnifiedAgriSample(
            sample_id=str(record["sample_id"]),
            **{modality: tensor},
            wavelengths=({modality: wavelengths} if wavelengths is not None else {}),
            sensor_id=payload["sensor_id"],
            scale_id=payload["scale_id"],
            pair_id=payload["pair_id"],
            metadata=payload["metadata"],
        )
    else:
        raise ValueError(f"unsupported agricultural asset: {asset['kind']}")
    if ablate:
        qwen_image = Image.new("RGB", qwen_image.size, color=(0, 0, 0))
    return sample, qwen_image


def prepare_batch(
    records: Sequence[dict[str, Any]],
    vocabulary: ConceptVocabulary,
    processor: Any,
    *,
    ablate: bool,
) -> Qwen25VLAgriMoEBatch:
    loaded = [load_visual_record(record, ablate=ablate) for record in records]
    agricultural_images = MultimodalCollator(variable_bands="pad")(
        [item[0] for item in loaded]
    )
    semantics = SemanticCollator(vocabulary)(
        [AgriculturalSemantics.from_mapping(record["semantics"]) for record in records]
    )
    messages = [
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
        for record in records
    ]
    prompt_text = [
        processor.apply_chat_template(
            message, tokenize=False, add_generation_prompt=True
        )
        for message in messages
    ]
    qwen_inputs = processor(
        text=prompt_text,
        images=[item[1] for item in loaded],
        padding=True,
        return_tensors="pt",
    )
    question_tokens = processor.tokenizer(
        [record["prompt"]["user"] for record in records],
        add_special_tokens=False,
        padding=True,
        return_tensors="pt",
    )
    image_grid = qwen_inputs["image_grid_thw"]
    if image_grid.shape[0] != len(records):
        raise RuntimeError("Development runner expected exactly one Qwen image per sample")
    return Qwen25VLAgriMoEBatch(
        agricultural_images=agricultural_images,
        semantics=semantics,
        qwen_inputs={name: value for name, value in qwen_inputs.items()},
        question_input_ids=question_tokens["input_ids"],
        question_attention_mask=question_tokens["attention_mask"].bool(),
        image_sample_ids=torch.arange(len(records), dtype=torch.long),
        answer_mode_ids=torch.tensor(
            [int(record["answer_mode_id"]) for record in records], dtype=torch.long
        ),
        labels=None,
    )


def evaluation_batches(
    records: Sequence[dict[str, Any]],
    positions: Sequence[int],
    *,
    rgb_batch_size: int,
    spectral_batch_size: int,
) -> list[list[int]]:
    if rgb_batch_size <= 0 or spectral_batch_size <= 0:
        raise ValueError("Development batch sizes must be positive")
    grouped: dict[tuple[str, str], list[int]] = defaultdict(list)
    for position in positions:
        record = records[position]
        kind = str(record["agricultural_asset"]["kind"])
        grouped[(str(record["answer_mode"]), kind)].append(position)
    batches = []
    for key in sorted(grouped):
        kind = key[1]
        batch_size = rgb_batch_size if kind == "rgb_image" else spectral_batch_size
        values = grouped[key]
        batches.extend(
            values[start : start + batch_size]
            for start in range(0, len(values), batch_size)
        )
    flattened = [position for batch in batches for position in batch]
    if sorted(flattened) != sorted(positions) or len(flattened) != len(set(flattened)):
        raise RuntimeError("Development batch plan lost or duplicated positions")
    return batches


def validate_completed_rows(
    rows: list[dict[str, Any]],
    records: Sequence[dict[str, Any]],
    allowed_positions: set[int],
    phase: str,
) -> set[int]:
    completed = set()
    for row in rows:
        position = int(row["position"])
        if (
            row.get("phase") != phase
            or position not in allowed_positions
            or row.get("sample_id") != records[position]["sample_id"]
            or position in completed
        ):
            raise ValueError(f"invalid or duplicate {phase} progress row")
        completed.add(position)
    return completed


def decode_new_tokens(
    sequences: torch.Tensor, prompt_width: int, processor: Any
) -> tuple[torch.Tensor, list[str]]:
    """Decode only tokens appended by generation, never the left-padded prompt."""

    if sequences.ndim != 2 or prompt_width <= 0 or sequences.shape[1] < prompt_width:
        raise ValueError("generated sequences do not contain the registered prompt prefix")
    generated = sequences[:, prompt_width:]
    return generated, processor.batch_decode(generated, skip_special_tokens=True)


def choice_prefix_allowed_tokens(
    records: Sequence[dict[str, Any]], tokenizer: Any, prompt_width: int
) -> Any | None:
    """Constrain choice decoding to one registered uppercase letter followed by EOS."""

    modes = {str(record["answer_mode"]) for record in records}
    if modes != {"choice"}:
        return None
    if prompt_width <= 0 or tokenizer.eos_token_id is None:
        raise ValueError("choice decoding requires a prompt width and EOS token")
    allowed_by_sample = []
    for record in records:
        token_ids = set()
        for letter in record["valid_letters"]:
            for candidate in (str(letter).upper(), f" {str(letter).upper()}"):
                encoded = tokenizer.encode(candidate, add_special_tokens=False)
                if len(encoded) == 1:
                    token_ids.add(int(encoded[0]))
        if not token_ids:
            raise ValueError("choice decoding found no single-token valid letter")
        allowed_by_sample.append(sorted(token_ids))

    def allowed(batch_id: int, input_ids: torch.Tensor) -> list[int]:
        generated_length = int(input_ids.shape[-1]) - prompt_width
        if generated_length <= 0:
            return allowed_by_sample[batch_id]
        return [int(tokenizer.eos_token_id)]

    return allowed


@torch.inference_mode()
def run_phase(
    *,
    phase: str,
    model: torch.nn.Module,
    records: Sequence[dict[str, Any]],
    positions: Sequence[int],
    vocabulary: ConceptVocabulary,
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
    rows = read_jsonl(output_path) if output_path.exists() else []
    allowed_positions = set(positions)
    completed = validate_completed_rows(rows, records, allowed_positions, phase)
    pending = [position for position in positions if position not in completed]
    batches = evaluation_batches(
        records,
        pending,
        rgb_batch_size=rgb_batch_size,
        spectral_batch_size=spectral_batch_size,
    )
    latencies = []
    generated_tokens = 0
    for batch_index, batch_positions in enumerate(batches, start=1):
        selected = [records[position] for position in batch_positions]
        max_new_tokens = {int(record["prompt"]["max_new_tokens"]) for record in selected}
        if len(max_new_tokens) != 1:
            raise RuntimeError("one generation batch contains multiple token budgets")
        batch = prepare_batch(
            selected, vocabulary, processor, ablate=ablate
        ).to(device)
        prompt_width = int(batch.qwen_inputs["input_ids"].shape[1])
        choice_constraint = choice_prefix_allowed_tokens(
            selected, processor.tokenizer, prompt_width
        )
        generation_arguments: dict[str, Any] = {
            "do_sample": False,
            "num_beams": 1,
            "use_cache": True,
            "repetition_penalty": 1.0,
            "max_new_tokens": max_new_tokens.pop(),
            "pad_token_id": processor.tokenizer.pad_token_id,
            "eos_token_id": processor.tokenizer.eos_token_id,
        }
        if choice_constraint is not None:
            generation_arguments["prefix_allowed_tokens_fn"] = choice_constraint
        torch.cuda.synchronize(device)
        started = time.perf_counter()
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model.generate(batch, **generation_arguments)
        torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - started
        latencies.append(elapsed)
        generated, predictions = decode_new_tokens(
            output["sequences"], prompt_width, processor
        )
        diagnostics = output["bridge_diagnostics"]
        stage2 = output["stage2_output"]["diagnostics"]
        if len(predictions) != len(selected):
            raise RuntimeError("Qwen generation output batch size differs")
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
                    "routing_probabilities": diagnostics.probabilities[local]
                    .float()
                    .cpu()
                    .tolist(),
                    "routing_top_indices": diagnostics.top_indices[local].cpu().tolist(),
                    "routing_top_weights": diagnostics.top_weights[local]
                    .float()
                    .cpu()
                    .tolist(),
                    "answer_mode_gate": float(
                        diagnostics.answer_mode_gates[local].float().cpu()
                    ),
                    "modality_attention": stage2["modality_attention"][local]
                    .float()
                    .cpu()
                    .tolist(),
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
    validate_completed_rows(rows, records, allowed_positions, phase)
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


def primary_summary(scored_rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    by_task: dict[str, list[float]] = defaultdict(list)
    by_mode: dict[str, list[float]] = defaultdict(list)
    by_dataset: dict[str, list[float]] = defaultdict(list)
    for row in scored_rows:
        value = float(
            row["token_f1"]
            if row["answer_mode"] == "generation"
            else row["task_correct"]
        )
        by_task[f"{row['dataset']}::{row['task_category']}"] .append(value)
        by_mode[str(row["answer_mode"])].append(value)
        by_dataset[str(row["dataset"])].append(value)
    task = {key: float(np.mean(values)) for key, values in sorted(by_task.items())}
    mode = {key: float(np.mean(values)) for key, values in sorted(by_mode.items())}
    dataset = {
        key: float(np.mean(values)) for key, values in sorted(by_dataset.items())
    }
    return {
        "definition": "generation=token_f1; all structured/short modes=task_correct",
        "macro_dataset_task": float(np.mean(list(task.values()))),
        "macro_answer_mode": float(np.mean(list(mode.values()))),
        "micro": float(np.mean([value for values in by_task.values() for value in values])),
        "dataset_task": task,
        "answer_mode": mode,
        "dataset": dataset,
    }


def metrics_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    metrics = score_prediction_rows(rows)
    per_sample = metrics.pop("per_sample")
    return {**metrics, "primary": primary_summary(per_sample)}


def routing_summary(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    probabilities = torch.tensor(
        [row["routing_probabilities"] for row in rows], dtype=torch.float64
    )
    top_indices = torch.tensor([row["routing_top_indices"] for row in rows])
    task_ids = torch.tensor([int(row["task_id"]) for row in rows], dtype=torch.long)
    modality_lookup = {"rgb": 0, "msi": 1, "hsi": 2}
    modality_ids = torch.tensor(
        [modality_lookup[str(row["agricultural_modality"])] for row in rows],
        dtype=torch.long,
    )
    mean_load = probabilities.mean(dim=0)
    top_counts = torch.bincount(top_indices.flatten(), minlength=probabilities.shape[1])
    top_fractions = top_counts.double() / top_counts.sum().clamp_min(1)
    if probabilities.shape[1] == 1:
        load = {
            "expert_load": [1.0],
            "minimum_load": 1.0,
            "maximum_load": 1.0,
            "normalized_entropy": 1.0,
        }
    else:
        normalized = mean_load / mean_load.sum()
        entropy = -(normalized * normalized.clamp_min(1e-12).log()).sum()
        load = {
            "expert_load": normalized.tolist(),
            "minimum_load": float(normalized.min()),
            "maximum_load": float(normalized.max()),
            "normalized_entropy": float(entropy / np.log(len(normalized))),
        }
    return {
        **load,
        "top_counts": top_counts.tolist(),
        "top_fractions": top_fractions.tolist(),
        "task_expert_mutual_information": group_expert_mutual_information(
            task_ids, probabilities
        ),
        "modality_expert_mutual_information": group_expert_mutual_information(
            modality_ids, probabilities
        ),
    }


def visual_dependence_summary(
    full_rows: Sequence[dict[str, Any]], ablated_rows: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {row["sample_id"]: row for row in full_rows}
    selected = [by_id[row["sample_id"]] for row in ablated_rows]
    full_metrics = metrics_summary(selected)
    ablated_metrics = metrics_summary(ablated_rows)
    return {
        "sample_count": len(selected),
        "full": full_metrics,
        "ablated": ablated_metrics,
        "macro_dataset_task_drop": (
            full_metrics["primary"]["macro_dataset_task"]
            - ablated_metrics["primary"]["macro_dataset_task"]
        ),
        "prediction_change_fraction": float(
            np.mean(
                [
                    str(full["prediction"]).strip() != str(ablated["prediction"]).strip()
                    for full, ablated in zip(selected, ablated_rows)
                ]
            )
        ),
    }


def replay_summary(
    full_rows: Sequence[dict[str, Any]], replay_rows: Sequence[dict[str, Any]]
) -> dict[str, Any]:
    by_id = {row["sample_id"]: row for row in full_rows}
    prediction_matches = []
    route_differences = []
    for replay in replay_rows:
        original = by_id[replay["sample_id"]]
        prediction_matches.append(original["prediction"] == replay["prediction"])
        route_differences.append(
            max(
                abs(float(left) - float(right))
                for left, right in zip(
                    original["routing_probabilities"], replay["routing_probabilities"]
                )
            )
        )
    return {
        "sample_count": len(replay_rows),
        "exact_prediction_replay_fraction": float(np.mean(prediction_matches)),
        "maximum_routing_probability_difference": float(max(route_differences, default=0.0)),
    }


def positions_for_ids(
    records: Sequence[dict[str, Any]], sample_ids: Sequence[str], label: str
) -> list[int]:
    by_id = {str(record["sample_id"]): position for position, record in enumerate(records)}
    if len(sample_ids) != len(set(sample_ids)) or not set(sample_ids).issubset(by_id):
        raise ValueError(f"registered {label} identities are duplicate or absent")
    return [by_id[sample_id] for sample_id in sample_ids]


def main() -> None:
    args = parse_args()
    protocol, loaded, records = load_protocol(args)
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("Qwen2.5-VL Development evaluation requires CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    seed = int(protocol["execution"]["seed"])
    set_determinism(seed)
    torch.cuda.reset_peak_memory_stats(device)
    output_dir = args.output_dir.expanduser().resolve()
    result_path = output_dir / "result.json"
    if result_path.exists():
        raise FileExistsError(f"Development result already exists: {result_path}")
    output_dir.mkdir(parents=True, exist_ok=True)

    model, vocabulary, processor, model_audit = build_model(
        protocol,
        loaded["warm_protocol"],
        loaded["checkpoint"],
        args.arm,
        device,
    )
    parameter_versions = {
        name: int(parameter._version) for name, parameter in model.named_parameters()
    }
    execution = protocol["execution"]
    rgb_batch_size = int(execution["rgb_batch_size"])
    spectral_batch_size = int(execution["spectral_batch_size"])
    all_positions = list(range(len(records)))
    started = time.time()
    full_rows, full_runtime = run_phase(
        phase="full",
        model=model,
        records=records,
        positions=all_positions,
        vocabulary=vocabulary,
        processor=processor,
        device=device,
        rgb_batch_size=rgb_batch_size,
        spectral_batch_size=spectral_batch_size,
        output_path=output_dir / "predictions.jsonl",
        resume=args.resume,
        ablate=False,
    )
    ablation_positions = positions_for_ids(
        records, protocol["visual_dependence"]["sample_ids"], "visual ablation"
    )
    ablated_rows, ablation_runtime = run_phase(
        phase="visual_ablation",
        model=model,
        records=records,
        positions=ablation_positions,
        vocabulary=vocabulary,
        processor=processor,
        device=device,
        rgb_batch_size=rgb_batch_size,
        spectral_batch_size=spectral_batch_size,
        output_path=output_dir / "visual_ablation_predictions.jsonl",
        resume=args.resume,
        ablate=True,
    )
    replay_positions = positions_for_ids(
        records, protocol["stability"]["sample_ids"], "deterministic replay"
    )
    replay_rows, replay_runtime = run_phase(
        phase="deterministic_replay",
        model=model,
        records=records,
        positions=replay_positions,
        vocabulary=vocabulary,
        processor=processor,
        device=device,
        rgb_batch_size=rgb_batch_size,
        spectral_batch_size=spectral_batch_size,
        output_path=output_dir / "replay_predictions.jsonl",
        resume=args.resume,
        ablate=False,
    )
    unchanged = parameter_versions == {
        name: int(parameter._version) for name, parameter in model.named_parameters()
    }
    metrics = metrics_summary(full_rows)
    visual_dependence = visual_dependence_summary(full_rows, ablated_rows)
    stability = replay_summary(full_rows, replay_rows)
    decision = protocol["arm_gates"]
    empty_prediction_fraction = float(
        np.mean([not str(row["prediction"]).strip() for row in full_rows])
    )
    checks = {
        "complete_4867": len(full_rows) == 4_867,
        "empty_prediction_fraction_acceptable": empty_prediction_fraction
        <= float(decision["maximum_empty_prediction_fraction"]),
        "parameters_unchanged": unchanged,
        "visual_dependence_drop": visual_dependence["macro_dataset_task_drop"]
        >= float(decision["minimum_visual_ablation_drop"]),
        "visual_prediction_change": visual_dependence["prediction_change_fraction"]
        >= float(decision["minimum_visual_prediction_change_fraction"]),
        "deterministic_predictions": stability["exact_prediction_replay_fraction"] == 1.0,
        "deterministic_routing": stability["maximum_routing_probability_difference"]
        <= float(decision["maximum_replay_routing_difference"]),
        "finite_primary": bool(np.isfinite(metrics["primary"]["macro_dataset_task"])),
    }
    result = {
        "format_version": 1,
        "status": "QWEN25_VL7B_AGRIMOE_DEVELOPMENT_ARM_COMPLETED",
        "scope": "frozen arm; complete 4,867-sample Development; no Test forwards",
        "arm": args.arm,
        "sample_count": len(full_rows),
        "dataset_counts": dict(Counter(row["dataset"] for row in full_rows)),
        "answer_mode_counts": dict(Counter(row["answer_mode"] for row in full_rows)),
        "audit": loaded["audit"],
        "model": model_audit,
        "metrics": metrics,
        "empty_prediction_fraction": empty_prediction_fraction,
        "routing": routing_summary(full_rows),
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
                "path": str((output_dir / "visual_ablation_predictions.jsonl").resolve()),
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
                "routing": result["routing"],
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
