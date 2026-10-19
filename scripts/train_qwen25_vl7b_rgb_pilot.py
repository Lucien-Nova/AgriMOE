#!/usr/bin/env python3
"""Train one preregistered Qwen2.5-VL-7B RGB causal-control arm on Train only."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from peft import LoraConfig, TaskType, get_peft_model
from PIL import Image
from torch import nn
from torchvision.transforms import functional as vision_functional
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

from agrimoe.data import (
    ConceptVocabulary,
    MultimodalCollator,
    SemanticCollator,
    UnifiedAgriSample,
)
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language import Qwen25VLAgriMoE, Qwen25VLAgriMoEBatch
from agrimoe.models.moe import AgriculturalBridgeMoE, AgriculturalBridgeMoEConfig
from agrimoe.models.query_former import Stage2TrainingModel
from scripts.smoke_qwen25_vl7b_agrimoe_train import (
    build_visual_tokenizer,
    load_query_model,
    qwen_training_inputs,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = ROOT.parent / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB最小训练预注册协议_v1.json"
EXPECTED_STATUS = "QWEN25_VL7B_RGB_MINIMUM_TRAINING_PREREGISTERED"
ARM_SPECS = {
    "a0_native": {
        "agricultural_branch": False,
        "num_experts": 0,
        "top_k": 0,
        "answer_mode_gate": False,
    },
    "a1_dense_bridge": {
        "agricultural_branch": True,
        "num_experts": 1,
        "top_k": 1,
        "answer_mode_gate": False,
    },
    "a2_semantic_moe": {
        "agricultural_branch": True,
        "num_experts": 4,
        "top_k": 2,
        "answer_mode_gate": True,
    },
    "a3_no_answer_gate": {
        "agricultural_branch": True,
        "num_experts": 4,
        "top_k": 2,
        "answer_mode_gate": False,
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "pilot"), required=True)
    parser.add_argument("--arm", choices=tuple(ARM_SPECS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def resolve_path(value: str) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT.parent / path).resolve()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    path = args.protocol.expanduser().resolve()
    observed = sha256_file(path)
    if observed != args.protocol_sha256:
        raise ValueError(
            f"RGB pilot protocol SHA mismatch: expected={args.protocol_sha256} "
            f"observed={observed}"
        )
    protocol = json.loads(path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise PermissionError("RGB pilot protocol is not preregistered")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("parameter_updates_from") != ["train"]
        or int(boundary.get("development_forwards", -1)) != 0
        or int(boundary.get("test_forwards", -1)) != 0
        or boundary.get("test_for_model_selection") is not False
    ):
        raise PermissionError("RGB pilot protocol crosses its Train-only boundary")
    if protocol.get("arms") != ARM_SPECS:
        raise ValueError("RGB pilot arm definitions differ from implementation")
    for relative_path, expected_sha256 in protocol.get("implementation", {}).items():
        implementation_path = resolve_path(relative_path)
        if sha256_file(implementation_path) != expected_sha256:
            raise ValueError(f"registered implementation changed: {relative_path}")
    execution = protocol["execution"][args.mode]
    allowed_arms = tuple(execution["arms"])
    if args.arm not in allowed_arms:
        raise PermissionError(f"{args.arm} is not registered for {args.mode}")
    expected_output = resolve_path(execution["outputs"][args.arm])
    if args.output_dir.expanduser().resolve() != expected_output:
        raise ValueError("RGB pilot output path differs from registration")
    return protocol, observed


def checked_input(specification: dict[str, str], label: str) -> Path:
    path = resolve_path(specification["path"])
    if not path.is_file():
        raise FileNotFoundError(f"{label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return path


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False


def load_manifest(path: Path, expected_sha256: str) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    if sha256_file(path) != expected_sha256:
        raise ValueError("RGB pilot manifest SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    records = payload.get("records")
    if (
        payload.get("status") != "QWEN25_VL7B_RGB_PILOT_TRAIN_MANIFEST_FROZEN"
        or not isinstance(records, list)
        or len(records) != 768
        or int(payload.get("development_records_selected", -1)) != 0
        or int(payload.get("test_records_selected", -1)) != 0
    ):
        raise ValueError("RGB pilot manifest is not the frozen Train-only cohort")
    if any(record.get("split") != "train" for record in records):
        raise PermissionError("RGB pilot manifest contains a non-Train sample")
    identity_rows = [
        "\t".join(
            (
                str(record["sample_id"]),
                str(record["image_sha256"]),
                str(record["dataset"]),
                str(record["task_id"]),
                str(record["answer_mode"]),
            )
        )
        for record in records
    ]
    observed_identity = hashlib.sha256("\n".join(identity_rows).encode()).hexdigest()
    if observed_identity != payload.get("ordered_identity_sha256"):
        raise ValueError("RGB pilot manifest ordered identity differs")
    return records, {
        "path": str(path),
        "sha256": expected_sha256,
        "ordered_identity_sha256": observed_identity,
        "record_count": len(records),
    }


def build_lora_qwen(model_path: Path, training: dict[str, Any]) -> nn.Module:
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=False,
        torch_dtype=torch.bfloat16,
        attn_implementation="sdpa",
    )
    model.requires_grad_(False)
    model.config.use_cache = False
    lora = training["lora"]
    model = get_peft_model(
        model,
        LoraConfig(
            task_type=TaskType.CAUSAL_LM,
            r=int(lora["rank"]),
            lora_alpha=int(lora["alpha"]),
            lora_dropout=float(lora["dropout"]),
            target_modules=tuple(lora["target_modules"]),
            bias="none",
        ),
    )
    trainable_names = [
        name for name, parameter in model.named_parameters() if parameter.requires_grad
    ]
    if not trainable_names or any("lora_" not in name for name in trainable_names):
        raise RuntimeError("Qwen PEFT exposed non-LoRA trainable parameters")
    if any(".visual." in name or ".mlp." in name for name in trainable_names):
        raise RuntimeError("LoRA crossed into native vision or Dense FFN modules")
    return model


def build_model(
    arm: str,
    protocol: dict[str, Any],
    paths: dict[str, Path],
    device: torch.device,
) -> nn.Module:
    language_model = build_lora_qwen(paths["qwen_model"], protocol["training"])
    if not ARM_SPECS[arm]["agricultural_branch"]:
        return language_model.to(device)

    visual_tokenizer = build_visual_tokenizer(
        paths["dofa_checkpoint"], paths["dofa_source_root"], paths["stage1_checkpoint"]
    )
    query_model = load_query_model(
        paths["query_config"],
        paths["qwen_config"],
        paths["query_checkpoint"],
    )
    arm_spec = ARM_SPECS[arm]
    bridge = AgriculturalBridgeMoE(
        AgriculturalBridgeMoEConfig(
            num_experts=int(arm_spec["num_experts"]),
            top_k=int(arm_spec["top_k"]),
            use_answer_mode_gate=bool(arm_spec["answer_mode_gate"]),
        )
    ).to(dtype=torch.bfloat16)
    if not arm_spec["answer_mode_gate"]:
        bridge.answer_mode_gate_logits.requires_grad_(False)
    if arm_spec["num_experts"] == 1:
        bridge.answer_mode_embedding.requires_grad_(False)
        bridge.condition_norm.requires_grad_(False)
        bridge.router.requires_grad_(False)
    return Qwen25VLAgriMoE(
        visual_tokenizer,
        Stage2TrainingModel(query_model),
        language_model,
        bridge,
        auxiliary_weight=float(protocol["training"]["auxiliary_weight"]),
        balance_weight=float(protocol["training"]["balance_weight"]),
    ).to(device)


def prepare_batch(
    record: dict[str, Any],
    vocabulary: ConceptVocabulary,
    processor: Any,
    max_sequence_tokens: int,
) -> Qwen25VLAgriMoEBatch:
    image_path = Path(record["image_path"])
    if sha256_file(image_path) != record["image_sha256"]:
        raise ValueError(f"RGB pilot image SHA-256 differs: {image_path}")
    with Image.open(image_path) as source:
        qwen_image = source.convert("RGB").copy()
    resized = vision_functional.resize(qwen_image, [224, 224])
    rgb = vision_functional.pil_to_tensor(resized).float().div_(255.0)
    pair_id = record.get("pair_id")
    agricultural_sample = UnifiedAgriSample(
        sample_id=pair_id or record["sample_id"],
        rgb=rgb,
        sensor_id=f"{record['dataset']}-RGB",
        scale_id="plant-closeup",
        pair_id=pair_id,
        metadata={
            "source_dataset": record["dataset"],
            "official_split": record["split"],
            "image_path": str(image_path),
        },
    )
    agricultural_images = MultimodalCollator(variable_bands="pad")(
        [agricultural_sample]
    )
    semantics = SemanticCollator(vocabulary)([record["semantics"]])
    qwen_inputs, labels, question_ids, _ = qwen_training_inputs(
        processor,
        qwen_image,
        str(record["question"]),
        str(record["answer"]),
        max_sequence_tokens=max_sequence_tokens,
    )
    image_grid = qwen_inputs["image_grid_thw"]
    return Qwen25VLAgriMoEBatch(
        agricultural_images=agricultural_images,
        semantics=semantics,
        qwen_inputs=qwen_inputs,
        question_input_ids=question_ids,
        question_attention_mask=torch.ones_like(question_ids, dtype=torch.bool),
        image_sample_ids=torch.zeros(image_grid.shape[0], dtype=torch.long),
        answer_mode_ids=torch.tensor([int(record["answer_mode_id"])], dtype=torch.long),
        labels=labels,
    )


def parameter_role(name: str) -> str | None:
    if "lora_" in name:
        return "lora"
    if name.startswith("stage2_model."):
        return "query"
    if ".bridge." in name:
        return "bridge"
    return None


def optimizer_for(
    model: nn.Module, training: dict[str, Any]
) -> tuple[torch.optim.Optimizer, dict[str, Any]]:
    grouped: dict[str, list[nn.Parameter]] = defaultdict(list)
    names: dict[str, list[str]] = defaultdict(list)
    invalid = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        role = parameter_role(name)
        if role is None:
            invalid.append(name)
            continue
        grouped[role].append(parameter)
        names[role].append(name)
    if invalid:
        raise RuntimeError(f"unregistered trainable tensors: {invalid[:8]}")
    learning_rates = training["learning_rates"]
    groups = [
        {
            "params": parameters,
            "lr": float(learning_rates[role]),
            "initial_lr": float(learning_rates[role]),
            "role": role,
        }
        for role, parameters in sorted(grouped.items())
    ]
    optimizer = torch.optim.AdamW(
        groups,
        betas=tuple(float(value) for value in training["adam_betas"]),
        eps=float(training["adam_epsilon"]),
        weight_decay=float(training["weight_decay"]),
    )
    audit = {
        role: {
            "tensor_count": len(grouped[role]),
            "parameter_count": sum(parameter.numel() for parameter in grouped[role]),
            "names_sha256": hashlib.sha256("\n".join(sorted(names[role])).encode()).hexdigest(),
            "peak_learning_rate": float(learning_rates[role]),
        }
        for role in sorted(grouped)
    }
    return optimizer, audit


def learning_rate_scale(update: int, total: int, warmup: int) -> float:
    if total <= 0 or warmup < 0 or warmup > total or update < 0 or update >= total:
        raise ValueError("invalid learning-rate schedule position")
    if warmup and update < warmup:
        return float(update + 1) / float(warmup)
    if total == warmup:
        return 1.0
    progress = float(update - warmup) / float(max(total - warmup - 1, 1))
    return 0.5 * (1.0 + math.cos(math.pi * min(max(progress, 0.0), 1.0)))


def set_learning_rates(optimizer: torch.optim.Optimizer, scale: float) -> None:
    for group in optimizer.param_groups:
        group["lr"] = float(group["initial_lr"]) * scale


def forward_model(
    model: nn.Module,
    arm: str,
    batch: Qwen25VLAgriMoEBatch,
) -> dict[str, Any]:
    if ARM_SPECS[arm]["agricultural_branch"]:
        return model(batch)
    output = model(
        **dict(batch.qwen_inputs),
        labels=batch.labels,
        use_cache=False,
    )
    if output.loss is None:
        raise RuntimeError("native Qwen pilot returned no language loss")
    zero = output.loss.float() * 0.0
    return {
        "loss": output.loss.float(),
        "language_loss": output.loss.float(),
        "stage2_loss": zero,
        "bridge_balance_loss": zero,
        "bridge_diagnostics": None,
    }


def gradient_norms(model: nn.Module) -> dict[str, float]:
    squared: dict[str, float] = defaultdict(float)
    for name, parameter in model.named_parameters():
        role = parameter_role(name)
        if role is None or parameter.grad is None:
            continue
        squared[role] += float(parameter.grad.detach().float().square().sum().cpu())
        if ".experts." in name:
            squared["experts"] += float(
                parameter.grad.detach().float().square().sum().cpu()
            )
        if name.endswith("bridge.output_projection.weight"):
            squared["bridge_output_projection"] += float(
                parameter.grad.detach().float().square().sum().cpu()
            )
    return {name: math.sqrt(value) for name, value in squared.items()}


def trainable_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in model.named_parameters()
        if parameter.requires_grad
    }


def load_trainable_state(model: nn.Module, state: dict[str, torch.Tensor]) -> None:
    parameters = dict(model.named_parameters())
    expected = {name for name, parameter in parameters.items() if parameter.requires_grad}
    if set(state) != expected:
        raise ValueError("resume trainable tensor names differ")
    with torch.no_grad():
        for name, value in state.items():
            target = parameters[name]
            if target.shape != value.shape:
                raise ValueError(f"resume tensor shape differs: {name}")
            target.copy_(value.to(device=target.device, dtype=target.dtype))


def save_progress(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    next_exposure: int,
    optimizer_updates: int,
    rows: list[dict[str, Any]],
    gradient_maxima: dict[str, float],
    protocol_sha256: str,
    arm: str,
    mode: str,
) -> None:
    atomic_torch_save(
        path,
        {
            "format_version": 1,
            "protocol_sha256": protocol_sha256,
            "arm": arm,
            "mode": mode,
            "next_exposure": next_exposure,
            "optimizer_updates": optimizer_updates,
            "trainable_state": trainable_state(model),
            "optimizer_state": optimizer.state_dict(),
            "rows": rows,
            "gradient_maxima": gradient_maxima,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(),
            "numpy_rng_state": np.random.get_state(),
            "python_rng_state": random.getstate(),
        },
    )


def restore_progress(
    path: Path,
    *,
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    protocol_sha256: str,
    arm: str,
    mode: str,
) -> tuple[int, int, list[dict[str, Any]], dict[str, float]]:
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if (
        payload.get("format_version") != 1
        or payload.get("protocol_sha256") != protocol_sha256
        or payload.get("arm") != arm
        or payload.get("mode") != mode
    ):
        raise ValueError("resume progress identity differs")
    load_trainable_state(model, payload["trainable_state"])
    optimizer.load_state_dict(payload["optimizer_state"])
    torch.set_rng_state(payload["torch_rng_state"])
    torch.cuda.set_rng_state(payload["cuda_rng_state"])
    np.random.set_state(payload["numpy_rng_state"])
    random.setstate(payload["python_rng_state"])
    return (
        int(payload["next_exposure"]),
        int(payload["optimizer_updates"]),
        list(payload["rows"]),
        dict(payload["gradient_maxima"]),
    )


def mean(values: list[float]) -> float:
    return math.fsum(values) / max(len(values), 1)


def task_expert_mutual_information(joint: torch.Tensor) -> float:
    if joint.numel() == 0 or float(joint.sum()) <= 0:
        return 0.0
    probabilities = joint.double() / joint.double().sum()
    task = probabilities.sum(dim=1, keepdim=True)
    expert = probabilities.sum(dim=0, keepdim=True)
    independent = task * expert
    selected = probabilities > 0
    return float(
        (probabilities[selected] * (probabilities[selected] / independent[selected]).log()).sum()
    )


def main() -> None:
    args = parse_args()
    protocol, protocol_sha256 = load_protocol(args)
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("Qwen2.5-VL-7B RGB pilot requires CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    seed = int(protocol["seed"])
    set_seed(seed)
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()

    inputs = protocol["inputs"]
    paths = {
        name: checked_input(specification, name)
        for name, specification in inputs.items()
        if name != "qwen_model"
    }
    qwen_model = resolve_path(inputs["qwen_model"]["path"])
    if sha256_file(qwen_model / "config.json") != inputs["qwen_model"]["config_sha256"]:
        raise ValueError("Qwen model config identity differs")
    paths["qwen_model"] = qwen_model
    paths["dofa_source_root"] = resolve_path(protocol["runtime"]["dofa_source_root"])
    records, manifest_audit = load_manifest(
        paths["train_manifest"], inputs["train_manifest"]["sha256"]
    )
    execution = protocol["execution"][args.mode]
    exposures = int(execution["train_exposures"])
    accumulation = int(execution["gradient_accumulation"])
    total_updates = int(execution["optimizer_updates"])
    if (
        exposures > len(records)
        or exposures % accumulation
        or exposures // accumulation != total_updates
    ):
        raise ValueError("registered RGB pilot budget is inconsistent")
    records = records[:exposures]

    output_dir = args.output_dir.expanduser().resolve()
    progress_path = output_dir / "progress.pt"
    checkpoint_path = output_dir / "checkpoint_train_only.pt"
    result_path = output_dir / "result.json"
    output_artifacts = (progress_path, checkpoint_path, result_path)
    if args.resume is None and any(path.exists() for path in output_artifacts):
        raise FileExistsError(f"refusing to overwrite RGB pilot: {output_dir}")
    if args.resume is not None and args.resume.expanduser().resolve() != progress_path:
        raise ValueError("resume must use the registered progress path")
    output_dir.mkdir(parents=True, exist_ok=True)

    processor = AutoProcessor.from_pretrained(
        qwen_model,
        local_files_only=True,
        trust_remote_code=False,
        min_pixels=224 * 224,
        max_pixels=224 * 224,
        use_fast=False,
    )
    vocabulary = ConceptVocabulary.load(paths["concept_vocabulary"])
    model = build_model(args.arm, protocol, paths, device)
    model.train()
    optimizer, optimizer_audit = optimizer_for(model, protocol["training"])
    frozen_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    ]
    frozen_versions = {
        name: int(parameter._version) for name, parameter in frozen_parameters
    }
    next_exposure = 0
    optimizer_updates = 0
    rows: list[dict[str, Any]] = []
    gradient_maxima: dict[str, float] = defaultdict(float)
    if args.resume is not None:
        next_exposure, optimizer_updates, rows, restored = restore_progress(
            progress_path,
            model=model,
            optimizer=optimizer,
            protocol_sha256=protocol_sha256,
            arm=args.arm,
            mode=args.mode,
        )
        gradient_maxima.update(restored)
    optimizer.zero_grad(set_to_none=True)

    num_experts = int(ARM_SPECS[args.arm]["num_experts"])
    route_joint = torch.zeros(13, num_experts, dtype=torch.float64)
    top_counts = torch.zeros(num_experts, dtype=torch.long)
    gate_values: list[float] = []
    for row in rows:
        routing = row.get("routing")
        if routing is None:
            continue
        task_id = int(row["task_id"])
        route_joint[task_id] += torch.tensor(routing["probabilities"])
        for expert_id in routing["top_indices"]:
            top_counts[int(expert_id)] += 1
        gate_values.extend(float(value) for value in routing["answer_mode_gates"])

    warmup_updates = int(execution["warmup_updates"])
    save_every = int(execution["save_every_updates"])
    max_sequence_tokens = int(protocol["training"]["max_sequence_tokens"])
    clip_norm = float(protocol["training"]["gradient_clip_norm"])
    for exposure_index in range(next_exposure, exposures):
        if exposure_index % accumulation == 0:
            scale = learning_rate_scale(optimizer_updates, total_updates, warmup_updates)
            set_learning_rates(optimizer, scale)
        record = records[exposure_index]
        batch = prepare_batch(
            record, vocabulary, processor, max_sequence_tokens
        ).to(device)
        output = forward_model(model, args.arm, batch)
        loss = output["loss"]
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite loss at exposure {exposure_index}")
        (loss / accumulation).backward()
        diagnostics = output["bridge_diagnostics"]
        routing = None
        if diagnostics is not None:
            probabilities = diagnostics.probabilities[0].double().cpu()
            route_joint[int(record["task_id"])] += probabilities
            indices = diagnostics.top_indices[0].cpu().tolist()
            for expert_id in indices:
                top_counts[int(expert_id)] += 1
            gates = diagnostics.answer_mode_gates.cpu().tolist()
            gate_values.extend(float(value) for value in gates)
            routing = {
                "probabilities": probabilities.tolist(),
                "top_indices": indices,
                "answer_mode_gates": gates,
            }
        rows.append(
            {
                "exposure": exposure_index + 1,
                "sample_id": record["sample_id"],
                "dataset": record["dataset"],
                "task_id": int(record["task_id"]),
                "answer_mode": record["answer_mode"],
                "total_loss": float(loss.detach().cpu()),
                "language_loss": float(output["language_loss"].detach().cpu()),
                "stage2_loss": float(output["stage2_loss"].detach().cpu()),
                "balance_loss": float(output["bridge_balance_loss"].detach().cpu()),
                "routing": routing,
            }
        )

        if (exposure_index + 1) % accumulation:
            continue
        norms = gradient_norms(model)
        for role, value in norms.items():
            gradient_maxima[role] = max(gradient_maxima[role], value)
        torch.nn.utils.clip_grad_norm_(
            [parameter for parameter in model.parameters() if parameter.requires_grad],
            clip_norm,
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_updates += 1
        if optimizer_updates % save_every == 0 and optimizer_updates < total_updates:
            save_progress(
                progress_path,
                model=model,
                optimizer=optimizer,
                next_exposure=exposure_index + 1,
                optimizer_updates=optimizer_updates,
                rows=rows,
                gradient_maxima=dict(gradient_maxima),
                protocol_sha256=protocol_sha256,
                arm=args.arm,
                mode=args.mode,
            )

    if optimizer_updates != total_updates or len(rows) != exposures:
        raise RuntimeError("RGB pilot did not complete its registered budget")
    required_roles = {"lora"}
    if ARM_SPECS[args.arm]["agricultural_branch"]:
        required_roles.update(("query", "bridge", "bridge_output_projection"))
        if total_updates > 1:
            required_roles.add("experts")
    missing_gradients = sorted(
        role for role in required_roles if gradient_maxima.get(role, 0.0) <= 0
    )
    if missing_gradients:
        raise RuntimeError(f"RGB pilot lacks required gradients: {missing_gradients}")
    frozen_unchanged = frozen_versions == {
        name: int(parameter._version) for name, parameter in frozen_parameters
    }
    if not frozen_unchanged:
        raise RuntimeError("a frozen RGB pilot parameter changed")

    checkpoint = {
        "format_version": 1,
        "scope": "Qwen2.5-VL-7B RGB Train-only causal-control pilot; not final Test model",
        "protocol_sha256": protocol_sha256,
        "mode": args.mode,
        "arm": args.arm,
        "seed": seed,
        "optimizer_updates": optimizer_updates,
        "train_exposures": exposures,
        "trainable_state": trainable_state(model),
        "development_forwards": 0,
        "test_forwards": 0,
    }
    atomic_torch_save(checkpoint_path, checkpoint)
    losses = [float(row["total_loss"]) for row in rows]
    quarter = max(len(losses) // 4, 1)
    group_losses: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        group_losses[f"{row['dataset']}::task_{row['task_id']}"] .append(
            float(row["total_loss"])
        )
    result = {
        "format_version": 1,
        "status": "QWEN25_VL7B_RGB_PILOT_COMPLETED",
        "scope": "Train-only architecture screen; no Development/Test model selection",
        "protocol_sha256": protocol_sha256,
        "mode": args.mode,
        "arm": args.arm,
        "arm_spec": ARM_SPECS[args.arm],
        "seed": seed,
        "manifest": manifest_audit,
        "training": {
            "train_exposures": exposures,
            "optimizer_updates": optimizer_updates,
            "micro_batch_size": 1,
            "gradient_accumulation": accumulation,
            "effective_batch_size": accumulation,
            "max_sequence_tokens": max_sequence_tokens,
            "optimizer_groups": optimizer_audit,
            "peak_memory_mib": torch.cuda.max_memory_allocated(device) / (1024**2),
            "elapsed_seconds": time.time() - started,
        },
        "losses": {
            "mean": mean(losses),
            "first_quarter_mean": mean(losses[:quarter]),
            "last_quarter_mean": mean(losses[-quarter:]),
            "last_minus_first": mean(losses[-quarter:]) - mean(losses[:quarter]),
            "per_dataset_task": {
                name: mean(values) for name, values in sorted(group_losses.items())
            },
        },
        "gradients": dict(sorted(gradient_maxima.items())),
        "routing": (
            None
            if num_experts == 0
            else {
                "top_counts": top_counts.tolist(),
                "mean_answer_mode_gate": mean(gate_values),
                "task_expert_mutual_information": task_expert_mutual_information(
                    route_joint
                ),
            }
        ),
        "invariants": {
            "frozen_parameters_unchanged": frozen_unchanged,
            "native_dense_ffn_replacements": 0,
            "development_forwards": 0,
            "test_forwards": 0,
            "required_gradients_present": not missing_gradients,
        },
        "checkpoint": {
            "path": str(checkpoint_path),
            "sha256": sha256_file(checkpoint_path),
        },
    }
    atomic_write_json(result_path, result)
    if progress_path.exists():
        progress_path.unlink()
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
