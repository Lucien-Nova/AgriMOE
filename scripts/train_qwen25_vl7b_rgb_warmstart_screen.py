#!/usr/bin/env python3
"""Train preregistered A1-warm-started Qwen2.5-VL-7B RGB control arms."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import torch
from torch import nn
from transformers import AutoProcessor

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language import Qwen25VLAgriMoE
from agrimoe.models.moe import (
    AgriculturalBridgeMoE,
    AgriculturalBridgeMoEConfig,
    IdentityCenteredAgriculturalBridgeMoE,
)
from agrimoe.models.query_former import Stage2TrainingModel
from scripts import train_qwen25_vl7b_rgb_pilot as pilot
from scripts.smoke_qwen25_vl7b_agrimoe_train import (
    build_visual_tokenizer,
    load_query_model,
)

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_PROTOCOL = (
    ROOT.parent
    / "实验方案/AgriMoE_Qwen2.5-VL-7B_RGB_DenseWarmStart预注册协议_v1.json"
)
EXPECTED_STATUS = "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_PREREGISTERED"
ARM_SPECS = {
    "b0_dense_continue": {
        "num_experts": 1,
        "top_k": 1,
        "answer_mode_gate": "disabled",
    },
    "b1_warm_moe": {
        "num_experts": 4,
        "top_k": 2,
        "answer_mode_gate": "disabled",
    },
    "b2_warm_moe_gate": {
        "num_experts": 4,
        "top_k": 2,
        "answer_mode_gate": "identity_centered_fp32",
    },
}
_EXPERT_PATTERN = re.compile(r"^(.*\.bridge\.experts\.)\d+(\..*)$")
_FRESH_MOE_MARKERS = (
    ".bridge.condition_norm.",
    ".bridge.answer_mode_embedding.",
    ".bridge.router.",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, default=DEFAULT_PROTOCOL)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "screen"), required=True)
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
            f"warm-start protocol SHA mismatch: expected={args.protocol_sha256} "
            f"observed={observed}"
        )
    protocol = json.loads(path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise PermissionError("warm-start screen protocol is not preregistered")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("parameter_updates_from") != ["train"]
        or int(boundary.get("development_forwards", -1)) != 0
        or int(boundary.get("test_forwards", -1)) != 0
        or boundary.get("test_for_model_selection") is not False
    ):
        raise PermissionError("warm-start screen crosses its Train-only boundary")
    if protocol.get("arms") != ARM_SPECS:
        raise ValueError("warm-start arm definitions differ from implementation")
    for relative_path, expected_sha256 in protocol.get("implementation", {}).items():
        if sha256_file(resolve_path(relative_path)) != expected_sha256:
            raise ValueError(f"registered implementation changed: {relative_path}")
    execution = protocol["execution"][args.mode]
    if args.arm not in tuple(execution["arms"]):
        raise PermissionError(f"{args.arm} is not registered for {args.mode}")
    if args.output_dir.expanduser().resolve() != resolve_path(
        execution["outputs"][args.arm]
    ):
        raise ValueError("warm-start output path differs from registration")
    return protocol, observed


def dense_parent_source_name(target_name: str) -> str:
    match = _EXPERT_PATTERN.match(target_name)
    if match is None:
        return target_name
    return f"{match.group(1)}0{match.group(2)}"


def is_allowed_fresh_moe_parameter(name: str) -> bool:
    return any(marker in name for marker in _FRESH_MOE_MARKERS) or name.endswith(
        ".bridge.answer_mode_gate_logits"
    )


def migrate_dense_parent_state(
    model: nn.Module,
    parent_state: dict[str, torch.Tensor],
    *,
    arm: str,
) -> dict[str, Any]:
    parameters = dict(model.named_parameters())
    target_names = {
        name for name, parameter in parameters.items() if parameter.requires_grad
    }
    consumed: set[str] = set()
    direct: list[str] = []
    replicated: list[str] = []
    fresh: list[str] = []
    with torch.no_grad():
        for name in sorted(target_names):
            source_name = dense_parent_source_name(name)
            source = parent_state.get(source_name)
            if source is None:
                if arm == "b0_dense_continue" or not is_allowed_fresh_moe_parameter(
                    name
                ):
                    raise KeyError(f"unregistered fresh warm-start parameter: {name}")
                fresh.append(name)
                continue
            target = parameters[name]
            if target.shape != source.shape:
                raise ValueError(f"warm-start shape mismatch: {name} <- {source_name}")
            target.copy_(source.to(device=target.device, dtype=target.dtype))
            consumed.add(source_name)
            if source_name == name:
                direct.append(name)
            else:
                replicated.append(name)
    missing_parent = sorted(set(parent_state) - consumed)
    if missing_parent:
        raise ValueError(f"unused dense-parent tensors: {missing_parent[:8]}")
    clone_groups: dict[str, list[str]] = defaultdict(list)
    for name in sorted(target_names):
        if ".bridge.experts." in name:
            clone_groups[dense_parent_source_name(name)].append(name)
    clones_exact = all(
        torch.equal(
            parameters[name].detach().cpu(),
            parent_state[source_name].to(dtype=parameters[name].dtype),
        )
        for source_name, names in clone_groups.items()
        for name in names
    )
    return {
        "arm": arm,
        "parent_tensor_count": len(parent_state),
        "target_trainable_tensor_count": len(target_names),
        "direct_copy_count": len(direct),
        "replicated_expert_tensor_count": len(replicated),
        "fresh_tensor_count": len(fresh),
        "fresh_names_sha256": hashlib.sha256(
            "\n".join(fresh).encode()
        ).hexdigest(),
        "fresh_names": fresh,
        "all_parent_tensors_consumed": not missing_parent,
        "expert_clones_exact": clones_exact,
    }


def build_model(
    arm: str,
    protocol: dict[str, Any],
    paths: dict[str, Path],
    device: torch.device,
) -> tuple[nn.Module, dict[str, Any]]:
    language_model = pilot.build_lora_qwen(paths["qwen_model"], protocol["training"])
    visual_tokenizer = build_visual_tokenizer(
        paths["dofa_checkpoint"], paths["dofa_source_root"], paths["stage1_checkpoint"]
    )
    query_model = load_query_model(
        paths["query_config"], paths["qwen_config"], paths["query_checkpoint"]
    )
    spec = ARM_SPECS[arm]
    config = AgriculturalBridgeMoEConfig(
        num_experts=int(spec["num_experts"]),
        top_k=int(spec["top_k"]),
        use_answer_mode_gate=spec["answer_mode_gate"] != "disabled",
    )
    bridge: AgriculturalBridgeMoE
    if spec["answer_mode_gate"] == "identity_centered_fp32":
        bridge = IdentityCenteredAgriculturalBridgeMoE(config).to(torch.bfloat16)
        bridge.promote_answer_mode_gate_to_float32()
    else:
        bridge = AgriculturalBridgeMoE(config).to(torch.bfloat16)
        bridge.answer_mode_gate_logits.requires_grad_(False)
    if int(spec["num_experts"]) == 1:
        bridge.answer_mode_embedding.requires_grad_(False)
        bridge.condition_norm.requires_grad_(False)
        bridge.router.requires_grad_(False)
    model = Qwen25VLAgriMoE(
        visual_tokenizer,
        Stage2TrainingModel(query_model),
        language_model,
        bridge,
        auxiliary_weight=float(protocol["training"]["auxiliary_weight"]),
        balance_weight=float(protocol["training"]["balance_weight"]),
    ).to(device)
    parent = torch.load(paths["parent_checkpoint"], map_location="cpu", weights_only=False)
    parent_spec = protocol["inputs"]["parent_checkpoint"]
    if (
        parent.get("protocol_sha256") != parent_spec["protocol_sha256"]
        or parent.get("mode") != "pilot"
        or parent.get("arm") != "a1_dense_bridge"
        or int(parent.get("optimizer_updates", -1)) != 96
        or int(parent.get("train_exposures", -1)) != 768
        or int(parent.get("development_forwards", -1)) != 0
        or int(parent.get("test_forwards", -1)) != 0
    ):
        raise ValueError("dense-parent checkpoint lineage differs")
    migration = migrate_dense_parent_state(
        model, parent["trainable_state"], arm=arm
    )
    migration.update(
        {
            "parent_checkpoint_path": str(paths["parent_checkpoint"]),
            "parent_checkpoint_sha256": parent_spec["sha256"],
            "parent_protocol_sha256": parent_spec["protocol_sha256"],
            "answer_mode_gate_dtype": str(model.bridge.answer_mode_gate_logits.dtype),
            "answer_mode_gate_initial_values": model.bridge.answer_mode_gate_logits.detach()
            .float()
            .cpu()
            .tolist(),
        }
    )
    if spec["answer_mode_gate"] == "identity_centered_fp32" and (
        model.bridge.answer_mode_gate_logits.dtype != torch.float32
        or any(migration["answer_mode_gate_initial_values"])
    ):
        raise RuntimeError("identity-centered answer gate is not zero-initialized FP32")
    return model, migration


def parameter_role(name: str) -> str | None:
    if name.endswith(".bridge.answer_mode_gate_logits"):
        return "gate"
    return pilot.parameter_role(name)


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
            "weight_decay": 0.0
            if role == "gate"
            else float(training["weight_decay"]),
            "role": role,
        }
        for role, parameters in sorted(grouped.items())
    ]
    optimizer = torch.optim.AdamW(
        groups,
        betas=tuple(float(value) for value in training["adam_betas"]),
        eps=float(training["adam_epsilon"]),
    )
    audit = {
        role: {
            "tensor_count": len(grouped[role]),
            "parameter_count": sum(p.numel() for p in grouped[role]),
            "names_sha256": hashlib.sha256(
                "\n".join(sorted(names[role])).encode()
            ).hexdigest(),
            "peak_learning_rate": float(learning_rates[role]),
            "weight_decay": 0.0
            if role == "gate"
            else float(training["weight_decay"]),
        }
        for role in sorted(grouped)
    }
    return optimizer, audit


def gradient_norms(model: nn.Module) -> dict[str, float]:
    squared: dict[str, float] = defaultdict(float)
    for name, parameter in model.named_parameters():
        role = parameter_role(name)
        if role is None or parameter.grad is None:
            continue
        value = float(parameter.grad.detach().float().square().sum().cpu())
        squared[role] += value
        if ".experts." in name:
            squared["experts"] += value
        if name.endswith("bridge.output_projection.weight"):
            squared["bridge_output_projection"] += value
    return {name: math.sqrt(value) for name, value in squared.items()}


def gate_summary(
    rows: list[dict[str, Any]], model: Qwen25VLAgriMoE
) -> dict[str, Any]:
    values: dict[str, list[float]] = defaultdict(list)
    for row in rows:
        routing = row["routing"]
        values[str(row["answer_mode"])].extend(routing["answer_mode_gates"])
    logits = model.bridge.answer_mode_gate_logits.detach().float().cpu()
    return {
        "parameter_dtype": str(model.bridge.answer_mode_gate_logits.dtype),
        "final_logits": logits.tolist(),
        "identity_centered_scales": (2.0 * logits.sigmoid()).tolist(),
        "observed_by_answer_mode": {
            mode: {
                "mean": pilot.mean(samples),
                "minimum": min(samples),
                "maximum": max(samples),
            }
            for mode, samples in sorted(values.items())
        },
    }


def routing_specialization_audit(
    rows: list[dict[str, Any]],
    *,
    num_experts: int,
    seed: int,
    permutations: int = 1000,
) -> dict[str, Any]:
    if num_experts == 1:
        return {
            "observed_mutual_information": 0.0,
            "normalized_mutual_information": 0.0,
            "permutation_count": permutations,
            "null_95th_percentile": 0.0,
            "permutation_p_value": 1.0,
        }
    tasks = torch.tensor([int(row["task_id"]) for row in rows], dtype=torch.long)
    probabilities = torch.tensor(
        [row["routing"]["probabilities"] for row in rows], dtype=torch.float64
    )
    task_count = max(int(tasks.max()) + 1, 13)

    def mutual_information(task_ids: torch.Tensor) -> float:
        joint = torch.zeros(task_count, num_experts, dtype=torch.float64)
        joint.index_add_(0, task_ids, probabilities)
        return pilot.task_expert_mutual_information(joint)

    observed = mutual_information(tasks)
    generator = torch.Generator().manual_seed(seed)
    null = [
        mutual_information(tasks[torch.randperm(len(tasks), generator=generator)])
        for _ in range(permutations)
    ]
    null_sorted = sorted(null)
    null_95 = null_sorted[min(math.ceil(0.95 * permutations) - 1, permutations - 1)]
    exceedances = sum(value >= observed for value in null)
    return {
        "observed_mutual_information": observed,
        "normalized_mutual_information": observed / math.log(num_experts),
        "permutation_count": permutations,
        "null_95th_percentile": null_95,
        "permutation_p_value": (exceedances + 1) / (permutations + 1),
    }


def expert_differentiation_audit(bridge: AgriculturalBridgeMoE) -> dict[str, Any]:
    vectors = [
        torch.cat(
            [parameter.detach().float().cpu().flatten() for parameter in expert.parameters()]
        )
        for expert in bridge.experts
    ]
    relative_distances = []
    for left_index, left in enumerate(vectors):
        for right in vectors[left_index + 1 :]:
            denominator = 0.5 * (left.norm() + right.norm()).clamp_min(1e-12)
            relative_distances.append(float((left - right).norm() / denominator))
    return {
        "expert_count": len(vectors),
        "pair_count": len(relative_distances),
        "minimum_pairwise_relative_l2": min(relative_distances, default=0.0),
        "mean_pairwise_relative_l2": pilot.mean(relative_distances),
        "maximum_pairwise_relative_l2": max(relative_distances, default=0.0),
    }


def main() -> None:
    args = parse_args()
    protocol, protocol_sha256 = load_protocol(args)
    if not torch.cuda.is_available() or not args.device.startswith("cuda"):
        raise RuntimeError("warm-start screen requires CUDA")
    device = torch.device(args.device)
    torch.cuda.set_device(device)
    pilot.set_seed(int(protocol["seed"]))
    torch.cuda.reset_peak_memory_stats(device)
    started = time.time()

    inputs = protocol["inputs"]
    paths = {
        name: pilot.checked_input(specification, name)
        for name, specification in inputs.items()
        if name != "qwen_model"
    }
    qwen_model = resolve_path(inputs["qwen_model"]["path"])
    if sha256_file(qwen_model / "config.json") != inputs["qwen_model"][
        "config_sha256"
    ]:
        raise ValueError("Qwen model config identity differs")
    paths["qwen_model"] = qwen_model
    paths["dofa_source_root"] = resolve_path(protocol["runtime"]["dofa_source_root"])
    records, manifest_audit = pilot.load_manifest(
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
        raise ValueError("registered warm-start budget is inconsistent")
    records = records[:exposures]

    output_dir = args.output_dir.expanduser().resolve()
    progress_path = output_dir / "progress.pt"
    checkpoint_path = output_dir / "checkpoint_train_only.pt"
    result_path = output_dir / "result.json"
    if args.resume is None and any(
        path.exists() for path in (progress_path, checkpoint_path, result_path)
    ):
        raise FileExistsError(f"refusing to overwrite warm-start screen: {output_dir}")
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
    model, migration_audit = build_model(args.arm, protocol, paths, device)
    model.train()
    optimizer, optimizer_audit = optimizer_for(model, protocol["training"])
    frozen_parameters = [
        (name, parameter)
        for name, parameter in model.named_parameters()
        if not parameter.requires_grad
    ]
    frozen_versions = {name: int(p._version) for name, p in frozen_parameters}
    next_exposure = 0
    optimizer_updates = 0
    rows: list[dict[str, Any]] = []
    gradient_maxima: dict[str, float] = defaultdict(float)
    if args.resume is not None:
        next_exposure, optimizer_updates, rows, restored = pilot.restore_progress(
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
    for row in rows:
        routing = row["routing"]
        route_joint[int(row["task_id"])] += torch.tensor(routing["probabilities"])
        for expert_id in routing["top_indices"]:
            top_counts[int(expert_id)] += 1

    warmup_updates = int(execution["warmup_updates"])
    save_every = int(execution["save_every_updates"])
    max_tokens = int(protocol["training"]["max_sequence_tokens"])
    clip_norm = float(protocol["training"]["gradient_clip_norm"])
    for exposure_index in range(next_exposure, exposures):
        if exposure_index % accumulation == 0:
            pilot.set_learning_rates(
                optimizer,
                pilot.learning_rate_scale(
                    optimizer_updates, total_updates, warmup_updates
                ),
            )
        record = records[exposure_index]
        batch = pilot.prepare_batch(
            record, vocabulary, processor, max_tokens
        ).to(device)
        output = model(batch)
        loss = output["loss"]
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f"non-finite loss at exposure {exposure_index}")
        (loss / accumulation).backward()
        diagnostics = output["bridge_diagnostics"]
        probabilities = diagnostics.probabilities[0].double().cpu()
        route_joint[int(record["task_id"])] += probabilities
        indices = diagnostics.top_indices[0].cpu().tolist()
        for expert_id in indices:
            top_counts[int(expert_id)] += 1
        routing = {
            "probabilities": probabilities.tolist(),
            "top_indices": indices,
            "answer_mode_gates": diagnostics.answer_mode_gates.float()
            .cpu()
            .tolist(),
        }
        rows.append(
            {
                "exposure": exposure_index + 1,
                "sample_id": record["sample_id"],
                "dataset": record["dataset"],
                "task_id": int(record["task_id"]),
                "answer_mode": record["answer_mode"],
                "answer_mode_id": int(record["answer_mode_id"]),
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
            [p for p in model.parameters() if p.requires_grad], clip_norm
        )
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        optimizer_updates += 1
        if optimizer_updates % save_every == 0 and optimizer_updates < total_updates:
            pilot.save_progress(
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
        raise RuntimeError("warm-start screen did not complete its registered budget")
    required_roles = {"lora", "query", "bridge", "bridge_output_projection", "experts"}
    if ARM_SPECS[args.arm]["answer_mode_gate"] == "identity_centered_fp32":
        required_roles.add("gate")
    missing_gradients = sorted(
        role for role in required_roles if gradient_maxima.get(role, 0.0) <= 0
    )
    if missing_gradients:
        raise RuntimeError(f"warm-start screen lacks gradients: {missing_gradients}")
    frozen_unchanged = frozen_versions == {
        name: int(parameter._version) for name, parameter in frozen_parameters
    }
    if not frozen_unchanged:
        raise RuntimeError("a frozen warm-start parameter changed")

    checkpoint = {
        "format_version": 1,
        "scope": "A1-warm-started RGB Train-only screen; not final Test model",
        "protocol_sha256": protocol_sha256,
        "mode": args.mode,
        "arm": args.arm,
        "seed": int(protocol["seed"]),
        "optimizer_updates": optimizer_updates,
        "train_exposures": exposures,
        "parent_checkpoint_sha256": migration_audit["parent_checkpoint_sha256"],
        "migration_audit": migration_audit,
        "trainable_state": pilot.trainable_state(model),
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
        "status": "QWEN25_VL7B_RGB_DENSE_WARMSTART_SCREEN_COMPLETED",
        "scope": "Train-only causal repair screen; no Development/Test selection",
        "protocol_sha256": protocol_sha256,
        "mode": args.mode,
        "arm": args.arm,
        "arm_spec": ARM_SPECS[args.arm],
        "seed": int(protocol["seed"]),
        "manifest": manifest_audit,
        "migration": migration_audit,
        "training": {
            "train_exposures": exposures,
            "optimizer_updates": optimizer_updates,
            "micro_batch_size": 1,
            "gradient_accumulation": accumulation,
            "effective_batch_size": accumulation,
            "max_sequence_tokens": max_tokens,
            "optimizer_groups": optimizer_audit,
            "peak_memory_mib": torch.cuda.max_memory_allocated(device) / (1024**2),
            "elapsed_seconds": time.time() - started,
        },
        "losses": {
            "mean": pilot.mean(losses),
            "first_quarter_mean": pilot.mean(losses[:quarter]),
            "last_quarter_mean": pilot.mean(losses[-quarter:]),
            "last_minus_first": pilot.mean(losses[-quarter:])
            - pilot.mean(losses[:quarter]),
            "per_dataset_task": {
                name: pilot.mean(values)
                for name, values in sorted(group_losses.items())
            },
        },
        "gradients": dict(sorted(gradient_maxima.items())),
        "routing": {
            "top_counts": top_counts.tolist(),
            "top_fractions": (top_counts.double() / top_counts.sum()).tolist(),
            "task_expert_probability_mass": route_joint.tolist(),
            "specialization": routing_specialization_audit(
                rows,
                num_experts=num_experts,
                seed=int(protocol["seed"]) + 1009,
            ),
            "expert_differentiation": expert_differentiation_audit(model.bridge),
        },
        "answer_mode_gate": gate_summary(rows, model),
        "invariants": {
            "dense_parent_loaded": migration_audit["all_parent_tensors_consumed"],
            "expert_clones_exact_at_initialization": migration_audit[
                "expert_clones_exact"
            ],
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
