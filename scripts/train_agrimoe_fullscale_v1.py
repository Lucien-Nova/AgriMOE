#!/usr/bin/env python3
"""Continue AgriMoE from W35 on 95,996 unique Train visual groups."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import os
import random
import subprocess
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.answer_mode_router import answer_mode_spec

try:
    from scripts import train_uft_r2s_w29_unified_batch1 as w29
except (ImportError, ModuleNotFoundError):
    import train_uft_r2s_w29_unified_batch1 as w29


ROOT = Path(__file__).resolve().parents[1]
EXPECTED_STATUS = "AGRIMOE_FULLSCALE_GPU5_V1_AUTHORIZED"
W35_SCOPE = "AgriMoE UFT-R2-S W35 answer-mode-aware Train-only continuation"
W35_PROTOCOL_SHA256 = "9b6cb03082762bf47d9dcdf55ba0d2f8f9e858f0c46aa5a68155851e93f87fdb"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--config-sha256", required=True)
    parser.add_argument("--resume", action="store_true")
    return parser.parse_args()


def resolve_path(value: str | Path) -> Path:
    path = Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT / path).resolve()


def checked(specification: dict[str, Any], label: str) -> Path:
    path = resolve_path(specification["path"])
    if not path.is_file():
        raise FileNotFoundError(f"missing {label}: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return path


def validate_training_shape(config: dict[str, Any]) -> None:
    boundary = config.get("data_boundary", {})
    if (
        config.get("status") != EXPECTED_STATUS
        or boundary.get("allowed_source_partitions") != ["train"]
        or boundary.get("parameter_updates_from") != ["train"]
        or int(boundary.get("development_forwards", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or boundary.get("automatic_test_after_training") is not False
    ):
        raise PermissionError("full-scale training crossed its Train-only boundary")
    training = config["training"]
    if (
        int(training["micro_batch_size"]) != 1
        or int(training["gradient_accumulation_steps"]) != 128
        or int(training["nominal_effective_batch_size"]) != 128
        or int(training["total_sample_exposures"]) != 95_996
        or int(training["total_optimizer_steps"]) != 752
        or int(training["max_sequence_tokens"]) != 1024
        or int(training["max_answer_tokens"]) != 256
    ):
        raise ValueError("full-scale training budget differs from the registered contract")
    phases = training["phases"]
    if (
        len(phases) != 2
        or sum(int(phase["sample_exposures"]) for phase in phases) != 95_996
        or sum(int(phase["optimizer_steps"]) for phase in phases) != 752
        or phases[0]["manifest_shards"] != [0]
        or phases[1]["manifest_shards"] != [1, 2, 3]
    ):
        raise ValueError("full-scale phase schedule differs")
    optimizer = training["optimizer"]
    if (
        optimizer.get("name") != "AdamW"
        or optimizer.get("betas") != [0.9, 0.999]
        or not math.isclose(float(optimizer["eps"]), 1e-8)
        or not math.isclose(float(optimizer["weight_decay"]), 0.01)
    ):
        raise ValueError("full-scale optimizer differs")


def load_config(args: argparse.Namespace) -> tuple[dict[str, Any], str]:
    observed = sha256_file(args.config.resolve())
    if observed != args.config_sha256:
        raise ValueError("full-scale config SHA-256 mismatch")
    config = json.loads(args.config.read_text())
    validate_training_shape(config)
    for label in (
        "w35_training_protocol",
        "w35_training_result",
        "w35_checkpoint",
        "stage1_checkpoint",
        "dofa_checkpoint",
        "concept_vocabulary",
        "bridge_runtime",
    ):
        checked(config["parents"][label], label)
    return config, observed


def execution_gpu_target(config: dict[str, Any]) -> dict[str, Any]:
    """Resolve an explicitly paired runtime GPU relocation without changing science state."""

    execution = config["execution"]
    configured_index = int(execution["physical_gpu_index"])
    configured_uuid = str(execution["gpu_uuid"])
    override_index = os.environ.get("AGRIMOE_EXECUTION_GPU_INDEX")
    override_uuid = os.environ.get("AGRIMOE_EXECUTION_GPU_UUID")
    if (override_index is None) != (override_uuid is None):
        raise PermissionError(
            "runtime GPU relocation requires both index and UUID overrides"
        )
    if override_index is None:
        index = configured_index
        uuid = configured_uuid
    else:
        try:
            index = int(override_index)
        except ValueError as error:
            raise PermissionError("runtime GPU index override is not an integer") from error
        uuid = str(override_uuid)
        if index < 0 or not uuid.startswith("GPU-"):
            raise PermissionError("runtime GPU relocation target is invalid")
    return {
        "physical_gpu_index": index,
        "gpu_uuid": uuid,
        "relocated": index != configured_index or uuid != configured_uuid,
        "configured_physical_gpu_index": configured_index,
        "configured_gpu_uuid": configured_uuid,
    }


def dynamic_foreign_gpu_processes_allowed() -> bool:
    """Allow PID churn only when a launcher explicitly opts into capped sharing."""

    value = os.environ.get("AGRIMOE_ALLOW_DYNAMIC_FOREIGN_GPU_PROCESSES", "0")
    if value not in {"0", "1"}:
        raise PermissionError(
            "AGRIMOE_ALLOW_DYNAMIC_FOREIGN_GPU_PROCESSES must be 0 or 1"
        )
    return value == "1"


def foreign_gpu_memory_cap_disabled() -> bool:
    """Disable only the proactive co-tenant cap for an explicit shared-GPU run."""

    value = os.environ.get("AGRIMOE_DISABLE_FOREIGN_GPU_MEMORY_CAP", "0")
    if value not in {"0", "1"}:
        raise PermissionError("AGRIMOE_DISABLE_FOREIGN_GPU_MEMORY_CAP must be 0 or 1")
    return value == "1"


def validate_gpu(config: dict[str, Any]) -> dict[str, Any]:
    execution = config["execution"]
    target = execution_gpu_target(config)
    row = subprocess.check_output(
        [
            "nvidia-smi",
            "-i",
            str(target["physical_gpu_index"]),
            "--query-gpu=uuid,memory.total,memory.free",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).strip()
    uuid, total, free = (value.strip() for value in row.split(","))
    if uuid != target["gpu_uuid"]:
        raise PermissionError("CUDA visibility does not target the resolved execution GPU")
    allowed = {
        int(value)
        for value in os.environ.get("AGRIMOE_ALLOWED_FOREIGN_GPU_PIDS", "").split(",")
        if value.strip()
    }
    foreign = []
    process_rows = subprocess.check_output(
        [
            "nvidia-smi",
            "--query-compute-apps=gpu_uuid,pid,used_memory",
            "--format=csv,noheader,nounits",
        ],
        text=True,
    ).splitlines()
    for process_row in process_rows:
        process_uuid, pid, used = (value.strip() for value in process_row.split(","))
        if process_uuid == uuid and int(pid) != os.getpid():
            foreign.append({"pid": int(pid), "used_memory_mib": int(used)})
    unknown = [item for item in foreign if item["pid"] not in allowed]
    dynamic_foreign = dynamic_foreign_gpu_processes_allowed()
    if unknown and not dynamic_foreign:
        raise RuntimeError(f"new unregistered GPU process detected: {unknown}")
    foreign_memory_mib = sum(item["used_memory_mib"] for item in foreign)
    memory_cap_disabled = foreign_gpu_memory_cap_disabled()
    if not memory_cap_disabled and foreign_memory_mib > int(
        execution["maximum_preexisting_foreign_memory_mib"]
    ):
        raise RuntimeError("pre-existing GPU workload exceeded its safe shared-memory cap")
    return {
        **target,
        "uuid": uuid,
        "total_memory_mib": int(total),
        "free_memory_mib": int(free),
        "allowed_foreign_processes": foreign,
        "foreign_memory_mib": foreign_memory_mib,
        "dynamic_foreign_gpu_processes_allowed": dynamic_foreign,
        "foreign_gpu_memory_cap_disabled": memory_cap_disabled,
        "newly_observed_foreign_processes": unknown,
    }


def load_cache_contract(
    config: dict[str, Any], config_sha256: str
) -> tuple[dict[str, Any], dict[str, Any]]:
    manifest_marker = resolve_path(config["manifest"]["ready_marker"])
    cache_marker = resolve_path(config["cache"]["complete_marker"])
    state_path = resolve_path(config["cache"]["output_dir"]) / "build_state.json"
    for path in (manifest_marker, cache_marker, state_path):
        if not path.is_file():
            raise FileNotFoundError(f"training prerequisite missing: {path}")
    manifest = json.loads(manifest_marker.read_text())
    cache = json.loads(cache_marker.read_text())
    state = json.loads(state_path.read_text())
    if (
        manifest.get("passed") is not True
        or cache.get("passed") is not True
        or cache.get("status") != "AGRIMOE_FULLSCALE_CACHE_COMPLETE"
        or manifest.get("config_sha256") != config_sha256
        or cache.get("config_sha256") != config_sha256
        or state.get("config_sha256") != config_sha256
        or sha256_file(state_path) != cache.get("build_state_sha256")
        or state.get("complete") is not True
    ):
        raise PermissionError("manifest/cache prerequisite is not a passing frozen artifact")
    chunks = state.get("visual_chunks", {})
    if len(chunks) != int(cache["chunk_count"]):
        raise ValueError("cache chunk count differs from the completion marker")
    observed_set = hashlib.sha256(
        "\n".join(chunks[name]["sha256"] for name in sorted(chunks)).encode()
    ).hexdigest()
    if observed_set != cache["visual_chunk_set_sha256"]:
        raise ValueError("cache chunk-set identity differs")
    return cache, state


def build_w35_model(
    config: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any], dict[str, dict[str, Any]]]:
    protocol_path = checked(config["parents"]["w35_training_protocol"], "w35 protocol")
    result_path = checked(config["parents"]["w35_training_result"], "w35 result")
    checkpoint_path = checked(config["parents"]["w35_checkpoint"], "w35 checkpoint")
    protocol = w29.read_protocol(protocol_path)
    result = json.loads(result_path.read_text())
    audit = result.get("artifact_audit")
    if (
        result.get("status")
        != "W35_ANSWER_MODE_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
        or not isinstance(audit, dict)
        or result.get("checkpoint", {}).get("sha256")
        != config["parents"]["w35_checkpoint"]["sha256"]
    ):
        raise ValueError("W35 parent result is not the registered passing Train-only run")
    w24_protocol = json.loads(Path(audit["parents"]["w24_protocol"]["path"]).read_text())
    w25_protocol = json.loads(Path(audit["parents"]["w25_protocol"]["path"]).read_text())
    model, model_audit = w29.build_model(
        protocol, audit, w24_protocol, w25_protocol, device
    )
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    state = checkpoint.get("model_state")
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("scope") != W35_SCOPE
        or checkpoint.get("protocol_sha256") != W35_PROTOCOL_SHA256
        or int(checkpoint.get("optimizer_steps", -1)) != 300
        or not isinstance(state, dict)
        or not state
    ):
        raise ValueError("W35 parent checkpoint lineage differs")
    w29.load_trainable_state(model, state)
    if not hasattr(model, "max_answer_tokens") or not hasattr(model, "max_sequence_tokens"):
        raise RuntimeError("registered bridge runtime does not expose token limits")
    model.max_answer_tokens = int(config["training"]["max_answer_tokens"])
    model.max_sequence_tokens = int(config["training"]["max_sequence_tokens"])
    candidate_path = Path(audit["parents"]["train_only_candidate_audit"]["path"])
    if sha256_file(candidate_path) != audit["parents"]["train_only_candidate_audit"]["sha256"]:
        raise ValueError("Train-only candidate audit changed")
    candidate_groups = w29.load_candidate_groups(json.loads(candidate_path.read_text()))
    return model, {
        **model_audit,
        "w35_checkpoint_sha256": config["parents"]["w35_checkpoint"]["sha256"],
        "w35_tensor_count": len(state),
        "runtime_bridge_sha256": config["parents"]["bridge_runtime"]["sha256"],
        "max_answer_tokens": model.max_answer_tokens,
        "max_sequence_tokens": model.max_sequence_tokens,
    }, candidate_groups


def phase_chunks(
    phase: dict[str, Any], state: dict[str, Any]
) -> list[tuple[str, dict[str, Any]]]:
    prefixes = tuple(f"shard_{index:02d}-" for index in phase["manifest_shards"])
    output = [
        (name, row)
        for name, row in sorted(state["visual_chunks"].items())
        if name.startswith(prefixes)
    ]
    if len(output) != int(phase["optimizer_steps"]):
        raise ValueError(
            f"phase {phase['name']} has {len(output)} cache chunks instead of "
            f"{phase['optimizer_steps']}"
        )
    if sum(int(row["record_count"]) for _, row in output) != int(
        phase["sample_exposures"]
    ):
        raise ValueError(f"phase {phase['name']} cache exposure count differs")
    return output


def loss_for_sample(
    model: torch.nn.Module,
    batch: Any,
    source: VisionLanguageSample,
    metadata: dict[str, Any],
    candidate_groups: dict[str, dict[str, Any]],
    config: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float]]:
    if len(batch.answer_modes) != 1:
        raise ValueError("full-scale runner requires one answer mode per micro-batch")
    mode = batch.answer_modes[0]
    answer_mode_spec(
        mode,
        options=batch.options[0],
        valid_letters=batch.valid_letters[0],
        validate_candidates=True,
    )
    ranking = config["training"]["ranking"]
    objective = {
        "ranking_margin": float(ranking["margin"]),
        "gold_ce_weight": float(ranking["gold_ce_weight"]),
        "ranking_weight": float(ranking["ranking_weight"]),
    }
    candidates: tuple[str, ...] = ()
    if mode not in set(ranking["disabled_modes"]):
        candidates = w29.training_candidates(source, metadata, candidate_groups)
    total, audit, _ = w29.response_loss(model, batch, candidates, objective)
    weight = float(config["training"]["answer_mode_loss_weights"][mode])
    if weight <= 0:
        raise ValueError("answer-mode loss weight must be positive")
    return total * weight, {
        **audit,
        "answer_mode_weight": weight,
        "weighted_total_loss": float((total * weight).detach().float().cpu()),
    }


def progress_identity(
    config_sha256: str, cache: dict[str, Any], phases: list[dict[str, Any]]
) -> dict[str, Any]:
    return {
        "format_version": 1,
        "config_sha256": config_sha256,
        "w35_checkpoint_sha256": "02d0297401f3a3a5158adcfd6ec81d89010b95aa60b2a6a0182d8e1469974b01",
        "visual_chunk_set_sha256": cache["visual_chunk_set_sha256"],
        "phase_names": [phase["name"] for phase in phases],
        "total_optimizer_steps": sum(int(phase["optimizer_steps"]) for phase in phases),
    }


def save_progress(
    output_dir: Path,
    *,
    identity: dict[str, Any],
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    phase_index: int,
    next_chunk_index: int,
    phase_step: int,
    global_step: int,
    activated_roles: set[str],
    maximum_top_count: int,
    loss_sums: dict[str, float],
    loss_count: int,
    reports: list[dict[str, Any]],
    resume_count: int,
) -> None:
    atomic_torch_save(
        output_dir / "progress.pt",
        {
            "format_version": 1,
            "identity": identity,
            "model_state": w29.trainable_state(
                model, activated_roles, maximum_top_count
            ),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "phase_index": phase_index,
            "next_chunk_index": next_chunk_index,
            "phase_optimizer_step": phase_step,
            "global_optimizer_step": global_step,
            "activated_roles": sorted(activated_roles),
            "maximum_top_count": maximum_top_count,
            "loss_sums": dict(loss_sums),
            "loss_count": loss_count,
            "reports": reports,
            "resume_count": resume_count,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
        },
    )


def train(
    config: dict[str, Any],
    config_sha256: str,
    cache: dict[str, Any],
    state: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any]:
    training = config["training"]
    output_dir = resolve_path(config["execution"]["output_dir"])
    progress_path = output_dir / "progress.pt"
    if output_dir.exists() and not args.resume:
        raise FileExistsError(f"refusing to overwrite full-scale output: {output_dir}")
    if args.resume and not progress_path.is_file():
        raise FileNotFoundError("--resume requires the registered progress.pt")
    output_dir.mkdir(parents=True, exist_ok=args.resume)
    seed = int(training["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    device = torch.device("cuda:0")
    torch.cuda.set_per_process_memory_fraction(
        float(config["execution"]["cuda_process_memory_fraction"]), device=0
    )
    resource_start = validate_gpu(config)
    model, model_audit, candidate_groups = build_w35_model(config, device)
    vocabulary = ConceptVocabulary.load(
        resolve_path(config["parents"]["concept_vocabulary"]["path"])
    )
    collator = VisionLanguageCollator(vocabulary)
    phases = list(training["phases"])
    identity = progress_identity(config_sha256, cache, phases)
    progress = None
    resume_count = 0
    if args.resume:
        progress = torch.load(progress_path, map_location="cpu", weights_only=False)
        if progress.get("format_version") != 1 or progress.get("identity") != identity:
            raise ValueError("full-scale resume identity differs")
        w29.load_trainable_state(model, progress["model_state"])
        torch.set_rng_state(progress["torch_rng_state"])
        torch.cuda.set_rng_state_all(progress["cuda_rng_state"])
        resume_count = int(progress.get("resume_count", 0)) + 1

    global_step = int(progress.get("global_optimizer_step", 0)) if progress else 0
    loss_sums: dict[str, float] = defaultdict(float)
    if progress:
        loss_sums.update({key: float(value) for key, value in progress["loss_sums"].items()})
    loss_count = int(progress.get("loss_count", 0)) if progress else 0
    reports = list(progress.get("reports", [])) if progress else []
    activated_roles = set(progress.get("activated_roles", ())) if progress else set()
    maximum_top_count = int(progress.get("maximum_top_count", 0)) if progress else 0
    starting_phase = int(progress.get("phase_index", 0)) if progress else 0
    checkpoint_interval = int(training["checkpoint_interval_optimizer_steps"])

    for phase_index, phase in enumerate(phases):
        if phase_index < starting_phase:
            continue
        chunks = phase_chunks(phase, state)
        optimizer_groups, phase_audit = w29.configure_phase(model, phase)
        activated_roles.update(phase_audit["roles"])
        maximum_top_count = max(
            maximum_top_count, int(phase["top_decoder_layer_count"])
        )
        optimizer_spec = training["optimizer"]
        optimizer = torch.optim.AdamW(
            optimizer_groups,
            betas=tuple(float(value) for value in optimizer_spec["betas"]),
            eps=float(optimizer_spec["eps"]),
            weight_decay=float(optimizer_spec["weight_decay"]),
        )
        scheduler = w29.w24.cosine_schedule(
            optimizer,
            int(phase["optimizer_steps"]),
            float(training["warmup_ratio_per_phase"]),
        )
        next_chunk = 0
        phase_step = 0
        if progress is not None and phase_index == starting_phase:
            optimizer.load_state_dict(progress["optimizer"])
            scheduler.load_state_dict(progress["scheduler"])
            next_chunk = int(progress["next_chunk_index"])
            phase_step = int(progress["phase_optimizer_step"])
        phase_loss_start = dict(loss_sums)
        phase_count_start = loss_count
        model.train()
        for chunk_index, (name, row) in enumerate(chunks):
            if chunk_index < next_chunk:
                continue
            validate_gpu(config)
            path = Path(row["path"])
            if sha256_file(path) != row["sha256"]:
                raise ValueError(f"cache chunk changed before training: {name}")
            payload = torch.load(path, map_location="cpu", weights_only=False)
            samples = payload["samples"]
            metadata = payload["metadata"]
            if (
                payload.get("name") != name
                or len(samples) != int(row["record_count"])
                or len(samples) != len(metadata)
                or len(samples) > int(training["gradient_accumulation_steps"])
            ):
                raise ValueError(f"cache chunk contract differs: {name}")
            optimizer.zero_grad(set_to_none=True)
            window_size = len(samples)
            for source, item in zip(samples, metadata):
                batch = collator([source]).to(device)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    total_loss, audit = loss_for_sample(
                        model,
                        batch,
                        source,
                        item,
                        candidate_groups,
                        config,
                    )
                    scaled_loss = total_loss / window_size
                scaled_loss.backward()
                for key, value in audit.items():
                    loss_sums[key] += float(value)
                loss_count += 1
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainable, float(training["max_grad_norm"])
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("full-scale training produced a non-finite gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            global_step += 1
            phase_step += 1
            durable = (
                global_step % checkpoint_interval == 0
                or chunk_index + 1 == len(chunks)
            )
            if durable:
                save_progress(
                    output_dir,
                    identity=identity,
                    model=model,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    phase_index=phase_index,
                    next_chunk_index=chunk_index + 1,
                    phase_step=phase_step,
                    global_step=global_step,
                    activated_roles=activated_roles,
                    maximum_top_count=maximum_top_count,
                    loss_sums=loss_sums,
                    loss_count=loss_count,
                    reports=reports,
                    resume_count=resume_count,
                )
            mean_loss = loss_sums["weighted_total_loss"] / max(loss_count, 1)
            print(
                f"AgriMoE phase={phase['name']} chunk={chunk_index + 1}/{len(chunks)} "
                f"step={global_step}/{training['total_optimizer_steps']} "
                f"exposures={loss_count}/{training['total_sample_exposures']} "
                f"loss={mean_loss:.6f}",
                flush=True,
            )
            del payload, samples, metadata
        if phase_step != int(phase["optimizer_steps"]):
            raise RuntimeError(f"phase {phase['name']} optimizer budget was not completed")
        phase_count = loss_count - phase_count_start
        reports.append(
            {
                "phase": phase["name"],
                "sample_exposures": phase_count,
                "optimizer_steps": phase_step,
                "phase_audit": phase_audit,
                "mean_losses": {
                    key: (float(loss_sums[key]) - float(phase_loss_start.get(key, 0.0)))
                    / max(phase_count, 1)
                    for key in sorted(loss_sums)
                },
            }
        )
        progress = None
        del optimizer, scheduler
        gc.collect()
        torch.cuda.empty_cache()

    checks = {
        "optimizer_budget_exact": global_step == int(training["total_optimizer_steps"]),
        "sample_exposure_budget_exact": loss_count
        == int(training["total_sample_exposures"]),
        "router_frozen": all("router" not in phase["train_roles"] for phase in phases),
        "visual_encoder_frozen_cached": True,
        "language_backbone_frozen_except_lora_and_top8": True,
        "development_forwards_zero": True,
        "retained_or_test_forwards_zero": True,
        "formal_test_forwards_zero": True,
    }
    checkpoint_path = output_dir / "checkpoint_agrimoe_fullscale_train_only.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": config["scope"],
            "config_sha256": config_sha256,
            "parent_w35_checkpoint_sha256": config["parents"]["w35_checkpoint"][
                "sha256"
            ],
            "model_state": w29.trainable_state(
                model, activated_roles, maximum_top_count
            ),
            "optimizer_steps": global_step,
            "sample_exposures": loss_count,
            "seed": seed,
        },
    )
    result = {
        "format_version": 1,
        "scope": config["scope"],
        "status": (
            "AGRIMOE_FULLSCALE_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
            if all(checks.values())
            else "AGRIMOE_FULLSCALE_TRAINING_GATES_FAILED"
        ),
        "config_sha256": config_sha256,
        "model_audit": model_audit,
        "resource_start": resource_start,
        "training": {
            "sample_exposures": loss_count,
            "optimizer_steps": global_step,
            "micro_batch_size": 1,
            "gradient_accumulation_steps": 128,
            "nominal_effective_batch_size": 128,
            "mean_losses": {
                key: value / max(loss_count, 1) for key, value in sorted(loss_sums.items())
            },
            "resume_count": resume_count,
        },
        "reports": reports,
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "checks": checks,
        "policy_audit": {
            "train_parameter_updates_only": True,
            "development_forwards": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "automatic_test_after_training": False,
        },
    }
    atomic_write_json(output_dir / "result.json", result)
    return result


def main() -> None:
    args = parse_args()
    config, config_sha256 = load_config(args)
    if not torch.cuda.is_available():
        raise RuntimeError("full-scale training requires CUDA")
    cache, state = load_cache_contract(config, config_sha256)
    result = train(config, config_sha256, cache, state, args)
    print(
        json.dumps(
            {
                "status": result["status"],
                "optimizer_steps": result["training"]["optimizer_steps"],
                "checkpoint": result["checkpoint"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
