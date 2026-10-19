#!/usr/bin/env python3
"""Train the fresh-parent AgriMoE model under the locked Track B exposure contract."""

from __future__ import annotations

import argparse
import gc
import json
import logging
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.data.track_b import balanced_interleave
from agrimoe.models.language import QwenVisionLanguageBridge
from agrimoe.models.moe.qwen_revision2 import QwenRevision2MoEController
from agrimoe.models.moe.semantic_revision2 import Revision2SemanticMoEConfig
from agrimoe.models.query_former import Stage2QueryModel, Stage2TrainingModel
from agrimoe.trainers.objective_aligned_vlm_trainer import objective_aligned_loss

try:
    from scripts.train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import UNIFIED_TASKS, load_query_config

ROOT = Path(__file__).resolve().parents[1]
STAGE1_SHA256 = "f2ffa5f75ece3be8ada5924fd028c4c952aea1f6c71a36e0edb232fd2194625f"
TOTAL_TRAIN = 23_999
EPOCHS = 4
UPDATES_PER_EPOCH = 188
TOTAL_UPDATES = 752
EFFECTIVE_BATCH = 128
WARMUP_UPDATES = 38


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "train"), required=True)
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--cache-audit", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--moe-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--accumulation-steps", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=2)
    return parser.parse_args()


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def _is_moe_parameter(name: str) -> bool:
    return (
        ".mlp.router." in name
        or ".mlp.condition_encoder." in name
        or ".mlp.specialists." in name
    )


def _is_lora_parameter(name: str) -> bool:
    return ".lora_" in name


def _build_moe_config(path: Path, vocabulary_size: int) -> Revision2SemanticMoEConfig:
    payload = json.loads(path.read_text())
    if payload.get("mode") != "m4_agrimoe_semantic_top2" or not payload.get("enabled"):
        raise ValueError("AgriMoE Track B requires the enabled semantic Top-2 configuration")
    values = {
        "hidden_size": 2048,
        "num_tasks": len(UNIFIED_TASKS),
        "num_concepts": vocabulary_size,
        "num_modalities": 3,
        "condition_dim": int(payload.get("condition_dim", 128)),
        "num_specialists": int(payload.get("num_specialists", 4)),
        "top_k": int(payload.get("top_k", 2)),
        "capacity_factor": float(payload.get("capacity_factor", 1.25)),
        "router_noise": float(payload.get("router_noise", 0.01)),
        "initialization_noise": float(payload.get("initialization_noise", 1e-4)),
        "balance_weight": float(payload.get("balance_weight", 0.01)),
        "z_loss_weight": float(payload.get("z_loss_weight", 0.001)),
        "specialist_adapter_rank": int(payload.get("specialist_adapter_rank", 16)),
        "use_task_condition": bool(payload.get("use_task_condition", True)),
        "use_concept_condition": bool(payload.get("use_concept_condition", True)),
        "use_modality_condition": bool(payload.get("use_modality_condition", True)),
        "use_visual_condition": bool(payload.get("use_visual_condition", True)),
        "visual_feature_dim": int(payload.get("visual_feature_dim", 128)),
        "max_task_scale": float(payload.get("max_task_scale", 0.5)),
        "max_concept_scale": float(payload.get("max_concept_scale", 0.5)),
        "max_modality_scale": float(payload.get("max_modality_scale", 0.5)),
        "max_visual_scale": float(payload.get("max_visual_scale", 0.5)),
        "semantic_start_fraction": float(payload.get("semantic_start_fraction", 0.6)),
        "semantic_ramp_fraction": float(payload.get("semantic_ramp_fraction", 0.2)),
        "freeze_token_router_after_semantic_start": bool(
            payload.get("freeze_token_router_after_semantic_start", False)
        ),
        "task_mi_weight": float(payload.get("task_mi_weight", 0.0)),
        "router_warmup_fraction": float(payload.get("router_warmup_fraction", 0.05)),
        "router_noise_end_fraction": float(payload.get("router_noise_end_fraction", 0.85)),
    }
    return Revision2SemanticMoEConfig(**values)


def build_model(
    args: argparse.Namespace,
    vocabulary: ConceptVocabulary,
    device: torch.device,
) -> QwenVisionLanguageBridge:
    _, query_config = load_query_config(args.query_config)
    query_model = Stage2QueryModel(
        visual_dim=256,
        hidden_dim=128,
        output_dim=256,
        num_tasks=len(UNIFIED_TASKS),
        concept_vocabulary_size=vocabulary.size,
        text_embedding_dim=2048,
        query_config=query_config,
        num_layers=2,
        num_heads=4,
    )
    bridge = QwenVisionLanguageBridge.from_pretrained(
        Stage2TrainingModel(query_model),
        args.qwen_model,
        query_output_dim=256,
        use_lora=True,
        lora_rank=16,
        max_answer_tokens=256,
        max_sequence_tokens=1024,
    )
    moe_config = _build_moe_config(args.moe_config, vocabulary.size)
    bridge.moe_controller = QwenRevision2MoEController.install(
        bridge.language_model, moe_config, layer_fraction=1 / 3
    )
    return bridge.to(device)


def _load_cache(args: argparse.Namespace) -> dict[str, Any]:
    audit = json.loads(args.cache_audit.read_text())
    if audit.get("status") != "PASS" or audit.get("sealed_test_used") is not False:
        raise PermissionError("AgriMoE cache audit is not a Train/Calibration-only PASS")
    observed_sha = audit.get("cache_sha256")
    if not observed_sha:
        raise ValueError("cache audit does not contain a SHA-256")
    actual_sha = sha256_file(args.cache_path)
    if actual_sha != observed_sha:
        raise ValueError(
            f"cache SHA-256 mismatch: audit={observed_sha} actual={actual_sha}"
        )
    cache = load_private_mmap_cache(args.cache_path)
    if not isinstance(cache, dict) or cache.get("provenance", {}).get("selection", {}).get(
        "sealed_test_used"
    ) is not False:
        raise PermissionError("cache provenance indicates sealed Test use")
    if cache.get("provenance", {}).get("stage1_checkpoint", {}).get("sha256") != STAGE1_SHA256:
        raise ValueError("cache was not built from the registered Stage 1 checkpoint")
    if args.mode == "train" and len(cache.get("train", ())) != TOTAL_TRAIN:
        raise ValueError("cache Train count does not match the frozen Track B contract")
    return cache


def _split_by_dataset(samples: list[VisionLanguageSample]) -> dict[str, list[VisionLanguageSample]]:
    groups = {"CDDM": [], "PlantExpertVQA": []}
    for sample in samples:
        sample_id = sample.stage2.sample_id
        if sample_id.startswith("cddm::"):
            groups["CDDM"].append(sample)
        elif sample_id.startswith("plantexpertvqa::"):
            groups["PlantExpertVQA"].append(sample)
        else:
            raise ValueError(f"unknown cached Track B sample identity: {sample_id}")
    if any(not values for values in groups.values()):
        raise ValueError("both frozen Track B datasets must be present")
    return groups


def _parameter_groups(
    model: torch.nn.Module,
) -> tuple[list[dict[str, Any]], dict[str, list[str]], set[str]]:
    groups: dict[str, list[tuple[str, torch.nn.Parameter]]] = {
        "bridge": [],
        "lora": [],
        "moe": [],
    }
    for name, parameter in model.named_parameters():
        if _is_moe_parameter(name):
            groups["moe"].append((name, parameter))
        elif _is_lora_parameter(name):
            groups["lora"].append((name, parameter))
        elif parameter.requires_grad:
            groups["bridge"].append((name, parameter))
    if not groups["bridge"] or not groups["lora"] or not groups["moe"]:
        raise RuntimeError("AgriMoE parameter groups are incomplete")
    lr = {"bridge": 0.0, "lora": 0.0, "moe": 0.0}
    optimizer_groups = [
        {"name": name, "params": [parameter for _, parameter in values], "lr": lr[name]}
        for name, values in groups.items()
    ]
    names = {name: [item[0] for item in values] for name, values in groups.items()}
    checkpoint_names = set(names["bridge"] + names["lora"] + names["moe"])
    return optimizer_groups, names, checkpoint_names


def _set_phase(
    model: QwenVisionLanguageBridge,
    names: dict[str, list[str]],
    *,
    train_adaptation: bool,
) -> None:
    parameters = dict(model.named_parameters())
    for name in names["bridge"]:
        parameters[name].requires_grad_(True)
    for name in names["lora"]:
        parameters[name].requires_grad_(train_adaptation)
    for name in names["moe"]:
        parameters[name].requires_grad_(train_adaptation)


def _set_learning_rates(optimizer: torch.optim.Optimizer, update: int) -> dict[str, float]:
    if update <= 0 or update > TOTAL_UPDATES:
        raise ValueError("global optimizer update is outside the frozen budget")
    if update <= WARMUP_UPDATES:
        bridge_lr = 2e-5 * update / WARMUP_UPDATES
    elif update <= UPDATES_PER_EPOCH:
        bridge_lr = 2e-5
    else:
        bridge_lr = 1e-5
    lora_lr = 0.0 if update <= UPDATES_PER_EPOCH else 1e-5
    moe_lr = 0.0 if update <= UPDATES_PER_EPOCH else 1e-4
    values = {"bridge": bridge_lr, "lora": lora_lr, "moe": moe_lr}
    for group in optimizer.param_groups:
        group["lr"] = values[str(group["name"])]
    return values


def _save_checkpoint(
    model: torch.nn.Module,
    output_dir: Path,
    epoch: int,
    checkpoint_names: set[str],
    state: dict[str, Any],
) -> None:
    payload = {
        "trainable_model": {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
            if name in checkpoint_names
        },
        "next_epoch": epoch + 1,
        "trainer_state": state,
    }
    torch.save(payload, output_dir / f"checkpoint_epoch_{epoch + 1:02d}.pt")
    torch.save(payload, output_dir / "checkpoint_trainable.pt")


def preflight(args: argparse.Namespace, cache: dict[str, Any]) -> dict[str, Any]:
    if args.batch_size <= 0 or args.accumulation_steps <= 0:
        raise ValueError("preflight batch settings must be positive")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    device = torch.device("cuda")
    model = build_model(args, vocabulary, device)
    model.train()
    collator = VisionLanguageCollator(vocabulary)
    samples = cache["train"][: args.batch_size]
    batch = collator(samples).to(device)
    model.moe_controller.set_training_progress(0.0)
    torch.cuda.reset_peak_memory_stats(device)
    output = model(batch)
    loss = output["per_sample_language_loss"].mean() + 0.2 * output["stage2_loss"] + output["moe_loss"]
    loss.backward()
    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    finite = bool(torch.isfinite(loss).item())
    gradient_count = sum(parameter.grad is not None for parameter in trainable)
    report = {
        "status": "PASS" if finite and gradient_count else "FAIL",
        "batch_size": args.batch_size,
        "effective_batch_size_if_locked": args.batch_size * args.accumulation_steps,
        "loss": float(loss.detach().cpu()),
        "gradient_parameter_tensors": gradient_count,
        "trainable_parameter_tensors": len(trainable),
        "allocated_memory_bytes": torch.cuda.max_memory_allocated(device),
        "reserved_memory_bytes": torch.cuda.max_memory_reserved(device),
        "sealed_test_forward_count": 0,
    }
    args.output_dir.mkdir(parents=True, exist_ok=False)
    (args.output_dir / "preflight_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False) + "\n"
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if report["status"] != "PASS":
        raise RuntimeError(f"AgriMoE preflight failed: {report}")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return report


def train(args: argparse.Namespace, cache: dict[str, Any]) -> dict[str, Any]:
    if args.batch_size * args.accumulation_steps != EFFECTIVE_BATCH:
        raise ValueError("physical batch multiplied by accumulation must equal 128")
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite AgriMoE output: {args.output_dir}")
    seed_everything(args.seed)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    device = torch.device("cuda")
    model = build_model(args, vocabulary, device)
    optimizer_groups, names, checkpoint_names = _parameter_groups(model)
    optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=0.01)
    _set_phase(model, names, train_adaptation=False)
    data_groups = _split_by_dataset(cache["train"])
    collator = VisionLanguageCollator(vocabulary)
    args.output_dir.mkdir(parents=True, exist_ok=False)
    run_config = {
        "stage": "fresh-parent AgriMoE Track B formal training",
        "seed": args.seed,
        "cache_path": str(args.cache_path.resolve()),
        "qwen_model": str(args.qwen_model.resolve()),
        "query_config": str(args.query_config.resolve()),
        "moe_config": str(args.moe_config.resolve()),
        "training": {
            "epochs": EPOCHS,
            "train_records_per_epoch": TOTAL_TRAIN,
            "batch_size": args.batch_size,
            "accumulation_steps": args.accumulation_steps,
            "effective_batch_size": EFFECTIVE_BATCH,
            "updates_per_epoch": UPDATES_PER_EPOCH,
            "total_updates": TOTAL_UPDATES,
            "max_answer_tokens": 256,
            "max_sequence_tokens": 1024,
            "objective": "sample-balanced",
        },
        "initialization": {
            "stage1_sha256": STAGE1_SHA256,
            "query_former": "fresh",
            "projector": "fresh",
            "lora": "fresh rank-16 q_proj/v_proj",
            "moe_router_and_expert_deltas": "fresh",
            "sealed_test_forward_count": 0,
        },
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(run_config, indent=2, ensure_ascii=False) + "\n"
    )
    history: list[dict[str, Any]] = []
    global_update = 0
    torch.cuda.reset_peak_memory_stats(device)
    for epoch in range(EPOCHS):
        adapting = epoch > 0
        _set_phase(model, names, train_adaptation=adapting)
        model.train()
        ordered = balanced_interleave(data_groups, seed=args.seed, epoch=epoch)
        loader = DataLoader(
            ordered,
            batch_size=args.batch_size,
            shuffle=False,
            collate_fn=collator,
            num_workers=args.num_workers,
            pin_memory=True,
        )
        expected_updates = int(np.ceil(len(loader) / args.accumulation_steps))
        if expected_updates != UPDATES_PER_EPOCH:
            raise RuntimeError(
                f"update budget drifted for batch={args.batch_size}, accumulation={args.accumulation_steps}: "
                f"{expected_updates} != {UPDATES_PER_EPOCH}"
            )
        optimizer.zero_grad(set_to_none=True)
        loss_sum = 0.0
        batch_count = 0
        for batch_index, batch in enumerate(loader, start=1):
            # VisionLanguageBatch owns the nested Stage2 tensors and exposes a
            # device-only ``to`` method; non_blocking is not part of that contract.
            batch = batch.to(device)
            if adapting:
                model.moe_controller.set_training_progress(
                    global_update / max(TOTAL_UPDATES - 1, 1)
                )
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(batch)
                total_loss, objective_language_loss = objective_aligned_loss(
                    output,
                    objective="sample-balanced",
                    auxiliary_weight=float(model.auxiliary_weight),
                )
            group_start = ((batch_index - 1) // args.accumulation_steps) * args.accumulation_steps
            group_size = min(args.accumulation_steps, len(loader) - group_start)
            (total_loss / group_size).backward()
            loss_sum += float(total_loss.detach().cpu())
            batch_count += 1
            should_step = batch_index % args.accumulation_steps == 0 or batch_index == len(loader)
            if not should_step:
                continue
            global_update += 1
            learning_rates = _set_learning_rates(optimizer, global_update)
            trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if global_update % 10 == 0 or global_update in {1, 38, 188, 189, TOTAL_UPDATES}:
                logging.info(
                    "seed=%d epoch=%d update=%d/%d loss=%.6f objective=%.6f "
                    "lr_bridge=%.3g lr_lora=%.3g lr_moe=%.3g",
                    args.seed,
                    epoch + 1,
                    global_update,
                    TOTAL_UPDATES,
                    float(total_loss.detach().cpu()),
                    float(objective_language_loss.detach().cpu()),
                    learning_rates["bridge"],
                    learning_rates["lora"],
                    learning_rates["moe"],
                )
        if global_update != (epoch + 1) * UPDATES_PER_EPOCH:
            raise RuntimeError("epoch ended with an incorrect global optimizer update count")
        record = {
            "epoch": epoch + 1,
            "phase": "bridge_warmup" if epoch == 0 else "bridge_lora_moe_adaptation",
            "sample_exposures": len(ordered),
            "mean_loss": loss_sum / max(batch_count, 1),
            "optimizer_updates": global_update,
            "peak_allocated_memory_bytes": torch.cuda.max_memory_allocated(device),
            "peak_reserved_memory_bytes": torch.cuda.max_memory_reserved(device),
        }
        history.append(record)
        state = {
            "global_optimizer_updates": global_update,
            "history": history,
            "sealed_test_forward_count": 0,
        }
        _save_checkpoint(model, args.output_dir, epoch, checkpoint_names, state)
        (args.output_dir / "history.json").write_text(
            json.dumps(history, indent=2, ensure_ascii=False) + "\n"
        )
    if global_update != TOTAL_UPDATES:
        raise RuntimeError("AgriMoE training did not complete the registered update budget")
    summary = {
        "status": "PASS",
        "seed": args.seed,
        "epochs": EPOCHS,
        "train_records_per_epoch": TOTAL_TRAIN,
        "total_optimizer_updates": global_update,
        "effective_batch_size": EFFECTIVE_BATCH,
        "batch_size": args.batch_size,
        "accumulation_steps": args.accumulation_steps,
        "history": history,
        "checkpoint": str((args.output_dir / "checkpoint_trainable.pt").resolve()),
        "sealed_test_forward_count": 0,
        "sealed_test_used": False,
    }
    (args.output_dir / "train_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False) + "\n"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    return summary


def main() -> None:
    args = parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("AgriMoE Track B requires CUDA")
    cache = _load_cache(args)
    if args.mode == "preflight":
        preflight(args, cache)
    else:
        train(args, cache)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    main()
