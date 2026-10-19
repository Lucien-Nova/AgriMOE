#!/usr/bin/env python3
"""Train a Train-only visual-utility candidate with a paired no-visual margin."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as functional
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.query_former import visual_anchor_alignment_loss
from scripts.train_evaluate_uft_r2s_factor import (
    R2SCacheDataset,
    balanced_indices,
    shared_dense_only,
)
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    build_strong_baseline,
    category_cross_entropy,
    category_slices,
    configure_trainable,
    load_potential_state,
    potential_state,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--r6-run-dir", type=Path, required=True)
    parser.add_argument("--u2-checkpoint", type=Path, required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--r5-model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--accumulation-steps", type=int, default=2)
    parser.add_argument("--checkpoint-interval", type=int, default=25)
    parser.add_argument("--max-optimizer-steps", type=int, default=0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def model_args(args: argparse.Namespace) -> SimpleNamespace:
    """Expose only the fields required by the existing audited model builder."""

    return SimpleNamespace(
        seed=args.seed,
        r6_run_dir=args.r6_run_dir,
        u2_checkpoint=args.u2_checkpoint,
        qwen_model=args.qwen_model,
        concept_vocabulary=args.concept_vocabulary,
        query_config=args.query_config,
        r5_model_config=args.r5_model_config,
    )


def load_protocol(args: argparse.Namespace) -> dict[str, Any]:
    """Verify immutable inputs before any Train-only forward is performed."""

    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite W21 output: {args.output_dir}")
    if args.batch_size <= 0 or args.accumulation_steps <= 0 or args.checkpoint_interval <= 0:
        raise ValueError("batch, accumulation, and checkpoint interval must be positive")
    if args.max_optimizer_steps < 0:
        raise ValueError("maximum optimizer steps cannot be negative")
    if sha256_file(args.protocol) != args.protocol_sha256:
        raise ValueError("W21 protocol SHA-256 mismatch")
    if sha256_file(args.cache) != args.cache_sha256:
        raise ValueError("W21 cache SHA-256 mismatch")
    protocol = json.loads(args.protocol.read_text())
    if protocol.get("status") != "TRAIN_ONLY_TUNING_CANDIDATE":
        raise ValueError("W21 protocol does not authorize Train-only tuning")
    if args.seed not in protocol["seeds"]:
        raise ValueError("W21 seed is not preregistered")
    if args.batch_size != int(protocol["training"]["micro_batch_size"]):
        raise ValueError("micro-batch size differs from W21 protocol")
    if args.accumulation_steps != int(protocol["training"]["accumulation_steps"]):
        raise ValueError("gradient accumulation differs from W21 protocol")
    if args.checkpoint_interval != int(protocol["training"]["checkpoint_interval"]):
        raise ValueError("checkpoint interval differs from W21 protocol")
    if args.smoke:
        if not args.max_optimizer_steps:
            raise ValueError("W21 smoke requires a bounded optimizer-step budget")
    elif args.max_optimizer_steps:
        raise ValueError("full W21 tuning must use the complete Train-only budget")
    if args.cache_sha256 != protocol["inputs"]["cache"]["sha256"]:
        raise ValueError("W21 cache differs from the preregistered input")

    seed_inputs = protocol["inputs"]["seed_parents"][str(args.seed)]
    locked = {
        "r6_run_config": args.r6_run_dir / "run_config.json",
        "r6_checkpoint": args.r6_run_dir / "checkpoint_trainable.pt",
        "u2_checkpoint": args.u2_checkpoint,
    }
    for name, path in locked.items():
        if sha256_file(path) != seed_inputs[name]["sha256"]:
            raise ValueError(f"{name} differs from W21 seed parent")
    common = {
        "concept_vocabulary": args.concept_vocabulary,
        "query_config": args.query_config,
        "r5_model_config": args.r5_model_config,
    }
    for name, path in common.items():
        if sha256_file(path) != protocol["inputs"][name]["sha256"]:
            raise ValueError(f"{name} differs from W21 protocol")
    for relative, expected in protocol["inputs"]["qwen_model_files"].items():
        if sha256_file(args.qwen_model / relative) != expected:
            raise ValueError(f"Qwen model file differs from W21 protocol: {relative}")
    code_root = Path(__file__).resolve().parents[1]
    for relative, expected in protocol["implementation_sha256"].items():
        if sha256_file(code_root / relative) != expected:
            raise ValueError(f"W21 implementation changed after registration: {relative}")
    return protocol


def ordered_train_indices(
    payload: dict[str, Any], protocol: dict[str, Any], seed: int, epoch: int, smoke: bool
) -> list[int]:
    per_group = int(
        protocol["training"][
            "smoke_samples_per_dataset_task" if smoke else "samples_per_dataset_task"
        ]
    )
    indices = balanced_indices(payload, "train", per_group)
    generator = torch.Generator().manual_seed(seed + epoch * 10_003)
    order = torch.randperm(len(indices), generator=generator).tolist()
    return [indices[position] for position in order]


def visual_utility_margin(
    matched_loss: torch.Tensor,
    no_visual_loss: torch.Tensor,
    margin: float,
) -> torch.Tensor:
    """Require matched visual evidence to beat a detached no-visual reference."""

    if matched_loss.shape != no_visual_loss.shape or matched_loss.ndim != 1:
        raise ValueError("paired language losses must have shape [B]")
    if not math.isfinite(margin) or margin < 0:
        raise ValueError("visual utility margin must be finite and non-negative")
    # Detaching the reference prevents the objective from winning by deliberately
    # degrading the no-visual branch; only the matched image path is optimized.
    return functional.relu(matched_loss - no_visual_loss.detach() + margin).mean()


def save_resume(
    path: Path,
    bridge: torch.nn.Module,
    *,
    epoch: int,
    next_batch_index: int,
    optimizer_state: dict[str, Any],
    scheduler_state: dict[str, Any],
    optimizer_step: int,
    global_optimizer_step: int,
    phase_name: str,
    phase_step: int,
    losses: list[dict[str, float]],
    reports: list[dict[str, Any]],
) -> None:
    atomic_torch_save(
        path,
        {
            "format_version": 1,
            "model_state": potential_state(bridge),
            "epoch": epoch,
            "next_batch_index": next_batch_index,
            "optimizer": optimizer_state,
            "scheduler": scheduler_state,
            "optimizer_step": optimizer_step,
            "global_optimizer_step": global_optimizer_step,
            "phase_name": phase_name,
            "phase_step": phase_step,
            "losses": losses,
            "reports": reports,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
        },
    )


def train_epoch(
    args: argparse.Namespace,
    protocol: dict[str, Any],
    payload: dict[str, Any],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    *,
    epoch: int,
    phase: dict[str, Any],
    resume_state: dict[str, Any] | None,
    reports: list[dict[str, Any]],
    optimizer_step_total: int,
    optimizer_state: dict[str, Any] | None,
    scheduler_state: dict[str, Any] | None,
    phase_step: int,
) -> tuple[dict[str, Any], int, dict[str, Any], dict[str, Any], int]:
    indices = ordered_train_indices(payload, protocol, args.seed, epoch, args.smoke)
    matched_loader = DataLoader(
        StrongBaselineDataset(payload, indices, condition="matched"),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
        generator=torch.Generator().manual_seed(args.seed + epoch * 10_003),
    )
    no_visual_loader = DataLoader(
        StrongBaselineDataset(payload, indices, condition="question_only"),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
        generator=torch.Generator().manual_seed(args.seed + epoch * 10_003),
    )
    groups = configure_trainable(bridge, phase)
    optimizer_groups = [{"params": groups["bridge"], "lr": float(phase["bridge_learning_rate"]), "name": "bridge"}]
    if groups["lora"]:
        optimizer_groups.append({"params": groups["lora"], "lr": float(phase["lora_learning_rate"]), "name": "lora"})
    optimizer = torch.optim.AdamW(
        optimizer_groups, weight_decay=float(protocol["training"]["weight_decay"])
    )
    steps_per_epoch = math.ceil(len(matched_loader) / args.accumulation_steps)
    total_phase_steps = args.max_optimizer_steps or steps_per_epoch * int(phase["epochs"])
    warmup = max(1, math.ceil(total_phase_steps * float(protocol["training"]["warmup_ratio"])))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup
        if step < warmup
        else 0.5 * (1 + math.cos(math.pi * min((step - warmup) / max(total_phase_steps - warmup, 1), 1))),
    )
    start_batch = 0
    optimizer_step = 0
    losses: list[dict[str, float]] = []
    if optimizer_state is not None:
        optimizer.load_state_dict(optimizer_state)
        if scheduler_state is None:
            raise ValueError("W21 optimizer state requires scheduler state")
        scheduler.load_state_dict(scheduler_state)
    if resume_state is not None and int(resume_state["epoch"]) == epoch:
        start_batch = int(resume_state["next_batch_index"])
        optimizer_step = int(resume_state["optimizer_step"])
        phase_step = int(resume_state["phase_step"])
        losses = list(resume_state["losses"])

    slices = category_slices(vocabulary)
    alignment_weight = float(protocol["training"]["alignment_loss_weight"])
    crop_weight = float(protocol["training"]["crop_classification_weight"])
    disease_weight = float(protocol["training"]["disease_classification_weight"])
    utility_weight = float(protocol["training"]["visual_utility_weight"])
    margin = float(protocol["training"]["visual_utility_margin"])
    bridge.train()
    optimizer.zero_grad(set_to_none=True)
    for batch_index, (batch, no_visual_batch) in enumerate(zip(matched_loader, no_visual_loader)):
        if batch_index < start_batch:
            continue
        batch = batch.to(device)
        no_visual_batch = no_visual_batch.to(device)
        sample_ids = [sample_id.removeprefix("matched:") for sample_id in batch.stage2.sample_ids]
        sample_weights = torch.ones(len(sample_ids), dtype=torch.float32, device=device)
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            output = bridge(batch)
            predictions = output["stage2_output"]["predictions"]
            per_sample_language = output["per_sample_language_loss"].float()
            language_loss = (per_sample_language * sample_weights).sum() / sample_weights.sum()
            alignment_loss = visual_anchor_alignment_loss(
                predictions["pooled_query"], predictions["visual_anchor"], batch.stage2.pair_ids
            )
            crop_loss, crop_accuracy = category_cross_entropy(
                predictions["concept_logits"], batch.stage2.concept_targets,
                batch.stage2.concept_mask, slices["crop"], sample_weights
            )
            disease_loss, disease_accuracy = category_cross_entropy(
                predictions["concept_logits"], batch.stage2.concept_targets,
                batch.stage2.concept_mask, slices["disease"], sample_weights
            )
            # The negative branch is a detached reference, so it is evaluated separately
            # without adding gradients or accidentally training on synthetic labels.
            with torch.no_grad():
                no_visual_output = bridge(no_visual_batch)
            no_visual_per_sample = no_visual_output["per_sample_language_loss"].float()
            utility_loss = visual_utility_margin(per_sample_language, no_visual_per_sample, margin)
            total_loss = (
                language_loss
                + bridge.auxiliary_weight * output["stage2_loss"]
                + alignment_weight * alignment_loss
                + crop_weight * crop_loss
                + disease_weight * disease_loss
                + utility_weight * utility_loss
            )
            (total_loss / args.accumulation_steps).backward()
        losses.append(
            {
                "total": float(total_loss.detach().float().cpu()),
                "language": float(language_loss.detach().float().cpu()),
                "no_visual_language": float(no_visual_per_sample.detach().mean().cpu()),
                "visual_utility_margin": float(utility_loss.detach().float().cpu()),
                "stage2": float(output["stage2_loss"].detach().float().cpu()),
                "alignment": float(alignment_loss.detach().float().cpu()),
                "crop_ce": float(crop_loss.detach().float().cpu()),
                "disease_ce": float(disease_loss.detach().float().cpu()),
                "crop_accuracy": float(crop_accuracy.float().cpu()),
                "disease_accuracy": float(disease_accuracy.float().cpu()),
            }
        )
        end_accumulation = (batch_index + 1) % args.accumulation_steps == 0
        end_loader = batch_index + 1 == len(matched_loader)
        if end_accumulation or end_loader:
            trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
            torch.nn.utils.clip_grad_norm_(trainable, float(protocol["training"]["max_grad_norm"]))
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1
            phase_step += 1
            optimizer_step_total += 1
            if optimizer_step % args.checkpoint_interval == 0:
                save_resume(
                    args.output_dir / "checkpoint_resume_latest.pt",
                    bridge,
                    epoch=epoch,
                    next_batch_index=batch_index + 1,
                    optimizer_state=optimizer.state_dict(),
                    scheduler_state=scheduler.state_dict(),
                    optimizer_step=optimizer_step,
                    global_optimizer_step=optimizer_step_total,
                    phase_name=phase["name"],
                    phase_step=phase_step,
                    losses=losses,
                    reports=reports,
                )
                recent = losses[-min(len(losses), 100):]
                print(
                    f"W21 seed={args.seed} epoch={epoch} step={optimizer_step}/{steps_per_epoch} "
                    f"loss={np.mean([item['total'] for item in recent]):.6f} "
                    f"visual_margin={np.mean([item['visual_utility_margin'] for item in recent]):.6f}",
                    flush=True,
                )
            if args.max_optimizer_steps and optimizer_step_total >= args.max_optimizer_steps:
                break
    if not losses or not np.isfinite([[value for value in item.values()] for item in losses]).all():
        raise RuntimeError("W21 produced empty or non-finite Train-only losses")
    report = {
        "epoch": epoch,
        "phase": phase["name"],
        "samples": len(indices),
        "optimizer_steps": optimizer_step,
        "global_optimizer_steps": optimizer_step_total,
        "sample_order_sha256": hashlib.sha256(
            "\n".join(payload["records"][index]["sample_id"] for index in indices).encode()
        ).hexdigest(),
        "mean_losses": {name: float(np.mean([item[name] for item in losses])) for name in losses[0]},
        "finite": True,
    }
    return report, optimizer_step_total, optimizer.state_dict(), scheduler.state_dict(), phase_step


def main() -> None:
    args = parse_args()
    protocol = load_protocol(args)
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)
    payload = load_private_mmap_cache(args.cache)
    if payload.get("protocol_sha256") != protocol["inputs"]["cache_build_protocol_sha256"]:
        raise ValueError("W21 cache provenance differs from its build protocol")
    device = torch.device("cuda")
    bridge, model_audit = build_strong_baseline(model_args(args), protocol, device)
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    reports: list[dict[str, Any]] = []
    resume_state = None
    optimizer_state = None
    scheduler_state = None
    optimizer_phase = None
    phase_step = 0
    optimizer_step_total = 0
    start_epoch = 0
    if args.resume is not None:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        load_potential_state(bridge, resume_state["model_state"])
        reports = list(resume_state["reports"])
        start_epoch = int(resume_state["epoch"])
        optimizer_state = resume_state["optimizer"]
        scheduler_state = resume_state["scheduler"]
        optimizer_phase = resume_state["phase_name"]
        phase_step = int(resume_state["phase_step"])
        optimizer_step_total = int(resume_state["global_optimizer_step"])
        torch.set_rng_state(resume_state["torch_rng_state"])
        torch.cuda.set_rng_state_all(resume_state["cuda_rng_state"])
    plan: list[dict[str, Any]] = []
    for phase in protocol["training"]["phases"]:
        for phase_epoch in range(int(phase["epochs"])):
            plan.append({**phase, "phase_epoch": phase_epoch})
    for epoch in range(start_epoch, len(plan)):
        phase = plan[epoch]
        if optimizer_phase != phase["name"]:
            optimizer_state = None
            scheduler_state = None
            phase_step = 0
            optimizer_phase = phase["name"]
        report, optimizer_step_total, optimizer_state, scheduler_state, phase_step = train_epoch(
            args, protocol, payload, bridge, vocabulary, device,
            epoch=epoch, phase=phase, resume_state=resume_state, reports=reports,
            optimizer_step_total=optimizer_step_total, optimizer_state=optimizer_state,
            scheduler_state=scheduler_state, phase_step=phase_step,
        )
        reports.append(report)
        resume_state = None
        checkpoint = args.output_dir / f"checkpoint_epoch_{epoch:02d}.pt"
        atomic_torch_save(
            checkpoint,
            {"format_version": 1, "scope": "W21 Train-only visual utility", "seed": args.seed,
             "epoch": epoch, "model_state": potential_state(bridge), "train_report": report},
        )
        atomic_write_json(
            args.output_dir / "progress.json",
            {"status": "TRAIN_ONLY_TUNING", "seed": args.seed, "epochs": reports,
             "formal_test_or_holdout_forwards": 0, "calibration_forwards": 0},
        )
        save_resume(
            args.output_dir / "checkpoint_resume_latest.pt", bridge, epoch=epoch + 1,
            next_batch_index=0, optimizer_state=optimizer_state, scheduler_state=scheduler_state,
            optimizer_step=0, global_optimizer_step=optimizer_step_total,
            phase_name=optimizer_phase, phase_step=phase_step, losses=[],
            reports=reports,
        )
        if args.max_optimizer_steps and optimizer_step_total >= args.max_optimizer_steps:
            break
    if not reports:
        raise RuntimeError("W21 produced no Train-only report")
    final_checkpoint = args.output_dir / "checkpoint_train_only.pt"
    atomic_torch_save(
        final_checkpoint,
        {"format_version": 1, "scope": "W21 Train-only visual utility", "seed": args.seed,
         "model_state": potential_state(bridge), "reports": reports},
    )
    report = {
        "format_version": 1,
        "scope": "AgriMoE UFT-R2-S W21 paired Train-only visual utility",
        "status": "TRAIN_ONLY_SMOKE" if args.smoke else "TRAIN_ONLY_TUNING_COMPLETE",
        "seed": args.seed,
        "epochs": reports,
        "final_checkpoint": {"path": str(final_checkpoint.resolve()), "sha256": sha256_file(final_checkpoint)},
        "model": model_audit,
        "policy": {
            "partition": "Train-only",
            "source_concept_labels_used_as_model_input": False,
            "matched_and_question_only_are_paired": True,
            "question_only_reference_detached": True,
            "calibration_forward_count": 0,
            "holdout_forward_count": 0,
            "formal_test_forward_count": 0,
            "candidate_freeze_authorized": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
