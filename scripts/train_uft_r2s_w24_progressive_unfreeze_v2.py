#!/usr/bin/env python3
"""Run the resumable, I/O-bounded W24 progressive-unfreezing schedule.

Version 2 reuses the frozen v1 model/data/scoring implementation.  It adds
phase-specific batching, exact cross-phase resume, and phase-specific checkpoint
strides so opening Qwen's final four layers does not write multi-GB optimizer state
after every step.  Only Train and Development inputs are accepted.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts.run_uft_r2s_w22r_composite_smoke import build_composite_model

EXPECTED_STATUS = "W24_V2_IO_BOUNDED_PROGRESSIVE_UNFREEZE_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "development"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-optimizer-steps", type=int, default=0)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    original = v1.EXPECTED_STATUS
    v1.EXPECTED_STATUS = EXPECTED_STATUS
    try:
        return v1.load_protocol(args)
    finally:
        v1.EXPECTED_STATUS = original


def optimizer_steps(epoch_size: int, micro_batch_size: int, accumulation_steps: int) -> int:
    if min(epoch_size, micro_batch_size, accumulation_steps) <= 0:
        raise ValueError("W24 v2 epoch and batch sizes must be positive")
    return math.ceil(math.ceil(epoch_size / micro_batch_size) / accumulation_steps)


def build_schedule(protocol: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    schedule = []
    global_epoch = 0
    for phase in protocol["training"]["phases"]:
        if mode == "smoke":
            micro_batch_size = int(phase["smoke_micro_batch_size"])
            accumulation_steps = int(phase["smoke_accumulation_steps"])
            epoch_size = micro_batch_size * accumulation_steps
            epochs = 1
        else:
            micro_batch_size = int(phase["micro_batch_size"])
            accumulation_steps = int(phase["accumulation_steps"])
            epoch_size = int(phase["epoch_size"])
            epochs = int(phase["epochs"])
        for phase_epoch in range(epochs):
            steps = optimizer_steps(epoch_size, micro_batch_size, accumulation_steps)
            schedule.append(
                {
                    "schedule_index": len(schedule),
                    "phase": phase,
                    "phase_epoch": phase_epoch,
                    "global_epoch": global_epoch,
                    "epoch_size": epoch_size,
                    "micro_batch_size": micro_batch_size,
                    "accumulation_steps": accumulation_steps,
                    "optimizer_steps": steps,
                    "checkpoint_interval": int(
                        phase[
                            "smoke_checkpoint_interval"
                            if mode == "smoke"
                            else "checkpoint_interval"
                        ]
                    ),
                }
            )
            global_epoch += 1
    if not schedule or any(item["checkpoint_interval"] <= 0 for item in schedule):
        raise ValueError("W24 v2 schedule is empty or has an invalid checkpoint interval")
    return schedule


def group_gradient_norms(optimizer_groups: list[dict[str, Any]]) -> dict[str, float]:
    norms = {}
    for group in optimizer_groups:
        squared = 0.0
        for parameter in group["params"]:
            if parameter.grad is not None:
                squared += float(parameter.grad.detach().float().square().sum().cpu())
        norms[str(group["name"])] = squared**0.5
    return norms


def cumulative_state_policy(
    schedule: list[dict[str, Any]], inclusive_index: int
) -> tuple[set[str], int]:
    roles: set[str] = set()
    top_count = 0
    for item in schedule[: inclusive_index + 1]:
        phase = item["phase"]
        roles.update(str(role) for role in phase["train_roles"])
        top_count = max(top_count, int(phase.get("top_decoder_layer_count", 0)))
    return roles, top_count


def validate_resume_lineage(
    state: dict[str, Any], audit: dict[str, Any], mode: str, schedule_size: int
) -> None:
    identity = state.get("identity", {})
    expected = {
        "protocol_sha256": audit["protocol"]["sha256"],
        "parent_sha256": {
            name: value["sha256"] for name, value in sorted(audit["parents"].items())
        },
        "training_input_sha256": {
            name: value["sha256"]
            for name, value in sorted(audit["training_inputs"].items())
        },
        "mode": mode,
    }
    differing = [key for key, value in expected.items() if identity.get(key) != value]
    next_index = int(state.get("next_schedule_index", -1))
    if not 0 <= next_index <= schedule_size:
        differing.append("next_schedule_index")
    if differing:
        raise ValueError(f"W24 v2 resume lineage mismatch: {sorted(differing)}")


def progress_payload(
    model: torch.nn.Module,
    *,
    schedule: list[dict[str, Any]],
    state_index: int,
    next_schedule_index: int,
    next_batch_index: int,
    identity: dict[str, Any],
    optimizer: torch.optim.Optimizer | None,
    scheduler: torch.optim.lr_scheduler.LRScheduler | None,
    global_optimizer_step: int,
    optimizer_step_in_schedule: int,
    loss_sums: dict[str, float],
    loss_count: int,
    maximum_gradient_norms: dict[str, float],
    reports: list[dict[str, Any]],
    resume_count: int,
) -> dict[str, Any]:
    roles, top_count = cumulative_state_policy(schedule, state_index)
    return {
        "format_version": 2,
        "identity": identity,
        "model_state": v1.changed_state(model, roles, top_count),
        "next_schedule_index": next_schedule_index,
        "next_batch_index": next_batch_index,
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "global_optimizer_step": global_optimizer_step,
        "optimizer_step_in_schedule": optimizer_step_in_schedule,
        "loss_sums": loss_sums,
        "loss_count": loss_count,
        "maximum_gradient_norms": maximum_gradient_norms,
        "reports": reports,
        "resume_count": resume_count,
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state": torch.cuda.get_rng_state_all(),
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    samples, metadata = v1.load_training_data(protocol, args.mode)
    train_coverage = v1.coverage(metadata["train"])
    development_coverage = v1.coverage(metadata["development"])
    expected_tasks = list(range(13))
    for label, report in (
        ("Train", train_coverage),
        ("Development", development_coverage),
    ):
        if report["task_ids"] != expected_tasks or report["modality_ids"] != [0, 1, 2]:
            raise ValueError(f"W24 v2 {label} does not cover all tasks and modalities")

    device = torch.device("cuda")
    w22o_protocol = json.loads(
        v1.resolve_workspace_path(protocol["parents"]["w22o_protocol"]["path"]).read_text()
    )
    model, wrappers, model_audit = build_composite_model(
        w22o_protocol,
        v1.resolve_workspace_path(protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    if len(wrappers) != 12:
        raise RuntimeError("W24 v2 expected twelve W22R residual wrappers")
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    decoder_count = len(model.language_model.get_base_model().model.layers)
    schedule = build_schedule(protocol, args.mode)
    total_optimizer_steps = sum(item["optimizer_steps"] for item in schedule)
    stop_after = args.stop_after_optimizer_steps or total_optimizer_steps
    if args.stop_after_optimizer_steps and args.mode != "smoke":
        raise ValueError("W24 v2 bounded stops are smoke-only")
    if not 0 < stop_after <= total_optimizer_steps:
        raise ValueError("W24 v2 stop boundary is outside the optimizer budget")

    resume_state = None
    resume_count = 0
    reports: list[dict[str, Any]] = []
    global_optimizer_step = 0
    resume_schedule_index = 0
    if args.resume is not None:
        resume_state = torch.load(args.resume, map_location="cpu", weights_only=False)
        validate_resume_lineage(resume_state, artifact_audit, args.mode, len(schedule))
        incompatible = model.load_state_dict(resume_state["model_state"], strict=False)
        if incompatible.unexpected_keys:
            raise ValueError(
                f"W24 v2 resume contains unexpected tensors: {incompatible.unexpected_keys[:3]}"
            )
        reports = list(resume_state["reports"])
        global_optimizer_step = int(resume_state["global_optimizer_step"])
        resume_schedule_index = int(resume_state["next_schedule_index"])
        resume_count = int(resume_state.get("resume_count", 0)) + 1
        torch.set_rng_state(resume_state["torch_rng_state"])
        torch.cuda.set_rng_state_all(resume_state["cuda_rng_state"])

    protocol_sha = artifact_audit["protocol"]["sha256"]
    for item in schedule:
        schedule_index = int(item["schedule_index"])
        if schedule_index < resume_schedule_index:
            continue
        phase = item["phase"]
        indices = v1.sample_order(
            metadata["train"],
            int(item["epoch_size"]),
            seed,
            int(item["global_epoch"]),
        )
        order_sha = v1.order_sha256(samples["train"], indices)
        identity = v1.checkpoint_identity(
            protocol_sha,
            artifact_audit,
            mode=args.mode,
            phase=str(phase["name"]),
            epoch=int(item["global_epoch"]),
            order_sha=order_sha,
        )
        optimizer_groups, phase_audit = v1.configure_phase(
            model, phase, decoder_layer_count=decoder_count
        )
        optimizer = torch.optim.AdamW(
            optimizer_groups,
            weight_decay=float(protocol["training"]["weight_decay"]),
        )
        scheduler = v1.cosine_schedule(
            optimizer,
            int(item["optimizer_steps"]),
            float(protocol["training"]["warmup_ratio"]),
        )
        start_batch = 0
        optimizer_step_in_schedule = 0
        loss_sums = {
            name: 0.0 for name in ("loss", "language_loss", "stage2_loss", "moe_loss")
        }
        loss_count = 0
        maximum_gradient_norms = {str(group["name"]): 0.0 for group in optimizer_groups}
        if resume_state is not None and schedule_index == resume_schedule_index:
            v1.validate_resume_identity(resume_state["identity"], identity)
            start_batch = int(resume_state["next_batch_index"])
            optimizer_step_in_schedule = int(resume_state["optimizer_step_in_schedule"])
            loss_sums = dict(resume_state["loss_sums"])
            loss_count = int(resume_state["loss_count"])
            maximum_gradient_norms = dict(resume_state["maximum_gradient_norms"])
            if resume_state["optimizer"] is not None:
                optimizer.load_state_dict(resume_state["optimizer"])
                scheduler.load_state_dict(resume_state["scheduler"])
        loader = DataLoader(
            v1.PromptedDataset(samples["train"], indices),
            batch_size=int(item["micro_batch_size"]),
            shuffle=False,
            num_workers=0,
            collate_fn=VisionLanguageCollator(vocabulary),
        )
        accumulation = int(item["accumulation_steps"])
        model.train()
        optimizer.zero_grad(set_to_none=True)
        for batch_index, batch in enumerate(loader):
            if batch_index < start_batch:
                continue
            batch = batch.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                output = model(batch)
                scaled_loss = output["loss"] / accumulation
            scaled_loss.backward()
            for name in loss_sums:
                loss_sums[name] += float(output[name].detach().float().cpu())
            loss_count += 1
            should_step = (
                (batch_index + 1) % accumulation == 0
                or batch_index + 1 == len(loader)
            )
            if not should_step:
                continue
            observed_group_norms = group_gradient_norms(optimizer_groups)
            for name, value in observed_group_norms.items():
                maximum_gradient_norms[name] = max(maximum_gradient_norms[name], value)
            trainable = [
                parameter for parameter in model.parameters() if parameter.requires_grad
            ]
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainable, float(protocol["training"]["max_grad_norm"])
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("W24 v2 produced a non-finite gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step_in_schedule += 1
            global_optimizer_step += 1

            checkpoint_due = (
                optimizer_step_in_schedule % int(item["checkpoint_interval"]) == 0
                or optimizer_step_in_schedule == int(item["optimizer_steps"])
                or global_optimizer_step == stop_after
            )
            if checkpoint_due:
                state = progress_payload(
                    model,
                    schedule=schedule,
                    state_index=schedule_index,
                    next_schedule_index=schedule_index,
                    next_batch_index=batch_index + 1,
                    identity=identity,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_optimizer_step=global_optimizer_step,
                    optimizer_step_in_schedule=optimizer_step_in_schedule,
                    loss_sums=loss_sums,
                    loss_count=loss_count,
                    maximum_gradient_norms=maximum_gradient_norms,
                    reports=reports,
                    resume_count=resume_count,
                )
                atomic_torch_save(args.output_dir / "progress.pt", state)
            if (
                optimizer_step_in_schedule % int(protocol["training"]["log_interval"]) == 0
                or optimizer_step_in_schedule == 1
            ):
                print(
                    f"W24-v2 mode={args.mode} phase={phase['name']} "
                    f"phase_step={optimizer_step_in_schedule}/{item['optimizer_steps']} "
                    f"global_step={global_optimizer_step}/{total_optimizer_steps} "
                    f"loss={loss_sums['loss'] / loss_count:.6f}",
                    flush=True,
                )
            if global_optimizer_step >= stop_after:
                break
        if global_optimizer_step >= stop_after and global_optimizer_step < total_optimizer_steps:
            print(
                json.dumps(
                    {
                        "status": "W24_V2_EXACT_STOP",
                        "optimizer_steps": global_optimizer_step,
                    }
                )
            )
            return

        report = {
            "phase": phase["name"],
            "phase_epoch": int(item["phase_epoch"]),
            "global_epoch": int(item["global_epoch"]),
            "sample_order_sha256": order_sha,
            "optimizer_steps": optimizer_step_in_schedule,
            "phase_audit": phase_audit,
            "maximum_gradient_norms": maximum_gradient_norms,
            "mean_losses": {name: value / loss_count for name, value in loss_sums.items()},
        }
        reports.append(report)
        boundary_state = progress_payload(
            model,
            schedule=schedule,
            state_index=schedule_index,
            next_schedule_index=schedule_index + 1,
            next_batch_index=0,
            identity=identity,
            optimizer=None,
            scheduler=None,
            global_optimizer_step=global_optimizer_step,
            optimizer_step_in_schedule=0,
            loss_sums={name: 0.0 for name in loss_sums},
            loss_count=0,
            maximum_gradient_norms={},
            reports=reports,
            resume_count=resume_count,
        )
        atomic_torch_save(args.output_dir / "progress.pt", boundary_state)
        resume_state = None

    evaluation = v1.evaluate_model(
        model,
        samples["development"],
        metadata["development"],
        vocabulary,
        device,
        batch_size=int(
            protocol["evaluation"][
                "smoke_batch_size" if args.mode == "smoke" else "batch_size"
            ]
        ),
        max_new_tokens=int(
            protocol["evaluation"][
                "smoke_max_new_tokens" if args.mode == "smoke" else "max_new_tokens"
            ]
        ),
    )
    routing = evaluation["routing"]
    gates = protocol["evaluation"]["routing_gates"]
    gradient_checks = {
        f"gradient_{role}": any(
            report["maximum_gradient_norms"].get(role, 0.0) > 0.0 for report in reports
        )
        for role in ("bridge", "residual", "lora", "expert_adapter", "router", "top_decoder")
    }
    checks = {
        "all_tasks_train": train_coverage["task_ids"] == expected_tasks,
        "all_tasks_development": development_coverage["task_ids"] == expected_tasks,
        "all_modalities_train": train_coverage["modality_ids"] == [0, 1, 2],
        "all_modalities_development": development_coverage["modality_ids"] == [0, 1, 2],
        "finite_training": bool(
            np.isfinite(
                [value for report in reports for value in report["mean_losses"].values()]
            ).all()
        ),
        "nonempty_generation": evaluation["nonempty_rate"] == 1.0,
        "minimum_expert_load": routing["minimum_load"] >= float(gates["minimum_load"]),
        "maximum_expert_load": routing["maximum_load"] <= float(gates["maximum_load"]),
        "load_cv": routing["load_cv"] <= float(gates["maximum_load_cv"]),
        "normalized_entropy": routing["normalized_entropy"]
        >= float(gates["minimum_normalized_entropy"]),
        "optimizer_budget_exact": global_optimizer_step == total_optimizer_steps,
        "formal_test_forwards_zero": True,
        **gradient_checks,
    }
    all_roles, maximum_top_count = cumulative_state_policy(schedule, len(schedule) - 1)
    checkpoint_path = args.output_dir / "checkpoint_development_only.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 2,
            "scope": protocol["scope"],
            "protocol_sha256": protocol_sha,
            "model_state": v1.changed_state(model, all_roles, maximum_top_count),
            "reports": reports,
        },
    )
    status = (
        "W24_V2_SMOKE_PASSED"
        if args.mode == "smoke" and all(checks.values())
        else "W24_V2_DEVELOPMENT_COMPLETED"
        if args.mode == "development" and all(checks.values())
        else "W24_V2_GATES_FAILED"
    )
    result = {
        "format_version": 2,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "artifact_audit": artifact_audit,
        "model_audit": model_audit,
        "train_coverage": train_coverage,
        "development_coverage": development_coverage,
        "schedule": schedule,
        "reports": reports,
        "optimizer_steps": global_optimizer_step,
        "resume_count": resume_count,
        "evaluation": evaluation,
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "checks": checks,
        "policy_audit": {
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_selection_from_test": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": status, "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
