#!/usr/bin/env python3
"""Train the W30 structured-rescue candidate on the audited Train partition.

W30 is deliberately a separate protocol from W29.  It restores the frozen W29
Train-only checkpoint and only updates the registered trainable roles; no
Development or formal partition is ever used for parameter updates.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
from dataclasses import replace
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as functional
from torch.utils.data import DataLoader

from agrimoe.data import (
    ConceptVocabulary,
    VisionLanguageBatch,
    VisionLanguageCollator,
)
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import normalize_vqa_answer
from scripts import train_uft_r2s_w24_progressive_unfreeze as w24
from scripts import train_uft_r2s_w24_structured_calibration_v5 as w24_v5
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25
from scripts import train_uft_r2s_w29_unified_batch1 as w29

EXPECTED_STATUS = "W30_EXECUTABLE_PREREGISTERED"
RESULT_STATUS = {
    "smoke": "W30_STRUCTURED_RESCUE_SMOKE_PASSED",
    "primary": "W30_PRIMARY_TRAINING_COMPLETED_DEVELOPMENT_PENDING",
}
ANSWER_MODES = w29.ANSWER_MODES


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=tuple(RESULT_STATUS), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-optimizer-steps", type=int, default=0)
    return parser.parse_args()


def merge_protocol(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = merge_protocol(merged[key], value)
        else:
            merged[key] = value
    return merged


def read_protocol(path: Path, seen: set[Path] | None = None) -> dict[str, Any]:
    resolved = path.resolve()
    visited = set() if seen is None else set(seen)
    if resolved in visited:
        raise ValueError("W30 protocol extension cycle")
    visited.add(resolved)
    payload = json.loads(resolved.read_text())
    extension = payload.pop("extends_protocol", None)
    if extension is None:
        return payload
    base_path = w24.resolve_workspace_path(extension["path"])
    if sha256_file(base_path) != extension["sha256"]:
        raise ValueError("W30 extended protocol SHA-256 mismatch")
    return merge_protocol(read_protocol(base_path, visited), payload)


def verify_file(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = w24.resolve_workspace_path(specification["path"])
    if not path.is_file():
        raise FileNotFoundError(f"W30 {label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W30 {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        set(boundary.get("allowed_source_partitions", ())) != {"train", "development"}
        or boundary.get("parameter_updates_from") != ["train_fit"]
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or int(boundary.get("formal_consumption_markers", -1)) != 0
        or boundary.get("formal_evaluation_authorized") is not False
        or boundary.get("existing_consumed_formal_manifests_may_be_reused") is not False
    ):
        raise PermissionError("W30 protocol crossed its Train/Development-only boundary")


def validate_protocol_shape(protocol: dict[str, Any]) -> None:
    validate_boundary(protocol)
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize executable W30 training")
    if protocol["training"].get("gradient_checkpointing") is not False:
        raise ValueError("W30 MoE route context requires gradient checkpointing disabled")
    weights = protocol["sampling"]["answer_mode_weights"]
    if set(weights) != set(ANSWER_MODES) or not math.isclose(
        math.fsum(float(value) for value in weights.values()), 1.0, abs_tol=1e-9
    ):
        raise ValueError("W30 answer-mode weights are invalid")
    phases = protocol["training"]["phases"]
    if (
        sum(int(phase["sample_exposures"]) for phase in phases)
        != int(protocol["training"]["total_sample_exposures"])
        or sum(int(phase["optimizer_steps"]) for phase in phases)
        != int(protocol["training"]["total_optimizer_steps"])
    ):
        raise ValueError("W30 phase budget differs from the registered total")
    for phase in [protocol["training"]["smoke_phase"], *phases]:
        exposures = int(phase["sample_exposures"])
        accumulation = int(phase["accumulation_steps"])
        if (
            int(phase["micro_batch_size"]) != 1
            or accumulation != 16
            or math.ceil(exposures / accumulation) != int(phase["optimizer_steps"])
        ):
            raise ValueError("W30 requires exact batch-one phase budgets")
    objective = protocol["response_objective"]
    if int(objective["differentiable_candidate_max"]) < 2:
        raise ValueError("W30 differentiable candidate limit must include binary groups")
    if not math.isclose(
        float(objective["gold_ce_weight"]) + float(objective["ranking_weight"]), 1.0,
        abs_tol=1e-9,
    ):
        raise ValueError("W30 response weights must sum to one")


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed = sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("W30 protocol SHA-256 mismatch")
    protocol = read_protocol(protocol_path)
    validate_protocol_shape(protocol)
    mode_config = protocol["execution"]["modes"][args.mode]
    expected_output = w24.resolve_workspace_path(mode_config["output_dir"])
    if args.output_dir.resolve() != expected_output:
        raise ValueError("W30 output differs from the registered path")
    if args.stop_after_optimizer_steps < 0:
        raise ValueError("W30 stop boundary cannot be negative")
    if args.mode != "smoke" and args.stop_after_optimizer_steps:
        raise ValueError("W30 bounded stops are smoke-only")
    progress_path = args.output_dir / "progress.pt"
    if args.resume is None and args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W30 output: {args.output_dir}")
    if args.resume is not None and (
        not args.resume.is_file() or args.resume.resolve() != progress_path.resolve()
    ):
        raise ValueError("W30 resume must use its registered progress checkpoint")
    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed},
        "parents": {},
        "training_inputs": {},
        "implementation": {},
    }
    for name, specification in protocol["parents"].items():
        audit["parents"][name] = verify_file(specification, name)
    for name, specification in protocol["training_inputs"].items():
        audit["training_inputs"][name] = verify_file(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = w24.CODE_ROOT / relative
        observed_file = sha256_file(path)
        if observed_file != expected:
            raise ValueError(f"W30 implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed_file,
        }
    w24_protocol = json.loads(Path(audit["parents"]["w24_protocol"]["path"]).read_text())
    w25_protocol = json.loads(Path(audit["parents"]["w25_protocol"]["path"]).read_text())
    return protocol, audit, w24_protocol, w25_protocol


def build_model(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    w24_protocol: dict[str, Any],
    w25_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    parent_audit = w29.w25_parent_audit(audit)
    model, model_audit = w25.build_parent(protocol, parent_audit, w24_protocol, device)
    adapter = w25.install_adapter(model, w25_protocol["architecture"], device)
    w25_checkpoint = torch.load(
        audit["parents"]["w25_checkpoint"]["path"], map_location="cpu", weights_only=False
    )
    if (
        w25_checkpoint.get("format_version") != 1
        or w25_checkpoint.get("protocol_sha256")
        != audit["parents"]["w25_protocol"]["sha256"]
        or w25_checkpoint.get("parent_checkpoint_sha256")
        != audit["parents"]["w24_checkpoint"]["sha256"]
    ):
        raise ValueError("W30 W25 checkpoint lineage differs")
    w25.load_adapter_state(adapter, w25_checkpoint["adapter_state"])
    del w25_checkpoint
    w29_checkpoint = torch.load(
        audit["parents"]["w29_checkpoint"]["path"], map_location="cpu", weights_only=False
    )
    expected_parent = {
        "w24": audit["parents"]["w24_checkpoint"]["sha256"],
        "w25": audit["parents"]["w25_checkpoint"]["sha256"],
    }
    if (
        w29_checkpoint.get("format_version") != 1
        or w29_checkpoint.get("protocol_sha256") != audit["parents"]["w29_protocol"]["sha256"]
        or w29_checkpoint.get("parent_checkpoint_sha256") != expected_parent
        or int(w29_checkpoint.get("optimizer_steps", -1))
        != int(protocol["parent"]["optimizer_steps"])
    ):
        raise ValueError("W30 W29 checkpoint lineage differs")
    state = w29_checkpoint.get("model_state", {})
    if not state:
        raise ValueError("W30 parent checkpoint has no trainable model state")
    w29.load_trainable_state(model, state)
    model.requires_grad_(False).eval()
    return model, {
        **model_audit,
        "w25_checkpoint_sha256": audit["parents"]["w25_checkpoint"]["sha256"],
        "w29_checkpoint_sha256": audit["parents"]["w29_checkpoint"]["sha256"],
        "w29_tensor_count": len(state),
        "w29_tensor_names_sha256": hashlib.sha256("\n".join(sorted(state)).encode()).hexdigest(),
    }


def differentiable_candidate_loss(
    model: torch.nn.Module,
    batch: VisionLanguageBatch,
    candidates: tuple[str, ...],
) -> torch.Tensor:
    """Compute normalized candidate CE with gradients for every candidate."""
    if len(batch.questions) != 1:
        raise ValueError("W30 candidate loss currently requires a single source sample")
    source = batch.stage2
    candidate_count = len(candidates)

    def repeat(value: torch.Tensor | None) -> torch.Tensor | None:
        return value.repeat_interleave(candidate_count, dim=0) if value is not None else None

    repeated_stage2 = replace(
        source,
        visual_tokens=repeat(source.visual_tokens),
        visual_mask=repeat(source.visual_mask),
        modality_ids=repeat(source.modality_ids),
        task_ids=repeat(source.task_ids),
        task_mask=repeat(source.task_mask),
        task_descriptions=source.task_descriptions * candidate_count,
        concept_targets=repeat(source.concept_targets),
        concept_mask=repeat(source.concept_mask),
        text_embeddings=repeat(source.text_embeddings),
        text_mask=repeat(source.text_mask),
        sample_ids=source.sample_ids * candidate_count,
        pair_ids=source.pair_ids * candidate_count,
        token_type_ids=repeat(source.token_type_ids),
        token_wavelengths=repeat(source.token_wavelengths),
    )
    candidate_batch = VisionLanguageBatch(
        repeated_stage2,
        batch.questions * candidate_count,
        tuple(candidates),
    )
    output = model(candidate_batch)
    scores = -output["per_sample_language_loss"]
    normalized_gold = normalize_vqa_answer(batch.answers[0])
    gold_indices = [
        index for index, candidate in enumerate(candidates)
        if normalize_vqa_answer(candidate) == normalized_gold
    ]
    if len(gold_indices) != 1:
        raise ValueError("W30 candidate group must contain exactly one normalized gold")
    return -functional.log_softmax(scores, dim=0)[gold_indices[0]]


def response_loss(
    model: torch.nn.Module,
    batch: VisionLanguageBatch,
    candidates: tuple[str, ...],
    objective: dict[str, Any],
) -> tuple[torch.Tensor, dict[str, float], torch.Tensor]:
    output = model(batch)
    visual_summary = output["stage2_output"]["predictions"]["pooled_query"]
    if visual_summary.ndim != 2 or visual_summary.shape[0] != len(batch.answers):
        raise ValueError("W30 pooled Router visual summary must have shape [B, D]")
    gold_loss = output["per_sample_language_loss"].mean()
    auxiliary = output["loss"] - output["language_loss"]
    ranking = gold_loss * 0.0
    candidate_method = "none"
    if candidates:
        max_differentiable = int(objective["differentiable_candidate_max"])
        if len(candidates) <= max_differentiable:
            ranking = differentiable_candidate_loss(model, batch, candidates)
            candidate_method = "all_candidate_softmax"
        else:
            with torch.no_grad():
                scores = model.score_candidate_answers(batch, (candidates,))[0]
            normalized_gold = normalize_vqa_answer(batch.answers[0])
            negative_indices = [
                index for index, candidate in enumerate(candidates)
                if normalize_vqa_answer(candidate) != normalized_gold
            ]
            if not negative_indices:
                raise ValueError("W30 candidate ranking has no negative answer")
            negative_index = max(negative_indices, key=lambda index: scores[index])
            negative_batch = VisionLanguageBatch(
                batch.stage2, batch.questions, (candidates[negative_index],)
            )
            negative_output = model(negative_batch)
            negative_score = -negative_output["per_sample_language_loss"].mean()
            gold_score = -gold_loss
            ranking = functional.softplus(
                negative_score - gold_score + float(objective["ranking_margin"])
            )
            candidate_method = "hard_negative_softplus"
    response = (
        float(objective["gold_ce_weight"]) * gold_loss
        + float(objective["ranking_weight"]) * ranking
        if candidates
        else gold_loss
    )
    total = response + auxiliary
    return (
        total,
        {
            "total_loss": float(total.detach().float().cpu()),
            "gold_ce": float(gold_loss.detach().float().cpu()),
            "ranking_loss": float(ranking.detach().float().cpu()),
            "moe_loss": float(output["moe_loss"].detach().float().cpu()),
            "stage2_loss": float(output["stage2_loss"].detach().float().cpu()),
            "used_candidate_ranking": float(bool(candidates)),
            "used_all_candidate_softmax": float(candidate_method == "all_candidate_softmax"),
        },
        visual_summary.detach(),
    )


def schedule_for_mode(protocol: dict[str, Any], mode: str) -> list[dict[str, Any]]:
    return [protocol["training"]["smoke_phase"]] if mode == "smoke" else list(protocol["training"]["phases"])


def main() -> None:
    args = parse_args()
    protocol, audit, w24_protocol, w25_protocol = load_protocol(args)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W30 training requires CUDA")
    mode_config = protocol["execution"]["modes"][args.mode]
    seed = int(mode_config["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    samples, metadata = w24_v5.load_structured_training_data(w24_protocol, "development")
    if w24.coverage(metadata["train"])["task_ids"] != list(range(13)):
        raise ValueError("W30 Train does not cover all thirteen tasks")
    fit_indices, monitor_indices, split_audit = w29.split_train_indices(
        samples["train"], float(protocol["train_monitor_split"]["monitor_fraction"]),
        str(protocol["train_monitor_split"]["salt"]),
    )
    candidate_result = json.loads(Path(audit["parents"]["train_only_candidate_audit"]["path"]).read_text())
    candidate_groups = w29.load_candidate_groups(candidate_result)
    phases = schedule_for_mode(protocol, args.mode)
    phase_orders, sampling_audits = [], []
    for phase_index, phase in enumerate(phases):
        order, sampling_audit = w29.build_train_order(
            samples["train"], metadata["train"], fit_indices,
            exposures=int(phase["sample_exposures"]), seed=seed, epoch=phase_index,
            answer_mode_weights={name: float(value) for name, value in protocol["sampling"]["answer_mode_weights"].items()},
            candidate_groups=candidate_groups,
        )
        phase_orders.append(order)
        sampling_audits.append(sampling_audit)
    total_steps = sum(int(phase["optimizer_steps"]) for phase in phases)
    stop_after = args.stop_after_optimizer_steps or total_steps
    if not 0 < stop_after <= total_steps:
        raise ValueError("W30 stop boundary is outside the optimizer budget")
    identity = {
        "format_version": 1,
        "protocol_sha256": audit["protocol"]["sha256"],
        "parent_checkpoint_sha256": audit["parents"]["w29_checkpoint"]["sha256"],
        "mode": args.mode,
        "seed": seed,
        "sample_order_sha256": [item["sample_order_sha256"] for item in sampling_audits],
        "total_optimizer_steps": total_steps,
    }
    vocabulary = ConceptVocabulary.load(w24.resolve_workspace_path(w24_protocol["training_inputs"]["concept_vocabulary"]["path"]))
    collator = VisionLanguageCollator(vocabulary)
    model, model_audit = build_model(protocol, audit, w24_protocol, w25_protocol, device)
    progress = None
    resume_count = 0
    if args.resume is not None:
        progress = torch.load(args.resume, map_location="cpu", weights_only=False)
        if progress.get("format_version") != 1 or progress.get("identity") != identity:
            raise ValueError("W30 resume identity differs")
        w29.load_trainable_state(model, progress["model_state"])
        resume_count = int(progress.get("resume_count", 0)) + 1
        torch.set_rng_state(progress["torch_rng_state"])
        torch.cuda.set_rng_state_all(progress["cuda_rng_state"])
    global_step = int(progress.get("global_optimizer_step", 0)) if progress else 0
    loss_sums: dict[str, float] = defaultdict(float)
    loss_count = 0
    role_gradient_max: dict[str, float] = defaultdict(float)
    expert_gradient_max: dict[str, float] = defaultdict(float)
    sidecar_reports: list[dict[str, Any]] = []
    activated_roles: set[str] = set(progress.get("activated_roles", [])) if progress else set()
    maximum_top_count = int(progress.get("maximum_top_count", 0)) if progress else 0
    starting_phase = int(progress.get("phase_index", 0)) if progress else 0
    reports = list(progress.get("reports", [])) if progress else []
    checkpoint_interval = int(protocol["execution"]["smoke_checkpoint_interval"] if args.mode == "smoke" else protocol["training"]["checkpoint_interval_optimizer_steps"])
    hard_collapse_count = 0
    for phase_index, (phase, order) in enumerate(zip(phases, phase_orders)):
        if phase_index < starting_phase:
            continue
        optimizer_groups, phase_audit = w29.configure_phase(model, phase)
        activated_roles.update(phase_audit["roles"])
        maximum_top_count = max(maximum_top_count, int(phase["top_decoder_layer_count"]))
        optimizer = torch.optim.AdamW(optimizer_groups, weight_decay=float(protocol["training"]["weight_decay"]))
        phase_steps = int(phase["optimizer_steps"])
        scheduler = w24.cosine_schedule(optimizer, phase_steps, float(protocol["training"]["warmup_ratio_per_phase"]))
        start_batch, phase_step = 0, 0
        if progress is not None and phase_index == starting_phase:
            optimizer.load_state_dict(progress["optimizer"])
            scheduler.load_state_dict(progress["scheduler"])
            start_batch = int(progress["next_batch_index"])
            phase_step = int(progress["phase_optimizer_step"])
            loss_sums.update({name: float(value) for name, value in progress.get("loss_sums", {}).items()})
            loss_count = int(progress.get("loss_count", 0))
            role_gradient_max.update(progress.get("role_gradient_max", {}))
            expert_gradient_max.update(progress.get("expert_gradient_max", {}))
            sidecar_reports = list(progress.get("sidecar_reports", []))
            reports = list(progress.get("reports", []))
        loader = DataLoader(w24.PromptedDataset(samples["train"], order), batch_size=1, shuffle=False, num_workers=0, collate_fn=collator)
        optimizer.zero_grad(set_to_none=True)
        window_samples, window_visual_summaries = [], []
        model.train()
        for batch_index, batch in enumerate(loader):
            if batch_index < start_batch:
                continue
            source_index = order[batch_index]
            source_sample = w24.PromptedDataset(samples["train"], [source_index])[0]
            batch = batch.to(device)
            candidates = w29.training_candidates(source_sample, metadata["train"][source_index], candidate_groups)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                total_loss, loss_audit, router_visual_summary = response_loss(model, batch, candidates, protocol["response_objective"])
                (total_loss / int(phase["accumulation_steps"])).backward()
            window_samples.append(source_sample)
            window_visual_summaries.append(router_visual_summary)
            for name, value in loss_audit.items():
                loss_sums[name] += float(value)
            loss_count += 1
            should_step = (batch_index + 1) % int(phase["accumulation_steps"]) == 0 or batch_index + 1 == len(loader)
            if not should_step:
                continue
            sidecar_audit = None
            if "router" in phase_audit["roles"]:
                sidecar_batch = collator(window_samples).to(device)
                sidecar_visual_summary = torch.cat(window_visual_summaries, dim=0)
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    sidecar, sidecar_audit = w29.differentiable_router_sidecar(model.moe_controller, sidecar_batch.stage2, sidecar_visual_summary, protocol["router_objective"])
                    (float(protocol["router_objective"]["sidecar_total_weight"]) * sidecar).backward()
                sidecar_audit["global_optimizer_step"] = global_step + 1
                sidecar_reports.append(sidecar_audit)
                collapse = protocol["expert_collapse_gates"]
                hard_collapse_count = hard_collapse_count + 1 if sidecar_audit["minimum_load"] < float(collapse["hard_minimum_expert_load"]) or sidecar_audit["normalized_entropy"] < float(collapse["hard_minimum_normalized_entropy"]) else 0
                if hard_collapse_count >= int(collapse["hard_collapse_steps"]):
                    raise RuntimeError("W30 Router reached the registered hard-collapse gate")
            gradient = w29.gradient_audit(model, phase_audit)
            w29.update_maxima(role_gradient_max, gradient["role_norms"])
            w29.update_maxima(expert_gradient_max, gradient["expert_adapter_norms"])
            trainable = [value for value in model.parameters() if value.requires_grad]
            clipped = torch.nn.utils.clip_grad_norm_(trainable, float(protocol["training"]["max_grad_norm"]))
            if not torch.isfinite(clipped):
                raise RuntimeError("W30 produced a non-finite gradient norm")
            optimizer.step(); optimizer.zero_grad(set_to_none=True); scheduler.step()
            window_samples.clear(); window_visual_summaries.clear()
            global_step += 1; phase_step += 1
            durable = global_step % checkpoint_interval == 0 or phase_step == phase_steps or global_step >= stop_after
            if durable:
                atomic_torch_save(args.output_dir / "progress.pt", {
                    "format_version": 1, "identity": identity,
                    "model_state": w29.trainable_state(model, activated_roles, maximum_top_count),
                    "optimizer": optimizer.state_dict(), "scheduler": scheduler.state_dict(),
                    "phase_index": phase_index, "next_batch_index": batch_index + 1,
                    "phase_optimizer_step": phase_step, "global_optimizer_step": global_step,
                    "reports": reports, "loss_sums": dict(loss_sums), "loss_count": loss_count,
                    "role_gradient_max": dict(role_gradient_max), "expert_gradient_max": dict(expert_gradient_max),
                    "sidecar_reports": sidecar_reports, "activated_roles": sorted(activated_roles),
                    "maximum_top_count": maximum_top_count, "resume_count": resume_count,
                    "torch_rng_state": torch.get_rng_state(), "cuda_rng_state": torch.cuda.get_rng_state_all(),
                })
            print(f"W30 mode={args.mode} phase={phase['name']} step={global_step}/{total_steps} loss={loss_sums['total_loss']/loss_count:.6f}", flush=True)
            if global_step >= stop_after:
                break
        if global_step < sum(int(item["optimizer_steps"]) for item in phases[: phase_index + 1]):
            break
        reports.append({"phase": phase["name"], "optimizer_steps": phase_step, "phase_audit": phase_audit, "mean_losses": {name: value / loss_count for name, value in sorted(loss_sums.items())}})
        progress = None
        del optimizer, scheduler, loader; gc.collect(); torch.cuda.empty_cache()
        if global_step >= stop_after:
            break
    if global_step < total_steps:
        print(json.dumps({"status": "W30_EXACT_STOP", "optimizer_steps": global_step}), flush=True)
        return
    checkpoint_path = args.output_dir / f"checkpoint_{args.mode}_train_only.pt"
    atomic_torch_save(checkpoint_path, {
        "format_version": 1, "scope": protocol["scope"], "protocol_sha256": audit["protocol"]["sha256"],
        "parent_checkpoint_sha256": audit["parents"]["w29_checkpoint"]["sha256"],
        "model_state": w29.trainable_state(model, activated_roles, maximum_top_count),
        "optimizer_steps": global_step, "seed": seed,
    })
    sidecar_final = sidecar_reports[-1] if sidecar_reports else None
    checks = {
        "train_fit_only_updates": True, "micro_batch_one_all_phases": all(int(phase["micro_batch_size"]) == 1 for phase in phases),
        "optimizer_budget_exact": global_step == total_steps, "pair_group_overlap_zero": split_audit["group_overlap_count"] == 0,
        "all_answer_modes_sampled": all(set(item["answer_mode_counts"]) == set(ANSWER_MODES) for item in sampling_audits),
        "all_trainable_roles_received_gradient": all(role_gradient_max.get(role, 0.0) > 0 for role in activated_roles),
        "all_four_expert_adapters_received_gradient": all(expert_gradient_max.get(str(index), 0.0) > 0 for index in range(4)),
        "candidate_ranking_exercised": loss_sums["used_candidate_ranking"] > 0,
        "all_candidate_softmax_exercised": loss_sums["used_all_candidate_softmax"] > 0,
        "router_sidecar_exercised": not any("router" in phase["train_roles"] for phase in phases) or bool(sidecar_reports),
        "minimum_expert_load": sidecar_final is None or sidecar_final["minimum_load"] >= float(protocol["expert_collapse_gates"]["minimum_expert_load"]),
        "maximum_expert_load": sidecar_final is None or sidecar_final["maximum_load"] <= float(protocol["expert_collapse_gates"]["maximum_expert_load"]),
        "normalized_entropy": sidecar_final is None or sidecar_final["normalized_entropy"] >= float(protocol["expert_collapse_gates"]["minimum_normalized_entropy"]),
        "retained_or_test_forwards_zero": True, "formal_test_forwards_zero": True, "formal_consumption_markers_zero": True,
    }
    passed = all(checks.values())
    result = {
        "format_version": 1, "scope": protocol["scope"], "status": RESULT_STATUS[args.mode] if passed else "W30_TRAINING_GATES_FAILED", "mode": args.mode,
        "artifact_audit": audit, "model_audit": model_audit, "train_monitor_split": split_audit, "sampling_audits": sampling_audits,
        "training": {"sample_exposures": sum(len(order) for order in phase_orders), "optimizer_steps": global_step, "micro_batch_size": 1, "accumulation_steps": 16,
                      "mean_losses": {name: value / loss_count for name, value in sorted(loss_sums.items())},
                      "role_gradient_max": dict(sorted(role_gradient_max.items())), "expert_gradient_max": dict(sorted(expert_gradient_max.items())), "resume_count": resume_count},
        "reports": reports, "router_sidecar": {"window_count": len(sidecar_reports), "final": sidecar_final},
        "checkpoint": {"path": str(checkpoint_path.resolve()), "sha256": sha256_file(checkpoint_path)}, "checks": checks,
        "policy_audit": {"train_fit_parameter_updates_only": True, "train_monitor_parameter_updates": 0, "development_forwards": 0, "retained_or_test_forwards": 0, "formal_test_forwards": 0, "formal_consumption_markers": 0, "formal_evaluation_authorized": False},
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
