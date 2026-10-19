#!/usr/bin/env python3
"""Train a task-conditioned visual residual in the final Qwen FFN blocks."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from contextlib import ExitStack, contextmanager
from pathlib import Path
from typing import Any, Iterator

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.decoder_visual_residual import (
    TaskConditionedDecoderVisualResidual,
)
from scripts import audit_uft_r2s_w22k_answer_aware_donors as w22k
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22g_signed_dual_branch as signed
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    StrongBaselineDataset,
    load_potential_state,
    potential_state,
)


EXPECTED_STATUS = "W22M_TASK_CONDITIONED_DECODER_VISUAL_RESIDUAL_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reject artifact drift before constructing the candidate or reading Train rows."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22M protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22M")
    output_key = "smoke_output_dir" if args.mode == "smoke" else "formal_output_dir"
    expected_output = resolve_workspace_path(protocol["execution"][output_key])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22M output differs from the preregistration")
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite W22M output: {args.output_dir}")
    if args.resume is not None and not args.resume.is_file():
        raise FileNotFoundError(f"W22M resume checkpoint is missing: {args.resume}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        required = specification.get("required_status")
        if required is not None:
            payload = json.loads(path.read_text())
            if payload.get("status") != required:
                raise ValueError(f"W22M parent status differs: {name}")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_inputs[name] = verify_file(
            resolve_workspace_path(specification["path"]), specification["sha256"], name
        )
    qwen = protocol["runtime_inputs"]["qwen_model"]
    qwen_root = resolve_workspace_path(qwen["path"])
    runtime_inputs["qwen_model"] = {
        relative: verify_file(qwen_root / relative, expected, f"Qwen {relative}")
        for relative, expected in qwen["files"].items()
    }

    implementation = {}
    for relative, expected in protocol["implementation_sha256"].items():
        path = CODE_ROOT / relative
        if expected == "registered_before_implementation":
            implementation[relative] = {
                "path": str(path.resolve()),
                "sha256": sha256_file(path),
                "registration": expected,
            }
        else:
            implementation[relative] = verify_file(path, expected, relative)
    return protocol, {
        "protocol": protocol_audit,
        "parents": parents,
        "runtime_inputs": runtime_inputs,
        "implementation": implementation,
    }


def initialize_parent(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild C2, load W22G, and leave every parent tensor frozen."""

    model_protocol = {
        **protocol,
        "execution": {"seed": int(protocol["training"]["seed"])},
    }
    bridge, audit = source.build_model(model_protocol, device)
    checkpoint_path = resolve_workspace_path(protocol["parents"]["w22g_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    bridge.requires_grad_(False)
    return bridge, {
        **audit,
        "w22g_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "tensor_count": len(checkpoint["model_state"]),
        },
    }


def language_decoder_layers(bridge: torch.nn.Module) -> torch.nn.ModuleList:
    """Resolve Qwen decoder layers beneath the PEFT wrapper."""

    language_model = bridge.language_model
    base_model = (
        language_model.get_base_model()
        if hasattr(language_model, "get_base_model")
        else language_model
    )
    decoder = getattr(base_model, "model", None)
    layers = getattr(decoder, "layers", None)
    if layers is None:
        raise TypeError("W22M language model does not expose decoder layers")
    return layers


def install_decoder_residuals(
    bridge: torch.nn.Module, protocol: dict[str, Any], device: torch.device
) -> list[TaskConditionedDecoderVisualResidual]:
    """Wrap exactly the final one-third layers already managed by the MoE controller."""

    architecture = protocol["architecture"]
    controller = bridge.moe_controller
    decoder_layers = language_decoder_layers(bridge)
    wrappers = []
    for decoder_index, base_ffn in zip(controller.layer_indices, controller.layers):
        if decoder_layers[decoder_index].mlp is not base_ffn:
            raise RuntimeError("W22M decoder/MoE layer identity mismatch")
        wrapper = TaskConditionedDecoderVisualResidual(
            base_ffn,
            hidden_size=int(bridge.language_model.config.hidden_size),
            visual_size=int(architecture["visual_feature_dim"]),
            rank=int(architecture["adapter_rank"]),
            num_tasks=int(architecture["task_classes"]),
        ).to(device)
        decoder_layers[decoder_index].mlp = wrapper
        wrappers.append(wrapper)
    expected = max(1, round(len(decoder_layers) / 3))
    if len(wrappers) != expected:
        raise RuntimeError("W22M did not wrap exactly the final one-third decoder layers")
    return wrappers


def adapter_named_parameters(
    wrappers: list[TaskConditionedDecoderVisualResidual],
) -> dict[str, torch.nn.Parameter]:
    """Return adapter parameters while excluding every wrapped parent FFN tensor."""

    parameters = {}
    for position, wrapper in enumerate(wrappers):
        for name, parameter in wrapper.named_parameters():
            if not name.startswith("base_ffn."):
                parameters[f"{position}.{name}"] = parameter
    if not parameters:
        raise RuntimeError("W22M found no decoder visual-residual parameters")
    return parameters


def configure_adapter_only(
    bridge: torch.nn.Module,
    wrappers: list[TaskConditionedDecoderVisualResidual],
) -> dict[str, torch.nn.Parameter]:
    """Freeze the complete inherited model and expose only new residual parameters."""

    bridge.requires_grad_(False)
    parameters = adapter_named_parameters(wrappers)
    for parameter in parameters.values():
        parameter.requires_grad_(True)
    allowed_parameter_ids = {id(parameter) for parameter in parameters.values()}
    unexpected = [
        name
        for name, parameter in bridge.named_parameters()
        if parameter.requires_grad and id(parameter) not in allowed_parameter_ids
    ]
    if unexpected:
        raise RuntimeError(f"W22M exposed inherited parameters: {unexpected[:3]}")
    return parameters


def adapter_state(
    wrappers: list[TaskConditionedDecoderVisualResidual],
) -> dict[str, torch.Tensor]:
    return {
        name: parameter.detach().cpu()
        for name, parameter in adapter_named_parameters(wrappers).items()
    }


def load_adapter_state(
    wrappers: list[TaskConditionedDecoderVisualResidual], state: dict[str, torch.Tensor]
) -> None:
    parameters = adapter_named_parameters(wrappers)
    if set(parameters) != set(state):
        raise ValueError("W22M adapter checkpoint keys differ")
    with torch.no_grad():
        for name, parameter in parameters.items():
            if parameter.shape != state[name].shape:
                raise ValueError(f"W22M adapter shape differs: {name}")
            parameter.copy_(state[name].to(parameter.device, parameter.dtype))


@contextmanager
def without_adapter_visual_condition(
    wrappers: list[TaskConditionedDecoderVisualResidual],
) -> Iterator[None]:
    """Suppress visual summaries in every decoder residual for true text-only control."""

    with ExitStack() as stack:
        for wrapper in wrappers:
            stack.enter_context(wrapper.without_visual_condition())
        yield


def hybrid_donors(
    payload: dict[str, Any], categories: dict[str, str]
) -> tuple[dict[int, int], dict[str, Any]]:
    """Change donors only for Detailed Verification; preserve every other W22G pair."""

    indices = list(payload["partitions"]["train"])
    current = source.donor_groups(payload, indices, categories)
    answer_aware, _ = w22k.answer_aware_donors(payload, indices, categories)
    donors = dict(current)
    target_indices = [
        index
        for index in indices
        if categories[payload["records"][index]["sample_id"]]
        == source.DETAILED_VERIFICATION
    ]
    for index in target_indices:
        donors[index] = answer_aware[index]
    jaccards = [
        w22k.answer_jaccard(
            payload["records"][index]["answer"],
            payload["records"][donors[index]]["answer"],
        )
        for index in target_indices
    ]
    return donors, {
        "target_record_count": len(target_indices),
        "target_donor_changed_fraction": float(
            np.mean([donors[index] != current[index] for index in target_indices])
        ),
        "target_mean_answer_jaccard": float(np.mean(jaccards)),
        "target_content_distinct": all(
            payload["records"][index]["image_sha256"]
            != payload["records"][donors[index]]["image_sha256"]
            for index in target_indices
        ),
        "target_disease_distinct": all(
            payload["records"][index]["disease"]
            != payload["records"][donors[index]]["disease"]
            for index in target_indices
        ),
    }


def training_loaders(
    payload: dict[str, Any],
    indices: list[int],
    donors: dict[int, int],
    vocabulary: ConceptVocabulary,
    batch_size: int,
) -> tuple[DataLoader, DataLoader]:
    collator = VisionLanguageCollator(vocabulary)
    matched = DataLoader(
        StrongBaselineDataset(payload, indices, condition="matched"),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )
    wrong = DataLoader(
        StrongBaselineDataset(
            payload,
            indices,
            visual_donors={index: donors[index] for index in indices},
            condition="same_task_shuffled",
        ),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collator,
    )
    return matched, wrong


def targeted_active_terms(
    matched_losses: torch.Tensor,
    wrong_reference: torch.Tensor,
    coefficients: torch.Tensor,
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Freeze the Detailed-only hinge active set and normalize within that role."""

    if not (matched_losses.shape == wrong_reference.shape == coefficients.shape):
        raise ValueError("W22M paired losses and coefficients must align")
    role_denominator = coefficients.sum().clamp_min(1.0)
    gap = matched_losses.detach() - wrong_reference.detach() + margin
    active = gap.gt(0) & coefficients.gt(0)
    active_weights = coefficients * active.float()
    matched_term = (matched_losses * active_weights).sum() / role_denominator
    hinge = (gap.clamp_min(0) * coefficients).sum() / role_denominator
    active_fraction = active.float().sum() / coefficients.gt(0).float().sum().clamp_min(1.0)
    return matched_term, active_weights.detach(), hinge.detach(), active_fraction.detach()


def save_resume(
    path: Path,
    wrappers: list[TaskConditionedDecoderVisualResidual],
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    *,
    next_batch_index: int,
    optimizer_step: int,
    losses: list[dict[str, float]],
    maximum_replay_difference: float,
) -> None:
    atomic_torch_save(
        path,
        {
            "format_version": 1,
            "adapter_state": adapter_state(wrappers),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "next_batch_index": next_batch_index,
            "optimizer_step": optimizer_step,
            "losses": losses,
            "maximum_replay_difference": maximum_replay_difference,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
        },
    )


def train(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    categories: dict[str, str],
    bridge: torch.nn.Module,
    wrappers: list[TaskConditionedDecoderVisualResidual],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    output_dir: Path,
    mode: str,
    resume_path: Path | None,
) -> tuple[dict[str, Any], Path]:
    """Train one deterministic epoch with Detailed-only signed wrong-image gradients."""

    indices = source.ordered_indices(payload, protocol, categories, mode)
    donors, donor_audit = hybrid_donors(payload, categories)
    if not all(
        (donor_audit["target_content_distinct"], donor_audit["target_disease_distinct"])
    ):
        raise RuntimeError("W22M answer-aware donor contract failed")
    training = protocol["training"]
    matched_loader, wrong_loader = training_loaders(
        payload,
        indices,
        donors,
        vocabulary,
        int(training["micro_batch_size"]),
    )
    trainable = configure_adapter_only(bridge, wrappers)
    initial_parent_state = potential_state(bridge)
    initial_adapter_state = adapter_state(wrappers)
    optimizer = torch.optim.AdamW(
        list(trainable.values()),
        lr=float(training["adapter_learning_rate"]),
        weight_decay=float(training["weight_decay"]),
    )
    accumulation = int(training["accumulation_steps"])
    optimizer_steps = math.ceil(len(matched_loader) / accumulation)
    warmup_steps = max(1, math.ceil(optimizer_steps * float(training["warmup_ratio"])))
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup_steps
        if step < warmup_steps
        else 0.5
        * (
            1
            + math.cos(
                math.pi
                * min((step - warmup_steps) / max(optimizer_steps - warmup_steps, 1), 1)
            )
        ),
    )

    start_batch = 0
    optimizer_step = 0
    losses: list[dict[str, float]] = []
    maximum_replay_difference = 0.0
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        load_adapter_state(wrappers, state["adapter_state"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_batch = int(state["next_batch_index"])
        optimizer_step = int(state["optimizer_step"])
        losses = list(state["losses"])
        maximum_replay_difference = float(state["maximum_replay_difference"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])

    margin = float(protocol["signed_margin_contract"]["margin"])
    smoke_steps = int(training["smoke_optimizer_steps"]) if mode == "smoke" else 0
    bridge.eval()
    optimizer.zero_grad(set_to_none=True)
    for batch_index, streams in enumerate(zip(matched_loader, wrong_loader)):
        if batch_index < start_batch:
            continue
        matched_batch, wrong_batch = streams
        sample_ids = source.raw_ids(matched_batch)
        if sample_ids != source.raw_ids(wrong_batch):
            raise ValueError("W22M intervention streams lost identity alignment")
        matched_batch = matched_batch.to(device)
        wrong_batch = wrong_batch.to(device)
        coefficients = torch.tensor(
            [
                float(protocol["signed_margin_contract"]["target_weight"])
                if categories[sample_id] == source.DETAILED_VERIFICATION
                else float(protocol["signed_margin_contract"]["other_source_category_weight"])
                for sample_id in sample_ids
            ],
            dtype=torch.float32,
            device=device,
        )

        wrong_reference = None
        if coefficients.gt(0).any():
            wrong_reference = signed.detached_gradient_mode_losses(bridge, wrong_batch)
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            output = bridge(matched_batch)
            matched_losses = output["per_sample_language_loss"].float()
            language_loss = matched_losses.mean()
            if wrong_reference is None:
                wrong_matched_term = language_loss * 0.0
                wrong_active_weights = coefficients
                wrong_hinge = language_loss.detach() * 0.0
                wrong_active_fraction = language_loss.detach() * 0.0
            else:
                (
                    wrong_matched_term,
                    wrong_active_weights,
                    wrong_hinge,
                    wrong_active_fraction,
                ) = targeted_active_terms(
                    matched_losses, wrong_reference, coefficients, margin
                )
            matched_objective = language_loss + wrong_matched_term
        (matched_objective / accumulation).backward()

        wrong_ascent = matched_objective.detach() * 0.0
        if wrong_reference is not None and wrong_active_weights.sum() > 0:
            role_denominator = coefficients.sum().clamp_min(1.0)
            wrong_ascent, wrong_replay = signed.negative_ascent_term(
                bridge, wrong_batch, wrong_active_weights, role_denominator
            )
            (wrong_ascent / accumulation).backward()
            maximum_replay_difference = max(
                maximum_replay_difference,
                float((wrong_reference - wrong_replay.detach()).abs().max().cpu()),
            )

        losses.append(
            {
                "total": float((matched_objective.detach() + wrong_ascent.detach()).cpu()),
                "language": float(language_loss.detach().cpu()),
                "wrong_hinge": float(wrong_hinge.cpu()),
                "wrong_active_fraction": float(wrong_active_fraction.cpu()),
                "wrong_ascent": float(wrong_ascent.detach().cpu()),
                "target_records": float(coefficients.gt(0).sum().cpu()),
            }
        )
        end_accumulation = (batch_index + 1) % accumulation == 0
        end_loader = batch_index + 1 == len(matched_loader)
        if end_accumulation or end_loader:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                list(trainable.values()), float(training["max_grad_norm"])
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("W22M produced a non-finite gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1
            if optimizer_step % int(training["checkpoint_interval"]) == 0:
                save_resume(
                    output_dir / "checkpoint_resume_latest.pt",
                    wrappers,
                    optimizer,
                    scheduler,
                    next_batch_index=batch_index + 1,
                    optimizer_step=optimizer_step,
                    losses=losses,
                    maximum_replay_difference=maximum_replay_difference,
                )
            if optimizer_step % 25 == 0 or optimizer_step == optimizer_steps:
                recent = losses[-50:]
                print(
                    f"W22M step={optimizer_step}/{optimizer_steps} "
                    f"language={np.mean([row['language'] for row in recent]):.6f} "
                    f"wrong_hinge={np.mean([row['wrong_hinge'] for row in recent]):.6f}",
                    flush=True,
                )
            if smoke_steps and optimizer_step >= smoke_steps:
                break

    final_parent_state = potential_state(bridge)
    parent_unchanged = all(
        torch.equal(initial_parent_state[name], final_parent_state[name])
        for name in initial_parent_state
    )
    final_adapter_state = adapter_state(wrappers)
    adapter_changed = any(
        not torch.equal(initial_adapter_state[name], final_adapter_state[name])
        for name in initial_adapter_state
    )
    if not parent_unchanged or not adapter_changed:
        raise RuntimeError("W22M parameter isolation audit failed")
    if not losses or not np.isfinite(
        [[value for value in row.values()] for row in losses]
    ).all():
        raise RuntimeError("W22M produced empty or non-finite losses")

    checkpoint_path = output_dir / "checkpoint_train_only.pt"
    report = {
        "samples": len(indices),
        "optimizer_steps": optimizer_step,
        "sample_order_sha256": hashlib.sha256(
            "\n".join(payload["records"][index]["sample_id"] for index in indices).encode()
        ).hexdigest(),
        "donor_audit": donor_audit,
        "trainable_tensor_count": len(trainable),
        "trainable_numel": sum(parameter.numel() for parameter in trainable.values()),
        "parent_potential_state_unchanged": parent_unchanged,
        "adapter_changed": adapter_changed,
        "maximum_wrong_replay_difference": maximum_replay_difference,
        "mean_losses": {
            key: float(np.mean([row[key] for row in losses])) for key in losses[0]
        },
        "finite": True,
    }
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": protocol["scope"],
            "seed": int(training["seed"]),
            "adapter_state": final_adapter_state,
            "train_report": report,
        },
    )
    return report, checkpoint_path


def loss_rows(
    bridge: torch.nn.Module,
    payload: dict[str, Any],
    indices: list[int],
    donors: dict[int, int],
    vocabulary: ConceptVocabulary,
    batch_size: int,
    device: torch.device,
    condition: str,
    wrappers: list[TaskConditionedDecoderVisualResidual],
) -> list[dict[str, Any]]:
    """Evaluate matched, category-aware wrong image, or corrected true text-only loss."""

    dataset = StrongBaselineDataset(
        payload,
        indices,
        visual_donors=donors if condition == "wrong_image" else None,
        condition="same_task_shuffled" if condition == "wrong_image" else "matched",
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    records = {record["sample_id"]: record for record in payload["records"]}
    rows = []
    with ExitStack() as stack:
        if condition == "true_text_only":
            stack.enter_context(bridge.without_visual_prefix())
            stack.enter_context(without_adapter_visual_condition(wrappers))
        stack.enter_context(torch.no_grad())
        for batch in loader:
            batch = batch.to(device)
            with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
                output = bridge(batch)
            losses = output["per_sample_language_loss"].float().cpu().tolist()
            for sample_id, loss in zip(batch.stage2.sample_ids, losses):
                raw_sample_id = sample_id.split(":", 1)[1]
                rows.append(
                    {
                        "sample_id": raw_sample_id,
                        "dataset": records[raw_sample_id]["dataset"],
                        "task": records[raw_sample_id]["task"],
                        "loss": float(loss),
                    }
                )
    return rows


def evaluate(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    categories: dict[str, str],
    bridge: torch.nn.Module,
    wrappers: list[TaskConditionedDecoderVisualResidual],
    vocabulary: ConceptVocabulary,
    device: torch.device,
    mode: str,
) -> dict[str, Any]:
    """Apply corrected text-only controls and every unchanged wrong-image hard gate."""

    indices = source.validation_indices(payload, categories, mode)
    donors = source.donor_groups(payload, indices, categories)
    bridge.requires_grad_(False).eval()
    condition_rows = {
        condition: loss_rows(
            bridge,
            payload,
            indices,
            donors,
            vocabulary,
            int(protocol["training"]["micro_batch_size"]),
            device,
            condition,
            wrappers,
        )
        for condition in ("matched", "true_text_only", "wrong_image")
    }
    identities = {
        condition: [row["sample_id"] for row in rows]
        for condition, rows in condition_rows.items()
    }
    if any(values != identities["matched"] for values in identities.values()):
        raise ValueError("W22M evaluation conditions lost identity alignment")
    rows = []
    for position, matched in enumerate(condition_rows["matched"]):
        sample_id = matched["sample_id"]
        rows.append(
            {
                "sample_id": sample_id,
                "dataset": matched["dataset"],
                "task": matched["task"],
                "source_category": categories[sample_id],
                "matched_loss": matched["loss"],
                "question_only_loss": condition_rows["true_text_only"][position]["loss"],
                "same_task_shuffled_loss": condition_rows["wrong_image"][position]["loss"],
            }
        )
    overall = source.metric_report(rows)
    by_task = source.grouped_reports(rows, lambda row: row["task"])
    by_category = source.grouped_reports(rows, lambda row: row["source_category"])
    selection = protocol["internal_selection"]
    values = {
        "overall_question_only": float(overall["question_only_loss_increase"]),
        "overall_wrong_image": float(overall["same_task_shuffled_loss_increase"]),
        "diagnostic_reasoning_question_only": float(
            by_task["diagnostic_reasoning"]["question_only_loss_increase"]
        ),
        "diagnostic_reasoning_wrong_image": float(
            by_task["diagnostic_reasoning"]["same_task_shuffled_loss_increase"]
        ),
        "visual_symptom_analysis_question_only": float(
            by_task["visual_symptom_analysis"]["question_only_loss_increase"]
        ),
        "visual_symptom_analysis_wrong_image": float(
            by_task["visual_symptom_analysis"]["same_task_shuffled_loss_increase"]
        ),
        "visual_attribute_grounding_question_only": float(
            by_category[source.VISUAL_ATTRIBUTE]["question_only_loss_increase"]
        ),
        "visual_attribute_grounding_wrong_image": float(
            by_category[source.VISUAL_ATTRIBUTE]["same_task_shuffled_loss_increase"]
        ),
        "detailed_verification_wrong_image": float(
            by_category[source.DETAILED_VERIFICATION]["same_task_shuffled_loss_increase"]
        ),
    }
    checks = {
        "overall_question_only": values["overall_question_only"]
        >= float(selection["minimum_overall_question_only_loss_increase"]),
        "overall_wrong_image": values["overall_wrong_image"]
        >= float(selection["minimum_overall_wrong_image_loss_increase"]),
        "diagnostic_reasoning_question_only": values[
            "diagnostic_reasoning_question_only"
        ]
        >= float(selection["minimum_weak_task_question_only_loss_increase"]),
        "diagnostic_reasoning_wrong_image": values["diagnostic_reasoning_wrong_image"]
        >= float(selection["minimum_weak_task_wrong_image_loss_increase"]),
        "visual_symptom_analysis_question_only": values[
            "visual_symptom_analysis_question_only"
        ]
        >= float(selection["minimum_weak_task_question_only_loss_increase"]),
        "visual_symptom_analysis_wrong_image": values[
            "visual_symptom_analysis_wrong_image"
        ]
        >= float(selection["minimum_weak_task_wrong_image_loss_increase"]),
        "visual_attribute_grounding_question_only": values[
            "visual_attribute_grounding_question_only"
        ]
        >= float(
            selection["minimum_visual_attribute_grounding_question_only_loss_increase"]
        ),
        "visual_attribute_grounding_wrong_image": values[
            "visual_attribute_grounding_wrong_image"
        ]
        >= float(selection["minimum_visual_attribute_grounding_wrong_image_loss_increase"]),
        "detailed_verification_wrong_image": values[
            "detailed_verification_wrong_image"
        ]
        >= float(selection["minimum_detailed_verification_wrong_image_loss_increase"]),
        "matched_loss_non_degraded": float(overall["mean_matched_loss"])
        <= float(selection["maximum_internal_matched_loss"]),
        "all_values_finite": all(np.isfinite(value) for value in values.values()),
    }
    return {
        "record_count": len(rows),
        "overall": overall,
        "by_task": by_task,
        "by_source_category": by_category,
        "gate_values": values,
        "checks": checks,
        "passed": all(checks.values()),
        "rows": rows,
    }


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    cache_path = resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    payload = load_private_mmap_cache(cache_path)
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(protocol["runtime_inputs"]["plant_train_parquet"]["path"]),
    )
    device = torch.device("cuda")
    bridge, model_audit = initialize_parent(protocol, device)
    wrappers = install_decoder_residuals(bridge, protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    train_report, checkpoint_path = train(
        protocol,
        payload,
        categories,
        bridge,
        wrappers,
        vocabulary,
        device,
        args.output_dir,
        args.mode,
        args.resume,
    )
    validation = evaluate(
        protocol,
        payload,
        categories,
        bridge,
        wrappers,
        vocabulary,
        device,
        args.mode,
    )
    checkpoint_audit = {
        "path": str(checkpoint_path.resolve()),
        "sha256": sha256_file(checkpoint_path),
    }
    selected = None
    if args.mode == "formal" and validation["passed"]:
        selected_path = args.output_dir / "checkpoint_selected_train_only.pt"
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        atomic_torch_save(selected_path, checkpoint)
        selected = {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
            "source_checkpoint": checkpoint_audit,
        }
    status = (
        "W22M_SMOKE_PASS"
        if args.mode == "smoke" and validation["passed"]
        else "W22M_SMOKE_ENGINEERING_PASS"
        if args.mode == "smoke"
        else "W22M_INTERNAL_SELECTION_PASSED"
        if validation["passed"]
        else "W22M_INTERNAL_SELECTION_FAILED"
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": sha256_file(args.protocol),
        "artifact_audit": artifact_audit,
        "category_audit": category_audit,
        "model_audit": model_audit,
        "architecture_audit": {
            "wrapped_decoder_indices": list(bridge.moe_controller.layer_indices),
            "wrapped_layer_count": len(wrappers),
            "trainable_module": "TaskConditionedDecoderVisualResidual",
        },
        "train_report": train_report,
        "checkpoint": checkpoint_audit,
        "validation": validation,
        "selected_checkpoint": selected,
        "policy_audit": {
            "safe_train_source_only": True,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
            "single_seed_tuning_only": True,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": status, "gates": validation["gate_values"]}, indent=2))


if __name__ == "__main__":
    main()
