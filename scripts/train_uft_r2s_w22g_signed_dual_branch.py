#!/usr/bin/env python3
"""Train the W22G bridge with bounded signed gradients on causal negatives."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageBatch
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.query_former import visual_anchor_alignment_loss
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    category_cross_entropy,
    category_slices,
    configure_trainable,
    entity_generation_answer,
    load_potential_state,
    potential_state,
)


EXPECTED_STATUS = "W22G_SIGNED_DUAL_BRANCH_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def load_protocol(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Reject input drift before loading any Train-source sample or model tensor."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22G protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22G")
    output_key = "smoke_output_dir" if args.mode == "smoke" else "formal_output_dir"
    expected_output = resolve_workspace_path(protocol["execution"][output_key])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22G output differs from the preregistration")
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite W22G output: {args.output_dir}")
    if args.resume is not None and not args.resume.is_file():
        raise FileNotFoundError(f"W22G resume checkpoint is missing: {args.resume}")

    parents = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        required_status = specification.get("required_status")
        if required_status is not None:
            payload = json.loads(path.read_text())
            if payload.get("status") != required_status:
                raise ValueError(f"W22G parent status differs: {name}")

    runtime_inputs = {}
    for name, specification in protocol["runtime_inputs"].items():
        if name == "qwen_model":
            continue
        runtime_inputs[name] = verify_file(
            resolve_workspace_path(specification["path"]),
            specification["sha256"],
            name,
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


def signed_coefficients(
    sample_ids: list[str],
    categories: dict[str, str],
    protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve immutable sample and intervention weights from source categories."""

    contract = protocol["signed_margin_contract"]
    diagnostic_categories = set(contract["diagnostic_reasoning"]["source_names"])
    sample_weights = []
    question_weights = []
    wrong_weights = []
    for sample_id in sample_ids:
        category = categories[sample_id]
        if category == source.VISUAL_ATTRIBUTE:
            specification = contract["visual_attribute_grounding"]
        elif category == source.DETAILED_VERIFICATION:
            specification = contract["detailed_verification"]
        elif category in diagnostic_categories:
            specification = contract["diagnostic_reasoning"]
        else:
            specification = contract["other_records"]
        sample_weights.append(
            min(
                float(specification["sample_multiplier"]),
                float(contract["maximum_sample_multiplier"]),
            )
        )
        question_weights.append(float(specification["question_only_weight"]))
        wrong_weights.append(float(specification["wrong_image_weight"]))
    return (
        torch.tensor(sample_weights, dtype=torch.float32, device=device),
        torch.tensor(question_weights, dtype=torch.float32, device=device),
        torch.tensor(wrong_weights, dtype=torch.float32, device=device),
    )


def active_signed_terms(
    matched_losses: torch.Tensor,
    negative_reference: torch.Tensor,
    sample_weights: torch.Tensor,
    coefficients: torch.Tensor,
    margin: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Freeze the hinge active set and return the matched-side signed objective."""

    if not (
        matched_losses.shape
        == negative_reference.shape
        == sample_weights.shape
        == coefficients.shape
    ):
        raise ValueError("W22G paired tensors must all have shape [B]")
    denominator = sample_weights.sum().clamp_min(1e-6)
    detached_gap = (
        matched_losses.detach().float()
        - negative_reference.detach().float()
        + margin
    )
    active = detached_gap.gt(0)
    active_weights = sample_weights.float() * coefficients.float() * active.float()
    matched_term = (matched_losses.float() * active_weights).sum() / denominator
    hinge_value = (
        detached_gap.clamp_min(0) * sample_weights.float() * coefficients.float()
    ).sum() / denominator
    active_fraction = active.float().mean()
    return matched_term, active_weights.detach(), hinge_value.detach(), active_fraction.detach()


def negative_ascent_term(
    bridge: torch.nn.Module,
    batch: VisionLanguageBatch,
    active_weights: torch.Tensor,
    denominator: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Maximize only active negative NLL values while retaining a bounded hinge."""

    with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
        negative_losses = bridge(batch)["per_sample_language_loss"].float()
    signed_term = -(negative_losses * active_weights).sum() / denominator
    return signed_term, negative_losses


def detached_gradient_mode_losses(
    bridge: torch.nn.Module,
    batch: VisionLanguageBatch,
) -> torch.Tensor:
    """Match the gradient replay kernel, then release its graph immediately."""

    # CUDA may select a different attention kernel under torch.no_grad(), which changed
    # wrong-image NLL by about 3e-2 in the first engineering Smoke. Running the same
    # grad-enabled kernel and detaching its output keeps the hinge active set exact.
    with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
        return bridge(batch)["per_sample_language_loss"].float().detach()


def initialize_model(
    protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Rebuild C2 and overlay the preregistered W22E epoch-1 state."""

    model_protocol = {
        **protocol,
        "execution": {"seed": int(protocol["training"]["seed"])},
    }
    bridge, audit = source.build_model(model_protocol, device)
    parent_path = resolve_workspace_path(
        protocol["parents"]["w22e_epoch_1_checkpoint"]["path"]
    )
    parent = torch.load(parent_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, parent["model_state"])
    return bridge, {
        **audit,
        "w22e_epoch_1_parent": {
            "path": str(parent_path.resolve()),
            "sha256": sha256_file(parent_path),
            "tensor_count": len(parent["model_state"]),
        },
    }


def train(
    protocol: dict[str, Any],
    payload: dict[str, Any],
    categories: dict[str, str],
    bridge: torch.nn.Module,
    vocabulary: ConceptVocabulary,
    device: torch.device,
    output_dir: Path,
    mode: str,
    resume_path: Path | None,
) -> tuple[dict[str, Any], Path]:
    """Run one bridge-only epoch with sequential signed negative gradients."""

    indices = source.ordered_indices(payload, protocol, categories, mode)
    training = protocol["training"]
    batch_size = int(training["micro_batch_size"])
    accumulation = int(training["accumulation_steps"])
    matched_loader, question_loader, wrong_loader, donors = source.build_training_streams(
        payload,
        indices,
        categories,
        vocabulary,
        batch_size,
    )
    donor_audit = {
        "content_distinct": all(
            payload["records"][index]["image_sha256"]
            != payload["records"][donor]["image_sha256"]
            for index, donor in donors.items()
        ),
        "different_entity_fraction": float(
            np.mean(
                [
                    (
                        payload["records"][index]["crop"],
                        payload["records"][index]["disease"],
                    )
                    != (
                        payload["records"][donor]["crop"],
                        payload["records"][donor]["disease"],
                    )
                    for index, donor in donors.items()
                ]
            )
        ),
    }
    if not donor_audit["content_distinct"]:
        raise RuntimeError("W22G retained matched content in the wrong-image stream")

    phase = training["phase"]
    if bool(phase["train_lora"]):
        raise ValueError("W22G preregistration requires frozen Qwen LoRA")
    groups = configure_trainable(bridge, phase)
    if groups["lora"]:
        raise RuntimeError("W22G unexpectedly exposed LoRA parameters")
    optimizer = torch.optim.AdamW(
        [
            {
                "params": groups["bridge"],
                "lr": float(phase["bridge_learning_rate"]),
                "name": "bridge",
            }
        ],
        weight_decay=float(training["weight_decay"]),
    )
    optimizer_steps = math.ceil(len(matched_loader) / accumulation)
    warmup_steps = max(
        1,
        math.ceil(optimizer_steps * float(training["warmup_ratio"])),
    )
    scheduler = torch.optim.lr_scheduler.LambdaLR(
        optimizer,
        lambda step: (step + 1) / warmup_steps
        if step < warmup_steps
        else 0.5
        * (
            1
            + math.cos(
                math.pi
                * min(
                    (step - warmup_steps)
                    / max(optimizer_steps - warmup_steps, 1),
                    1,
                )
            )
        ),
    )

    start_batch = 0
    optimizer_step = 0
    losses: list[dict[str, float]] = []
    maximum_replay_difference = {"question_only": 0.0, "wrong_image": 0.0}
    if resume_path is not None:
        state = torch.load(resume_path, map_location="cpu", weights_only=False)
        load_potential_state(bridge, state["model_state"])
        optimizer.load_state_dict(state["optimizer"])
        scheduler.load_state_dict(state["scheduler"])
        start_batch = int(state["next_batch_index"])
        optimizer_step = int(state["optimizer_step"])
        losses = list(state["losses"])
        maximum_replay_difference = dict(state["maximum_replay_difference"])
        torch.set_rng_state(state["torch_rng_state"])
        torch.cuda.set_rng_state_all(state["cuda_rng_state"])

    records = {record["sample_id"]: record for record in payload["records"]}
    slices = category_slices(vocabulary)
    margin = float(protocol["signed_margin_contract"]["margin"])
    smoke_steps = int(training["smoke_optimizer_steps"]) if mode == "smoke" else 0

    # Eval mode removes dropout so detached active-set forwards and gradient replays
    # are numerically identical while all selected bridge parameters remain trainable.
    bridge.eval()
    optimizer.zero_grad(set_to_none=True)
    for batch_index, streams in enumerate(
        zip(matched_loader, question_loader, wrong_loader)
    ):
        if batch_index < start_batch:
            continue
        matched_batch, question_batch, wrong_batch = streams
        sample_ids = source.raw_ids(matched_batch)
        if sample_ids != source.raw_ids(question_batch) or sample_ids != source.raw_ids(
            wrong_batch
        ):
            raise ValueError("W22G intervention streams lost identity alignment")
        matched_batch = matched_batch.to(device)
        question_batch = question_batch.to(device)
        wrong_batch = wrong_batch.to(device)
        sample_weights, question_coefficients, wrong_coefficients = signed_coefficients(
            sample_ids,
            categories,
            protocol,
            device,
        )
        denominator = sample_weights.sum().clamp_min(1e-6)

        # Detached prepasses define a fixed hinge active set. They deliberately use
        # grad-enabled CUDA kernels so their values are bit-identical to each replay.
        question_reference = detached_gradient_mode_losses(bridge, question_batch)
        wrong_reference = detached_gradient_mode_losses(bridge, wrong_batch)

        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            output = bridge(matched_batch)
            predictions = output["stage2_output"]["predictions"]
            matched_losses = output["per_sample_language_loss"].float()
            language_loss = (matched_losses * sample_weights).sum() / denominator
            alignment_loss = visual_anchor_alignment_loss(
                predictions["pooled_query"],
                predictions["visual_anchor"],
                matched_batch.stage2.pair_ids,
            )
            crop_loss, crop_accuracy = category_cross_entropy(
                predictions["concept_logits"],
                matched_batch.stage2.concept_targets,
                matched_batch.stage2.concept_mask,
                slices["crop"],
                sample_weights,
            )
            disease_loss, disease_accuracy = category_cross_entropy(
                predictions["concept_logits"],
                matched_batch.stage2.concept_targets,
                matched_batch.stage2.concept_mask,
                slices["disease"],
                sample_weights,
            )
            (
                question_matched_term,
                question_active_weights,
                question_hinge,
                question_active_fraction,
            ) = active_signed_terms(
                matched_losses,
                question_reference,
                sample_weights,
                question_coefficients,
                margin,
            )
            (
                wrong_matched_term,
                wrong_active_weights,
                wrong_hinge,
                wrong_active_fraction,
            ) = active_signed_terms(
                matched_losses,
                wrong_reference,
                sample_weights,
                wrong_coefficients,
                margin,
            )
            matched_objective = (
                language_loss
                + bridge.auxiliary_weight * output["stage2_loss"]
                + float(training["alignment_loss_weight"]) * alignment_loss
                + float(training["crop_classification_weight"]) * crop_loss
                + float(training["disease_classification_weight"]) * disease_loss
                + question_matched_term
                + wrong_matched_term
            )
        (matched_objective / accumulation).backward()

        # The two ascent terms are replayed sequentially. Their negative signs make
        # active intervention NLL increase, unlike the detached W22E/F objective.
        question_ascent, question_replay = negative_ascent_term(
            bridge,
            question_batch,
            question_active_weights,
            denominator,
        )
        (question_ascent / accumulation).backward()
        wrong_ascent, wrong_replay = negative_ascent_term(
            bridge,
            wrong_batch,
            wrong_active_weights,
            denominator,
        )
        (wrong_ascent / accumulation).backward()
        maximum_replay_difference["question_only"] = max(
            maximum_replay_difference["question_only"],
            float((question_reference - question_replay.detach()).abs().max().cpu()),
        )
        maximum_replay_difference["wrong_image"] = max(
            maximum_replay_difference["wrong_image"],
            float((wrong_reference - wrong_replay.detach()).abs().max().cpu()),
        )

        entity_batch = VisionLanguageBatch(
            matched_batch.stage2,
            tuple(
                "Identify the crop and disease from the visual evidence. "
                "Use exactly: Crop: <name>. Disease: <name>."
                for _ in sample_ids
            ),
            tuple(entity_generation_answer(records[sample_id]) for sample_id in sample_ids),
        )
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            entity_losses = bridge(entity_batch)["per_sample_language_loss"].float()
            entity_loss = (entity_losses * sample_weights).sum() / denominator
            weighted_entity = float(training["entity_generation_weight"]) * entity_loss
        (weighted_entity / accumulation).backward()

        signed_total = (
            matched_objective.detach()
            + question_ascent.detach()
            + wrong_ascent.detach()
            + weighted_entity.detach()
        )
        losses.append(
            {
                "signed_total": float(signed_total.float().cpu()),
                "language": float(language_loss.detach().cpu()),
                "entity_language": float(entity_loss.detach().cpu()),
                "question_hinge": float(question_hinge.cpu()),
                "wrong_hinge": float(wrong_hinge.cpu()),
                "question_active_fraction": float(question_active_fraction.cpu()),
                "wrong_active_fraction": float(wrong_active_fraction.cpu()),
                "question_ascent": float(question_ascent.detach().cpu()),
                "wrong_ascent": float(wrong_ascent.detach().cpu()),
                "stage2": float(output["stage2_loss"].detach().float().cpu()),
                "alignment": float(alignment_loss.detach().float().cpu()),
                "crop_ce": float(crop_loss.detach().cpu()),
                "disease_ce": float(disease_loss.detach().cpu()),
                "crop_accuracy": float(crop_accuracy.cpu()),
                "disease_accuracy": float(disease_accuracy.cpu()),
            }
        )

        end_accumulation = (batch_index + 1) % accumulation == 0
        end_loader = batch_index + 1 == len(matched_loader)
        if end_accumulation or end_loader:
            trainable = [
                parameter for parameter in bridge.parameters() if parameter.requires_grad
            ]
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainable,
                float(training["max_grad_norm"]),
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("W22G produced a non-finite gradient norm")
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            scheduler.step()
            optimizer_step += 1
            if optimizer_step % int(training["checkpoint_interval"]) == 0:
                atomic_torch_save(
                    output_dir / "checkpoint_resume_latest.pt",
                    {
                        "format_version": 1,
                        "model_state": potential_state(bridge),
                        "next_batch_index": batch_index + 1,
                        "optimizer_step": optimizer_step,
                        "optimizer": optimizer.state_dict(),
                        "scheduler": scheduler.state_dict(),
                        "losses": losses,
                        "maximum_replay_difference": maximum_replay_difference,
                        "torch_rng_state": torch.get_rng_state(),
                        "cuda_rng_state": torch.cuda.get_rng_state_all(),
                    },
                )
                recent = losses[-min(100, len(losses)) :]
                print(
                    f"W22G step={optimizer_step}/{optimizer_steps} "
                    f"loss={np.mean([row['signed_total'] for row in recent]):.6f} "
                    f"q_hinge={np.mean([row['question_hinge'] for row in recent]):.6f} "
                    f"wrong_hinge={np.mean([row['wrong_hinge'] for row in recent]):.6f}",
                    flush=True,
                )
            if smoke_steps and optimizer_step >= smoke_steps:
                break

    if not losses or not np.isfinite(
        [[value for value in row.values()] for row in losses]
    ).all():
        raise RuntimeError("W22G produced empty or non-finite losses")
    if max(maximum_replay_difference.values()) > 1e-6:
        raise RuntimeError(
            f"W22G detached and gradient negative forwards diverged: "
            f"{maximum_replay_difference}"
        )

    checkpoint = output_dir / "checkpoint_train_only.pt"
    report = {
        "samples": len(indices),
        "optimizer_steps": optimizer_step,
        "sample_order_sha256": hashlib.sha256(
            "\n".join(payload["records"][index]["sample_id"] for index in indices).encode()
        ).hexdigest(),
        "donor_audit": donor_audit,
        "gradient_contract": {
            "qwen_lora_trainable_parameters": 0,
            "sequential_decoder_graphs": True,
            "deterministic_module_mode": "eval",
            "maximum_negative_replay_difference": maximum_replay_difference,
        },
        "mean_losses": {
            key: float(np.mean([row[key] for row in losses])) for key in losses[0]
        },
        "finite": True,
    }
    atomic_torch_save(
        checkpoint,
        {
            "format_version": 1,
            "scope": protocol["scope"],
            "seed": int(training["seed"]),
            "model_state": potential_state(bridge),
            "train_report": report,
        },
    )
    return report, checkpoint


def main() -> None:
    args = parse_args()
    protocol, artifact_audit = load_protocol(args)
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)
    payload = load_private_mmap_cache(
        resolve_workspace_path(protocol["runtime_inputs"]["expanded_cache"]["path"])
    )
    cache_audit = source.validate_cache(payload, protocol)
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(
            protocol["runtime_inputs"]["plant_train_parquet"]["path"]
        ),
    )
    device = torch.device("cuda")
    bridge, model_audit = initialize_model(protocol, device)
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(protocol["runtime_inputs"]["concept_vocabulary"]["path"])
    )
    train_report, checkpoint = train(
        protocol,
        payload,
        categories,
        bridge,
        vocabulary,
        device,
        args.output_dir,
        args.mode,
        args.resume,
    )
    validation = source.evaluate(
        protocol,
        payload,
        categories,
        bridge,
        vocabulary,
        device,
        args.mode,
    )
    checkpoint_audit = {
        "path": str(checkpoint.resolve()),
        "sha256": sha256_file(checkpoint),
    }
    selected = None
    if args.mode == "formal" and validation["passed"]:
        selected_path = args.output_dir / "checkpoint_selected_train_only.pt"
        parent = torch.load(checkpoint, map_location="cpu", weights_only=False)
        atomic_torch_save(
            selected_path,
            {
                "format_version": 1,
                "scope": protocol["scope"],
                "seed": seed,
                "selection_score": validation["selection_score"],
                "model_state": parent["model_state"],
                "source_checkpoint": checkpoint_audit,
            },
        )
        selected = {
            "path": str(selected_path.resolve()),
            "sha256": sha256_file(selected_path),
        }
    status = (
        "W22G_SMOKE_PASS"
        if args.mode == "smoke"
        else (
            "W22G_INTERNAL_SELECTION_PASSED"
            if validation["passed"]
            else "W22G_INTERNAL_SELECTION_FAILED"
        )
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": artifact_audit,
        "cache_audit": cache_audit,
        "category_audit": category_audit,
        "model_audit": model_audit,
        "train_report": train_report,
        "checkpoint": checkpoint_audit,
        "validation": validation,
        "selected_checkpoint": selected,
        "policy_audit": {
            "safe_train_source_only": True,
            "plant_answer_columns_read_for_category_join": 0,
            "old_calibration_forwards": 0,
            "w21i_or_w21j_new_forwards": 0,
            "new_confirmation_identity_access": 0,
            "holdout_forwards": 0,
            "formal_test_forwards": 0,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
