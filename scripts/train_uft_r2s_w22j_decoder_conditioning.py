#!/usr/bin/env python3
"""Train only Qwen LoRA to respond to frozen W22G visual-prefix differences."""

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

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from scripts import train_uft_r2s_w22f_category_aware_dual_negative as source
from scripts import train_uft_r2s_w22g_signed_dual_branch as signed
from scripts.smoke_uft_r2s_w18d_unified_migration import (
    CODE_ROOT,
    resolve_workspace_path,
    verify_file,
)
from scripts.train_evaluate_uft_r2s_factor import shared_dense_only
from scripts.train_uft_r2s_strong_baseline_seed import (
    load_potential_state,
    potential_state,
)


EXPECTED_STATUS = "W22J_DECODER_CONDITIONING_REPAIR_PREREGISTERED"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "formal"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    return parser.parse_args()


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Verify W22J, its parents, and the inherited W22H runtime contract."""

    protocol_path = args.protocol.resolve()
    protocol_audit = verify_file(protocol_path, args.protocol_sha256, "W22J protocol")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W22J")
    output_key = "smoke_output_dir" if args.mode == "smoke" else "formal_output_dir"
    expected_output = resolve_workspace_path(protocol["execution"][output_key])
    if args.output_dir.resolve() != expected_output.resolve():
        raise ValueError("W22J output differs from preregistration")
    if args.output_dir.exists() and args.resume is None:
        raise FileExistsError(f"refusing to overwrite W22J output: {args.output_dir}")
    if args.resume is not None and not args.resume.is_file():
        raise FileNotFoundError(f"W22J resume checkpoint is missing: {args.resume}")

    parents = {}
    parent_payloads = {}
    for name, specification in protocol["parents"].items():
        path = resolve_workspace_path(specification["path"])
        parents[name] = verify_file(path, specification["sha256"], name)
        if path.suffix == ".json":
            payload = json.loads(path.read_text())
            parent_payloads[name] = payload
            required_status = specification.get("required_status")
            if required_status is not None and payload.get("status") != required_status:
                raise ValueError(f"W22J parent status differs: {name}")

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
    return protocol, parent_payloads["w22h_protocol"], {
        "protocol": protocol_audit,
        "parents": parents,
        "implementation": implementation,
    }


def verify_inherited_inputs(parent_protocol: dict[str, Any]) -> dict[str, Any]:
    """Recheck every model/data file inherited from W22H."""

    audit = {}
    for name, specification in parent_protocol["runtime_inputs"].items():
        if name == "qwen_model":
            root = resolve_workspace_path(specification["path"])
            audit[name] = {
                relative: verify_file(root / relative, expected, f"Qwen {relative}")
                for relative, expected in specification["files"].items()
            }
        else:
            audit[name] = verify_file(
                resolve_workspace_path(specification["path"]),
                specification["sha256"],
                name,
            )
    return audit


def build_candidate(
    protocol: dict[str, Any],
    parent_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    """Reconstruct C2 and load the exact W22G bridge/LoRA state."""

    model_protocol = {
        **parent_protocol,
        "execution": {"seed": int(protocol["training"]["seed"])},
        "architecture": {
            **parent_protocol["architecture"],
            "dedicated_question_queries": 4,
        },
    }
    bridge, model_audit = source.build_model(model_protocol, device)
    checkpoint_path = resolve_workspace_path(protocol["parents"]["w22g_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    load_potential_state(bridge, checkpoint["model_state"])
    return bridge, {
        **model_audit,
        "w22g_checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
            "tensor_count": len(checkpoint["model_state"]),
        },
    }


def configure_lora_only(bridge: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Expose Qwen LoRA while freezing every vision, bridge, base-LLM, and MoE tensor."""

    bridge.requires_grad_(False)
    parameters = []
    for name, parameter in bridge.named_parameters():
        if ".lora_" in name:
            parameter.requires_grad_(True)
            parameters.append(parameter)
    if not parameters:
        raise RuntimeError("W22J found no Qwen LoRA parameters")
    unexpected = [
        name
        for name, parameter in bridge.named_parameters()
        if parameter.requires_grad and ".lora_" not in name
    ]
    if unexpected:
        raise RuntimeError(f"W22J exposed non-LoRA parameters: {unexpected[:3]}")
    return parameters


def signed_coefficients(
    sample_ids: list[str],
    categories: dict[str, str],
    protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resolve preregistered source-role coefficients for decoder conditioning."""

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


def immutable_non_lora_audit(
    initial_state: dict[str, torch.Tensor], final_state: dict[str, torch.Tensor]
) -> dict[str, Any]:
    """Prove that W22J changed no stored tensor outside Qwen LoRA."""

    if initial_state.keys() != final_state.keys():
        raise ValueError("W22J potential-state keys changed")
    changed = [
        name
        for name in initial_state
        if not torch.equal(initial_state[name], final_state[name])
    ]
    non_lora_changed = [name for name in changed if ".lora_" not in name]
    checks = {
        "at_least_one_lora_tensor_changed": bool(changed),
        "all_changed_tensors_are_lora": not non_lora_changed,
    }
    if not all(checks.values()):
        raise RuntimeError(
            f"W22J immutable-bridge audit failed: {checks}, {non_lora_changed[:3]}"
        )
    return {
        "checks": checks,
        "changed_tensor_count": len(changed),
        "changed_non_lora_tensors": non_lora_changed,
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
    """Run one LoRA-only epoch with sequential signed decoder gradients."""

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
        raise RuntimeError("W22J retained matched content in the wrong-image stream")

    initial_state = potential_state(bridge)
    trainable = configure_lora_only(bridge)
    trainable_numel = sum(parameter.numel() for parameter in trainable)
    optimizer = torch.optim.AdamW(
        trainable,
        lr=float(training["lora_learning_rate"]),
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

    margin = float(protocol["signed_margin_contract"]["margin"])
    smoke_steps = int(training["smoke_optimizer_steps"]) if mode == "smoke" else 0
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
            raise ValueError("W22J intervention streams lost identity alignment")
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

        # Use the same grad-enabled kernel for detached references and replays so the
        # fixed active set is not altered by CUDA inference/training kernel selection.
        question_reference = signed.detached_gradient_mode_losses(bridge, question_batch)
        wrong_reference = signed.detached_gradient_mode_losses(bridge, wrong_batch)
        with shared_dense_only(bridge), torch.autocast("cuda", dtype=torch.bfloat16):
            matched_losses = bridge(matched_batch)["per_sample_language_loss"].float()
            language_loss = (matched_losses * sample_weights).sum() / denominator
            (
                question_matched_term,
                question_active_weights,
                question_hinge,
                question_active_fraction,
            ) = signed.active_signed_terms(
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
            ) = signed.active_signed_terms(
                matched_losses,
                wrong_reference,
                sample_weights,
                wrong_coefficients,
                margin,
            )
            matched_objective = (
                language_loss + question_matched_term + wrong_matched_term
            )
        (matched_objective / accumulation).backward()

        question_ascent, question_replay = signed.negative_ascent_term(
            bridge,
            question_batch,
            question_active_weights,
            denominator,
        )
        (question_ascent / accumulation).backward()
        wrong_ascent, wrong_replay = signed.negative_ascent_term(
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
        signed_total = (
            matched_objective.detach() + question_ascent.detach() + wrong_ascent.detach()
        )
        losses.append(
            {
                "signed_total": float(signed_total.float().cpu()),
                "language": float(language_loss.detach().cpu()),
                "question_hinge": float(question_hinge.cpu()),
                "wrong_hinge": float(wrong_hinge.cpu()),
                "question_active_fraction": float(question_active_fraction.cpu()),
                "wrong_active_fraction": float(wrong_active_fraction.cpu()),
                "question_ascent": float(question_ascent.detach().cpu()),
                "wrong_ascent": float(wrong_ascent.detach().cpu()),
            }
        )

        end_accumulation = (batch_index + 1) % accumulation == 0
        end_loader = batch_index + 1 == len(matched_loader)
        if end_accumulation or end_loader:
            gradient_norm = torch.nn.utils.clip_grad_norm_(
                trainable,
                float(training["max_grad_norm"]),
            )
            if not torch.isfinite(gradient_norm):
                raise RuntimeError("W22J produced a non-finite gradient norm")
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
                    f"W22J step={optimizer_step}/{optimizer_steps} "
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
        raise RuntimeError("W22J produced empty or non-finite losses")
    if max(maximum_replay_difference.values()) > 1e-6:
        raise RuntimeError(
            f"W22J detached and gradient negative forwards diverged: "
            f"{maximum_replay_difference}"
        )
    final_state = potential_state(bridge)
    immutability = immutable_non_lora_audit(initial_state, final_state)
    checkpoint = output_dir / "checkpoint_train_only.pt"
    report = {
        "samples": len(indices),
        "optimizer_steps": optimizer_step,
        "sample_order_sha256": hashlib.sha256(
            "\n".join(payload["records"][index]["sample_id"] for index in indices).encode()
        ).hexdigest(),
        "donor_audit": donor_audit,
        "trainable_lora_numel": trainable_numel,
        "immutability_audit": immutability,
        "gradient_contract": {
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
            "model_state": final_state,
            "train_report": report,
        },
    )
    return report, checkpoint


def main() -> None:
    args = parse_args()
    protocol, parent_protocol, artifact_audit = load_protocol(args)
    inherited_inputs = verify_inherited_inputs(parent_protocol)
    seed = int(protocol["training"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    payload = load_private_mmap_cache(
        resolve_workspace_path(parent_protocol["runtime_inputs"]["expanded_cache"]["path"])
    )
    cache_audit = source.validate_cache(payload, parent_protocol)
    categories, category_audit = source.source_categories(
        payload,
        resolve_workspace_path(
            parent_protocol["runtime_inputs"]["plant_train_parquet"]["path"]
        ),
    )
    vocabulary = ConceptVocabulary.load(
        resolve_workspace_path(
            parent_protocol["runtime_inputs"]["concept_vocabulary"]["path"]
        )
    )
    device = torch.device("cuda")
    bridge, model_audit = build_candidate(protocol, parent_protocol, device)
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
    validation_protocol = {
        **parent_protocol,
        "training": {
            **parent_protocol["training"],
            "micro_batch_size": int(protocol["training"]["micro_batch_size"]),
        },
        "internal_selection": protocol["internal_selection"],
    }
    validation = source.evaluate(
        validation_protocol,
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
        "W22J_SMOKE_PASS"
        if args.mode == "smoke"
        else (
            "W22J_INTERNAL_SELECTION_PASSED"
            if validation["passed"]
            else "W22J_INTERNAL_SELECTION_FAILED"
        )
    )
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": status,
        "mode": args.mode,
        "protocol": str(args.protocol.resolve()),
        "protocol_sha256": args.protocol_sha256,
        "artifact_audit": {
            **artifact_audit,
            "inherited_runtime_inputs": inherited_inputs,
        },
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
    print(json.dumps(result, indent=2, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
