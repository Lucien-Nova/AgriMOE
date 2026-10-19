#!/usr/bin/env python3
"""Train a rich expert-summary adapter on the frozen W24 v7 decoder path."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import (
    ConceptVocabulary,
    VisionLanguageCollator,
    VisionLanguageSample,
)
from agrimoe.data.stage4_cache import atomic_torch_save, atomic_write_json, sha256_file
from agrimoe.models.language.expert_feature_visual_summary import (
    ExpertFeatureVisualSummary,
)
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w24_structured_calibration_v5 as training_v5

EXPECTED_STATUS = "W25_RICH_EXPERT_SUMMARY_ADAPTER_NON_TEST_PREREGISTERED"
RESULT_STATUS = {
    "smoke": "W25_RICH_EXPERT_SUMMARY_SMOKE_PASSED",
    "development": "W25_RICH_EXPERT_SUMMARY_DEVELOPMENT_COMPLETED",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("smoke", "development"), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--stop-after-optimizer-steps", type=int, default=0)
    return parser.parse_args()


def verify_file(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W25 {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        set(boundary.get("allowed_partitions", ())) != {"train", "development"}
        or int(boundary.get("formal_or_test_forwards", -1)) != 0
        or boundary.get("formal_evaluation_authorized") is not False
        or boundary.get("parent_parameter_updates") != 0
    ):
        raise PermissionError("W25 expert-summary protocol crossed its non-Test boundary")


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed = sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("W25 expert-summary protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W25 expert-summary training")
    validate_boundary(protocol)
    expected_output = v1.resolve_workspace_path(
        protocol["execution"][f"{args.mode}_output_dir"]
    )
    if args.output_dir.resolve() != expected_output:
        raise ValueError("W25 output differs from the registered path")
    if args.stop_after_optimizer_steps < 0:
        raise ValueError("W25 stop boundary cannot be negative")
    if args.mode != "smoke" and args.stop_after_optimizer_steps:
        raise ValueError("W25 bounded stops are smoke-only")
    progress_path = args.output_dir / "progress.pt"
    if args.resume is None and args.output_dir.exists():
        raise FileExistsError(f"refusing to overwrite W25 output: {args.output_dir}")
    if args.resume is not None and (
        not args.resume.is_file() or args.resume.resolve() != progress_path.resolve()
    ):
        raise ValueError("W25 resume must use its registered progress checkpoint")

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
        path = v1.CODE_ROOT / relative
        observed_file = sha256_file(path)
        if observed_file != expected:
            raise ValueError(f"W25 implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed_file,
        }

    parent_protocol = json.loads(
        Path(audit["parents"]["v7_training_protocol"]["path"]).read_text()
    )
    if parent_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("W25 has the wrong v7 training lineage")
    v1.validate_non_test_boundary(parent_protocol)
    parent_result = json.loads(
        Path(audit["parents"]["v7_training_result"]["path"]).read_text()
    )
    answer_v5.validate_training_result(
        parent_result, audit["parents"]["v7_checkpoint"]
    )
    return protocol, audit, parent_protocol


def select_development_indices(
    samples: Sequence[VisionLanguageSample],
    metadata: Sequence[dict[str, Any]],
    per_task: int,
) -> list[int]:
    if per_task <= 0:
        raise ValueError("W25 Development samples per task must be positive")
    groups: dict[int, list[int]] = {}
    for index, item in enumerate(metadata):
        groups.setdefault(int(item["task_id"]), []).append(index)
    if sorted(groups) != list(range(13)):
        raise ValueError("W25 Development subset does not cover all thirteen tasks")
    selected = []
    for task_id, indices in sorted(groups.items()):
        ordered = sorted(indices, key=lambda index: samples[index].stage2.sample_id)
        if len(ordered) < per_task:
            raise ValueError(f"W25 task {task_id} lacks Development samples")
        selected.extend(ordered[:per_task])
    return selected


def adapter_state(adapter: ExpertFeatureVisualSummary) -> dict[str, torch.Tensor]:
    return {name: value.detach().cpu() for name, value in adapter.state_dict().items()}


def load_adapter_state(
    adapter: ExpertFeatureVisualSummary, state: dict[str, torch.Tensor]
) -> None:
    expected = adapter.state_dict()
    if set(state) != set(expected):
        raise ValueError("W25 adapter checkpoint keys differ")
    mismatches = [
        name for name, value in state.items() if value.shape != expected[name].shape
    ]
    if mismatches:
        raise ValueError(f"W25 adapter checkpoint shapes differ: {mismatches[:3]}")
    adapter.load_state_dict(state, strict=True)


def order_sha256(
    samples: Sequence[VisionLanguageSample], indices: Sequence[int]
) -> str:
    rows = [samples[index].stage2.sample_id for index in indices]
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


def parent_parameter_versions(model: torch.nn.Module) -> dict[str, int]:
    return {
        name: int(parameter._version)
        for name, parameter in model.named_parameters()
        if not name.startswith("decoder_visual_summary_adapter.")
    }


def build_parent(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    parent_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    model, model_audit = answer_v4.build_candidate(parent_protocol, device)
    checkpoint_audit = tri.load_frozen_checkpoint(
        model,
        label="w24_v7_parent",
        checkpoint_path=Path(audit["parents"]["v7_checkpoint"]["path"]),
        checkpoint_sha256=audit["parents"]["v7_checkpoint"]["sha256"],
        training_protocol_sha256=audit["parents"]["v7_training_protocol"][
            "sha256"
        ],
        training_protocol=parent_protocol,
    )
    semantic_audit = answer_v4.enable_frozen_full_semantics(model)
    model.eval()
    return model, {
        "model": model_audit,
        "checkpoint": checkpoint_audit,
        "semantic_inference": semantic_audit,
        "base_model": "complete frozen W24 v7",
        "new_trainable_module": "ExpertFeatureVisualSummary",
        "formal_evaluation_authorized": bool(
            protocol["data_boundary"]["formal_evaluation_authorized"]
        ),
    }


def install_adapter(
    model: torch.nn.Module, architecture: dict[str, Any], device: torch.device
) -> ExpertFeatureVisualSummary:
    adapter = ExpertFeatureVisualSummary(
        output_dim=int(architecture["output_dim"]),
        rank=int(architecture["rank"]),
    ).to(device)
    model.enable_decoder_visual_summary_adapter(adapter)
    model.requires_grad_(False)
    adapter.requires_grad_(True)
    trainable = [name for name, value in model.named_parameters() if value.requires_grad]
    expected = [
        f"decoder_visual_summary_adapter.{name}"
        for name, _ in adapter.named_parameters()
    ]
    if trainable != expected:
        raise RuntimeError("W25 exposed parameters outside the new expert-summary adapter")
    model.eval()
    adapter.train()
    return adapter


def full_parent_equivalence(
    model: torch.nn.Module,
    adapter: ExpertFeatureVisualSummary,
    batch: Any,
    parent_output: dict[str, Any],
) -> dict[str, Any]:
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        candidate = model(batch)
        stage2_output = model.stage2_model(batch.stage2)
        predictions = stage2_output["predictions"]
        summary = adapter(batch.stage2, predictions)
    logits_equal = torch.equal(parent_output["answer_logits"], candidate["answer_logits"])
    summary_equal = torch.equal(summary, predictions["pooled_query"])
    if not logits_equal or not summary_equal:
        raise RuntimeError("W25 zero initialization does not preserve the v7 parent")
    return {
        "answer_logits_exact": logits_equal,
        "decoder_summary_exact": summary_equal,
        "checked_batch_size": len(batch.questions),
    }


def main() -> None:
    args = parse_args()
    protocol, audit, parent_protocol = load_protocol(args)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W25 expert-summary training requires CUDA")
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    args.output_dir.mkdir(parents=True, exist_ok=args.resume is not None)

    samples, metadata = training_v5.load_structured_training_data(
        parent_protocol, args.mode
    )
    train_coverage = v1.coverage(metadata["train"])
    development_coverage = v1.coverage(metadata["development"])
    if (
        train_coverage["task_ids"] != list(range(13))
        or development_coverage["task_ids"] != list(range(13))
        or train_coverage["modality_ids"] != [0, 1, 2]
        or development_coverage["modality_ids"] != [0, 1, 2]
    ):
        raise ValueError("W25 data does not cover all tasks and modalities")
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            parent_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    config = protocol["training"][args.mode]
    exposures = int(config["sample_exposures"])
    accumulation = int(config["accumulation_steps"])
    if int(config["micro_batch_size"]) != 1 or min(exposures, accumulation) <= 0:
        raise ValueError("W25 requires positive micro-batch-one training")
    indices, sampling_audit = training_v5.answer_mode_balanced_order(
        metadata["train"],
        exposures,
        seed,
        0,
        {name: float(value) for name, value in config["answer_mode_weights"].items()},
        micro_batch_size=1,
        require_multitask_batches=False,
    )
    total_steps = math.ceil(len(indices) / accumulation)
    if total_steps != int(config["optimizer_steps"]):
        raise ValueError("W25 optimizer budget differs from sample exposures")
    stop_after = args.stop_after_optimizer_steps or total_steps
    if not 0 < stop_after <= total_steps:
        raise ValueError("W25 stop boundary is outside the optimizer budget")

    model, model_audit = build_parent(protocol, audit, parent_protocol, device)
    equivalence_sample = v1.PromptedDataset(samples["train"], indices[:1])[0]
    equivalence_batch = VisionLanguageCollator(vocabulary)([equivalence_sample]).to(
        device
    )
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        parent_output = model(equivalence_batch)
    adapter = install_adapter(model, protocol["architecture"], device)
    equivalence = full_parent_equivalence(
        model, adapter, equivalence_batch, parent_output
    )
    del parent_output
    parent_versions = parent_parameter_versions(model)

    optimizer = torch.optim.AdamW(
        adapter.parameters(),
        lr=float(config["learning_rate"]),
        weight_decay=float(config["weight_decay"]),
    )
    scheduler = v1.cosine_schedule(
        optimizer, total_steps, float(config["warmup_ratio"])
    )
    identity = {
        "format_version": 1,
        "protocol_sha256": audit["protocol"]["sha256"],
        "parent_checkpoint_sha256": audit["parents"]["v7_checkpoint"]["sha256"],
        "mode": args.mode,
        "sample_order_sha256": order_sha256(samples["train"], indices),
        "sample_exposures": len(indices),
        "optimizer_steps": total_steps,
    }
    start_batch = 0
    global_step = 0
    loss_sum = 0.0
    loss_count = 0
    maximum_gradient_norm = 0.0
    resume_count = 0
    if args.resume is not None:
        progress = torch.load(args.resume, map_location="cpu", weights_only=False)
        if progress.get("format_version") != 1 or progress.get("identity") != identity:
            raise ValueError("W25 resume identity differs")
        load_adapter_state(adapter, progress["adapter_state"])
        optimizer.load_state_dict(progress["optimizer"])
        scheduler.load_state_dict(progress["scheduler"])
        start_batch = int(progress["next_batch_index"])
        global_step = int(progress["global_optimizer_step"])
        loss_sum = float(progress["language_loss_sum"])
        loss_count = int(progress["language_loss_count"])
        maximum_gradient_norm = float(progress["maximum_gradient_norm"])
        resume_count = int(progress.get("resume_count", 0)) + 1
        torch.set_rng_state(progress["torch_rng_state"])
        torch.cuda.set_rng_state_all(progress["cuda_rng_state"])

    loader = DataLoader(
        v1.PromptedDataset(samples["train"], indices),
        batch_size=1,
        shuffle=False,
        num_workers=0,
        collate_fn=VisionLanguageCollator(vocabulary),
    )
    optimizer.zero_grad(set_to_none=True)
    for batch_index, batch in enumerate(loader):
        if batch_index < start_batch:
            continue
        batch = batch.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            output = model(batch)
            language_loss = output["language_loss"]
            scaled_loss = language_loss / accumulation
        scaled_loss.backward()
        loss_sum += float(language_loss.detach().float().cpu())
        loss_count += 1
        should_step = (
            (batch_index + 1) % accumulation == 0
            or batch_index + 1 == len(loader)
        )
        if not should_step:
            continue
        squared = sum(
            float(parameter.grad.detach().float().square().sum().cpu())
            for parameter in adapter.parameters()
            if parameter.grad is not None
        )
        gradient_norm = squared**0.5
        maximum_gradient_norm = max(maximum_gradient_norm, gradient_norm)
        clipped = torch.nn.utils.clip_grad_norm_(
            list(adapter.parameters()), float(config["max_grad_norm"])
        )
        if not math.isfinite(float(clipped)) or gradient_norm <= 0:
            raise RuntimeError("W25 produced a non-finite or zero adapter gradient")
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        scheduler.step()
        global_step += 1
        progress = {
            "format_version": 1,
            "identity": identity,
            "adapter_state": adapter_state(adapter),
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "next_batch_index": batch_index + 1,
            "global_optimizer_step": global_step,
            "language_loss_sum": loss_sum,
            "language_loss_count": loss_count,
            "maximum_gradient_norm": maximum_gradient_norm,
            "resume_count": resume_count,
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state_all(),
        }
        atomic_torch_save(args.output_dir / "progress.pt", progress)
        print(
            f"W25 mode={args.mode} step={global_step}/{total_steps} "
            f"language_loss={loss_sum / loss_count:.6f}",
            flush=True,
        )
        if global_step >= stop_after:
            break
    if global_step < total_steps:
        print(
            json.dumps(
                {"status": "W25_EXACT_STOP", "optimizer_steps": global_step}
            ),
            flush=True,
        )
        return
    if parent_parameter_versions(model) != parent_versions:
        raise RuntimeError("W25 changed a frozen v7 parent parameter")

    per_task = int(protocol["evaluation"][args.mode]["samples_per_task"])
    development_indices = select_development_indices(
        samples["development"], metadata["development"], per_task
    )
    selected_samples = [
        v1.PromptedDataset(samples["development"], [index])[0]
        for index in development_indices
    ]
    selected_metadata = [metadata["development"][index] for index in development_indices]
    evaluation = v1.evaluate_model(
        model,
        selected_samples,
        selected_metadata,
        vocabulary,
        device,
        batch_size=1,
        max_new_tokens=int(protocol["evaluation"][args.mode]["max_new_tokens"]),
    )
    routing = evaluation["routing"]
    checks = {
        "parent_logits_exact_at_initialization": equivalence[
            "answer_logits_exact"
        ],
        "parent_decoder_summary_exact_at_initialization": equivalence[
            "decoder_summary_exact"
        ],
        "micro_batch_one": int(config["micro_batch_size"]) == 1,
        "adapter_gradient_nonzero": maximum_gradient_norm > 0,
        "optimizer_budget_exact": global_step == total_steps,
        "frozen_parent_unchanged": parent_parameter_versions(model) == parent_versions,
        "all_tasks_evaluated": sorted(
            {int(item["task_id"]) for item in selected_metadata}
        )
        == list(range(13)),
        "nonempty_generation": evaluation["nonempty_rate"] == 1.0,
        "minimum_expert_load": routing["minimum_load"] >= 0.1,
        "normalized_routing_entropy": routing["normalized_entropy"] >= 0.5,
        "formal_or_test_forwards_zero": True,
    }
    checkpoint_path = args.output_dir / f"checkpoint_{args.mode}_only.pt"
    atomic_torch_save(
        checkpoint_path,
        {
            "format_version": 1,
            "scope": protocol["scope"],
            "protocol_sha256": audit["protocol"]["sha256"],
            "parent_checkpoint_sha256": audit["parents"]["v7_checkpoint"]["sha256"],
            "adapter_state": adapter_state(adapter),
            "optimizer_steps": global_step,
        },
    )
    passed = all(checks.values())
    result = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS[args.mode] if passed else "W25_GATES_FAILED",
        "mode": args.mode,
        "artifact_audit": audit,
        "model_audit": model_audit,
        "architecture": protocol["architecture"],
        "parent_equivalence": equivalence,
        "train_coverage": train_coverage,
        "development_coverage": development_coverage,
        "sampling_audit": sampling_audit,
        "training": {
            "sample_exposures": len(indices),
            "optimizer_steps": global_step,
            "micro_batch_size": 1,
            "accumulation_steps": accumulation,
            "mean_language_loss": loss_sum / loss_count,
            "maximum_gradient_norm": maximum_gradient_norm,
            "resume_count": resume_count,
        },
        "evaluation": evaluation,
        "checkpoint": {
            "path": str(checkpoint_path.resolve()),
            "sha256": sha256_file(checkpoint_path),
        },
        "checks": checks,
        "policy_audit": {
            "train_or_development_forwards_only": True,
            "formal_or_test_forwards": 0,
            "parent_parameter_updates": 0,
            "formal_evaluation_authorized": False,
        },
    }
    atomic_write_json(args.output_dir / "result.json", result)
    print(json.dumps({"status": result["status"], "checks": checks}, indent=2))


if __name__ == "__main__":
    main()
