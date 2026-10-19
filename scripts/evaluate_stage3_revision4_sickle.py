#!/usr/bin/env python3
"""Evaluate frozen B0/R4 models in the preregistered paired SICKLE spectral gate."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageSample
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.evaluation import expert_load_statistics
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from agrimoe.trainers.vision_language_trainer import (
    answer_token_f1,
    has_alphanumeric_text,
    normalized_exact_match,
)

try:
    from scripts.evaluate_stage3_revision4_holdout import load_candidate
    from scripts.train_stage3_moe_acceptance import audit_revision3_adapter_overlay
    from scripts.train_stage3_revision4_seed import build_bridge, load_config
except ModuleNotFoundError:
    from evaluate_stage3_revision4_holdout import load_candidate
    from train_stage3_moe_acceptance import audit_revision3_adapter_overlay
    from train_stage3_revision4_seed import build_bridge, load_config


REGISTERED_SEEDS = (20260861, 20260862, 20260863)
NATIVE_TASKS = {10: "crop", 11: "transplant"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=("calibration", "formal"), required=True)
    parser.add_argument("--model-role", choices=("B0", "R4"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path)
    parser.add_argument("--candidate-checkpoint-sha256")
    parser.add_argument("--r4-calibration-freeze", type=Path, required=True)
    parser.add_argument("--r4-calibration-freeze-sha256", required=True)
    parser.add_argument("--protocol-lock", type=Path, required=True)
    parser.add_argument("--protocol-lock-sha256", required=True)
    parser.add_argument("--spectral-candidate-freeze", type=Path)
    parser.add_argument("--spectral-candidate-freeze-sha256")
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint-sha256", required=True)
    parser.add_argument("--m2-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--m2-parent-sha256", required=True)
    parser.add_argument("--sickle-cache", type=Path, required=True)
    parser.add_argument("--sickle-cache-sha256", required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--limit-per-task", type=int)
    return parser.parse_args()


def stable_seed(seed: int, *parts: str) -> int:
    """Derive a process-stable intervention seed without Python's salted hash."""

    digest = hashlib.sha256(":".join((str(seed), *parts)).encode()).digest()
    return int.from_bytes(digest[:4], "big")


def verify_authorization(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify immutable artifacts and phase authorization before loading a model."""

    checked = (
        (args.protocol_lock, args.protocol_lock_sha256, "SICKLE protocol lock"),
        (
            args.r4_calibration_freeze,
            args.r4_calibration_freeze_sha256,
            "R4 Calibration freeze",
        ),
        (
            args.stage2_trainable_checkpoint,
            args.stage2_checkpoint_sha256,
            "Stage 2 parent",
        ),
        (args.m2_parent_checkpoint, args.m2_parent_sha256, "M2 parent"),
        (args.sickle_cache, args.sickle_cache_sha256, "SICKLE paired cache"),
    )
    for path, expected, label in checked:
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(
                f"{label} SHA-256 mismatch: expected={expected} observed={observed}"
            )
    lock = json.loads(args.protocol_lock.read_text())
    if lock.get("calibration_forward_authorized") is not True:
        raise ValueError("SICKLE protocol lock does not authorize Calibration")
    if (
        lock.get("artifacts", {}).get("sickle_cache", {}).get("sha256")
        != args.sickle_cache_sha256
    ):
        raise ValueError("SICKLE protocol lock references a different cache")

    spectral_freeze: dict[str, Any] = {}
    if args.phase == "formal":
        if args.spectral_candidate_freeze is None or not args.spectral_candidate_freeze_sha256:
            raise ValueError("formal SICKLE evaluation requires a spectral candidate freeze")
        if (
            sha256_file(args.spectral_candidate_freeze)
            != args.spectral_candidate_freeze_sha256
        ):
            raise ValueError("spectral candidate freeze SHA-256 mismatch")
        spectral_freeze = json.loads(args.spectral_candidate_freeze.read_text())
        if spectral_freeze.get("official_val_forward_authorized") is not True:
            raise ValueError("spectral candidate freeze does not authorize official Val")
        if spectral_freeze.get("protocol_lock_sha256") != args.protocol_lock_sha256:
            raise ValueError("spectral candidate freeze references another protocol lock")
    elif args.spectral_candidate_freeze is not None:
        raise ValueError("Calibration must not receive a spectral candidate freeze")
    return lock, spectral_freeze


def validate_model_role(args: argparse.Namespace) -> None:
    """Reject model/checkpoint combinations that could silently change the comparison."""

    if args.model_role == "R4":
        if args.seed not in REGISTERED_SEEDS:
            raise ValueError("R4 SICKLE runs require one of the three frozen Seeds")
        if args.candidate_checkpoint is None or not args.candidate_checkpoint_sha256:
            raise ValueError("R4 requires its frozen candidate checkpoint")
    elif args.candidate_checkpoint is not None or args.candidate_checkpoint_sha256:
        raise ValueError("B0 must not receive an R4 candidate checkpoint")
    if args.batch_size != 2:
        raise ValueError("the frozen SICKLE protocol requires batch size 2")
    if args.limit_per_task is not None:
        if args.phase != "calibration" or not str(args.output_dir).endswith("smoke"):
            raise ValueError("sample limits are allowed only for a Calibration smoke output")
        if args.limit_per_task <= 0:
            raise ValueError("limit-per-task must be positive")


def remap_partition(
    cache: dict[str, Any],
    partition: str,
    protocol: dict[str, Any],
    limit_per_task: int | None,
) -> dict[str, dict[str, list[VisionLanguageSample]]]:
    """Map SICKLE native tasks onto frozen R4 rows without creating parameters."""

    proxy_map = {
        int(native_id): int(record["r4_task_id"])
        for native_id, record in protocol["task_proxy_map"].items()
    }
    grouped = {
        task: {"rgb": [], "msi": []} for task in NATIVE_TASKS.values()
    }
    for view in ("rgb", "msi"):
        for sample in cache[f"{partition}_{view}"]:
            native_id = sample.stage2.semantics.task_id
            if native_id not in NATIVE_TASKS or native_id not in proxy_map:
                raise ValueError(f"unregistered SICKLE task ID: {native_id}")
            task = NATIVE_TASKS[native_id]
            semantics = replace(
                sample.stage2.semantics,
                task_id=proxy_map[native_id],
            )
            grouped[task][view].append(
                replace(sample, stage2=replace(sample.stage2, semantics=semantics))
            )
    for task, views in grouped.items():
        views["rgb"].sort(key=lambda sample: sample.stage2.pair_id or "")
        views["msi"].sort(key=lambda sample: sample.stage2.pair_id or "")
        if limit_per_task is not None:
            views["rgb"] = views["rgb"][:limit_per_task]
            views["msi"] = views["msi"][:limit_per_task]
        rgb_pairs = [sample.stage2.pair_id for sample in views["rgb"]]
        msi_pairs = [sample.stage2.pair_id for sample in views["msi"]]
        if rgb_pairs != msi_pairs or any(pair_id is None for pair_id in rgb_pairs):
            raise ValueError(f"{task} RGB/MSI pair order differs after proxy mapping")
        if any(
            rgb.question != msi.question or rgb.answer != msi.answer
            for rgb, msi in zip(views["rgb"], views["msi"])
        ):
            raise ValueError(f"{task} paired text differs after proxy mapping")
    return grouped


@contextmanager
def routing_intervention(
    controller: Any,
    model_role: str,
    intervention: str,
    candidate: int | None,
    comparison: int | None,
) -> Iterator[None]:
    """Compose frozen Teacher routing with one preregistered causal intervention."""

    with ExitStack() as stack:
        if model_role == "B0":
            stack.enter_context(controller.teacher_routing())
        if intervention.startswith("zero_expert_"):
            expert = int(intervention.rsplit("_", 1)[1])
            stack.enter_context(controller.zero_specialist_routes({expert}))
        elif intervention == "random_routing":
            stack.enter_context(controller.random_routing())
        elif intervention == "swap_candidate_comparison":
            if candidate is None or comparison is None:
                raise ValueError("swap intervention requires frozen expert identities")
            stack.enter_context(controller.swap_specialists(candidate, comparison))
        elif intervention != "baseline":
            raise ValueError(f"unknown SICKLE intervention: {intervention}")
        yield


def finite_nested(value: Any) -> bool:
    """Return whether every numeric leaf in a nested report is finite."""

    if isinstance(value, dict):
        return all(finite_nested(item) for item in value.values())
    if isinstance(value, (list, tuple)):
        return all(finite_nested(item) for item in value)
    if isinstance(value, (int, float)):
        return math.isfinite(float(value))
    return True


@torch.inference_mode()
def evaluate_domain(
    bridge: torch.nn.Module,
    collator: Revision3VisionLanguageCollator,
    samples: list[VisionLanguageSample],
    device: torch.device,
    *,
    model_role: str,
    intervention: str,
    candidate: int | None,
    comparison: int | None,
    batch_size: int,
    generate: bool,
    max_new_tokens: int,
    seed: int,
) -> dict[str, Any]:
    """Measure per-sample language loss and route load for one task/view cell."""

    loader = DataLoader(
        samples,
        batch_size=batch_size,
        shuffle=False,
        collate_fn=collator,
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("SICKLE spectral evaluation requires a MoE controller")
    losses: list[float] = []
    per_sample_loads: list[torch.Tensor] = []
    predictions: list[str] = []
    references: list[str] = []
    prediction_records: list[dict[str, Any]] = []
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    bridge.eval()
    with routing_intervention(
        controller, model_role, intervention, candidate, comparison
    ):
        for batch in loader:
            batch = batch.to(device)
            output = bridge(batch)
            losses.extend(
                float(value) for value in output["per_sample_language_loss"].cpu()
            )
            diagnostics = output["moe_diagnostics"]
            layer_load = torch.tensor(
                [layer["per_sample_weighted_load"] for layer in diagnostics["layers"]],
                dtype=torch.float32,
            ).mean(dim=0)
            per_sample_loads.append(layer_load)
            if generate:
                generated = bridge.generate(
                    batch,
                    max_new_tokens=max_new_tokens,
                    min_new_tokens=1,
                )
                predictions.extend(generated)
                references.extend(batch.answers)
                prediction_records.extend(
                    {
                        "sample_id": sample_id,
                        "pair_id": pair_id,
                        "prediction": prediction,
                        "reference": reference,
                    }
                    for sample_id, pair_id, prediction, reference in zip(
                        batch.stage2.sample_ids,
                        batch.stage2.pair_ids,
                        generated,
                        batch.answers,
                    )
                )
    load_tensor = torch.cat(per_sample_loads)
    route_statistics = expert_load_statistics(load_tensor.mean(dim=0))
    result: dict[str, Any] = {
        "sample_count": len(losses),
        "mean_language_loss": float(np.mean(losses)),
        "per_sample_language_loss": losses,
        "routing": route_statistics,
        "per_sample_weighted_expert_load": load_tensor.tolist(),
        "generation_performed": generate,
        "generation_sample_count": len(predictions),
    }
    if generate:
        token_f1 = [
            answer_token_f1(prediction, reference)
            for prediction, reference in zip(predictions, references)
        ]
        exact_match = [
            normalized_exact_match(prediction, reference)
            for prediction, reference in zip(predictions, references)
        ]
        result.update(
            {
                "token_f1": float(np.mean(token_f1)),
                "exact_match": float(np.mean(exact_match)),
                "nonempty_rate": float(
                    np.mean([has_alphanumeric_text(value) for value in predictions])
                ),
                "predictions": prediction_records,
            }
        )
    if not finite_nested(result):
        raise RuntimeError("non-finite SICKLE evaluation output")
    return result


def main() -> None:
    args = parse_args()
    validate_model_role(args)
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to repeat SICKLE evaluation: {args.output_dir}")
    protocol_lock, spectral_freeze = verify_authorization(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("full R4 SICKLE evaluation requires CUDA")

    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    _, model_config = load_config(args.model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    bridge, transfer_audit, parent_audit = build_bridge(
        args, vocabulary, model_config, stage2_checkpoint, device
    )
    candidate_audit = None
    if args.model_role == "R4":
        r4_freeze = json.loads(args.r4_calibration_freeze.read_text())
        candidate_audit = load_candidate(
            bridge,
            args.candidate_checkpoint,
            args.candidate_checkpoint_sha256,
            args.seed,
            r4_freeze,
        )
    bridge.requires_grad_(False)

    rgb_adapter = build_frozen_revision3_rgb_adapter(
        stage2_checkpoint, bottleneck_dim=128
    )
    collator = Revision3VisionLanguageCollator(vocabulary, rgb_adapter)
    cache = torch.load(args.sickle_cache, map_location="cpu", weights_only=False)
    partition = "calibration" if args.phase == "calibration" else "sealed_official_val"
    grouped = remap_partition(
        cache,
        partition,
        protocol_lock["protocol"],
        args.limit_per_task,
    )
    adapter_audit = audit_revision3_adapter_overlay(
        grouped["crop"]["rgb"][0], vocabulary, collator
    )

    candidate = None
    comparison = None
    if args.phase == "formal" and args.model_role == "R4":
        frozen_experts = spectral_freeze.get("experts_by_seed", {}).get(str(args.seed))
        if frozen_experts is None:
            raise ValueError(f"spectral candidate freeze has no expert pair for Seed {args.seed}")
        candidate = int(frozen_experts["candidate_expert"])
        comparison = int(frozen_experts["comparison_expert"])
    if args.phase == "calibration":
        interventions = ["baseline", *(f"zero_expert_{index}" for index in range(4))]
    elif args.model_role == "B0":
        interventions = ["baseline"]
    else:
        interventions = [
            "baseline",
            f"zero_expert_{candidate}",
            f"zero_expert_{comparison}",
            "random_routing",
            "swap_candidate_comparison",
        ]

    args.output_dir.mkdir(parents=True, exist_ok=False)
    evaluations: dict[str, Any] = {}
    for intervention in interventions:
        evaluations[intervention] = {}
        for task in ("crop", "transplant"):
            evaluations[intervention][task] = {}
            for view in ("rgb", "msi"):
                # Generation is a baseline reporting metric, never an intervention selector.
                generate = args.phase == "formal" and intervention == "baseline"
                domain_seed = stable_seed(args.seed, args.phase, intervention, task, view)
                evaluations[intervention][task][view] = evaluate_domain(
                    bridge,
                    collator,
                    grouped[task][view],
                    device,
                    model_role=args.model_role,
                    intervention=intervention,
                    candidate=candidate,
                    comparison=comparison,
                    batch_size=args.batch_size,
                    generate=generate,
                    max_new_tokens=args.max_new_tokens,
                    seed=domain_seed,
                )

    expected_per_task = args.limit_per_task or (24 if args.phase == "calibration" else 12)
    all_cells_complete = all(
        cell[view]["sample_count"] == expected_per_task
        for intervention in evaluations.values()
        for cell in intervention.values()
        for view in ("rgb", "msi")
    )
    generation_cells = [
        cell[view]
        for intervention_name, intervention in evaluations.items()
        if intervention_name == "baseline"
        for cell in intervention.values()
        for view in ("rgb", "msi")
    ]
    engineering_checks = {
        "exact_m2_parent_load": parent_audit["exact_parent_load"],
        "candidate_exact_load": candidate_audit is None or candidate_audit["exact_load"],
        "frozen_parameter_count": sum(
            parameter.requires_grad for parameter in bridge.parameters()
        )
        == 0,
        "no_training_performed": True,
        "no_task_rows_expanded": model_config.num_tasks == 6,
        "all_cells_complete": all_cells_complete,
        "all_metrics_finite": finite_nested(evaluations),
        "formal_generations_complete": args.phase != "formal"
        or all(cell["generation_sample_count"] == expected_per_task for cell in generation_cells),
        "formal_generations_nonempty": args.phase != "formal"
        or all(cell["nonempty_rate"] == 1.0 for cell in generation_cells),
        "official_val_read_only_in_formal": partition == "sealed_official_val"
        if args.phase == "formal"
        else partition == "calibration",
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 SICKLE frozen paired spectral gate",
        "phase": args.phase,
        "model_role": args.model_role,
        "seed": args.seed,
        "smoke": args.limit_per_task is not None,
        "partition": partition,
        "task_proxy_map": protocol_lock["protocol"]["task_proxy_map"],
        "protocol_lock_sha256": args.protocol_lock_sha256,
        "spectral_candidate_freeze_sha256": args.spectral_candidate_freeze_sha256,
        "stage2_transfer": transfer_audit,
        "m2_parent": parent_audit,
        "candidate_checkpoint": candidate_audit,
        "candidate_expert": candidate,
        "comparison_expert": comparison,
        "rgb_adapter_audit": adapter_audit,
        "evaluations": evaluations,
        "engineering_checks": engineering_checks,
        "passed": all(engineering_checks.values()),
    }
    (args.output_dir / "sickle_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError("R4 SICKLE model evaluation failed engineering checks")


if __name__ == "__main__":
    main()
