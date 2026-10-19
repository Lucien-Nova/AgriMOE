#!/usr/bin/env python3
"""Evaluate frozen B0/R4 models on a locked paired RGB/spectral diagnostic."""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageSample
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)

try:
    from scripts.evaluate_stage3_revision4_holdout import load_candidate
    from scripts.evaluate_stage3_revision4_sickle import (
        evaluate_domain,
        finite_nested,
        stable_seed,
    )
    from scripts.train_stage3_moe_acceptance import audit_revision3_adapter_overlay
    from scripts.train_stage3_revision4_seed import build_bridge, load_config
except ModuleNotFoundError:
    from evaluate_stage3_revision4_holdout import load_candidate
    from evaluate_stage3_revision4_sickle import (
        evaluate_domain,
        finite_nested,
        stable_seed,
    )
    from train_stage3_moe_acceptance import audit_revision3_adapter_overlay
    from train_stage3_revision4_seed import build_bridge, load_config


REGISTERED_SEEDS = (20260861, 20260862, 20260863)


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
    parser.add_argument("--cache", type=Path, required=True)
    parser.add_argument("--cache-sha256", required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--limit-per-task", type=int)
    return parser.parse_args()


def verify_inputs(args: argparse.Namespace) -> tuple[dict[str, Any], dict[str, Any]]:
    """Verify every immutable artifact and phase-specific access permission."""

    checked = (
        (args.protocol_lock, args.protocol_lock_sha256, "protocol lock"),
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
        (args.cache, args.cache_sha256, "paired spectral cache"),
    )
    for path, expected, label in checked:
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"{label} SHA-256 mismatch: {observed} != {expected}")
    lock = json.loads(args.protocol_lock.read_text())
    if lock.get("calibration_forward_authorized") is not True:
        raise ValueError("protocol lock does not authorize Calibration")
    if lock["artifacts"]["cache"]["sha256"] != args.cache_sha256:
        raise ValueError("protocol lock references a different cache")

    spectral_freeze: dict[str, Any] = {}
    if args.phase == "formal":
        if args.spectral_candidate_freeze is None or not args.spectral_candidate_freeze_sha256:
            raise ValueError("Formal evaluation requires a spectral candidate freeze")
        if sha256_file(args.spectral_candidate_freeze) != args.spectral_candidate_freeze_sha256:
            raise ValueError("spectral candidate freeze SHA-256 mismatch")
        spectral_freeze = json.loads(args.spectral_candidate_freeze.read_text())
        if spectral_freeze.get("formal_forward_authorized") is not True:
            raise ValueError("candidate freeze does not authorize Formal evaluation")
        if spectral_freeze.get("protocol_lock_sha256") != args.protocol_lock_sha256:
            raise ValueError("candidate freeze references another protocol lock")
    elif args.spectral_candidate_freeze is not None:
        raise ValueError("Calibration must not receive a candidate freeze")
    return lock, spectral_freeze


def validate_model_role(args: argparse.Namespace) -> None:
    if args.model_role == "R4":
        if args.seed not in REGISTERED_SEEDS:
            raise ValueError("R4 paired diagnostics require one registered Seed")
        if args.candidate_checkpoint is None or not args.candidate_checkpoint_sha256:
            raise ValueError("R4 requires its frozen candidate checkpoint")
    elif args.candidate_checkpoint is not None or args.candidate_checkpoint_sha256:
        raise ValueError("B0 must not receive an R4 candidate checkpoint")
    if args.batch_size != 2:
        raise ValueError("frozen paired diagnostics require batch size 2")
    if args.limit_per_task is not None:
        if args.phase != "calibration" or not str(args.output_dir).endswith("smoke"):
            raise ValueError("limits are allowed only for Calibration smoke outputs")
        if args.limit_per_task <= 0:
            raise ValueError("limit-per-task must be positive")


def grouped_partition(
    cache: dict[str, Any],
    protocol: dict[str, Any],
    phase: str,
    limit_per_task: int | None,
) -> dict[str, dict[str, list[VisionLanguageSample]]]:
    """Group paired samples by preregistered native task without adding task rows."""

    spectral_view = protocol["spectral_view"]
    definitions = protocol["tasks"][phase]
    task_by_id = {
        int(record["r4_task_id"]): task for task, record in definitions.items()
    }
    grouped = {
        task: {"rgb": [], spectral_view: []} for task in definitions
    }
    for view in ("rgb", spectral_view):
        for sample in cache[f"{phase}_{view}"]:
            task_id = sample.stage2.semantics.task_id
            if task_id not in task_by_id:
                raise ValueError(f"unregistered {phase} task ID: {task_id}")
            grouped[task_by_id[task_id]][view].append(sample)
    for task, views in grouped.items():
        for view in views:
            views[view].sort(key=lambda sample: sample.stage2.pair_id or "")
            if limit_per_task is not None:
                views[view] = views[view][:limit_per_task]
        rgb_pairs = [sample.stage2.pair_id for sample in views["rgb"]]
        spectral_pairs = [
            sample.stage2.pair_id for sample in views[spectral_view]
        ]
        if rgb_pairs != spectral_pairs or any(pair is None for pair in rgb_pairs):
            raise ValueError(f"{task} paired sample order differs")
        if any(
            rgb.question != spectral.question or rgb.answer != spectral.answer
            for rgb, spectral in zip(views["rgb"], views[spectral_view])
        ):
            raise ValueError(f"{task} paired text differs")
    return grouped


def main() -> None:
    args = parse_args()
    validate_model_role(args)
    if args.output_dir.exists():
        raise FileExistsError(f"refusing repeated evaluation: {args.output_dir}")
    protocol_lock, spectral_freeze = verify_inputs(args)
    protocol = protocol_lock["protocol"]

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("full paired R4 diagnostics require CUDA")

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
    cache = torch.load(args.cache, map_location="cpu", weights_only=False)
    grouped = grouped_partition(
        cache, protocol, args.phase, args.limit_per_task
    )
    first_task = next(iter(grouped))
    adapter_audit = audit_revision3_adapter_overlay(
        grouped[first_task]["rgb"][0], vocabulary, collator
    )

    candidate = None
    comparison = None
    if args.phase == "formal" and args.model_role == "R4":
        frozen = spectral_freeze.get("experts_by_seed", {}).get(str(args.seed))
        if frozen is None:
            raise ValueError(f"candidate freeze lacks Seed {args.seed}")
        candidate = int(frozen["candidate_expert"])
        comparison = int(frozen["comparison_expert"])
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

    spectral_view = protocol["spectral_view"]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    evaluations: dict[str, Any] = {}
    for intervention in interventions:
        evaluations[intervention] = {}
        for task, views in grouped.items():
            evaluations[intervention][task] = {}
            for view in ("rgb", spectral_view):
                generate = args.phase == "formal" and intervention == "baseline"
                evaluations[intervention][task][view] = evaluate_domain(
                    bridge,
                    collator,
                    views[view],
                    device,
                    model_role=args.model_role,
                    intervention=intervention,
                    candidate=candidate,
                    comparison=comparison,
                    batch_size=args.batch_size,
                    generate=generate,
                    max_new_tokens=args.max_new_tokens,
                    seed=stable_seed(
                        args.seed,
                        protocol["dataset_id"],
                        args.phase,
                        intervention,
                        task,
                        view,
                    ),
                )

    expected_by_task = {
        task: args.limit_per_task or int(record["pair_count"])
        for task, record in protocol["tasks"][args.phase].items()
    }
    all_cells_complete = all(
        cell[view]["sample_count"] == expected_by_task[task]
        for intervention in evaluations.values()
        for task, cell in intervention.items()
        for view in ("rgb", spectral_view)
    )
    generation_cells = [
        cell[view]
        for name, intervention in evaluations.items()
        if name == "baseline"
        for cell in intervention.values()
        for view in ("rgb", spectral_view)
    ]
    engineering_checks = {
        "exact_m2_parent_load": parent_audit["exact_parent_load"],
        "candidate_exact_load": candidate_audit is None or candidate_audit["exact_load"],
        "all_parameters_frozen": sum(
            parameter.requires_grad for parameter in bridge.parameters()
        )
        == 0,
        "no_training_performed": True,
        "no_backward_performed": True,
        "no_optimizer_created": True,
        "no_task_rows_expanded": model_config.num_tasks == 6,
        "all_cells_complete": all_cells_complete,
        "all_metrics_finite": finite_nested(evaluations),
        "formal_generations_complete": args.phase != "formal"
        or all(
            cell["generation_sample_count"] == cell["sample_count"]
            for cell in generation_cells
        ),
        "formal_generations_nonempty": args.phase != "formal"
        or all(cell["nonempty_rate"] == 1.0 for cell in generation_cells),
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 frozen paired spectral diagnostic",
        "dataset_id": protocol["dataset_id"],
        "phase": args.phase,
        "model_role": args.model_role,
        "seed": args.seed,
        "smoke": args.limit_per_task is not None,
        "spectral_view": spectral_view,
        "task_definitions": protocol["tasks"][args.phase],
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
    (args.output_dir / "paired_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError("paired spectral model evaluation failed engineering checks")


if __name__ == "__main__":
    main()
