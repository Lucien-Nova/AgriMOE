#!/usr/bin/env python3
"""Evaluate one frozen R4 model exactly once on Independent-Holdout."""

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

from agrimoe.data import ConceptVocabulary
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig

try:
    from scripts.train_stage2_vlm_acceptance import UNIFIED_TASKS
    from scripts.train_stage3_moe_acceptance import audit_revision3_adapter_overlay
    from scripts.train_stage3_revision4_seed import (
        TaskHomogeneousBatchSampler,
        build_bridge,
        load_config,
    )
except ModuleNotFoundError:
    from train_stage2_vlm_acceptance import UNIFIED_TASKS
    from train_stage3_moe_acceptance import audit_revision3_adapter_overlay
    from train_stage3_revision4_seed import (
        TaskHomogeneousBatchSampler,
        build_bridge,
        load_config,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-role", choices=("B0", "R4"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path)
    parser.add_argument("--candidate-checkpoint-sha256")
    parser.add_argument("--calibration-freeze", type=Path, required=True)
    parser.add_argument("--calibration-freeze-sha256", required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint-sha256", required=True)
    parser.add_argument("--m2-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--m2-parent-sha256", required=True)
    parser.add_argument("--holdout-cache", type=Path, required=True)
    parser.add_argument("--holdout-cache-sha256", required=True)
    parser.add_argument("--manifest-lock", type=Path, required=True)
    parser.add_argument("--manifest-lock-sha256", required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--generation-samples", type=int, required=True)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    return parser.parse_args()


def load_candidate(
    bridge: torch.nn.Module,
    path: Path,
    expected_sha256: str,
    expected_seed: int,
    freeze: dict[str, Any],
) -> dict[str, Any]:
    """Load exactly the semantic tensors frozen after Calibration."""

    frozen = freeze["candidate_checkpoints"].get(str(expected_seed))
    if frozen is None or frozen["sha256"] != expected_sha256:
        raise ValueError("candidate is not authorized by the Calibration freeze")
    if sha256_file(path) != expected_sha256:
        raise ValueError("candidate checkpoint SHA-256 mismatch")
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("next_epoch") != 2:
        raise ValueError("R4 Holdout requires the frozen final two-epoch checkpoint")
    state = payload.get("trainable_model")
    trainable_names = {
        name for name, parameter in bridge.named_parameters() if parameter.requires_grad
    }
    if not isinstance(state, dict) or set(state) != trainable_names:
        raise ValueError("candidate semantic tensor set differs from the frozen model")
    if not all(bool(torch.isfinite(tensor).all()) for tensor in state.values()):
        raise ValueError("candidate checkpoint contains non-finite tensors")
    incompatible = bridge.load_state_dict(state, strict=False)
    if incompatible.unexpected_keys or set(state).intersection(incompatible.missing_keys):
        raise ValueError("candidate semantic tensors were not loaded exactly")
    return {
        "path": str(path.resolve()),
        "sha256": expected_sha256,
        "seed": expected_seed,
        "tensor_count": len(state),
        "parameter_count": sum(tensor.numel() for tensor in state.values()),
        "exact_load": True,
    }


def finite_metrics(metrics: dict[str, Any]) -> bool:
    values = [
        float(metrics[name])
        for name in (
            "loss",
            "exact_match",
            "token_f1",
            "rouge_l",
            "macro_dataset_task_token_f1",
            "macro_dataset_task_loss",
        )
    ]
    for task in metrics["dataset_task_metrics"].values():
        values.extend((float(task["token_f1"]), float(task["loss"])))
    return all(math.isfinite(value) for value in values)


def main() -> None:
    args = parse_args()
    if args.output_dir.exists():
        raise FileExistsError(f"refusing to repeat Holdout evaluation: {args.output_dir}")
    if args.model_role == "R4" and (
        args.candidate_checkpoint is None
        or not args.candidate_checkpoint_sha256
    ):
        raise ValueError("R4 Holdout evaluation requires its frozen checkpoint")
    if args.model_role == "B0" and (
        args.candidate_checkpoint is not None or args.candidate_checkpoint_sha256
    ):
        raise ValueError("B0 must not receive a candidate checkpoint")
    checked = (
        (args.calibration_freeze, args.calibration_freeze_sha256, "Calibration freeze"),
        (args.holdout_cache, args.holdout_cache_sha256, "Holdout cache"),
        (args.manifest_lock, args.manifest_lock_sha256, "manifest lock"),
        (
            args.stage2_trainable_checkpoint,
            args.stage2_checkpoint_sha256,
            "Stage 2 parent",
        ),
        (args.m2_parent_checkpoint, args.m2_parent_sha256, "M2 parent"),
    )
    for path, expected, label in checked:
        if sha256_file(path) != expected:
            raise ValueError(f"{label} SHA-256 mismatch")
    freeze = json.loads(args.calibration_freeze.read_text())
    if freeze.get("holdout_access_authorized") is not True:
        raise ValueError("Calibration freeze does not authorize Holdout")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("full R4 Holdout generation requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    document, model_config = load_config(args.model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    cache = load_private_mmap_cache(args.holdout_cache)
    holdout_samples = sorted(
        cache["holdout"],
        key=lambda sample: (
            sample.stage2.semantics.task_id,
            sample.stage2.sample_id,
        ),
    )
    if len(holdout_samples) != args.generation_samples:
        raise ValueError("Holdout evaluation must consume all frozen samples")
    bridge, transfer_audit, parent_audit = build_bridge(
        args, vocabulary, model_config, stage2_checkpoint, device
    )
    candidate_audit = None
    if args.model_role == "R4":
        candidate_audit = load_candidate(
            bridge,
            args.candidate_checkpoint,
            args.candidate_checkpoint_sha256,
            args.seed,
            freeze,
        )
    adapter = build_frozen_revision3_rgb_adapter(stage2_checkpoint, bottleneck_dim=128)
    collator = Revision3VisionLanguageCollator(vocabulary, adapter)
    adapter_audit = audit_revision3_adapter_overlay(
        holdout_samples[0], vocabulary, collator
    )
    loader = DataLoader(
        holdout_samples,
        batch_sampler=TaskHomogeneousBatchSampler(holdout_samples, args.batch_size),
        collate_fn=collator,
    )
    groups = [
        ("PlantExpertVQA", sample.stage2.semantics.task_id)
        for sample in holdout_samples
    ]
    trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.0)
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(args.output_dir),
            epochs=1,
            accumulation_steps=1,
            amp=True,
            generation_samples=args.generation_samples,
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config={
            "stage": "Stage 3 Revision 4 one-time Independent-Holdout",
            "model_role": args.model_role,
            "seed": args.seed,
            "candidate_config": document,
            "model_config_sha256": sha256_file(args.model_config),
            "stage2_transfer": transfer_audit,
            "m2_parent": parent_audit,
            "candidate_checkpoint": candidate_audit,
            "calibration_freeze_sha256": args.calibration_freeze_sha256,
            "holdout_cache_sha256": args.holdout_cache_sha256,
            "manifest_lock_sha256": args.manifest_lock_sha256,
            "rgb_adapter_audit": adapter_audit,
            "training_performed": False,
            "development_used": False,
            "retained_test_used": False,
            "sealed_test_used": False,
            "holdout_used": True,
            "holdout_evaluation_ordinal": 1,
        },
        evaluation_groups=groups,
    )
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("Holdout evaluation requires an installed M2 Router")
    if args.model_role == "B0":
        with controller.teacher_routing():
            metrics = trainer.evaluate(loader)
    else:
        metrics = trainer.evaluate(loader)

    expected_tasks = {
        f"PlantExpertVQA::task_{task_id}" for task_id in range(len(UNIFIED_TASKS))
    }
    checks = {
        "exact_m2_parent_load": parent_audit["exact_parent_load"],
        "candidate_exact_load": candidate_audit is None
        or candidate_audit["exact_load"],
        "no_training_performed": True,
        "holdout_count_matches": metrics["generation_sample_count"]
        == len(holdout_samples),
        "all_generations_nonempty": metrics["nonempty_rate"] == 1.0,
        "all_metrics_finite": finite_metrics(metrics),
        "all_tasks_present": set(metrics["dataset_task_metrics"]) == expected_tasks,
        "development_not_used": True,
        "retained_test_not_used": True,
        "sealed_test_not_used": True,
        "single_holdout_evaluation": True,
    }
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 one-time Independent-Holdout model result",
        "model_role": args.model_role,
        "seed": args.seed,
        "validation": metrics,
        "candidate_checkpoint": candidate_audit,
        "m2_parent": parent_audit,
        "calibration_freeze_sha256": args.calibration_freeze_sha256,
        "holdout_cache_sha256": args.holdout_cache_sha256,
        "manifest_lock_sha256": args.manifest_lock_sha256,
        "engineering_checks": checks,
        "passed": all(checks.values()),
    }
    (args.output_dir / "holdout_summary.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    if not summary["passed"]:
        raise RuntimeError("R4 Holdout model evaluation failed engineering checks")


if __name__ == "__main__":
    main()
