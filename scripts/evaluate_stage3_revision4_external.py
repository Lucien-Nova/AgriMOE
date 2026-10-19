#!/usr/bin/env python3
"""Evaluate one frozen B0 or R4 model on both authorized external datasets."""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import defaultdict
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
import torch
from rouge_score.rouge_scorer import RougeScorer
from torch.utils.data import DataLoader, Sampler

from agrimoe.data import ConceptVocabulary, VisionLanguageSample
from agrimoe.data.mmap_cache import load_private_mmap_cache
from agrimoe.data.stage4_cache import sha256_file
from agrimoe.models.language.revision3_transfer import (
    Revision3VisionLanguageCollator,
    build_frozen_revision3_rgb_adapter,
    load_revision3_checkpoint_state,
)
from agrimoe.trainers import VisionLanguageTrainer, VisionLanguageTrainerConfig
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


class ExternalGroupBatchSampler(Sampler[list[int]]):
    """Keep each batch inside one native external task in stable order."""

    def __init__(self, metadata: list[dict[str, Any]], batch_size: int) -> None:
        if batch_size <= 0:
            raise ValueError("external evaluation batch size must be positive")
        self.batch_size = batch_size
        grouped: dict[str, list[int]] = defaultdict(list)
        for index, record in enumerate(metadata):
            grouped[str(record["native_task"])].append(index)
        if not grouped:
            raise ValueError("external evaluation metadata is empty")
        self.groups = [grouped[key] for key in sorted(grouped)]
        self.ordered_indices = [index for group in self.groups for index in group]

    def __iter__(self) -> Iterator[list[int]]:
        for group in self.groups:
            for start in range(0, len(group), self.batch_size):
                yield group[start : start + self.batch_size]

    def __len__(self) -> int:
        return sum(
            math.ceil(len(group) / self.batch_size) for group in self.groups
        )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-role", choices=("B0", "R4"), required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--candidate-checkpoint", type=Path)
    parser.add_argument("--candidate-checkpoint-sha256")
    parser.add_argument("--calibration-freeze", type=Path, required=True)
    parser.add_argument("--calibration-freeze-sha256", required=True)
    parser.add_argument("--holdout-aggregate", type=Path, required=True)
    parser.add_argument("--holdout-aggregate-sha256", required=True)
    parser.add_argument("--qwen-model", type=Path, required=True)
    parser.add_argument("--concept-vocabulary", type=Path, required=True)
    parser.add_argument("--query-config", type=Path, required=True)
    parser.add_argument("--stage2-trainable-checkpoint", type=Path, required=True)
    parser.add_argument("--stage2-checkpoint-sha256", required=True)
    parser.add_argument("--m2-parent-checkpoint", type=Path, required=True)
    parser.add_argument("--m2-parent-sha256", required=True)
    parser.add_argument("--external-cache", type=Path, required=True)
    parser.add_argument("--external-cache-sha256", required=True)
    parser.add_argument("--manifest-lock", type=Path, required=True)
    parser.add_argument("--manifest-lock-sha256", required=True)
    parser.add_argument("--model-config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument(
        "--resume-completed-datasets",
        action="store_true",
        help="Recover complete dataset outputs and evaluate only missing datasets.",
    )
    return parser.parse_args()


def verify_external_authorization(args: argparse.Namespace) -> dict[str, Any]:
    """Require the immutable Holdout pass before any external model forward."""

    checked = (
        (args.calibration_freeze, args.calibration_freeze_sha256, "Calibration freeze"),
        (args.holdout_aggregate, args.holdout_aggregate_sha256, "Holdout aggregate"),
        (args.external_cache, args.external_cache_sha256, "external cache"),
        (args.manifest_lock, args.manifest_lock_sha256, "external manifest lock"),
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
    holdout = json.loads(args.holdout_aggregate.read_text())
    if (
        holdout.get("decision") != "INTERNAL_PASS"
        or holdout.get("external_gate_authorized") is not True
    ):
        raise ValueError("Holdout does not authorize the external semantic gate")
    return json.loads(args.calibration_freeze.read_text())


def summarize_native_metrics(
    records: list[dict[str, Any]], metadata: list[dict[str, Any]]
) -> dict[str, Any]:
    """Compute reporting metrics by native task without changing the gate metric."""

    if len(records) != len(metadata):
        raise ValueError("generation and native-task metadata counts differ")
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    buckets: dict[str, dict[str, list[float]]] = defaultdict(
        lambda: {"token_f1": [], "exact_match": [], "rouge_l": []}
    )
    for record, meta in zip(records, metadata):
        prediction = record["prediction"]
        reference = record["reference"]
        task = str(meta["native_task"])
        buckets[task]["token_f1"].append(answer_token_f1(prediction, reference))
        buckets[task]["exact_match"].append(
            normalized_exact_match(prediction, reference)
        )
        buckets[task]["rouge_l"].append(
            scorer.score(reference, prediction)["rougeL"].fmeasure
        )
        # Enrich raw predictions so every metric can be recomputed offline.
        record.update(meta)
    task_metrics = {
        task: {
            metric: sum(values) / len(values)
            for metric, values in metric_values.items()
        }
        | {"sample_count": len(metric_values["token_f1"])}
        for task, metric_values in sorted(buckets.items())
    }
    return {
        "native_task_metrics": task_metrics,
        "macro_native_task_token_f1": sum(
            values["token_f1"] for values in task_metrics.values()
        )
        / len(task_metrics),
        "macro_native_task_exact_match": sum(
            values["exact_match"] for values in task_metrics.values()
        )
        / len(task_metrics),
        "macro_native_task_rouge_l": sum(
            values["rouge_l"] for values in task_metrics.values()
        )
        / len(task_metrics),
    }


def finite_validation(validation: dict[str, Any]) -> bool:
    values = [
        validation["loss"],
        validation["exact_match"],
        validation["token_f1"],
        validation["rouge_l"],
        validation["macro_dataset_task_token_f1"],
        validation["macro_dataset_task_loss"],
        validation["macro_native_task_token_f1"],
        validation["macro_native_task_exact_match"],
        validation["macro_native_task_rouge_l"],
    ]
    for task in validation["native_task_metrics"].values():
        values.extend((task["token_f1"], task["exact_match"], task["rouge_l"]))
    # Routing reports contain both scalar statistics and an expert-load vector.
    # Recursively flatten numeric values instead of coercing the vector itself.
    stack = list(validation["routing"].values())
    while stack:
        value = stack.pop()
        if isinstance(value, (list, tuple)):
            stack.extend(value)
        elif isinstance(value, (int, float)):
            values.append(value)
    return all(
        math.isfinite(float(value)) for value in values if value is not None
    )


def recover_completed_dataset(
    *,
    dataset: str,
    metadata: list[dict[str, Any]],
    output_dir: Path,
) -> tuple[dict[str, Any], dict[str, str]]:
    """Recover reporting metrics after a completed forward-only evaluation.

    The original failure happened after generation and router traces were atomically
    written. Recovery therefore recomputes text metrics from immutable predictions and
    never invokes the model again. Loss is deliberately marked unavailable because it
    was not persisted by the trainer before the reporting exception.
    """

    sampler = ExternalGroupBatchSampler(metadata, batch_size=1)
    ordered_metadata = [metadata[index] for index in sampler.ordered_indices]
    generation_path = output_dir / "generation_samples.json"
    routing_path = output_dir / "routing_evaluation.json"
    trace_path = output_dir / "router_trace.pt"
    run_config_path = output_dir / "run_config.json"
    required = (generation_path, routing_path, trace_path, run_config_path)
    if any(not path.is_file() for path in required):
        raise ValueError(f"{dataset} cannot be recovered from incomplete evidence")
    generations = json.loads(generation_path.read_text())
    if len(generations) != len(ordered_metadata):
        raise ValueError(f"{dataset} recovered generation count mismatch")
    native = summarize_native_metrics(generations, ordered_metadata)
    exact = [
        normalized_exact_match(record["prediction"], record["reference"])
        for record in generations
    ]
    token_f1 = [
        answer_token_f1(record["prediction"], record["reference"])
        for record in generations
    ]
    scorer = RougeScorer(["rougeL"], use_stemmer=True)
    rouge = [
        scorer.score(record["reference"], record["prediction"])["rougeL"].fmeasure
        for record in generations
    ]
    routing = json.loads(routing_path.read_text())
    task_ids = {
        task: next(
            record["r4_task_id"]
            for record in ordered_metadata
            if record["native_task"] == task
        )
        for task in native["native_task_metrics"]
    }
    task_metrics = {
        f"{dataset}/{task}::task_{task_ids[task]}": {
            "token_f1": values["token_f1"],
            "loss": None,
            "sample_count": values["sample_count"],
        }
        for task, values in native["native_task_metrics"].items()
    }
    metrics = {
        "loss": None,
        "exact_match": sum(exact) / len(exact),
        "token_f1": sum(token_f1) / len(token_f1),
        "rouge_l": sum(rouge) / len(rouge),
        "nonempty_rate": sum(
            has_alphanumeric_text(record["prediction"]) for record in generations
        )
        / len(generations),
        "generation_sample_count": len(generations),
        "dataset_task_metrics": task_metrics,
        "macro_dataset_task_token_f1": native["macro_native_task_token_f1"],
        "macro_dataset_task_loss": None,
        "routing": routing,
        **native,
    }
    checks = {
        "generation_count_matches": len(generations) == len(metadata),
        "all_generations_nonempty": metrics["nonempty_rate"] == 1.0,
        "all_available_metrics_finite": finite_validation(metrics),
        "all_native_tasks_present": len(metrics["native_task_metrics"])
        == (4 if dataset == "EarthVQA" else 1),
        "model_forward_not_repeated": True,
        "loss_unavailable_but_not_a_gate_metric": True,
        "training_not_performed": True,
        "retained_or_sealed_test_not_used": True,
    }
    generation_path.write_text(json.dumps(generations, indent=2) + "\n")
    result = {
        "dataset": dataset,
        "validation": metrics,
        "recovered_after_reporting_exception": True,
        "checks": checks,
        "passed": all(checks.values()),
    }
    evidence = {
        str(path.resolve()): sha256_file(path) for path in required
    }
    return result, evidence


def evaluate_dataset(
    *,
    dataset: str,
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
    bridge: torch.nn.Module,
    collator: Any,
    device: torch.device,
    args: argparse.Namespace,
    common_run: dict[str, Any],
) -> tuple[dict[str, Any], dict[str, str]]:
    sampler = ExternalGroupBatchSampler(metadata, args.batch_size)
    ordered_metadata = [metadata[index] for index in sampler.ordered_indices]
    loader = DataLoader(samples, batch_sampler=sampler, collate_fn=collator)
    groups = [
        (f"{dataset}/{record['native_task']}", int(record["r4_task_id"]))
        for record in ordered_metadata
    ]
    output_dir = args.output_dir / dataset
    trainable = [parameter for parameter in bridge.parameters() if parameter.requires_grad]
    optimizer = torch.optim.SGD(trainable, lr=0.0)
    trainer = VisionLanguageTrainer(
        bridge,
        optimizer,
        VisionLanguageTrainerConfig(
            output_dir=str(output_dir),
            epochs=1,
            accumulation_steps=1,
            amp=True,
            generation_samples=len(samples),
            max_new_tokens=args.max_new_tokens,
            evaluate_each_epoch=False,
            evaluate_final=True,
        ),
        device,
        run_config={
            **common_run,
            "dataset": dataset,
            "external_evaluation_ordinal": 1,
            "external_sample_count": len(samples),
        },
        evaluation_groups=groups,
    )
    metrics = trainer.evaluate(loader)
    generation_path = output_dir / "generation_samples.json"
    generations = json.loads(generation_path.read_text())
    metrics.update(summarize_native_metrics(generations, ordered_metadata))
    generation_path.write_text(json.dumps(generations, indent=2) + "\n")
    epoch_path = output_dir / "generation_samples_epoch_000.json"
    epoch_path.write_text(json.dumps(generations, indent=2) + "\n")
    checks = {
        "generation_count_matches": metrics["generation_sample_count"] == len(samples),
        "all_generations_nonempty": metrics["nonempty_rate"] == 1.0
        and all(has_alphanumeric_text(record["prediction"]) for record in generations),
        "all_metrics_finite": finite_validation(metrics),
        "all_native_tasks_present": len(metrics["native_task_metrics"])
        == (4 if dataset == "EarthVQA" else 1),
        "single_external_evaluation": True,
        "training_not_performed": True,
        "retained_or_sealed_test_not_used": True,
    }
    result = {
        "dataset": dataset,
        "validation": metrics,
        "checks": checks,
        "passed": all(checks.values()),
    }
    evidence = {
        str(path.resolve()): sha256_file(path)
        for path in (
            generation_path,
            output_dir / "run_config.json",
            output_dir / "routing_evaluation.json",
            output_dir / "router_trace.pt",
        )
    }
    return result, evidence


def main() -> None:
    args = parse_args()
    if args.output_dir.exists() and not args.resume_completed_datasets:
        raise FileExistsError(f"refusing to repeat external evaluation: {args.output_dir}")
    if (args.output_dir / "external_summary.json").exists():
        raise FileExistsError("external model summary already exists")
    if args.model_role == "R4" and (
        args.candidate_checkpoint is None
        or not args.candidate_checkpoint_sha256
    ):
        raise ValueError("R4 external evaluation requires its frozen checkpoint")
    if args.model_role == "B0" and (
        args.candidate_checkpoint is not None or args.candidate_checkpoint_sha256
    ):
        raise ValueError("B0 must not receive a candidate checkpoint")
    freeze = verify_external_authorization(args)

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("full R4 external generation requires CUDA")
    vocabulary = ConceptVocabulary.load(args.concept_vocabulary)
    document, model_config = load_config(args.model_config, vocabulary.size)
    stage2_checkpoint = load_revision3_checkpoint_state(
        args.stage2_trainable_checkpoint,
        expected_sha256=args.stage2_checkpoint_sha256,
    )
    cache = load_private_mmap_cache(args.external_cache)
    if cache["provenance"]["manifest_lock"]["sha256"] != args.manifest_lock_sha256:
        raise ValueError("external cache was built from a different manifest lock")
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
    first_sample = cache["datasets"]["EarthVQA"][0]
    adapter_audit = audit_revision3_adapter_overlay(first_sample, vocabulary, collator)
    common_run = {
        "stage": "Stage 3 Revision 4 external semantic generalization gate",
        "model_role": args.model_role,
        "seed": args.seed,
        "candidate_config": document,
        "model_config_sha256": sha256_file(args.model_config),
        "stage2_transfer": transfer_audit,
        "m2_parent": parent_audit,
        "candidate_checkpoint": candidate_audit,
        "holdout_aggregate_sha256": args.holdout_aggregate_sha256,
        "external_cache_sha256": args.external_cache_sha256,
        "manifest_lock_sha256": args.manifest_lock_sha256,
        "rgb_adapter_audit": adapter_audit,
        "training_performed": False,
        "development_used": False,
        "retained_test_used": False,
        "sealed_test_used": False,
        "holdout_used_for_tuning": False,
        "post_forward_recovery_enabled": args.resume_completed_datasets,
    }
    results = {}
    evidence = {}
    controller = bridge.moe_controller
    if controller is None:
        raise RuntimeError("external evaluation requires the installed M2 Router")
    context = controller.teacher_routing() if args.model_role == "B0" else torch.no_grad()
    with context:
        for dataset in ("EarthVQA", "AgroInstruct"):
            dataset_output = args.output_dir / dataset
            generation_path = dataset_output / "generation_samples.json"
            if generation_path.is_file():
                if not args.resume_completed_datasets:
                    raise FileExistsError(f"refusing to repeat {dataset} evaluation")
                result, dataset_evidence = recover_completed_dataset(
                    dataset=dataset,
                    metadata=cache["metadata"][dataset],
                    output_dir=dataset_output,
                )
            else:
                result, dataset_evidence = evaluate_dataset(
                    dataset=dataset,
                    samples=cache["datasets"][dataset],
                    metadata=cache["metadata"][dataset],
                    bridge=bridge,
                    collator=collator,
                    device=device,
                    args=args,
                    common_run=common_run,
                )
            results[dataset] = result
            evidence.update(dataset_evidence)
    summary = {
        "format_version": 1,
        "stage": "Stage 3 Revision 4 external semantic model result",
        "model_role": args.model_role,
        "seed": args.seed,
        "datasets": results,
        "candidate_checkpoint": candidate_audit,
        "m2_parent": parent_audit,
        "holdout_aggregate_sha256": args.holdout_aggregate_sha256,
        "external_cache_sha256": args.external_cache_sha256,
        "manifest_lock_sha256": args.manifest_lock_sha256,
        "training_performed": False,
        "retained_or_sealed_test_forward_count": 0,
        "passed": all(result["passed"] for result in results.values()),
        "evidence": evidence,
    }
    summary_path = args.output_dir / "external_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    if not summary["passed"]:
        raise RuntimeError("R4 external model evaluation failed engineering checks")


if __name__ == "__main__":
    main()
