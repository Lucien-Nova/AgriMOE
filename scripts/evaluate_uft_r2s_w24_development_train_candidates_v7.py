#!/usr/bin/env python3
"""Evaluate Train-only candidate decoding on eligible W24 Development groups."""

from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from torch.utils.data import DataLoader

from agrimoe.data import ConceptVocabulary, VisionLanguageCollator, VisionLanguageSample
from agrimoe.data.stage4_cache import (
    atomic_torch_save,
    atomic_write_json,
    sha256_file,
)
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts import audit_uft_r2s_w24_train_only_candidates_v7 as candidate_audit_v7
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v5 as answer_v5
from scripts import evaluate_uft_r2s_w24_development_choice_v6 as choice_v6
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1

EXPECTED_STATUS = "W24_V7_DEVELOPMENT_TRAIN_CANDIDATE_PREREGISTERED"
EXPECTED_RESULT_STATUS = "W24_V7_DEVELOPMENT_TRAIN_CANDIDATE_COMPLETED"
PRIMARY_LABEL = "train_conditional_v7"
METHOD_LABELS = (
    PRIMARY_LABEL,
    "train_prior_025_v7",
    "train_prior_050_v7",
    "train_majority_v7",
)
BASELINE_LABEL = "v6_choice_composite"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def validate_candidate_audit(result: dict[str, Any]) -> None:
    if (
        result.get("format_version") != 1
        or result.get("status") != candidate_audit_v7.EXPECTED_RESULT_STATUS
        or result.get("audit_passed") is not True
    ):
        raise ValueError("v7 candidate manifest has the wrong identity")
    policy = result.get("policy_audit", {})
    if (
        policy.get("candidate_construction_partition") != "train"
        or policy.get("development_usage") != "coverage_audit_only"
        or policy.get("parameter_updates") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("formal_test_forwards") != 0
    ):
        raise ValueError("v7 candidate manifest crossed its split/Test boundary")
    split = result.get("candidate_audit", {}).get("split_audit", {})
    if (
        split.get("sample_id_overlap_count") != 0
        or split.get("candidate_construction_partition") != "train"
    ):
        raise ValueError("v7 candidate manifest failed split isolation")


def eligible_candidate_groups(result: dict[str, Any]) -> dict[str, dict[str, Any]]:
    validate_candidate_audit(result)
    eligible = {}
    for group in result["candidate_audit"]["groups"]:
        if not group["eligible_for_candidate_decoding"]:
            continue
        if (
            group["development_coverage"] != 1.0
            or group["development_missing_reference_hashes"]
        ):
            raise ValueError("eligible candidate group lacks complete Train coverage")
        candidates = group["train_candidates"]
        if not candidates or len(candidates) != int(group["train_candidate_count"]):
            raise ValueError("eligible candidate group has an invalid Train manifest")
        key = str(group["key"])
        if key in eligible:
            raise ValueError(f"duplicate eligible candidate group: {key}")
        eligible[key] = group
    if not eligible:
        raise ValueError("candidate manifest has no eligible Development groups")
    return eligible


def validate_v6_choice_result(result: dict[str, Any]) -> None:
    if (
        result.get("format_version") != 1
        or result.get("status") != choice_v6.EXPECTED_RESULT_STATUS
        or int(result.get("sample_count", -1)) != 12
        or result.get("choice_gate_passed") is not True
    ):
        raise ValueError("v7 has the wrong frozen v6 choice result")
    policy = result.get("policy_audit", {})
    if (
        policy.get("partition") != "development"
        or policy.get("parameter_updates") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("formal_test_forwards") != 0
    ):
        raise ValueError("frozen v6 choice result crossed its Test/update boundary")
    rows = result.get("predictions", {}).get("constrained_first_token_v6", [])
    if len(rows) != 12 or any(row.get("answer_mode") != "choice" for row in rows):
        raise ValueError("frozen v6 choice result lacks constrained rows")


def load_protocol(
    args: argparse.Namespace,
) -> tuple[
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
    dict[str, Any],
]:
    protocol_path = args.protocol.resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("W24 v7 Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W24 v7 Development decoding")
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or boundary.get("candidate_manifest_source") != "train_only_frozen_audit"
        or boundary.get("test_forwards") != 0
        or boundary.get("parameter_updates") != 0
        or boundary.get("parameter_or_prompt_selection_from_test") is not False
    ):
        raise ValueError("v7 Development decoding has an invalid Test/update boundary")

    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("v7 Development output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite v7 Development result: {args.output}")
    progress_path = v1.resolve_workspace_path(protocol["execution"]["progress"])
    expected_progress = args.output.parent / f"{args.output.stem}.{PRIMARY_LABEL}.progress.pt"
    if progress_path.resolve() != expected_progress.resolve():
        raise ValueError("v7 Development progress path differs from its fixed filename")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "shared_artifacts": {},
        "implementation": {},
        "training_inputs": {},
        "progress_path": str(progress_path),
    }
    for name, specification in protocol["shared_artifacts"].items():
        audit["shared_artifacts"][name] = answer_v4._verify(specification, name)
    for relative, expected_sha in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected_sha:
            raise ValueError(f"v7 Development implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    training_protocol = json.loads(
        Path(audit["shared_artifacts"]["training_protocol"]["path"]).read_text()
    )
    if training_protocol.get("status") != answer_v5.EXPECTED_TRAINING_STATUS:
        raise ValueError("v7 Development decoding has the wrong training protocol")
    v1.validate_non_test_boundary(training_protocol)
    audit["training_inputs"] = {
        name: answer_v4._verify(specification, f"training_input.{name}")
        for name, specification in training_protocol["training_inputs"].items()
    }
    training_result = json.loads(
        Path(audit["shared_artifacts"]["training_result"]["path"]).read_text()
    )
    answer_v5.validate_training_result(
        training_result, audit["shared_artifacts"]["checkpoint"]
    )
    v5_result = json.loads(
        Path(audit["shared_artifacts"]["v5_result"]["path"]).read_text()
    )
    choice_v6.validate_frozen_v5_result(v5_result)
    v6_choice = json.loads(
        Path(audit["shared_artifacts"]["v6_choice_result"]["path"]).read_text()
    )
    validate_v6_choice_result(v6_choice)
    candidate_result = json.loads(
        Path(audit["shared_artifacts"]["candidate_audit"]["path"]).read_text()
    )
    validate_candidate_audit(candidate_result)
    return (
        protocol,
        audit,
        training_protocol,
        training_result,
        v5_result,
        {"choice": v6_choice, "candidates": candidate_result},
    )


def group_key(dataset: str, task_id: int, answer_mode: str) -> str:
    return f"{dataset}::{int(task_id)}::{answer_mode}"


def prior_adjusted_scores(
    scores: Sequence[float],
    counts: Sequence[int],
    *,
    weight: float,
    smoothing: float = 1.0,
) -> list[float]:
    if len(scores) != len(counts) or not scores:
        raise ValueError("prior adjustment requires aligned non-empty scores and counts")
    if weight < 0 or smoothing <= 0 or any(int(count) < 0 for count in counts):
        raise ValueError("prior adjustment parameters are invalid")
    denominator = sum(int(count) for count in counts) + smoothing * len(counts)
    return [
        float(score)
        + weight * math.log((int(count) + smoothing) / denominator)
        for score, count in zip(scores, counts)
    ]


def compose_rows(
    base_rows: Sequence[dict[str, Any]],
    replacement_sets: Sequence[Sequence[dict[str, Any]]],
) -> list[dict[str, Any]]:
    replacements: dict[str, str] = {}
    for selected in replacement_sets:
        for row in selected:
            sample_id = str(row["sample_id"])
            if sample_id in replacements:
                raise ValueError(f"duplicate composite replacement: {sample_id}")
            replacements[sample_id] = str(row["prediction"])
    base_ids = {str(row["sample_id"]) for row in base_rows}
    if not set(replacements) <= base_ids:
        raise ValueError("composite replacement is absent from the frozen base")
    return [
        {**row, "prediction": replacements.get(str(row["sample_id"]), row["prediction"])}
        for row in base_rows
    ]


def progress_identity(
    *,
    protocol_sha256: str,
    checkpoint_sha256: str,
    candidate_audit_sha256: str,
    sequence_rows: Sequence[str],
    batch_size: int,
) -> dict[str, Any]:
    return {
        "protocol_sha256": protocol_sha256,
        "checkpoint_sha256": checkpoint_sha256,
        "candidate_audit_sha256": candidate_audit_sha256,
        "partition": "development",
        "sample_count": len(sequence_rows),
        "sequence_sha256": hashlib.sha256("\n".join(sequence_rows).encode()).hexdigest(),
        "batch_size": int(batch_size),
    }


def validate_progress_state(state: dict[str, Any], identity: dict[str, Any]) -> None:
    if state.get("format_version") != 1 or state.get("identity") != identity:
        raise ValueError("v7 candidate evaluation resume identity mismatch")
    next_index = int(state.get("next_sequence_index", -1))
    if not 0 <= next_index <= int(identity["sample_count"]):
        raise ValueError("v7 candidate evaluation next index is invalid")
    if len(state.get("rows", {})) != next_index:
        raise ValueError("v7 candidate evaluation progress rows are misaligned")


def empty_progress_state(identity: dict[str, Any]) -> dict[str, Any]:
    return {
        "format_version": 1,
        "identity": identity,
        "next_sequence_index": 0,
        "processed_batch_count": 0,
        "resume_count": 0,
        "rows": {},
    }


def decision_checks(
    protocol: dict[str, Any],
    metrics: dict[str, Any],
    comparisons: dict[str, Any],
    primary_candidate_rows: Sequence[dict[str, Any]],
    inherited_v5_checks: dict[str, bool],
) -> dict[str, bool]:
    primary = metrics[PRIMARY_LABEL]["primary"]
    modes = primary["answer_mode"]
    decision = protocol["decision"]
    comparison = comparisons[f"{PRIMARY_LABEL}_vs_full_semantic_v4"]
    inherited_names = (
        "structured_v5_generation_noninferior",
        "structured_v5_language_loss_not_above_v4",
        "structured_v5_minimum_expert_load",
        "structured_v5_maximum_expert_load",
        "structured_v5_load_cv",
        "structured_v5_normalized_entropy",
        "structured_v5_task_mi",
        "structured_v5_router_frozen_and_deterministic",
    )
    return {
        "all_candidate_rows_use_train_manifest_values": all(
            row["prediction"] in row["train_candidates"]
            for row in primary_candidate_rows
        ),
        "primary_above_frozen_floor": primary["macro_dataset_task"]
        >= float(decision["minimum_macro_dataset_task_primary"]),
        "primary_bootstrap_superior_to_v4": comparison[
            "paired_macro_dataset_task_bootstrap"
        ]["ci95_lower"]
        >= float(decision["minimum_bootstrap_ci95_lower_vs_v4"]),
        "choice_floor": modes["choice"] >= float(decision["minimum_choice_primary"]),
        "numeric_floor": modes["numeric"] >= float(decision["minimum_numeric_primary"]),
        "numeric_range_floor": modes["numeric_range"]
        >= float(decision["minimum_numeric_range_primary"]),
        "short_floor": modes["short"] >= float(decision["minimum_short_primary"]),
        "inherited_generation_loss_and_router_gates": all(
            inherited_v5_checks.get(name) is True for name in inherited_names
        ),
        "test_and_parameter_selection_boundary_preserved": True,
    }


@torch.no_grad()
def resumable_candidate_evaluate(
    model: torch.nn.Module,
    samples: list[VisionLanguageSample],
    metadata: list[dict[str, Any]],
    contracts: list[common.AnswerContract],
    vocabulary: ConceptVocabulary,
    groups: dict[str, dict[str, Any]],
    device: torch.device,
    batch_size: int,
    *,
    progress_path: Path,
    identity: dict[str, Any],
    checkpoint_interval_batches: int,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, Any]]:
    positions_by_group: dict[str, list[int]] = defaultdict(list)
    for position, (contract, item) in enumerate(zip(contracts, metadata)):
        key = group_key(str(item["dataset"]), int(item["task_id"]), contract.answer_mode)
        if key in groups:
            positions_by_group[key].append(position)
    segments = [(key, positions_by_group[key]) for key in sorted(groups)]
    sequence = [position for _, positions in segments for position in positions]
    if len(sequence) != int(identity["sample_count"]):
        raise ValueError("v7 eligible Development sequence changed")

    if progress_path.exists():
        state = torch.load(progress_path, map_location="cpu", weights_only=False)
        validate_progress_state(state, identity)
        state["resume_count"] = int(state.get("resume_count", 0)) + 1
    else:
        state = empty_progress_state(identity)

    model.eval()
    segment_start = 0
    for key, positions in segments:
        segment_end = segment_start + len(positions)
        next_index = int(state["next_sequence_index"])
        if next_index >= segment_end:
            segment_start = segment_end
            continue
        local_start = max(0, next_index - segment_start)
        selected_positions = positions[local_start:]
        group = groups[key]
        candidate_entries = group["train_candidates"]
        candidates = tuple(str(entry["answer"]) for entry in candidate_entries)
        counts = tuple(int(entry["count"]) for entry in candidate_entries)
        formal_prompts = [
            build_formal_prompt(
                contracts[position].question,
                answer_mode=contracts[position].answer_mode,
                options=contracts[position].options,
                valid_letters=contracts[position].valid_letters,
            )
            for position in selected_positions
        ]
        prompted = [
            VisionLanguageSample(samples[position].stage2, prompt.user, samples[position].answer)
            for position, prompt in zip(selected_positions, formal_prompts)
        ]
        loader = DataLoader(
            prompted,
            batch_size=batch_size,
            shuffle=False,
            num_workers=0,
            collate_fn=VisionLanguageCollator(vocabulary),
        )
        offset = 0
        for batch in loader:
            batch_positions = selected_positions[offset : offset + len(batch.answers)]
            batch_prompts = formal_prompts[offset : offset + len(batch.answers)]
            offset += len(batch.answers)
            batch = batch.to(device)
            batch_candidates = tuple(candidates for _ in batch_positions)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                score_rows = model.score_candidate_answers(batch, batch_candidates)
            for position, prompt, scores in zip(batch_positions, batch_prompts, score_rows):
                contract = contracts[position]
                item = metadata[position]
                base = {
                    "sample_id": samples[position].stage2.sample_id,
                    "dataset": str(item["dataset"]),
                    "task_category": contract.task_category,
                    "task_id": int(item["task_id"]),
                    "answer_mode": contract.answer_mode,
                    "reference": samples[position].answer,
                    "options": list(contract.options),
                    "valid_letters": list(contract.valid_letters),
                    "prompt_sha256": hashlib.sha256(prompt.user.encode()).hexdigest(),
                    "max_new_tokens": prompt.max_new_tokens,
                    "candidate_group": key,
                    "train_candidates": list(candidates),
                }
                prior_025 = prior_adjusted_scores(scores, counts, weight=0.25)
                prior_050 = prior_adjusted_scores(scores, counts, weight=0.50)
                predictions = {
                    PRIMARY_LABEL: choice_v6.select_candidate(candidates, scores),
                    "train_prior_025_v7": choice_v6.select_candidate(
                        candidates, prior_025
                    ),
                    "train_prior_050_v7": choice_v6.select_candidate(
                        candidates, prior_050
                    ),
                    "train_majority_v7": candidates[
                        max(range(len(counts)), key=lambda index: counts[index])
                    ],
                }
                sequence_index = int(state["next_sequence_index"])
                state["rows"][str(sequence_index)] = {
                    "position": position,
                    "methods": {
                        label: {
                            **base,
                            "prediction": predictions[label],
                            "candidate_scores": [float(value) for value in scores],
                        }
                        for label in METHOD_LABELS
                    },
                }
                state["next_sequence_index"] = sequence_index + 1
            state["processed_batch_count"] = int(state["processed_batch_count"]) + 1
            checkpoint_due = (
                int(state["processed_batch_count"]) % checkpoint_interval_batches == 0
                or int(state["next_sequence_index"]) == len(sequence)
            )
            if checkpoint_due:
                atomic_torch_save(progress_path, state)
                print(
                    f"W24-v7-candidates samples={state['next_sequence_index']}/"
                    f"{len(sequence)} batches={state['processed_batch_count']}",
                    flush=True,
                )
        if offset != len(selected_positions):
            raise RuntimeError(f"v7 candidate evaluation lost group {key}")
        segment_start = segment_end

    validate_progress_state(state, identity)
    by_position = {
        int(entry["position"]): entry["methods"] for entry in state["rows"].values()
    }
    ordered_positions = sorted(sequence)
    rows = {
        label: [by_position[position][label] for position in ordered_positions]
        for label in METHOD_LABELS
    }
    return rows, {
        "path": str(progress_path.resolve()),
        "sha256": sha256_file(progress_path),
        "processed_sample_count": len(sequence),
        "processed_batch_count": int(state["processed_batch_count"]),
        "resume_count": int(state["resume_count"]),
        "identity": identity,
    }


def main() -> None:
    args = parse_args()
    (
        protocol,
        audit,
        training_protocol,
        training_result,
        v5_result,
        frozen,
    ) = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral_audit = common.verify_spectral_sources(
        Path(audit["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(
        training_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples,
        metadata,
        Path(audit["shared_artifacts"]["resolved_index"]["path"]),
    )
    source_audit["spectral"] = spectral_audit
    groups = eligible_candidate_groups(frozen["candidates"])
    positions = [
        position
        for position, (contract, item) in enumerate(zip(contracts, metadata))
        if group_key(str(item["dataset"]), int(item["task_id"]), contract.answer_mode)
        in groups
    ]
    expected_count = int(protocol["evaluation"]["sample_count"])
    if len(positions) != expected_count:
        raise ValueError("v7 eligible Development sample count changed")
    sequence_rows = []
    for key in sorted(groups):
        for position in positions:
            contract = contracts[position]
            item = metadata[position]
            if group_key(str(item["dataset"]), int(item["task_id"]), contract.answer_mode) != key:
                continue
            prompt = build_formal_prompt(
                contract.question,
                answer_mode=contract.answer_mode,
                options=contract.options,
                valid_letters=contract.valid_letters,
            )
            candidates = [entry["answer"] for entry in groups[key]["train_candidates"]]
            sequence_rows.append(
                "\t".join(
                    (
                        samples[position].stage2.sample_id,
                        key,
                        hashlib.sha256(prompt.user.encode()).hexdigest(),
                        hashlib.sha256("\n".join(candidates).encode()).hexdigest(),
                    )
                )
            )
    identity = progress_identity(
        protocol_sha256=audit["protocol"]["sha256"],
        checkpoint_sha256=audit["shared_artifacts"]["checkpoint"]["sha256"],
        candidate_audit_sha256=audit["shared_artifacts"]["candidate_audit"]["sha256"],
        sequence_rows=sequence_rows,
        batch_size=int(protocol["execution"]["batch_size"]),
    )
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            training_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    device = torch.device("cuda")
    model, model_audit = answer_v4.build_candidate(training_protocol, device)
    checkpoint_audit = tri.load_frozen_checkpoint(
        model,
        label="structured_v5",
        checkpoint_path=Path(audit["shared_artifacts"]["checkpoint"]["path"]),
        checkpoint_sha256=audit["shared_artifacts"]["checkpoint"]["sha256"],
        training_protocol_sha256=audit["shared_artifacts"]["training_protocol"][
            "sha256"
        ],
        training_protocol=training_protocol,
    )
    semantic_audit = answer_v4.enable_frozen_full_semantics(model)
    candidate_rows, progress_audit = resumable_candidate_evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        groups,
        device,
        int(protocol["execution"]["batch_size"]),
        progress_path=Path(audit["progress_path"]),
        identity=identity,
        checkpoint_interval_batches=int(
            protocol["execution"]["checkpoint_interval_batches"]
        ),
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    frozen_candidate_rows = [
        v5_result["predictions"]["structured_v5"][position]
        for position in sorted(positions)
    ]
    tri.assert_aligned_rows(
        {"structured_v5": frozen_candidate_rows, **candidate_rows}
    )
    choice_rows = frozen["choice"]["predictions"]["constrained_first_token_v6"]
    v5_rows = v5_result["predictions"]["structured_v5"]
    composite_rows = {
        BASELINE_LABEL: compose_rows(v5_rows, (choice_rows,)),
        **{
            label: compose_rows(v5_rows, (choice_rows, candidate_rows[label]))
            for label in METHOD_LABELS
        },
    }
    full_rows = {
        "full_semantic_v4": v5_result["predictions"]["full_semantic_v4"],
        "structured_v5": v5_rows,
        **composite_rows,
    }
    metrics = {label: common.grouped_metrics(rows) for label, rows in full_rows.items()}
    candidate_metrics = {
        label: common.grouped_metrics(rows) for label, rows in candidate_rows.items()
    }
    repeats = int(protocol["decision"]["bootstrap_repeats"])
    bootstrap_seed = int(protocol["decision"]["bootstrap_seed"])
    comparisons = {
        f"{label}_vs_full_semantic_v4": common.paired_primary_comparison(
            metrics[label],
            metrics["full_semantic_v4"],
            repeats=repeats,
            seed=bootstrap_seed,
        )
        for label in METHOD_LABELS
    }
    comparisons.update(
        {
            f"{label}_vs_{BASELINE_LABEL}": common.paired_primary_comparison(
                metrics[label],
                metrics[BASELINE_LABEL],
                repeats=repeats,
                seed=bootstrap_seed,
            )
            for label in METHOD_LABELS
        }
    )
    checks = decision_checks(
        protocol,
        metrics,
        comparisons,
        candidate_rows[PRIMARY_LABEL],
        v5_result["decision_checks"],
    )
    report = {
        "format_version": 1,
        "scope": "W24 v7 Train-only candidate decoding on eligible Development groups",
        "status": EXPECTED_RESULT_STATUS,
        "structured_gate_passed": all(checks.values()),
        "sample_count": len(positions),
        "group_count": len(groups),
        "group_sample_counts": dict(
            sorted(Counter(row["candidate_group"] for row in candidate_rows[PRIMARY_LABEL]).items())
        ),
        "audit": audit,
        "source_audit": source_audit,
        "development_loader_audit": loader_audit,
        "model_audit": model_audit,
        "checkpoint_audit": checkpoint_audit,
        "semantic_inference_audit": semantic_audit,
        "evaluation_progress_audit": progress_audit,
        "training_result_sha256": audit["shared_artifacts"]["training_result"]["sha256"],
        "candidate_audit_sha256": audit["shared_artifacts"]["candidate_audit"]["sha256"],
        "v5_result_sha256": audit["shared_artifacts"]["v5_result"]["sha256"],
        "v6_choice_result_sha256": audit["shared_artifacts"]["v6_choice_result"]["sha256"],
        "metrics": metrics,
        "candidate_subset_metrics": candidate_metrics,
        "paired_comparisons": comparisons,
        "decision_checks": checks,
        "inherited_training_policy_audit": training_result["policy_audit"],
        "policy_audit": {
            "partition": "development",
            "candidate_manifest_source": "train_only_frozen_audit",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
            "formal_evaluation_authorized": False,
        },
        "candidate_predictions": candidate_rows,
        "composite_predictions": composite_rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "structured_gate_passed": report["structured_gate_passed"],
                "sample_count": report["sample_count"],
                "primary": {
                    label: metrics[label]["primary"] for label in (BASELINE_LABEL, *METHOD_LABELS)
                },
                "primary_comparison": comparisons[
                    f"{PRIMARY_LABEL}_vs_full_semantic_v4"
                ],
                "decision_checks": checks,
                "progress": progress_audit,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
