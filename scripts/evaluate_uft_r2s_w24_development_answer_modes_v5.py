#!/usr/bin/env python3
"""Evaluate the frozen W24 v5 checkpoint on source-resolved Development only."""

from __future__ import annotations

import gc
import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v4 as answer_v4
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1

EXPECTED_STATUS = "W24_V5_DEVELOPMENT_ANSWER_MODE_COMPARISON_PREREGISTERED"
EXPECTED_TRAINING_STATUS = (
    "W24_V5_SOURCE_RESOLVED_STRUCTURED_CALIBRATION_PREREGISTERED"
)
EXPECTED_RESULT_STATUS = "W24_V5_DEVELOPMENT_COMPLETED"
EXPECTED_CONTROL_STATUS = "W24_V4_DEVELOPMENT_ANSWER_MODE_COMPARISON_COMPLETED"
CONTROL_LABELS = ("parent", "diagnostic_v2", "full_semantic_v4")
CANDIDATE_LABEL = "structured_v5"


def validate_training_result(
    result: dict[str, Any], checkpoint_audit: dict[str, str]
) -> None:
    if (
        result.get("format_version") != 5
        or result.get("status") != EXPECTED_RESULT_STATUS
        or result.get("mode") != "development"
        or not result.get("checks")
        or not all(result["checks"].values())
    ):
        raise ValueError("v5 candidate has not passed every frozen Development gate")
    required = (
        "semantic_progress_active_all_phases",
        "router_phase_task_mi_eligible",
        "router_phase_moe_auxiliary_finite",
        "router_phase_moe_auxiliary_nonzero",
        "router_phase_has_trainable_semantic_parameters",
        "top_decoder_phase_router_frozen",
        "evaluation_full_semantic_progress",
        "development_task_mi_not_below_legacy",
        "source_resolved_answer_modes_sampled",
        "non_router_micro_batch_one",
        "router_micro_batch_multisample",
        "router_sampler_task_mi_capable",
        "formal_test_forwards_still_zero",
    )
    if any(result["checks"].get(name) is not True for name in required):
        raise ValueError("v5 candidate lacks required structured/semantic evidence")
    policy = result.get("policy_audit", {})
    if (
        policy.get("formal_test_forwards") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("parameter_selection_from_test") is not False
    ):
        raise ValueError("v5 candidate crossed the registered Test boundary")
    checkpoint = result.get("checkpoint", {})
    if (
        Path(checkpoint.get("path", "")).resolve()
        != Path(checkpoint_audit["path"]).resolve()
        or checkpoint.get("sha256") != checkpoint_audit["sha256"]
    ):
        raise ValueError("v5 result and registered checkpoint differ")


def validate_frozen_controls(result: dict[str, Any]) -> None:
    if (
        result.get("format_version") != 1
        or result.get("status") != EXPECTED_CONTROL_STATUS
        or result.get("answer_mode_gate_passed") is not True
        or int(result.get("sample_count", -1)) != 4867
    ):
        raise ValueError("frozen v4 answer-mode control has the wrong identity")
    policy = result.get("policy_audit", {})
    if (
        policy.get("formal_test_forwards") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("parameter_updates") != 0
    ):
        raise ValueError("frozen v4 controls crossed the Test/update boundary")
    predictions = result.get("predictions", {})
    if any(len(predictions.get(label, [])) != 4867 for label in CONTROL_LABELS):
        raise ValueError("frozen v4 controls do not contain every Development row")
    tri.assert_aligned_rows({label: predictions[label] for label in CONTROL_LABELS})


def load_protocol(
    args: Any,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("W24 v5 answer-mode protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W24 v5 comparison")
    boundary = protocol.get("data_boundary", {})
    if boundary.get("allowed_partitions") != ["development"]:
        raise ValueError("v5 answer-mode evaluation permits only Development")
    if boundary.get("test_forwards") != 0 or boundary.get("parameter_updates") != 0:
        raise ValueError("v5 answer-mode evaluation requires zero Test/update operations")
    if boundary.get("parameter_or_prompt_selection_from_test") is not False:
        raise ValueError("v5 answer-mode evaluation prohibits Test-based selection")

    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("v5 answer-mode output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite v5 answer-mode output: {args.output}")
    expected_progress = args.output.parent / f"{args.output.stem}.{CANDIDATE_LABEL}.progress.pt"
    progress_path = v1.resolve_workspace_path(protocol["execution"]["progress"])
    if progress_path.resolve() != expected_progress.resolve():
        raise ValueError("v5 answer-mode progress path differs from its fixed filename")
    if int(protocol["execution"]["checkpoint_interval_batches"]) <= 0:
        raise ValueError("v5 answer-mode checkpoint interval must be positive")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "shared_artifacts": {},
        "implementation": {},
        "run": {},
        "progress_path": str(progress_path),
    }
    for name, specification in protocol["shared_artifacts"].items():
        audit["shared_artifacts"][name] = answer_v4._verify(specification, name)
    for relative, expected_sha in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected_sha:
            raise ValueError(f"v5 answer-mode implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    run = protocol.get("run", {})
    if run.get("role") != "structured_output_paper_candidate":
        raise ValueError("v5 run has the wrong registered comparison role")
    audit["run"] = {
        name: answer_v4._verify(run[name], f"run.{name}")
        for name in ("training_protocol", "training_result", "checkpoint")
    }
    training_protocol = json.loads(Path(audit["run"]["training_protocol"]["path"]).read_text())
    if training_protocol.get("status") != EXPECTED_TRAINING_STATUS:
        raise ValueError("v5 candidate has the wrong training protocol")
    v1.validate_non_test_boundary(training_protocol)
    audit["run"]["parents"] = {
        name: answer_v4._verify(specification, f"run.parent.{name}")
        for name, specification in training_protocol["parents"].items()
    }
    audit["run"]["training_inputs"] = {
        name: answer_v4._verify(specification, f"run.training_input.{name}")
        for name, specification in training_protocol["training_inputs"].items()
    }
    training_result = json.loads(Path(audit["run"]["training_result"]["path"]).read_text())
    validate_training_result(training_result, audit["run"]["checkpoint"])
    controls = json.loads(
        Path(audit["shared_artifacts"]["frozen_v4_result"]["path"]).read_text()
    )
    validate_frozen_controls(controls)
    return protocol, audit, training_protocol, {"training": training_result, "controls": controls}


def decision_checks(
    protocol: dict[str, Any],
    metrics: dict[str, Any],
    comparisons: dict[str, Any],
    losses: dict[str, float],
    routing: dict[str, Any],
    semantic: dict[str, Any],
    rows: list[dict[str, Any]],
) -> dict[str, bool]:
    decision = protocol["decision"]
    gates = decision["routing_gates"]
    primary = metrics[CANDIDATE_LABEL]["primary"]
    v4_comparison = comparisons["structured_v5_vs_full_semantic_v4"]
    modes = primary["answer_mode"]
    return {
        "all_rows_share_frozen_prompt_and_scorer_contract": True,
        "structured_v5_primary_above_frozen_floor": primary["macro_dataset_task"]
        >= float(decision["minimum_v5_macro_dataset_task_primary"]),
        "structured_v5_point_estimate_above_v4": v4_comparison[
            "macro_dataset_task_difference"
        ]
        > 0.0,
        "structured_v5_v4_bootstrap_superior": v4_comparison[
            "paired_macro_dataset_task_bootstrap"
        ]["ci95_lower"]
        >= float(decision["minimum_v5_bootstrap_ci95_lower_vs_v4"]),
        "structured_v5_choice_floor": modes["choice"]
        >= float(decision["minimum_choice_primary"]),
        "structured_v5_numeric_floor": modes["numeric"]
        >= float(decision["minimum_numeric_primary"]),
        "structured_v5_numeric_range_floor": modes["numeric_range"]
        >= float(decision["minimum_numeric_range_primary"]),
        "structured_v5_short_floor": modes["short"]
        >= float(decision["minimum_short_primary"]),
        "structured_v5_generation_noninferior": modes["generation"]
        >= metrics["full_semantic_v4"]["primary"]["answer_mode"]["generation"]
        + float(decision["generation_noninferiority_margin"]),
        "structured_v5_language_loss_not_above_v4": losses[CANDIDATE_LABEL]
        <= losses["full_semantic_v4"],
        "structured_v5_nonempty": all(str(row["prediction"]).strip() for row in rows),
        "structured_v5_minimum_expert_load": routing["minimum_load"]
        >= float(gates["minimum_load"]),
        "structured_v5_maximum_expert_load": routing["maximum_load"]
        <= float(gates["maximum_load"]),
        "structured_v5_load_cv": routing["load_cv"] <= float(gates["maximum_load_cv"]),
        "structured_v5_normalized_entropy": routing["normalized_entropy"]
        >= float(gates["minimum_normalized_entropy"]),
        "structured_v5_task_mi": routing["task_expert_mutual_information"]
        >= float(gates["minimum_task_expert_mutual_information"]),
        "structured_v5_router_frozen_and_deterministic": semantic["router_locked"]
        and semantic["trainable_router_parameter_count"] == 0
        and semantic["routing_noise_min"] == 0.0
        and semantic["routing_noise_max"] == 0.0
        and semantic["semantic_progress_min"] == 1.0
        and semantic["semantic_progress_max"] == 1.0,
    }


def main() -> None:
    args = answer_v4.parse_args()
    protocol, audit, training_protocol, results = load_protocol(args)
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral_audit = common.verify_spectral_sources(
        Path(audit["run"]["training_inputs"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(
        training_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples, metadata, Path(audit["shared_artifacts"]["resolved_index"]["path"])
    )
    source_audit["spectral"] = spectral_audit
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(training_protocol["training_inputs"]["concept_vocabulary"]["path"])
    )

    device = torch.device("cuda")
    model, model_audit = answer_v4.build_candidate(training_protocol, device)
    checkpoint_audit = tri.load_frozen_checkpoint(
        model,
        label=CANDIDATE_LABEL,
        checkpoint_path=Path(audit["run"]["checkpoint"]["path"]),
        checkpoint_sha256=audit["run"]["checkpoint"]["sha256"],
        training_protocol_sha256=audit["run"]["training_protocol"]["sha256"],
        training_protocol=training_protocol,
    )
    semantic_audit = answer_v4.enable_frozen_full_semantics(model)
    candidate_rows, candidate_routing, progress_audit = tri.resumable_evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        device,
        int(protocol["execution"]["batch_size"]),
        progress_path=Path(audit["progress_path"]),
        identity=tri.answer_evaluation_identity(
            protocol_sha256=audit["protocol"]["sha256"],
            label=CANDIDATE_LABEL,
            model_sha256=audit["run"]["checkpoint"]["sha256"],
            samples=samples,
            metadata=metadata,
            contracts=contracts,
            batch_size=int(protocol["execution"]["batch_size"]),
        ),
        checkpoint_interval_batches=int(protocol["execution"]["checkpoint_interval_batches"]),
        seed=seed,
    )
    del model
    gc.collect()
    torch.cuda.empty_cache()

    frozen_rows = results["controls"]["predictions"]
    rows = {label: frozen_rows[label] for label in CONTROL_LABELS}
    rows[CANDIDATE_LABEL] = candidate_rows
    tri.assert_aligned_rows(rows)
    metrics = {label: common.grouped_metrics(selected) for label, selected in rows.items()}
    repeats = int(protocol["decision"]["bootstrap_repeats"])
    bootstrap_seed = int(protocol["decision"]["bootstrap_seed"])
    comparisons = {
        "structured_v5_vs_full_semantic_v4": common.paired_primary_comparison(
            metrics[CANDIDATE_LABEL],
            metrics["full_semantic_v4"],
            repeats=repeats,
            seed=bootstrap_seed,
        ),
        "structured_v5_vs_diagnostic_v2": common.paired_primary_comparison(
            metrics[CANDIDATE_LABEL],
            metrics["diagnostic_v2"],
            repeats=repeats,
            seed=bootstrap_seed,
        ),
    }
    losses = {
        label: answer_v4._mean_language_loss(selected) for label, selected in rows.items()
    }
    checks = decision_checks(
        protocol,
        metrics,
        comparisons,
        losses,
        candidate_routing,
        semantic_audit,
        candidate_rows,
    )
    report = {
        "format_version": 1,
        "scope": "W24 v5 source-resolved Development answer-mode comparison against frozen v4 controls",
        "status": "W24_V5_DEVELOPMENT_ANSWER_MODE_COMPARISON_COMPLETED",
        "answer_mode_gate_passed": all(checks.values()),
        "sample_count": len(candidate_rows),
        "answer_mode_counts": dict(
            sorted(Counter(row["answer_mode"] for row in candidate_rows).items())
        ),
        "dataset_counts": dict(sorted(Counter(row["dataset"] for row in candidate_rows).items())),
        "audit": audit,
        "source_audit": source_audit,
        "development_loader_audit": loader_audit,
        "model_audit": model_audit,
        "checkpoint_audit": checkpoint_audit,
        "semantic_inference_audit": semantic_audit,
        "evaluation_progress_audit": progress_audit,
        "training_result_sha256": audit["run"]["training_result"]["sha256"],
        "frozen_v4_result_sha256": audit["shared_artifacts"]["frozen_v4_result"]["sha256"],
        "metrics": metrics,
        "paired_comparisons": comparisons,
        "mean_matched_language_loss": losses,
        "routing": {CANDIDATE_LABEL: candidate_routing},
        "decision_checks": checks,
        "policy_audit": {
            "partition": "development",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
            "training_formal_test_forwards": results["training"]["policy_audit"][
                "formal_test_forwards"
            ],
            "formal_evaluation_authorized": False,
        },
        "predictions": rows,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "answer_mode_gate_passed": report["answer_mode_gate_passed"],
                "primary": {label: value["primary"] for label, value in metrics.items()},
                "paired_comparisons": comparisons,
                "mean_matched_language_loss": losses,
                "routing": report["routing"],
                "decision_checks": checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
