#!/usr/bin/env python3
"""Evaluate the frozen W24 v4 candidate with source-resolved answer modes.

Only the v4 candidate is forwarded.  The parent and diagnostic-v2 rows are
reused from the frozen tri-v2 Development result after SHA and row-contract
validation, avoiding two redundant Development generations.  There is no Test
input surface and no parameter update path.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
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
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w24_semantic_progress_v4 as training_v4
from scripts import train_uft_r2s_w24_semantic_progress_v4_retry as retry_v4

EXPECTED_STATUS = "W24_V4_DEVELOPMENT_ANSWER_MODE_COMPARISON_PREREGISTERED"
EXPECTED_TRAINING_STATUS = (
    "W24_V4_FULL_SEMANTIC_SPLIT_ROUTER_ENGINEERING_RETRY_PREREGISTERED"
)
EXPECTED_RESULT_STATUS = "W24_V4_DEVELOPMENT_COMPLETED"
EXPECTED_FROZEN_CONTROL_STATUS = (
    "W24_V3_DEVELOPMENT_ANSWER_MODE_TRI_COMPARISON_COMPLETED"
)
CONTROL_LABELS = ("parent", "diagnostic_v2")
CANDIDATE_LABEL = "full_semantic_v4"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def _verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return {"path": str(path), "sha256": observed}


def validate_training_result(
    result: dict[str, Any], checkpoint_audit: dict[str, str]
) -> None:
    if (
        result.get("format_version") != 4
        or result.get("status") != EXPECTED_RESULT_STATUS
        or result.get("mode") != "development"
        or not result.get("checks")
        or not all(result["checks"].values())
    ):
        raise ValueError("v4 candidate has not passed every frozen Development gate")
    required_checks = (
        "semantic_progress_active_all_phases",
        "router_phase_task_mi_eligible",
        "router_phase_moe_auxiliary_finite",
        "router_phase_moe_auxiliary_nonzero",
        "router_phase_has_trainable_semantic_parameters",
        "top_decoder_phase_router_frozen",
        "evaluation_full_semantic_progress",
        "development_task_mi_not_below_legacy",
    )
    if any(result["checks"].get(name) is not True for name in required_checks):
        raise ValueError("v4 candidate lacks required full-semantic evidence")
    policy = result.get("policy_audit", {})
    if (
        policy.get("formal_test_forwards") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("parameter_selection_from_test") is not False
    ):
        raise ValueError("v4 candidate crossed the registered Test boundary")
    checkpoint = result.get("checkpoint", {})
    if (
        Path(checkpoint.get("path", "")).resolve()
        != Path(checkpoint_audit["path"]).resolve()
        or checkpoint.get("sha256") != checkpoint_audit["sha256"]
    ):
        raise ValueError("v4 result and registered checkpoint differ")


def validate_frozen_controls(result: dict[str, Any]) -> None:
    if (
        result.get("format_version") != 2
        or result.get("status") != EXPECTED_FROZEN_CONTROL_STATUS
        or int(result.get("sample_count", -1)) != 4867
    ):
        raise ValueError("frozen parent/v2 answer-mode result has the wrong identity")
    policy = result.get("policy_audit", {})
    if (
        policy.get("formal_test_forwards") != 0
        or policy.get("retained_or_test_forwards") != 0
        or policy.get("parameter_updates") != 0
    ):
        raise ValueError("frozen parent/v2 controls crossed the Test/update boundary")
    predictions = result.get("predictions", {})
    if any(len(predictions.get(label, [])) != 4867 for label in CONTROL_LABELS):
        raise ValueError("frozen parent/v2 controls do not contain every Development row")
    tri.assert_aligned_rows({label: predictions[label] for label in CONTROL_LABELS})


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed_sha = sha256_file(protocol_path)
    if observed_sha != args.protocol_sha256:
        raise ValueError("W24 v4 answer-mode protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize the W24 v4 comparison")

    boundary = protocol.get("data_boundary", {})
    if boundary.get("allowed_partitions") != ["development"]:
        raise ValueError("v4 answer-mode evaluation permits only Development")
    if boundary.get("test_forwards") != 0 or boundary.get("parameter_updates") != 0:
        raise ValueError("v4 answer-mode evaluation requires zero Test/update operations")
    if boundary.get("parameter_or_prompt_selection_from_test") is not False:
        raise ValueError("v4 answer-mode evaluation prohibits Test-based selection")

    expected_output = v1.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("v4 answer-mode output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite v4 answer-mode output: {args.output}")
    expected_progress = args.output.parent / f"{args.output.stem}.{CANDIDATE_LABEL}.progress.pt"
    progress_path = v1.resolve_workspace_path(protocol["execution"]["progress"])
    if progress_path.resolve() != expected_progress.resolve():
        raise ValueError("v4 answer-mode progress path differs from its fixed filename")
    if int(protocol["execution"]["checkpoint_interval_batches"]) <= 0:
        raise ValueError("v4 answer-mode checkpoint interval must be positive")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed_sha},
        "shared_artifacts": {},
        "implementation": {},
        "run": {},
        "progress_path": str(progress_path),
    }
    for name, specification in protocol["shared_artifacts"].items():
        audit["shared_artifacts"][name] = _verify(specification, name)
    for relative, expected_sha in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected_sha:
            raise ValueError(f"v4 answer-mode implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    run = protocol.get("run", {})
    if run.get("role") != "full_semantic_paper_candidate":
        raise ValueError("v4 run has the wrong registered comparison role")
    audit["run"] = {
        name: _verify(run[name], f"run.{name}")
        for name in ("training_protocol", "training_result", "checkpoint")
    }
    training_protocol = json.loads(Path(audit["run"]["training_protocol"]["path"]).read_text())
    if training_protocol.get("status") != EXPECTED_TRAINING_STATUS:
        raise ValueError("v4 candidate has the wrong training protocol")
    v1.validate_non_test_boundary(training_protocol)
    audit["run"]["parents"] = {
        name: _verify(specification, f"run.parent.{name}")
        for name, specification in training_protocol["parents"].items()
    }
    audit["run"]["training_inputs"] = {
        name: _verify(specification, f"run.training_input.{name}")
        for name, specification in training_protocol["training_inputs"].items()
    }
    training_result = json.loads(Path(audit["run"]["training_result"]["path"]).read_text())
    validate_training_result(training_result, audit["run"]["checkpoint"])

    frozen_controls = json.loads(
        Path(audit["shared_artifacts"]["frozen_parent_v2_result"]["path"]).read_text()
    )
    validate_frozen_controls(frozen_controls)
    return protocol, audit, training_protocol, {
        "training": training_result,
        "controls": frozen_controls,
    }


def enable_frozen_full_semantics(model: torch.nn.Module) -> dict[str, Any]:
    model.requires_grad_(False).eval()
    controller = getattr(model, "moe_controller", None)
    if controller is None or len(controller.layers) != 12:
        raise TypeError("v4 answer-mode candidate requires twelve semantic MoE layers")
    values = retry_v4._enable_full_semantics(controller)
    controller.router_locked = True
    router_parameters = training_v4._router_parameters(controller)
    for parameter in router_parameters:
        parameter.requires_grad_(False)
    noises = [float(layer.router.active_noise) for layer in controller.layers]
    trainable = sum(parameter.numel() for parameter in router_parameters if parameter.requires_grad)
    if trainable != 0 or any(noise != 0.0 for noise in noises):
        raise ValueError("v4 answer-mode Router was not deterministically frozen")
    return {
        "layer_count": len(controller.layers),
        "semantic_progress_min": min(values),
        "semantic_progress_max": max(values),
        "routing_noise_min": min(noises),
        "routing_noise_max": max(noises),
        "router_locked": bool(controller.router_locked),
        "router_parameter_count": sum(parameter.numel() for parameter in router_parameters),
        "trainable_router_parameter_count": trainable,
    }


def build_candidate(
    training_protocol: dict[str, Any], device: torch.device
) -> tuple[torch.nn.Module, dict[str, Any]]:
    w22o_protocol = json.loads(
        v1.resolve_workspace_path(training_protocol["parents"]["w22o_protocol"]["path"])
        .read_text()
    )
    model, wrappers, model_audit = training_v4.build_semantic_composite_model(
        w22o_protocol,
        v1.resolve_workspace_path(training_protocol["parents"]["w22r_checkpoint"]["path"]),
        device,
    )
    if len(wrappers) != 12:
        raise RuntimeError("v4 answer-mode evaluator expected twelve residual wrappers")
    return model, model_audit


def _mean_language_loss(rows: list[dict[str, Any]]) -> float:
    return float(np.mean([float(row["matched_language_loss"]) for row in rows]))


def main() -> None:
    args = parse_args()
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
        samples,
        metadata,
        Path(audit["shared_artifacts"]["resolved_index"]["path"]),
    )
    source_audit["spectral"] = spectral_audit
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(training_protocol["training_inputs"]["concept_vocabulary"]["path"])
    )

    device = torch.device("cuda")
    model, model_audit = build_candidate(training_protocol, device)
    checkpoint_audit = tri.load_frozen_checkpoint(
        model,
        label=CANDIDATE_LABEL,
        checkpoint_path=Path(audit["run"]["checkpoint"]["path"]),
        checkpoint_sha256=audit["run"]["checkpoint"]["sha256"],
        training_protocol_sha256=audit["run"]["training_protocol"]["sha256"],
        training_protocol=training_protocol,
    )
    semantic_audit = enable_frozen_full_semantics(model)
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
    rows = {
        "parent": frozen_rows["parent"],
        "diagnostic_v2": frozen_rows["diagnostic_v2"],
        CANDIDATE_LABEL: candidate_rows,
    }
    tri.assert_aligned_rows(rows)
    metrics = {label: common.grouped_metrics(selected) for label, selected in rows.items()}
    repeats = int(protocol["decision"]["bootstrap_repeats"])
    bootstrap_seed = int(protocol["decision"]["bootstrap_seed"])
    comparisons = {
        "full_semantic_v4_vs_parent": common.paired_primary_comparison(
            metrics[CANDIDATE_LABEL], metrics["parent"], repeats=repeats, seed=bootstrap_seed
        ),
        "full_semantic_v4_vs_diagnostic_v2": common.paired_primary_comparison(
            metrics[CANDIDATE_LABEL],
            metrics["diagnostic_v2"],
            repeats=repeats,
            seed=bootstrap_seed,
        ),
    }
    losses = {label: _mean_language_loss(selected) for label, selected in rows.items()}
    parent_comparison = comparisons["full_semantic_v4_vs_parent"]
    v2_comparison = comparisons["full_semantic_v4_vs_diagnostic_v2"]
    decision = protocol["decision"]
    routing_gates = decision["routing_gates"]
    decision_checks = {
        "all_rows_share_frozen_prompt_and_scorer_contract": True,
        "full_semantic_v4_primary_above_frozen_floor": (
            metrics[CANDIDATE_LABEL]["primary"]["macro_dataset_task"]
            >= float(decision["minimum_v4_macro_dataset_task_primary"])
        ),
        "full_semantic_v4_point_estimate_not_below_parent": (
            parent_comparison["macro_dataset_task_difference"] >= 0.0
        ),
        "full_semantic_v4_parent_bootstrap_noninferior": (
            parent_comparison["paired_macro_dataset_task_bootstrap"]["ci95_lower"]
            >= float(decision["minimum_v4_bootstrap_ci95_lower_vs_parent"])
        ),
        "full_semantic_v4_not_below_diagnostic_v2": (
            v2_comparison["macro_dataset_task_difference"] >= 0.0
        ),
        "full_semantic_v4_language_loss_not_above_parent": (
            losses[CANDIDATE_LABEL] <= losses["parent"]
        ),
        "full_semantic_v4_nonempty": all(
            str(row["prediction"]).strip() for row in candidate_rows
        ),
        "full_semantic_v4_minimum_expert_load": (
            candidate_routing["minimum_load"] >= float(routing_gates["minimum_load"])
        ),
        "full_semantic_v4_maximum_expert_load": (
            candidate_routing["maximum_load"] <= float(routing_gates["maximum_load"])
        ),
        "full_semantic_v4_load_cv": (
            candidate_routing["load_cv"] <= float(routing_gates["maximum_load_cv"])
        ),
        "full_semantic_v4_normalized_entropy": (
            candidate_routing["normalized_entropy"]
            >= float(routing_gates["minimum_normalized_entropy"])
        ),
        "full_semantic_v4_task_mi": (
            candidate_routing["task_expert_mutual_information"]
            >= float(routing_gates["minimum_task_expert_mutual_information"])
        ),
        "full_semantic_v4_router_frozen_and_deterministic": (
            semantic_audit["router_locked"]
            and semantic_audit["trainable_router_parameter_count"] == 0
            and semantic_audit["routing_noise_min"] == 0.0
            and semantic_audit["routing_noise_max"] == 0.0
            and semantic_audit["semantic_progress_min"] == 1.0
            and semantic_audit["semantic_progress_max"] == 1.0
        ),
    }
    report = {
        "format_version": 1,
        "scope": "W24 v4 source-resolved Development answer-mode comparison against frozen parent/v2 controls",
        "status": "W24_V4_DEVELOPMENT_ANSWER_MODE_COMPARISON_COMPLETED",
        "answer_mode_gate_passed": all(decision_checks.values()),
        "sample_count": len(candidate_rows),
        "answer_mode_counts": dict(sorted(Counter(row["answer_mode"] for row in candidate_rows).items())),
        "dataset_counts": dict(sorted(Counter(row["dataset"] for row in candidate_rows).items())),
        "audit": audit,
        "source_audit": source_audit,
        "development_loader_audit": loader_audit,
        "model_audit": model_audit,
        "checkpoint_audit": checkpoint_audit,
        "semantic_inference_audit": semantic_audit,
        "evaluation_progress_audit": progress_audit,
        "training_result_sha256": audit["run"]["training_result"]["sha256"],
        "frozen_control_result_sha256": audit["shared_artifacts"]["frozen_parent_v2_result"]["sha256"],
        "metrics": metrics,
        "paired_comparisons": comparisons,
        "mean_matched_language_loss": {
            **losses,
            "full_semantic_v4_minus_parent": losses[CANDIDATE_LABEL] - losses["parent"],
            "full_semantic_v4_minus_diagnostic_v2": losses[CANDIDATE_LABEL] - losses["diagnostic_v2"],
        },
        "routing": {CANDIDATE_LABEL: candidate_routing},
        "decision_checks": decision_checks,
        "policy_audit": {
            "partition": "development",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
            "training_formal_test_forwards": results["training"]["policy_audit"]["formal_test_forwards"],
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
                "sample_count": report["sample_count"],
                "primary": {label: value["primary"] for label, value in metrics.items()},
                "paired_comparisons": comparisons,
                "mean_matched_language_loss": report["mean_matched_language_loss"],
                "routing": report["routing"],
                "semantic_inference_audit": semantic_audit,
                "decision_checks": decision_checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
