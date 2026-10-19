#!/usr/bin/env python3
"""Evaluate frozen W25 with the frozen W24 v7 Train-only candidate scorer."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary, VisionLanguageSample
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from agrimoe.models.language.expert_feature_visual_summary import (
    ExpertFeatureVisualSummary,
)
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1
from scripts import train_uft_r2s_w25_expert_summary_adapter as w25

EXPECTED_STATUS = "W25_V7_DEVELOPMENT_TRAIN_CANDIDATE_PREREGISTERED"
RESULT_STATUS = {
    "preflight": "W25_V7_DEVELOPMENT_TRAIN_CANDIDATE_PREFLIGHT_COMPLETED",
    "development": "W25_V7_DEVELOPMENT_TRAIN_CANDIDATE_COMPLETED",
}
PRIMARY_LABEL = "w25_train_prior_050_v7"
FROZEN_BASELINE_LABEL = "frozen_train_majority_v7"
LABEL_MAP = {
    candidate_v7.PRIMARY_LABEL: "w25_train_conditional_v7",
    "train_prior_025_v7": "w25_train_prior_025_v7",
    "train_prior_050_v7": PRIMARY_LABEL,
    "train_majority_v7": "w25_train_majority_v7",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--mode", choices=("preflight", "development"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = v1.resolve_workspace_path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W25 candidate {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or boundary.get("candidate_manifest_source") != "train_only_frozen_audit"
        or boundary.get("formal_evaluation_authorized") is not False
    ):
        raise PermissionError("W25 candidate protocol crossed its non-Test boundary")


def validate_frozen_v7_result(
    result: dict[str, Any], *, expected_sample_count: int, expected_baseline: float
) -> None:
    policy = result.get("policy_audit", {})
    if (
        result.get("status") != candidate_v7.EXPECTED_RESULT_STATUS
        or result.get("structured_gate_passed") is not True
        or int(result.get("sample_count", -1)) != expected_sample_count
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
    ):
        raise ValueError("W25 candidate evaluation has the wrong frozen v7 result")
    observed_baseline = float(
        result["metrics"]["train_majority_v7"]["primary"][
            "macro_dataset_task"
        ]
    )
    if not math.isclose(observed_baseline, expected_baseline, abs_tol=1e-15):
        raise ValueError("frozen v7 train-majority baseline changed")
    candidate_rows = result.get("candidate_predictions", {})
    if any(
        len(candidate_rows.get(label, ())) != expected_sample_count
        for label in candidate_v7.METHOD_LABELS
    ):
        raise ValueError("frozen v7 result lacks aligned candidate rows")
    composites = result.get("composite_predictions", {})
    required = (candidate_v7.BASELINE_LABEL, *candidate_v7.METHOD_LABELS)
    if any(not composites.get(label) for label in required):
        raise ValueError("frozen v7 result lacks composite rows")
    tri.assert_aligned_rows({label: composites[label] for label in required})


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
    protocol_sha = sha256_file(protocol_path)
    if protocol_sha != args.protocol_sha256:
        raise ValueError("W25 candidate protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W25 candidate Development")
    validate_boundary(protocol)
    expected_output = v1.resolve_workspace_path(
        protocol["execution"][f"{args.mode}_output"]
    )
    if args.output.resolve() != expected_output:
        raise ValueError("W25 candidate output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W25 candidate result: {args.output}")
    progress_path = v1.resolve_workspace_path(
        protocol["execution"][f"{args.mode}_progress"]
    )
    if progress_path.resolve() != (
        args.output.parent / f"{args.output.stem}.{PRIMARY_LABEL}.progress.pt"
    ).resolve():
        raise ValueError("W25 candidate progress path differs from its fixed name")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": protocol_sha},
        "artifacts": {},
        "implementation": {},
        "progress_path": str(progress_path),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = v1.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"W25 candidate implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }

    resume_protocol_sha = protocol["execution"].get(
        "resume_identity_protocol_sha256"
    )
    if resume_protocol_sha is not None:
        if (
            args.mode != "development"
            or audit["artifacts"].get("failed_protocol", {}).get("sha256")
            != resume_protocol_sha
            or "cpu_finalization_failure_record" not in audit["artifacts"]
            or not progress_path.is_file()
        ):
            raise ValueError("W25 retry does not have an authorized complete progress")
        failure = json.loads(
            Path(
                audit["artifacts"]["cpu_finalization_failure_record"]["path"]
            ).read_text()
        )
        failed_progress = failure.get("progress", {})
        if (
            failure.get("status")
            != "W25_V7_CPU_FINALIZATION_FAILED_AFTER_DEVELOPMENT_FORWARDS"
            or int(failure.get("policy_audit", {}).get("development_forwards", -1))
            != int(protocol["evaluation"]["development_sample_count"])
            or int(failure.get("policy_audit", {}).get("retained_or_test_forwards", -1))
            != 0
            or int(failure.get("policy_audit", {}).get("formal_test_forwards", -1))
            != 0
            or v1.resolve_workspace_path(failed_progress.get("path", "")).resolve()
            != progress_path.resolve()
            or failed_progress.get("sha256") != sha256_file(progress_path)
            or int(failed_progress.get("processed_sample_count", -1))
            != int(protocol["evaluation"]["development_sample_count"])
        ):
            raise ValueError("W25 retry failure record or progress changed")
        audit["resume_authorization"] = {
            "identity_protocol_sha256": resume_protocol_sha,
            "failure_record": audit["artifacts"]["cpu_finalization_failure_record"],
            "complete_progress_sha256": failed_progress["sha256"],
            "candidate_forwards_current_run": 0,
        }

    parent_protocol = json.loads(
        Path(audit["artifacts"]["parent_training_protocol"]["path"]).read_text()
    )
    v1.validate_non_test_boundary(parent_protocol)
    w25_protocol = json.loads(
        Path(audit["artifacts"]["w25_training_protocol"]["path"]).read_text()
    )
    w25_result = json.loads(
        Path(audit["artifacts"]["w25_result"]["path"]).read_text()
    )
    registered_checkpoint = audit["artifacts"]["w25_checkpoint"]
    if (
        w25_protocol.get("status") != w25.EXPECTED_STATUS
        or w25_result.get("status") != w25.RESULT_STATUS["development"]
        or w25_result.get("mode") != "development"
        or not w25_result.get("checks")
        or not all(w25_result["checks"].values())
        or int(w25_result.get("policy_audit", {}).get("formal_or_test_forwards", -1))
        != 0
        or w25_result.get("checkpoint", {}).get("sha256")
        != registered_checkpoint["sha256"]
        or Path(w25_result.get("checkpoint", {}).get("path", "")).resolve()
        != Path(registered_checkpoint["path"]).resolve()
    ):
        raise ValueError("W25 candidate checkpoint is not a passing frozen parent")

    v7_protocol = json.loads(
        Path(audit["artifacts"]["v7_candidate_protocol"]["path"]).read_text()
    )
    v7_result = json.loads(
        Path(audit["artifacts"]["v7_candidate_result"]["path"]).read_text()
    )
    expected_count = int(protocol["evaluation"]["development_sample_count"])
    validate_frozen_v7_result(
        v7_result,
        expected_sample_count=expected_count,
        expected_baseline=float(protocol["decision"]["frozen_baseline_macro"]),
    )
    if (
        v7_protocol.get("status") != candidate_v7.EXPECTED_STATUS
        or v7_protocol.get("shared_artifacts", {}).get("candidate_audit", {}).get(
            "sha256"
        )
        != audit["artifacts"]["candidate_audit"]["sha256"]
        or v7_protocol.get("shared_artifacts", {}).get("resolved_index", {}).get(
            "sha256"
        )
        != audit["artifacts"]["resolved_index"]["sha256"]
        or v7_protocol.get("shared_artifacts", {}).get("training_protocol", {}).get(
            "sha256"
        )
        != audit["artifacts"]["parent_training_protocol"]["sha256"]
    ):
        raise ValueError("W25 candidate evaluation has inconsistent v7 lineage")
    candidate_audit = json.loads(
        Path(audit["artifacts"]["candidate_audit"]["path"]).read_text()
    )
    candidate_v7.validate_candidate_audit(candidate_audit)
    return protocol, audit, parent_protocol, w25_protocol, w25_result, {
        "protocol": v7_protocol,
        "result": v7_result,
        "candidate_audit": candidate_audit,
    }


def build_frozen_w25(
    protocol: dict[str, Any],
    audit: dict[str, Any],
    parent_protocol: dict[str, Any],
    w25_protocol: dict[str, Any],
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    parent_audit = {
        "parents": {
            "v7_checkpoint": audit["artifacts"]["parent_checkpoint"],
            "v7_training_protocol": audit["artifacts"]["parent_training_protocol"],
        }
    }
    model, model_audit = w25.build_parent(
        protocol, parent_audit, parent_protocol, device
    )
    architecture = w25_protocol["architecture"]
    adapter = ExpertFeatureVisualSummary(
        output_dim=int(architecture["output_dim"]),
        rank=int(architecture["rank"]),
    ).to(device)
    checkpoint_path = Path(audit["artifacts"]["w25_checkpoint"]["path"])
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("protocol_sha256")
        != audit["artifacts"]["w25_training_protocol"]["sha256"]
        or checkpoint.get("parent_checkpoint_sha256")
        != audit["artifacts"]["parent_checkpoint"]["sha256"]
        or int(checkpoint.get("optimizer_steps", -1))
        != int(w25_protocol["training"]["development"]["optimizer_steps"])
    ):
        raise ValueError("W25 adapter checkpoint lineage changed")
    w25.load_adapter_state(adapter, checkpoint["adapter_state"])
    model.enable_decoder_visual_summary_adapter(adapter)
    model.requires_grad_(False).eval()
    if any(parameter.requires_grad for parameter in model.parameters()):
        raise RuntimeError("frozen W25 candidate exposes trainable parameters")
    return model, {
        **model_audit,
        "base_model": "complete frozen W24 v7",
        "decoder_visual_summary": "frozen W25 rich expert adapter",
        "w25_checkpoint_sha256": audit["artifacts"]["w25_checkpoint"]["sha256"],
        "adapter_tensor_count": len(checkpoint["adapter_state"]),
        "optimizer_steps_during_evaluation": 0,
        "formal_evaluation_authorized": False,
    }


def select_preflight_positions(
    samples: Sequence[VisionLanguageSample],
    metadata: Sequence[dict[str, Any]],
    contracts: Sequence[common.AnswerContract],
    groups: dict[str, dict[str, Any]],
) -> list[int]:
    selected: list[int] = []
    for key in sorted(groups):
        eligible = [
            position
            for position, (item, contract) in enumerate(zip(metadata, contracts))
            if candidate_v7.group_key(
                str(item["dataset"]), int(item["task_id"]), contract.answer_mode
            )
            == key
        ]
        if not eligible:
            raise ValueError(f"W25 preflight group has no Development sample: {key}")
        selected.append(min(eligible, key=lambda index: samples[index].stage2.sample_id))
    return selected


def sequence_rows(
    samples: Sequence[VisionLanguageSample],
    metadata: Sequence[dict[str, Any]],
    contracts: Sequence[common.AnswerContract],
    groups: dict[str, dict[str, Any]],
) -> list[str]:
    rows = []
    for key in sorted(groups):
        for sample, item, contract in zip(samples, metadata, contracts):
            observed = candidate_v7.group_key(
                str(item["dataset"]), int(item["task_id"]), contract.answer_mode
            )
            if observed != key:
                continue
            prompt = build_formal_prompt(
                contract.question,
                answer_mode=contract.answer_mode,
                options=contract.options,
                valid_letters=contract.valid_letters,
            )
            candidates = [entry["answer"] for entry in groups[key]["train_candidates"]]
            rows.append(
                "\t".join(
                    (
                        sample.stage2.sample_id,
                        key,
                        hashlib.sha256(prompt.user.encode()).hexdigest(),
                        hashlib.sha256("\n".join(candidates).encode()).hexdigest(),
                    )
                )
            )
    return rows


def rename_candidate_rows(
    rows: dict[str, list[dict[str, Any]]]
) -> dict[str, list[dict[str, Any]]]:
    if set(rows) != set(LABEL_MAP):
        raise ValueError("W25 candidate method labels changed")
    return {LABEL_MAP[label]: rows[label] for label in candidate_v7.METHOD_LABELS}


def parameter_versions(model: torch.nn.Module) -> dict[str, int]:
    return {name: int(parameter._version) for name, parameter in model.named_parameters()}


def aligned_predictions_equal(
    left: Sequence[dict[str, Any]], right: Sequence[dict[str, Any]]
) -> bool:
    if len(left) != len(right):
        return False
    return all(
        first["sample_id"] == second["sample_id"]
        and first["reference"] == second["reference"]
        and first["prediction"] == second["prediction"]
        for first, second in zip(left, right)
    )


def decision_checks(
    protocol: dict[str, Any],
    metrics: dict[str, Any],
    comparisons: dict[str, Any],
    candidate_rows: dict[str, list[dict[str, Any]]],
    *,
    majority_rule_invariant: bool,
    parameters_unchanged: bool,
) -> dict[str, bool]:
    primary = metrics[PRIMARY_LABEL]["primary"]["macro_dataset_task"]
    baseline = metrics[FROZEN_BASELINE_LABEL]["primary"]["macro_dataset_task"]
    bootstrap = comparisons[f"{PRIMARY_LABEL}_vs_{FROZEN_BASELINE_LABEL}"][
        "paired_macro_dataset_task_bootstrap"
    ]
    return {
        "all_candidate_rows_use_train_manifest_values": all(
            row["prediction"] in row["train_candidates"]
            for rows in candidate_rows.values()
            for row in rows
        ),
        "frozen_baseline_identity": math.isclose(
            baseline,
            float(protocol["decision"]["frozen_baseline_macro"]),
            abs_tol=1e-15,
        ),
        "primary_strictly_above_frozen_baseline": primary > baseline,
        "primary_bootstrap_noninferior_to_frozen_baseline": float(
            bootstrap["ci95_lower"]
        )
        >= float(protocol["decision"]["minimum_bootstrap_ci95_lower"]),
        "w25_majority_rule_invariant": majority_rule_invariant,
        "frozen_parameters_unchanged": parameters_unchanged,
        "test_and_update_boundary_preserved": True,
    }


def main() -> None:
    args = parse_args()
    protocol, audit, parent_protocol, w25_protocol, _, frozen = load_protocol(args)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W25 candidate evaluation requires CUDA")
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral_audit = common.verify_spectral_sources(
        Path(audit["artifacts"]["spectral_index"]["path"])
    )
    samples, metadata, loader_audit = common.load_development_data(
        parent_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples, metadata, Path(audit["artifacts"]["resolved_index"]["path"])
    )
    source_audit["spectral"] = spectral_audit
    groups = candidate_v7.eligible_candidate_groups(frozen["candidate_audit"])
    eligible = [
        position
        for position, (item, contract) in enumerate(zip(metadata, contracts))
        if candidate_v7.group_key(
            str(item["dataset"]), int(item["task_id"]), contract.answer_mode
        )
        in groups
    ]
    expected_count = int(protocol["evaluation"]["development_sample_count"])
    if len(eligible) != expected_count:
        raise ValueError("W25 eligible Development sample count changed")
    selected = (
        select_preflight_positions(samples, metadata, contracts, groups)
        if args.mode == "preflight"
        else eligible
    )
    selected_samples = [samples[index] for index in selected]
    selected_metadata = [metadata[index] for index in selected]
    selected_contracts = [contracts[index] for index in selected]
    expected_selected = int(protocol["evaluation"][f"{args.mode}_sample_count"])
    if len(selected) != expected_selected:
        raise ValueError("W25 selected Development sample count changed")

    rows_for_identity = sequence_rows(
        selected_samples, selected_metadata, selected_contracts, groups
    )
    identity = candidate_v7.progress_identity(
        protocol_sha256=protocol["execution"].get(
            "resume_identity_protocol_sha256", audit["protocol"]["sha256"]
        ),
        checkpoint_sha256=audit["artifacts"]["w25_checkpoint"]["sha256"],
        candidate_audit_sha256=audit["artifacts"]["candidate_audit"]["sha256"],
        sequence_rows=rows_for_identity,
        batch_size=int(protocol["execution"]["batch_size"]),
    )
    vocabulary = ConceptVocabulary.load(
        v1.resolve_workspace_path(
            parent_protocol["training_inputs"]["concept_vocabulary"]["path"]
        )
    )
    model, model_audit = build_frozen_w25(
        protocol, audit, parent_protocol, w25_protocol, device
    )
    versions_before = parameter_versions(model)
    source_rows, progress_audit = candidate_v7.resumable_candidate_evaluate(
        model,
        selected_samples,
        selected_metadata,
        selected_contracts,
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
    unchanged = parameter_versions(model) == versions_before
    candidate_rows = rename_candidate_rows(source_rows)
    del model
    gc.collect()
    torch.cuda.empty_cache()

    candidate_metrics = {
        label: common.grouped_metrics(rows) for label, rows in candidate_rows.items()
    }
    report: dict[str, Any] = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS[args.mode],
        "mode": args.mode,
        "sample_count": len(selected),
        "group_count": len(groups),
        "audit": audit,
        "source_audit": source_audit,
        "development_loader_audit": loader_audit,
        "model_audit": model_audit,
        "evaluation_progress_audit": progress_audit,
        "candidate_subset_metrics": candidate_metrics,
        "candidate_predictions": candidate_rows,
        "checks": {
            "all_groups_covered": len(selected) >= len(groups),
            "all_candidate_rows_use_train_manifest_values": all(
                row["prediction"] in row["train_candidates"]
                for rows in candidate_rows.values()
                for row in rows
            ),
            "frozen_parameters_unchanged": unchanged,
            "formal_or_test_forwards_zero": True,
            "parameter_updates_zero": True,
        },
        "policy_audit": {
            "partition": "development",
            "candidate_manifest_source": "train_only_frozen_audit",
            "development_sample_forwards_total": len(selected),
            "development_sample_forwards_current_run": (
                0 if "resume_authorization" in audit else len(selected)
            ),
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "parameter_or_prompt_selection_from_test": False,
            "formal_evaluation_authorized": False,
        },
    }
    if args.mode == "development":
        frozen_result = frozen["result"]
        base_rows = frozen_result["composite_predictions"][candidate_v7.BASELINE_LABEL]
        composite_rows = {
            label: candidate_v7.compose_rows(base_rows, (rows,))
            for label, rows in candidate_rows.items()
        }
        frozen_majority = frozen_result["composite_predictions"]["train_majority_v7"]
        full_rows = {
            FROZEN_BASELINE_LABEL: frozen_majority,
            **composite_rows,
        }
        tri.assert_aligned_rows(full_rows)
        metrics = {label: common.grouped_metrics(rows) for label, rows in full_rows.items()}
        repeats = int(protocol["decision"]["bootstrap_repeats"])
        bootstrap_seed = int(protocol["decision"]["bootstrap_seed"])
        comparisons = {
            f"{label}_vs_{FROZEN_BASELINE_LABEL}": common.paired_primary_comparison(
                metrics[label],
                metrics[FROZEN_BASELINE_LABEL],
                repeats=repeats,
                seed=bootstrap_seed,
            )
            for label in composite_rows
        }
        same_method = {
            label: common.paired_primary_comparison(
                metrics[label],
                common.grouped_metrics(
                    frozen_result["composite_predictions"][source_label]
                ),
                repeats=repeats,
                seed=bootstrap_seed,
            )
            for source_label, label in LABEL_MAP.items()
        }
        checks = decision_checks(
            protocol,
            metrics,
            comparisons,
            candidate_rows,
            majority_rule_invariant=aligned_predictions_equal(
                composite_rows["w25_train_majority_v7"], frozen_majority
            ),
            parameters_unchanged=unchanged,
        )
        report.update(
            {
                "development_gate_passed": all(checks.values()),
                "metrics": metrics,
                "paired_comparisons_vs_frozen_majority": comparisons,
                "paired_comparisons_vs_same_w24_decoder": same_method,
                "decision_checks": checks,
                "composite_predictions": composite_rows,
            }
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "mode": args.mode,
                "sample_count": report["sample_count"],
                "checks": report.get("decision_checks", report["checks"]),
                "primary": report.get("metrics", {}).get(PRIMARY_LABEL, {}).get(
                    "primary"
                ),
                "frozen_baseline": report.get("metrics", {})
                .get(FROZEN_BASELINE_LABEL, {})
                .get("primary"),
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
