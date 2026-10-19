#!/usr/bin/env python3
"""Evaluate one frozen W29 checkpoint on the complete Development partition."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import math
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch

from agrimoe.data import ConceptVocabulary
from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_answer_modes_v3 as tri
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidate_v7
from scripts import evaluate_uft_r2s_w25_development_train_candidates_v7 as w25_eval
from scripts import train_uft_r2s_w24_progressive_unfreeze as w24
from scripts import train_uft_r2s_w29_unified_batch1 as w29

EXPECTED_STATUS = "W29_RAW_DEVELOPMENT_PREREGISTERED"
EXPECTED_TRAINING_RESULT_STATUS = "W29_PRIMARY_TRAINING_COMPLETED_DEVELOPMENT_PENDING"
RESULT_STATUS = "W29_RAW_DEVELOPMENT_COMPLETED"
RAW_LABEL = "w29_raw_train_conditional_v7"
W28_LABEL = "w28_cross_fitted_group_prior"
W28_SOURCE_LABEL = "cross_fitted_group_prior_v28"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    return parser.parse_args()


def verify(specification: dict[str, Any], label: str) -> dict[str, str]:
    path = w24.resolve_workspace_path(specification["path"])
    if not path.is_file():
        raise FileNotFoundError(f"W29 Development {label} is missing: {path}")
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"W29 Development {label} SHA-256 mismatch: {observed}")
    return {"path": str(path.resolve()), "sha256": observed}


def validate_boundary(protocol: dict[str, Any]) -> None:
    boundary = protocol.get("data_boundary", {})
    if (
        boundary.get("allowed_partitions") != ["development"]
        or int(boundary.get("parameter_updates", -1)) != 0
        or int(boundary.get("retained_or_test_forwards", -1)) != 0
        or int(boundary.get("formal_test_forwards", -1)) != 0
        or int(boundary.get("formal_consumption_markers", -1)) != 0
        or boundary.get("candidate_manifest_source") != "train_only_frozen_audit"
        or boundary.get("formal_evaluation_authorized") is not False
    ):
        raise PermissionError("W29 raw evaluation crossed its Development-only boundary")


def validate_primary_result(
    result: dict[str, Any],
    checkpoint_audit: dict[str, str],
    training_protocol_sha256: str,
    expected_steps: int,
) -> None:
    policy = result.get("policy_audit", {})
    checkpoint = result.get("checkpoint", {})
    if (
        result.get("format_version") != 1
        or result.get("status") != EXPECTED_TRAINING_RESULT_STATUS
        or result.get("mode") != "primary"
        or not result.get("checks")
        or not all(result["checks"].values())
        or int(result.get("training", {}).get("optimizer_steps", -1)) != expected_steps
        or int(policy.get("development_forwards", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
        or int(policy.get("formal_consumption_markers", -1)) != 0
        or checkpoint.get("sha256") != checkpoint_audit["sha256"]
        or Path(checkpoint.get("path", "")).resolve()
        != Path(checkpoint_audit["path"]).resolve()
        or result.get("artifact_audit", {}).get("protocol", {}).get("sha256")
        != training_protocol_sha256
    ):
        raise ValueError("W29 primary result is not a frozen passing Train-only run")


def validate_w28_result(result: dict[str, Any], expected_rows: int) -> None:
    policy = result.get("policy_audit", {})
    rows = result.get("cross_fitted_composite_predictions", ())
    if (
        result.get("status") != "W28_CROSS_FITTED_PRIOR_CALIBRATION_COMPLETED"
        or result.get("paper_gate_passed") is not True
        or not result.get("decision_checks")
        or not all(result["decision_checks"].values())
        or len(rows) != expected_rows
        or int(policy.get("model_forwards", -1)) != 0
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("retained_or_test_forwards", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != 0
    ):
        raise ValueError("W29 raw evaluation has the wrong frozen W28 control")


def verify_training_lineage(training_protocol: dict[str, Any]) -> dict[str, Any]:
    audit: dict[str, Any] = {"parents": {}, "training_inputs": {}, "implementation": {}}
    for name, specification in training_protocol["parents"].items():
        audit["parents"][name] = verify(specification, f"training_parent.{name}")
    for name, specification in training_protocol["training_inputs"].items():
        audit["training_inputs"][name] = verify(
            specification, f"training_input.{name}"
        )
    for relative, expected in training_protocol["implementation_sha256"].items():
        path = w24.CODE_ROOT / relative
        observed = sha256_file(path)
        if observed != expected:
            raise ValueError(f"W29 training implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed,
        }
    return audit


def load_protocol(
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    protocol_path = args.protocol.resolve()
    observed = sha256_file(protocol_path)
    if observed != args.protocol_sha256:
        raise ValueError("W29 raw Development protocol SHA-256 mismatch")
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != EXPECTED_STATUS:
        raise ValueError("protocol does not authorize W29 raw Development")
    validate_boundary(protocol)
    expected_output = w24.resolve_workspace_path(protocol["execution"]["output"])
    if args.output.resolve() != expected_output:
        raise ValueError("W29 raw Development output differs from the registered path")
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite W29 raw result: {args.output}")
    generation_progress = w24.resolve_workspace_path(
        protocol["execution"]["generation_progress"]
    )
    candidate_progress = w24.resolve_workspace_path(
        protocol["execution"]["candidate_progress"]
    )
    if generation_progress.resolve() != (
        args.output.parent / f"{args.output.stem}.generation.progress.pt"
    ).resolve() or candidate_progress.resolve() != (
        args.output.parent / f"{args.output.stem}.candidates.progress.pt"
    ).resolve():
        raise ValueError("W29 raw Development progress names differ")

    audit: dict[str, Any] = {
        "protocol": {"path": str(protocol_path), "sha256": observed},
        "artifacts": {},
        "implementation": {},
        "generation_progress_path": str(generation_progress),
        "candidate_progress_path": str(candidate_progress),
    }
    for name, specification in protocol["artifacts"].items():
        audit["artifacts"][name] = verify(specification, name)
    for relative, expected in protocol["implementation_sha256"].items():
        path = w24.CODE_ROOT / relative
        observed_file = sha256_file(path)
        if observed_file != expected:
            raise ValueError(f"W29 Development implementation changed: {relative}")
        audit["implementation"][relative] = {
            "path": str(path.resolve()),
            "sha256": observed_file,
        }

    training_protocol = w29.read_protocol(
        Path(audit["artifacts"]["primary_training_protocol"]["path"])
    )
    w29.validate_protocol_shape(training_protocol)
    if "primary" not in training_protocol["execution"]["modes"]:
        raise ValueError("W29 raw evaluation lacks the primary training mode")
    training_audit = verify_training_lineage(training_protocol)
    training_result = json.loads(
        Path(audit["artifacts"]["primary_training_result"]["path"]).read_text()
    )
    validate_primary_result(
        training_result,
        audit["artifacts"]["primary_checkpoint"],
        audit["artifacts"]["primary_training_protocol"]["sha256"],
        int(training_protocol["training"]["total_optimizer_steps"]),
    )
    w28_result = json.loads(Path(training_audit["parents"]["w28_result"]["path"]).read_text())
    validate_w28_result(w28_result, int(protocol["evaluation"]["sample_count"]))
    return protocol, audit, training_protocol, training_audit, w28_result


def expected_checkpoint_keys(
    model: torch.nn.Module, training_protocol: dict[str, Any]
) -> set[str]:
    phases = training_protocol["training"]["phases"]
    roles = {str(role) for phase in phases for role in phase["train_roles"]}
    top_count = max(int(phase["top_decoder_layer_count"]) for phase in phases)
    base = model.language_model.get_base_model()
    decoder_count = len(base.model.layers)
    top_layers = set(range(decoder_count - top_count, decoder_count))
    return {
        name
        for name in model.state_dict()
        if w29.parameter_role(name, top_decoder_layers=top_layers) in roles
    }


def build_frozen_w29(
    training_protocol: dict[str, Any],
    training_audit: dict[str, Any],
    checkpoint_audit: dict[str, str],
    training_protocol_sha256: str,
    device: torch.device,
) -> tuple[torch.nn.Module, dict[str, Any]]:
    w24_protocol = json.loads(Path(training_audit["parents"]["w24_protocol"]["path"]).read_text())
    w25_protocol = json.loads(Path(training_audit["parents"]["w25_protocol"]["path"]).read_text())
    model, model_audit = w29.build_model(
        training_protocol, training_audit, w24_protocol, w25_protocol, device
    )
    checkpoint = torch.load(
        checkpoint_audit["path"], map_location="cpu", weights_only=False
    )
    state = checkpoint.get("model_state", {})
    expected = expected_checkpoint_keys(model, training_protocol)
    if (
        checkpoint.get("format_version") != 1
        or checkpoint.get("protocol_sha256") != training_protocol_sha256
        or checkpoint.get("parent_checkpoint_sha256")
        != {
            "w24": training_audit["parents"]["w24_checkpoint"]["sha256"],
            "w25": training_audit["parents"]["w25_checkpoint"]["sha256"],
        }
        or int(checkpoint.get("optimizer_steps", -1))
        != int(training_protocol["training"]["total_optimizer_steps"])
        or int(checkpoint.get("seed", -1))
        != int(training_protocol["execution"]["modes"]["primary"]["seed"])
        or set(state) != expected
    ):
        raise ValueError("W29 primary checkpoint lineage or tensor contract differs")
    model_state = model.state_dict()
    mismatches = [
        name for name, value in state.items() if value.shape != model_state[name].shape
    ]
    if mismatches:
        raise ValueError(f"W29 primary checkpoint shape mismatch: {mismatches[:3]}")
    w29.load_trainable_state(model, state)
    checkpoint_model_audit = {
        "path": str(Path(checkpoint_audit["path"]).resolve()),
        "sha256": checkpoint_audit["sha256"],
        "tensor_count": len(state),
        "parameter_count": sum(int(value.numel()) for value in state.values()),
        "tensor_names_sha256": hashlib.sha256(
            "\n".join(sorted(state)).encode()
        ).hexdigest(),
    }
    model.requires_grad_(False).eval()
    del checkpoint, state, model_state
    gc.collect()
    return model, {**model_audit, "w29_checkpoint": checkpoint_model_audit}


def raw_gate_checks(
    protocol: dict[str, Any],
    metrics: dict[str, Any],
    candidate_rows: list[dict[str, Any]],
    *,
    parameters_unchanged: bool,
) -> dict[str, bool]:
    primary = metrics[RAW_LABEL]["primary"]
    baseline = metrics[W28_LABEL]["primary"]
    gates = protocol["gates"]
    mode_keys_match = set(primary["answer_mode"]) == set(baseline["answer_mode"])
    dataset_keys_match = set(primary["dataset"]) == set(baseline["dataset"])
    return {
        "complete_development_count": int(protocol["evaluation"]["sample_count"])
        == len(metrics[RAW_LABEL]["overall"]["per_sample"]),
        "all_candidate_rows_use_train_manifest_values": all(
            row["prediction"] in row["train_candidates"] for row in candidate_rows
        ),
        "minimum_macro_dataset_task": primary["macro_dataset_task"]
        >= float(gates["minimum_macro_dataset_task"]),
        "minimum_generation_token_f1": primary["answer_mode"]["generation"]
        >= float(gates["minimum_generation_token_f1"]),
        "minimum_short_task_correct": primary["answer_mode"]["short"]
        >= float(gates["minimum_short_task_correct"]),
        "maximum_any_answer_mode_drop_vs_w28": mode_keys_match
        and all(
            primary["answer_mode"][name]
            >= baseline["answer_mode"][name]
            - float(gates["maximum_any_answer_mode_drop_vs_w28"])
            for name in baseline["answer_mode"]
        ),
        "maximum_any_dataset_drop_vs_w28": dataset_keys_match
        and all(
            primary["dataset"][name]
            >= baseline["dataset"][name]
            - float(gates["maximum_any_dataset_drop_vs_w28"])
            for name in baseline["dataset"]
        ),
        "frozen_parameters_unchanged": parameters_unchanged,
        "test_formal_and_update_boundary_preserved": True,
    }


def main() -> None:
    args = parse_args()
    protocol, audit, training_protocol, training_audit, w28_result = load_protocol(args)
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("W29 raw Development requires CUDA")
    seed = int(protocol["execution"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    spectral_audit = common.verify_spectral_sources(
        Path(training_audit["training_inputs"]["spectral_index"]["path"])
    )
    w24_protocol = json.loads(Path(training_audit["parents"]["w24_protocol"]["path"]).read_text())
    samples, metadata, loader_audit = common.load_development_data(
        w24_protocol, spectral_audit
    )
    contracts, source_audit = common.resolve_contracts(
        samples,
        metadata,
        Path(training_audit["training_inputs"]["resolved_records_index"]["path"]),
    )
    source_audit["spectral"] = spectral_audit
    expected_count = int(protocol["evaluation"]["sample_count"])
    if len(samples) != expected_count or len(metadata) != expected_count:
        raise ValueError("W29 Development sample count changed")
    candidate_result = json.loads(
        Path(training_audit["parents"]["train_only_candidate_audit"]["path"]).read_text()
    )
    groups = candidate_v7.eligible_candidate_groups(candidate_result)
    candidate_sequence = w25_eval.sequence_rows(samples, metadata, contracts, groups)
    if len(candidate_sequence) != int(protocol["evaluation"]["candidate_sample_count"]):
        raise ValueError("W29 Development candidate sample count changed")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    vocabulary = ConceptVocabulary.load(
        Path(training_audit["training_inputs"]["concept_vocabulary"]["path"])
    )
    model, model_audit = build_frozen_w29(
        training_protocol,
        training_audit,
        audit["artifacts"]["primary_checkpoint"],
        audit["artifacts"]["primary_training_protocol"]["sha256"],
        device,
    )
    versions_before = w25_eval.parameter_versions(model)
    generation_rows, routing, generation_progress = tri.resumable_evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        device,
        int(protocol["execution"]["batch_size"]),
        progress_path=Path(audit["generation_progress_path"]),
        identity=tri.answer_evaluation_identity(
            protocol_sha256=audit["protocol"]["sha256"],
            label=RAW_LABEL,
            model_sha256=audit["artifacts"]["primary_checkpoint"]["sha256"],
            samples=samples,
            metadata=metadata,
            contracts=contracts,
            batch_size=int(protocol["execution"]["batch_size"]),
        ),
        checkpoint_interval_batches=int(
            protocol["execution"]["checkpoint_interval_batches"]
        ),
        seed=seed,
    )
    candidate_source_rows, candidate_progress = candidate_v7.resumable_candidate_evaluate(
        model,
        samples,
        metadata,
        contracts,
        vocabulary,
        groups,
        device,
        int(protocol["execution"]["batch_size"]),
        progress_path=Path(audit["candidate_progress_path"]),
        identity=candidate_v7.progress_identity(
            protocol_sha256=audit["protocol"]["sha256"],
            checkpoint_sha256=audit["artifacts"]["primary_checkpoint"]["sha256"],
            candidate_audit_sha256=training_audit["parents"][
                "train_only_candidate_audit"
            ]["sha256"],
            sequence_rows=candidate_sequence,
            batch_size=int(protocol["execution"]["batch_size"]),
        ),
        checkpoint_interval_batches=int(
            protocol["execution"]["checkpoint_interval_batches"]
        ),
    )
    parameters_unchanged = w25_eval.parameter_versions(model) == versions_before
    raw_candidate_rows = candidate_source_rows[candidate_v7.PRIMARY_LABEL]
    raw_rows = candidate_v7.compose_rows(generation_rows, (raw_candidate_rows,))
    w28_rows = w28_result["cross_fitted_composite_predictions"]
    tri.assert_aligned_rows({RAW_LABEL: raw_rows, W28_LABEL: w28_rows})
    del model
    gc.collect()
    torch.cuda.empty_cache()

    rows = {RAW_LABEL: raw_rows, W28_LABEL: w28_rows}
    metrics = {label: common.grouped_metrics(value) for label, value in rows.items()}
    frozen_macro = float(
        w28_result["metrics"][W28_SOURCE_LABEL]["primary"]["macro_dataset_task"]
    )
    if not math.isclose(
        metrics[W28_LABEL]["primary"]["macro_dataset_task"],
        frozen_macro,
        abs_tol=1e-15,
    ):
        raise ValueError("W29 recomputed W28 metric differs from its frozen report")
    comparison = common.paired_primary_comparison(
        metrics[RAW_LABEL],
        metrics[W28_LABEL],
        repeats=int(protocol["comparison"]["bootstrap_repeats"]),
        seed=int(protocol["comparison"]["bootstrap_seed"]),
    )
    checks = raw_gate_checks(
        protocol,
        metrics,
        raw_candidate_rows,
        parameters_unchanged=parameters_unchanged,
    )
    primary = metrics[RAW_LABEL]["primary"]
    report = {
        "format_version": 1,
        "scope": protocol["scope"],
        "status": RESULT_STATUS,
        "raw_development_gate_passed": all(checks.values()),
        "sample_count": len(raw_rows),
        "candidate_sample_count": len(raw_candidate_rows),
        "audit": audit,
        "training_lineage_audit": training_audit,
        "source_audit": source_audit,
        "development_loader_audit": loader_audit,
        "model_audit": model_audit,
        "generation_progress_audit": generation_progress,
        "candidate_progress_audit": candidate_progress,
        "metrics": metrics,
        "paired_comparison_vs_w28": comparison,
        "worst_dataset": min(primary["dataset"].items(), key=lambda item: item[1]),
        "routing": routing,
        "decision_checks": checks,
        "generation_predictions": generation_rows,
        "candidate_predictions": raw_candidate_rows,
        "composite_predictions": raw_rows,
        "policy_audit": {
            "partition": "development",
            "development_generation_samples": len(generation_rows),
            "development_candidate_likelihood_samples": len(raw_candidate_rows),
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
            "formal_consumption_markers": 0,
            "formal_evaluation_authorized": False,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(args.output, report)
    print(
        json.dumps(
            {
                "status": report["status"],
                "raw_development_gate_passed": report["raw_development_gate_passed"],
                "primary": primary,
                "paired_comparison_vs_w28": comparison,
                "worst_dataset": report["worst_dataset"],
                "routing": routing,
                "decision_checks": checks,
                "policy_audit": report["policy_audit"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
