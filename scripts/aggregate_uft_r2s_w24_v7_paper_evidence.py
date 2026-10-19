#!/usr/bin/env python3
"""Aggregate W24 v7 paper evidence without inventing missing metrics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from scripts import train_uft_r2s_w24_progressive_unfreeze as v1


FORMAL_STATUS = "W24_V7_FORMAL_DATASET_COMPLETED"
ROBUSTNESS_STATUS = "W24_V7_DEVELOPMENT_ROBUSTNESS_COMPLETED"
ROBUSTNESS_PROTOCOL_SHA256 = (
    "c6780e4c395fab88850f01fe139a96469b719c8b5343ac9e405ac5f811865b40"
)
ROBUSTNESS_SAMPLE_COUNT = 600
ROBUSTNESS_CONDITIONS = [
    "matched",
    "question_only",
    "same_task_shuffled",
    "blank",
]
EFFICIENCY_STATUS = "W24_V7_CONTROLLED_EFFICIENCY_COMPLETED"
EFFICIENCY_PROTOCOL_SHA256 = (
    "4fc16a720df559666253e191d52cbdc4039a981dc1600aac6709b8b762dbf6ab"
)
CLAIM_STATUS = "W24_V7_CLAIM_BOUNDARIES_AUDITED"
PROJECT_COMPARISON_STATUS = (
    "W24_V7_AGROMIND_PROJECT_BASELINE_COMPARISON_COMPLETED"
)
PROJECT_COMPARISON_SPLITS = {
    "VPR": "agromind_vpr",
    "AS": "agromind_as",
    "CO": "agromind_co",
    "OC": "agromind_oc",
    "PDD": "agromind_pdd",
    "PL": "agromind_pl",
}
CURRENT_CHECKPOINT_SHA256 = (
    "ccffd4ecfa294fa138a3892e1027eafa25abb77940b2ae75d23536daf0ef0f65"
)


FORMAL_SPECS = {
    "agromind_vpr": {
        "result": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_vpr.json",
        "progress": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_vpr.progress.pt",
        "expected_samples": 653,
        "protocol_sha256": "aa5d59d06bd800c4f57e986c36af392af2a4326b75f8daad8a756563e29347e1",
        "manifest_sha256": "6bca941b28070e518cb1716cc2a742b978c5c285bc537f557f76ce7ff09670db",
    },
    "agromind_as": {
        "result": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_as.json",
        "progress": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_as.progress.pt",
        "expected_samples": 3176,
        "protocol_sha256": "377c29730b3e39cfe8b9b981b6ee0bb9edcddeca744084b87b890722845cd84e",
        "manifest_sha256": "913db249cb5b1c3be58d4e7b92cf36ba33ff4f3f62c707d28a674e9f34539e84",
    },
    "agromind_co": {
        "result": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_co.json",
        "progress": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_co.progress.pt",
        "expected_samples": 3030,
        "protocol_sha256": "e3ae81acd387d29c8a0992a54741cd1f939bca06bdeedb4fd3d7b0afe9737132",
        "manifest_sha256": "1bd723eb5d504c93a6ffa21aab126ddb760b5586e4949f07fd1fb89f7dcce49c",
    },
    "agromind_oc": {
        "result": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_oc.json",
        "progress": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_oc.progress.pt",
        "expected_samples": 3279,
        "protocol_sha256": "20dba1fe5672a4ab2d18d54dd930d8fefa8447985899cb38acb9bb4d9e4c847a",
        "manifest_sha256": "6a73b08bc81c17509e2e498a7eb12b4c11bffa15259bfb42d91e503f51bc5687",
    },
    "agromind_pdd": {
        "result": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_pdd.json",
        "progress": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_pdd.progress.pt",
        "expected_samples": 1604,
        "protocol_sha256": "a0351a86ebfaaaca748a8dcce00aa909dd6f600ef71b968bb226b4c41a5f63a9",
        "manifest_sha256": "e4a5b6b4956cf354c21ff5c64fb2dc10be4e2660441788df27c6f6d1e3339ee6",
    },
    "agromind_pl": {
        "result": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v2/agromind_pl.json",
        "progress": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v2/agromind_pl.progress.pt",
        "expected_samples": 1141,
        "protocol_sha256": "2d029add7b7b367334bad14b64e5b7199744cdb92f8f27c98776bf7f03b8253b",
        "manifest_sha256": "22c69c794938604afc0ef5fb5cd692ee88de1ee306da556b69b43c45f3640c6e",
        "failure": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/agromind_pl.failed_attempt_v1.json",
        "retry_protocol": "实验方案/AgriMoE_UFT-R2-S_W24_v7_AgroMindPL混合预算修复正式重试协议_v2.json",
    },
    "plantexpertvqa": {
        "result": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/plantexpertvqa.json",
        "progress": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/plantexpertvqa.progress.pt",
        "expected_samples": 108865,
        "protocol_sha256": "b448e7dcddefb9eab8cfb787fe7f951664f6ca1e9aff4d1e1a210a2819c3e5b8",
        "manifest_sha256": "7047953cbfb59d39e7d9d83682ef6cd2a1ce030f70efa8877e808f5675b81154",
    },
    "earthvqa_val": {
        "result": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/earthvqa_val.json",
        "progress": "AgriMoE/outputs/uft_r2s_w24_v7_formal_v1/earthvqa_val.progress.pt",
        "expected_samples": 55893,
        "protocol_sha256": "6c3148bb0de4f61c9b490b45a3f1d20bb1c7b41dff893f44ddcc045d1973d4f7",
        "manifest_sha256": "7d19329de76e7c155d372e695da89dc5474a1553c2479a77993ae28374fd467b",
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--require-complete", action="store_true")
    return parser.parse_args()


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    retained = {
        key: metrics[key]
        for key in ("sample_count", "micro", "macro_task", "bbox")
        if key in metrics
    }
    if not retained or any(value is None for key, value in retained.items() if key != "bbox"):
        raise ValueError("completed formal result lacks compact metrics")
    return retained


def checkpoint_from_result(result: dict[str, Any]) -> str | None:
    return (
        result.get("audit", {})
        .get("artifacts", {})
        .get("checkpoint", {})
        .get("sha256")
    )


def completed_formal_state(
    result: dict[str, Any], *, dataset_key: str, expected_samples: int
) -> dict[str, Any]:
    policy = result.get("policy_audit", {})
    progress = result.get("progress_audit", {})
    marker = result.get("consumption_marker_audit", {})
    if (
        result.get("status") != FORMAL_STATUS
        or result.get("dataset_key") != dataset_key
        or int(result.get("sample_count", -1)) != expected_samples
        or checkpoint_from_result(result) != CURRENT_CHECKPOINT_SHA256
        or result.get("evaluation_role", {}).get("selection_use") != "report_only"
        or policy.get("result_use") != "report_only"
        or policy.get("optimizer_steps") != 0
        or policy.get("parameter_updates") != 0
        or policy.get("parameter_prompt_scorer_checkpoint_selection_from_result")
        is not False
        or int(policy.get("formal_teacher_forced_sample_forwards", -1))
        != expected_samples
        or int(policy.get("formal_decoding_sample_forwards", -1))
        != expected_samples
        or int(progress.get("sample_count", -1)) != expected_samples
        or not progress.get("sha256")
        or not marker.get("sha256")
    ):
        raise ValueError(f"completed formal result contract changed: {dataset_key}")
    return {
        "state": "completed",
        "sample_count": expected_samples,
        "evaluation_role": result["evaluation_role"],
        "manifest": result["manifest"],
        "metrics": compact_metrics(result["metrics"]),
        "routing": result.get("routing"),
        "decoder_counts": result.get("decoder_counts"),
        "protocol": result["protocol"],
    }


def progress_state(path: Path, expected_samples: int) -> dict[str, Any]:
    progress = torch.load(path, map_location="cpu", weights_only=False)
    rows = progress.get("rows")
    next_index = int(progress.get("next_sequence_index", -1))
    if not isinstance(rows, dict) or next_index != len(rows):
        raise ValueError("formal progress is not an exact prefix")
    if not 0 <= next_index < expected_samples:
        raise ValueError("formal progress count is outside the registered dataset")
    return {
        "state": "running",
        "completed_samples": next_index,
        "expected_samples": expected_samples,
        "processed_batch_count": int(progress["processed_batch_count"]),
        "resume_count": int(progress["resume_count"]),
        "progress_sha256": sha256_file(path),
    }


def formal_state(dataset_key: str, specification: dict[str, Any]) -> dict[str, Any]:
    result_path = v1.resolve_workspace_path(specification["result"])
    progress_path = v1.resolve_workspace_path(specification["progress"])
    expected_samples = int(specification["expected_samples"])
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if (
            result.get("protocol", {}).get("sha256")
            != specification["protocol_sha256"]
            or result.get("manifest", {}).get("sha256")
            != specification["manifest_sha256"]
        ):
            raise ValueError(f"formal protocol or manifest changed: {dataset_key}")
        state = completed_formal_state(
            result, dataset_key=dataset_key, expected_samples=expected_samples
        )
        state["result"] = {
            "path": str(result_path.resolve()),
            "sha256": sha256_file(result_path),
        }
        return state
    if progress_path.exists():
        progress = torch.load(progress_path, map_location="cpu", weights_only=False)
        identity = progress.get("identity", {})
        if (
            identity.get("dataset") != dataset_key
            or identity.get("protocol_sha256") != specification["protocol_sha256"]
            or identity.get("manifest_sha256") != specification["manifest_sha256"]
            or identity.get("checkpoint_sha256") != CURRENT_CHECKPOINT_SHA256
            or int(identity.get("sample_count", -1)) != expected_samples
        ):
            raise ValueError(f"formal progress identity changed: {dataset_key}")
        return progress_state(progress_path, expected_samples)
    failure = specification.get("failure")
    if failure is not None:
        failure_path = v1.resolve_workspace_path(failure)
        retry_path = v1.resolve_workspace_path(specification["retry_protocol"])
        if failure_path.exists() and retry_path.exists():
            return {
                "state": "failed_retry_registered",
                "expected_samples": expected_samples,
                "failure": {
                    "path": str(failure_path.resolve()),
                    "sha256": sha256_file(failure_path),
                },
                "retry_protocol": {
                    "path": str(retry_path.resolve()),
                    "sha256": sha256_file(retry_path),
                },
                "metrics": "unavailable",
            }
    return {
        "state": "missing",
        "expected_samples": expected_samples,
        "metrics": "unavailable",
    }


def optional_result_state(
    relative: str, expected_status: str, *, progress_relative: str | None = None
) -> dict[str, Any]:
    result_path = v1.resolve_workspace_path(relative)
    if result_path.exists():
        result = json.loads(result_path.read_text())
        if result.get("status") != expected_status:
            raise ValueError(f"result has unexpected status: {result_path}")
        return {
            "state": "completed",
            "result": {
                "path": str(result_path.resolve()),
                "sha256": sha256_file(result_path),
            },
            "payload": result,
        }
    if progress_relative is not None:
        progress_path = v1.resolve_workspace_path(progress_relative)
        if progress_path.exists():
            progress = torch.load(progress_path, map_location="cpu", weights_only=False)
            next_index = int(progress.get("next_index", -1))
            rows = progress.get("rows")
            if not isinstance(rows, list) or len(rows) != next_index:
                raise ValueError("optional result progress is not an exact prefix")
            return {
                "state": "running",
                "completed_samples": next_index,
                "expected_samples": int(progress["identity"]["sample_count"]),
                "processed_batch_count": int(progress["processed_batch_count"]),
                "resume_count": int(progress["resume_count"]),
                "progress_sha256": sha256_file(progress_path),
            }
    return {"state": "missing", "metrics": "unavailable"}


def controlled_efficiency_state(relative: str) -> dict[str, Any]:
    result_path = v1.resolve_workspace_path(relative)
    if not result_path.exists():
        return {"state": "missing", "metrics": "unavailable"}
    result = json.loads(result_path.read_text())
    contracts = result.get("input_contracts", {})
    policy = result.get("policy_audit", {})
    parameters = result.get("parameters", {})
    checks = result.get("checks", {})
    if (
        result.get("status") != EFFICIENCY_STATUS
        or result.get("protocol", {}).get("sha256") != EFFICIENCY_PROTOCOL_SHA256
        or not contracts
        or not all(
            "raw_image_shape_per_sample" in contract
            and "online_visual_token_count_per_sample" in contract
            for contract in contracts.values()
        )
        or int(parameters.get("trainable_parameters", -1)) != 0
        or checks.get("gpu_idle_gate_passed") is not True
        or policy.get("formal_or_test_forwards") != 0
        or policy.get("parameter_updates") != 0
    ):
        raise ValueError("controlled raw-image efficiency contract changed")
    return {
        "state": "completed",
        "result": {
            "path": str(result_path.resolve()),
            "sha256": sha256_file(result_path),
        },
        "payload": result,
    }


def controlled_robustness_state(
    relative: str, *, progress_relative: str
) -> dict[str, Any]:
    result_path = v1.resolve_workspace_path(relative)
    if result_path.exists():
        result = json.loads(result_path.read_text())
        identity = result.get("identity", {})
        policy = result.get("policy_audit", {})
        checks = result.get("checks", {})
        if (
            result.get("status") != ROBUSTNESS_STATUS
            or result.get("sample_count") != ROBUSTNESS_SAMPLE_COUNT
            or result.get("conditions") != ROBUSTNESS_CONDITIONS
            or identity.get("protocol_sha256") != ROBUSTNESS_PROTOCOL_SHA256
            or identity.get("checkpoint_sha256") != CURRENT_CHECKPOINT_SHA256
            or identity.get("sample_count") != ROBUSTNESS_SAMPLE_COUNT
            or identity.get("conditions") != ROBUSTNESS_CONDITIONS
            or not checks
            or not all(checks.values())
            or policy.get("partition") != "internal_validation"
            or policy.get("parameter_updates") != 0
            or policy.get("formal_test_forwards") != 0
            or policy.get("post_result_selection") is not False
        ):
            raise ValueError("controlled visual-causal robustness contract changed")
        return {
            "state": "completed",
            "result": {
                "path": str(result_path.resolve()),
                "sha256": sha256_file(result_path),
            },
            "payload": result,
        }
    progress_path = v1.resolve_workspace_path(progress_relative)
    if not progress_path.exists():
        return {"state": "missing", "metrics": "unavailable"}
    progress = torch.load(progress_path, map_location="cpu", weights_only=False)
    identity = progress.get("identity", {})
    if (
        identity.get("protocol_sha256") != ROBUSTNESS_PROTOCOL_SHA256
        or identity.get("checkpoint_sha256") != CURRENT_CHECKPOINT_SHA256
        or identity.get("sample_count") != ROBUSTNESS_SAMPLE_COUNT
        or identity.get("conditions") != ROBUSTNESS_CONDITIONS
    ):
        raise ValueError("controlled robustness progress identity changed")
    rows = progress.get("rows")
    next_index = int(progress.get("next_index", -1))
    if (
        not isinstance(rows, list)
        or next_index != len(rows)
        or not 0 <= next_index < ROBUSTNESS_SAMPLE_COUNT
    ):
        raise ValueError("controlled robustness progress is not an exact prefix")
    return {
        "state": "running",
        "completed_samples": next_index,
        "expected_samples": ROBUSTNESS_SAMPLE_COUNT,
        "processed_batch_count": int(progress["processed_batch_count"]),
        "resume_count": int(progress["resume_count"]),
        "progress_sha256": sha256_file(progress_path),
        "progress_protocol_sha256": identity["protocol_sha256"],
        "progress_checkpoint_sha256": identity["checkpoint_sha256"],
    }


def readiness(
    formal: dict[str, dict[str, Any]],
    robustness: dict[str, Any],
    efficiency: dict[str, Any],
    claims: dict[str, Any],
    project_comparison: dict[str, Any],
) -> dict[str, bool]:
    checks = {
        "all_authorized_v7_formal_completed": all(
            value["state"] == "completed" for value in formal.values()
        ),
        "robustness_completed": robustness["state"] == "completed",
        "efficiency_completed": efficiency["state"] == "completed",
        "claim_boundaries_completed": claims["state"] == "completed",
        "project_internal_comparison_completed": project_comparison["state"]
        == "completed",
        "cddm_and_agmmu_current_v7_explicitly_unavailable": True,
        "missing_metrics_not_filled_with_zero": True,
    }
    return {**checks, "paper_evidence_ready": all(checks.values())}


def strip_payload(state: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
    output = {key: value for key, value in state.items() if key != "payload"}
    if state.get("state") == "completed":
        payload = state["payload"]
        for key in keys:
            if key in payload:
                output[key] = payload[key]
    return output


def validate_project_comparison(
    result: dict[str, Any], formal: dict[str, dict[str, Any]]
) -> None:
    policy = result.get("policy_audit", {})
    splits = result.get("splits", {})
    if (
        result.get("status") != PROJECT_COMPARISON_STATUS
        or result.get("comparison_valid") is not True
        or set(splits) != set(PROJECT_COMPARISON_SPLITS)
        or policy.get("model_forwards") != 0
        or policy.get("parameter_updates") != 0
        or policy.get("prediction_changes") != 0
        or policy.get("result_used_for_model_prompt_scorer_or_decoder_selection")
        is not False
        or policy.get("external_results_read") != 0
        or policy.get("missing_metrics_filled_with_zero") is not False
    ):
        raise ValueError("project comparison policy or split contract changed")
    sota_splits = []
    for split, formal_key in PROJECT_COMPARISON_SPLITS.items():
        row = splits[split]
        formal_row = formal[formal_key]
        if formal_row.get("state") != "completed":
            raise ValueError("project comparison precedes its current formal result")
        sample_count = int(row.get("sample_count", -1))
        current = row.get("current", {})
        baselines = row.get("baselines", [])
        decision = row.get("decision", {})
        current_score = float(current.get("metrics", {}).get("micro", {}).get("task_correct", -1))
        if (
            sample_count != formal_row["sample_count"]
            or current.get("sha256") != formal_row["result"]["sha256"]
            or int(current.get("metrics", {}).get("sample_count", -1)) != sample_count
            or not baselines
            or any(
                int(baseline.get("retained_intersection_count", -1)) != sample_count
                or int(baseline.get("metrics", {}).get("sample_count", -1))
                != sample_count
                for baseline in baselines
            )
            or current_score
            != float(formal_row["metrics"]["micro"]["task_correct"])
        ):
            raise ValueError(f"project comparison identity changed: {split}")
        best_score = max(
            float(baseline["metrics"]["micro"]["task_correct"])
            for baseline in baselines
        )
        is_sota = current_score > best_score
        if (
            float(decision.get("current", -1)) != current_score
            or float(decision.get("best_frozen_project_baseline", -1)) != best_score
            or decision.get(
                "current_is_project_tested_sota_on_exact_retained_subset"
            )
            is not is_sota
        ):
            raise ValueError(f"project comparison decision changed: {split}")
        if is_sota:
            sota_splits.append(split)
    summary = result.get("summary", {})
    if (
        int(summary.get("compared_split_count", -1)) != len(PROJECT_COMPARISON_SPLITS)
        or int(summary.get("project_tested_sota_split_count", -1))
        != len(sota_splits)
        or summary.get("project_tested_sota_splits") != sota_splits
    ):
        raise ValueError("project comparison summary changed")


def project_comparison_state(
    relative: str, formal: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    path = v1.resolve_workspace_path(relative)
    if not path.exists():
        return {"state": "missing", "metrics": "unavailable"}
    result = json.loads(path.read_text())
    validate_project_comparison(result, formal)
    return {
        "state": "completed",
        "result": {"path": str(path.resolve()), "sha256": sha256_file(path)},
        "payload": result,
    }


def build_report() -> dict[str, Any]:
    formal = {
        key: formal_state(key, specification)
        for key, specification in FORMAL_SPECS.items()
    }
    robustness_raw = controlled_robustness_state(
        "AgriMoE/outputs/uft_r2s_w24_v7_development_robustness_v2/result.json",
        progress_relative=(
            "AgriMoE/outputs/uft_r2s_w24_v7_development_robustness_v2/"
            "result.progress.pt"
        ),
    )
    efficiency_raw = controlled_efficiency_state(
        "AgriMoE/outputs/uft_r2s_w24_v7_efficiency_v1/result.json"
    )
    claims_raw = optional_result_state(
        "AgriMoE/outputs/uft_r2s_w24_v7_claim_boundaries_v1/result.json",
        CLAIM_STATUS,
    )
    comparison_raw = project_comparison_state(
        (
            "AgriMoE/outputs/uft_r2s_w24_v7_project_comparisons_v1/"
            "agromind_exact_retained.json"
        ),
        formal,
    )
    robust = strip_payload(
        robustness_raw,
        ("sample_count", "conditions", "metrics", "causal_diagnostics", "checks"),
    )
    efficiency = strip_payload(
        efficiency_raw,
        (
            "parameters",
            "hardware_preload",
            "hardware_runtime",
            "input_contracts",
            "measurements",
            "checks",
        ),
    )
    claims = strip_payload(claims_raw, ("training_datasets", "benchmarks", "checks"))
    comparison = strip_payload(
        comparison_raw,
        ("comparison_valid", "splits", "summary", "policy_audit"),
    )
    ready = readiness(formal, robust, efficiency, claims, comparison)
    return {
        "format_version": 1,
        "scope": "W24 v7 current project paper-evidence aggregation",
        "status": "ready" if ready["paper_evidence_ready"] else "incomplete",
        "current_checkpoint_sha256": CURRENT_CHECKPOINT_SHA256,
        "formal": formal,
        "unavailable_for_current_v7": {
            "cddm_retained_test": {
                "state": "unavailable",
                "reason": "one-time set consumed by a different W24 checkpoint",
                "old_metric_attributed_to_current_v7": False,
            },
            "agmmu_filtered_eval": {
                "state": "unavailable",
                "reason": "one-time set consumed by a different W24 checkpoint",
                "old_metric_attributed_to_current_v7": False,
            },
        },
        "robustness": robust,
        "efficiency": efficiency,
        "claim_boundaries": claims,
        "project_internal_comparison": comparison,
        "readiness": ready,
        "aggregation_policy": {
            "missing_metrics_filled_with_zero": False,
            "failed_results_dropped": False,
            "old_checkpoint_metrics_relabelled_as_v7": False,
            "test_results_used_for_selection": False,
        },
    }


def main() -> None:
    args = parse_args()
    report = build_report()
    if args.require_complete and report["status"] != "ready":
        raise RuntimeError(f"W24 v7 paper evidence is incomplete: {report['readiness']}")
    if args.output is not None:
        output = args.output.resolve()
        if output.exists():
            raise FileExistsError(f"refusing to overwrite paper evidence: {output}")
        output.parent.mkdir(parents=True, exist_ok=True)
        report["implementation"] = {
            "path": str(Path(__file__).resolve()),
            "sha256": sha256_file(Path(__file__).resolve()),
        }
        atomic_write_json(output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
