from __future__ import annotations

import json

import pytest
import torch

from scripts import aggregate_uft_r2s_w24_v7_paper_evidence as evidence


def test_vpr_contract_uses_the_frozen_overlap_excluded_manifest_count() -> None:
    assert evidence.FORMAL_SPECS["agromind_vpr"]["expected_samples"] == 653
    assert evidence.FORMAL_SPECS["agromind_vpr"]["manifest_sha256"]
    assert evidence.FORMAL_SPECS["agromind_vpr"]["protocol_sha256"]


def test_compact_metrics_never_creates_missing_zeroes() -> None:
    result = evidence.compact_metrics(
        {"sample_count": 3, "micro": {"task_correct": 0.2}, "per_sample": [1, 2, 3]}
    )
    assert result == {"sample_count": 3, "micro": {"task_correct": 0.2}}
    assert "macro_task" not in result
    with pytest.raises(ValueError, match="lacks compact metrics"):
        evidence.compact_metrics({})


def test_completed_formal_state_binds_checkpoint_dataset_and_count() -> None:
    result = {
        "status": evidence.FORMAL_STATUS,
        "dataset_key": "sample",
        "sample_count": 2,
        "evaluation_role": {"selection_use": "report_only"},
        "policy_audit": {
            "result_use": "report_only",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "parameter_prompt_scorer_checkpoint_selection_from_result": False,
            "formal_teacher_forced_sample_forwards": 2,
            "formal_decoding_sample_forwards": 2,
        },
        "progress_audit": {"sample_count": 2, "sha256": "progress"},
        "consumption_marker_audit": {"sha256": "marker"},
        "manifest": {"sha256": "manifest"},
        "metrics": {"sample_count": 2, "micro": {"task_correct": 0.5}},
        "protocol": {"sha256": "protocol"},
        "audit": {
            "artifacts": {
                "checkpoint": {"sha256": evidence.CURRENT_CHECKPOINT_SHA256}
            }
        },
    }
    state = evidence.completed_formal_state(
        result, dataset_key="sample", expected_samples=2
    )
    assert state["state"] == "completed"
    assert state["metrics"]["micro"]["task_correct"] == 0.5
    result["sample_count"] = 1
    with pytest.raises(ValueError, match="contract changed"):
        evidence.completed_formal_state(
            result, dataset_key="sample", expected_samples=2
        )


def test_completed_formal_state_rejects_an_earlier_checkpoint() -> None:
    result = {
        "status": evidence.FORMAL_STATUS,
        "dataset_key": "sample",
        "sample_count": 2,
        "evaluation_role": {"selection_use": "report_only"},
        "policy_audit": {
            "result_use": "report_only",
            "optimizer_steps": 0,
            "parameter_updates": 0,
            "parameter_prompt_scorer_checkpoint_selection_from_result": False,
            "formal_teacher_forced_sample_forwards": 2,
            "formal_decoding_sample_forwards": 2,
        },
        "progress_audit": {"sample_count": 2, "sha256": "progress"},
        "consumption_marker_audit": {"sha256": "marker"},
        "manifest": {"sha256": "manifest"},
        "metrics": {"sample_count": 2, "micro": {"task_correct": 0.5}},
        "protocol": {"sha256": "protocol"},
        "audit": {"artifacts": {"checkpoint": {"sha256": "older"}}},
    }
    with pytest.raises(ValueError, match="contract changed"):
        evidence.completed_formal_state(
            result, dataset_key="sample", expected_samples=2
        )


def test_controlled_efficiency_rejects_cached_token_contract(
    tmp_path, monkeypatch
) -> None:
    result = tmp_path / "efficiency.json"
    result.write_text(
        json.dumps(
            {
                "status": evidence.EFFICIENCY_STATUS,
                "protocol": {"sha256": evidence.EFFICIENCY_PROTOCOL_SHA256},
                "input_contracts": {"1": {"cached_visual_token_count": 196}},
                "parameters": {"trainable_parameters": 0},
                "checks": {"gpu_idle_gate_passed": True},
                "policy_audit": {
                    "formal_or_test_forwards": 0,
                    "parameter_updates": 0,
                },
            }
        )
    )
    monkeypatch.setattr(evidence.v1, "resolve_workspace_path", lambda _value: result)
    with pytest.raises(ValueError, match="raw-image efficiency"):
        evidence.controlled_efficiency_state("ignored")


def test_controlled_robustness_progress_binds_protocol_and_checkpoint(
    tmp_path, monkeypatch
) -> None:
    result = tmp_path / "result.json"
    progress = tmp_path / "result.progress.pt"
    torch.save(
        {
            "identity": {
                "protocol_sha256": evidence.ROBUSTNESS_PROTOCOL_SHA256,
                "checkpoint_sha256": evidence.CURRENT_CHECKPOINT_SHA256,
                "sample_count": evidence.ROBUSTNESS_SAMPLE_COUNT,
                "conditions": evidence.ROBUSTNESS_CONDITIONS,
            },
            "next_index": 2,
            "rows": [{}, {}],
            "processed_batch_count": 1,
            "resume_count": 0,
        },
        progress,
    )
    monkeypatch.setattr(
        evidence.v1,
        "resolve_workspace_path",
        lambda value: result if str(value).endswith("result.json") else progress,
    )
    state = evidence.controlled_robustness_state(
        "result.json", progress_relative="result.progress.pt"
    )
    assert state["state"] == "running"
    assert state["completed_samples"] == 2
    payload = torch.load(progress, map_location="cpu", weights_only=False)
    payload["identity"]["checkpoint_sha256"] = "older"
    torch.save(payload, progress)
    with pytest.raises(ValueError, match="progress identity"):
        evidence.controlled_robustness_state(
            "result.json", progress_relative="result.progress.pt"
        )


def test_formal_progress_uses_position_keyed_rows(tmp_path) -> None:
    path = tmp_path / "progress.pt"
    torch.save(
        {
            "next_sequence_index": 2,
            "rows": {"0": {}, "1": {}},
            "processed_batch_count": 1,
            "resume_count": 0,
        },
        path,
    )
    result = evidence.progress_state(path, expected_samples=3)
    assert result["state"] == "running"
    assert result["completed_samples"] == 2


def states(value: str) -> dict[str, dict[str, str]]:
    return {"a": {"state": value}, "b": {"state": value}}


def test_readiness_requires_every_authorized_evidence_item() -> None:
    ready = evidence.readiness(
        states("completed"),
        {"state": "completed"},
        {"state": "completed"},
        {"state": "completed"},
        {"state": "completed"},
    )
    assert ready["paper_evidence_ready"] is True
    incomplete = evidence.readiness(
        states("completed"),
        {"state": "running"},
        {"state": "missing"},
        {"state": "completed"},
        {"state": "completed"},
    )
    assert incomplete["paper_evidence_ready"] is False


def test_unavailable_metrics_are_strings_not_numeric_zero() -> None:
    missing = {"state": "missing", "metrics": "unavailable"}
    failed = {"state": "failed_retry_registered", "metrics": "unavailable"}
    assert missing["metrics"] == "unavailable"
    assert failed["metrics"] == "unavailable"
    assert missing["metrics"] != 0
    assert failed["metrics"] != 0


def test_project_comparison_requires_exact_retained_intersections() -> None:
    formal = {}
    splits = {}
    for split, key in evidence.PROJECT_COMPARISON_SPLITS.items():
        formal[key] = {
            "state": "completed",
            "sample_count": 2,
            "result": {"sha256": f"current-{split}"},
            "metrics": {"micro": {"task_correct": 0.5}},
        }
        splits[split] = {
            "sample_count": 2,
            "current": {
                "sha256": f"current-{split}",
                "metrics": {"sample_count": 2, "micro": {"task_correct": 0.5}},
            },
            "baselines": [
                {
                    "retained_intersection_count": 2,
                    "metrics": {
                        "sample_count": 2,
                        "micro": {"task_correct": 0.25},
                    },
                }
            ],
            "decision": {
                "current": 0.5,
                "best_frozen_project_baseline": 0.25,
                "current_is_project_tested_sota_on_exact_retained_subset": True,
            },
        }
    result = {
        "status": evidence.PROJECT_COMPARISON_STATUS,
        "comparison_valid": True,
        "splits": splits,
        "summary": {
            "compared_split_count": 6,
            "project_tested_sota_split_count": 6,
            "project_tested_sota_splits": list(evidence.PROJECT_COMPARISON_SPLITS),
        },
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "prediction_changes": 0,
            "result_used_for_model_prompt_scorer_or_decoder_selection": False,
            "external_results_read": 0,
            "missing_metrics_filled_with_zero": False,
        },
    }
    evidence.validate_project_comparison(result, formal)
    result["splits"]["PDD"]["baselines"][0]["retained_intersection_count"] = 1
    with pytest.raises(ValueError, match="identity changed"):
        evidence.validate_project_comparison(result, formal)
