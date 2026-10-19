from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import pytest

from scripts import wait_and_finalize_w24_v7_paper_supplement as supplement


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def protocol() -> dict:
    return {
        "status": "W24_V7_PAPER_SUPPLEMENT_PREREGISTERED",
        "implementation": {},
        "inputs": {
            "paper_evidence_v1": {
                "path": "paper.json",
                "aggregator_sha256": "aggregator",
            },
            "plantexpertvqa_project_comparison": {
                "path": "comparison.json",
                "manifest_sha256": "manifest",
                "baseline_sources": {
                    "1": {
                        "result_sha256": "baseline-result",
                        "predictions_sha256": "baseline-predictions",
                    }
                },
            },
        },
        "earthvqa_comparison_boundary": {"full_legacy_baseline_available": False},
        "execution": {"output": "supplement.json"},
    }


def paper() -> dict:
    readiness = {
        "all_authorized_v7_formal_completed": True,
        "robustness_completed": True,
        "efficiency_completed": True,
        "claim_boundaries_completed": True,
        "project_internal_comparison_completed": True,
        "cddm_and_agmmu_current_v7_explicitly_unavailable": True,
        "missing_metrics_not_filled_with_zero": True,
        "paper_evidence_ready": True,
    }
    return {
        "status": "ready",
        "current_checkpoint_sha256": supplement.CURRENT_CHECKPOINT_SHA256,
        "implementation": {"sha256": "aggregator"},
        "readiness": readiness,
        "aggregation_policy": {
            "missing_metrics_filled_with_zero": False,
            "failed_results_dropped": False,
            "old_checkpoint_metrics_relabelled_as_v7": False,
            "test_results_used_for_selection": False,
        },
        "formal": {
            "plantexpertvqa": {
                "state": "completed",
                "sample_count": 108865,
                "result": {"sha256": "current-result"},
            },
            "earthvqa_val": {"state": "completed", "sample_count": 55893},
        },
    }


def comparison() -> dict:
    baseline = {
        "label": "seed-1",
        "seed": 1,
        "source": {
            "result_sha256": "baseline-result",
            "predictions_sha256": "baseline-predictions",
        },
        "metrics": {"micro": {"task_correct": 0.2}},
        "paired_current_minus_baseline": {
            "metrics": {"task_correct": {"ci95_lower": 0.05, "ci95_upper": 0.15}}
        },
    }
    return {
        "status": supplement.COMPARISON_STATUS,
        "comparison_valid": True,
        "dataset": "PlantExpertVQA",
        "split": "test",
        "sample_count": 108865,
        "manifest": {"sha256": "manifest"},
        "current": {
            "sha256": "current-result",
            "metrics": {"micro": {"task_correct": 0.3}},
        },
        "baselines": [baseline],
        "decision": {
            "primary_metric": "micro.task_correct",
            "current": 0.3,
            "best_frozen_project_baseline_label": "seed-1",
            "best_frozen_project_baseline": 0.2,
            "absolute_improvement": 0.09999999999999998,
            "paired_ci95_lower_vs_best": 0.05,
            "paired_ci95_upper_vs_best": 0.15,
            "current_is_project_tested_sota_on_exact_retained_subset": True,
            "current_significantly_above_best_at_paired_95ci": True,
        },
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "prediction_changes": 0,
            "result_used_for_model_prompt_scorer_decoder_or_checkpoint_selection": False,
            "external_results_read": 0,
            "missing_metrics_filled_with_zero": False,
        },
    }


def test_load_protocol_verifies_registered_implementations(
    tmp_path: Path, monkeypatch
) -> None:
    implementation = tmp_path / "implementation.py"
    implementation.write_text("frozen")
    value = protocol()
    value["implementation"] = {
        "runner": {"path": "implementation.py", "sha256": digest(implementation)}
    }
    path = tmp_path / "protocol.json"
    write_json(path, value)
    monkeypatch.setattr(supplement, "WORKSPACE_ROOT", tmp_path)
    assert supplement.load_protocol(path, digest(path)) == value
    implementation.write_text("changed")
    with pytest.raises(ValueError, match="registered implementation changed"):
        supplement.load_protocol(path, digest(path))


def test_validate_paper_requires_complete_readiness() -> None:
    value = paper()
    supplement.validate_paper(value, protocol())
    value["readiness"]["efficiency_completed"] = False
    with pytest.raises(ValueError, match="paper evidence v1 contract changed"):
        supplement.validate_paper(value, protocol())


def test_validate_comparison_recomputes_decision() -> None:
    value = comparison()
    supplement.validate_comparison(value, protocol())
    value["decision"]["current_is_project_tested_sota_on_exact_retained_subset"] = False
    with pytest.raises(ValueError, match="comparison decision changed"):
        supplement.validate_comparison(value, protocol())


def test_build_report_requires_same_current_result(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr(supplement, "WORKSPACE_ROOT", tmp_path)
    value = protocol()
    paper_value = paper()
    comparison_value = comparison()
    write_json(tmp_path / "paper.json", paper_value)
    write_json(tmp_path / "comparison.json", comparison_value)
    protocol_path = tmp_path / "protocol.json"
    write_json(protocol_path, value)
    report = supplement.build_report(value, protocol_path)
    assert report["status"] == supplement.SUPPLEMENT_STATUS
    assert report["checks"]["plant_current_result_matches_paper_evidence"] is True
    assert report["policy_audit"]["model_forwards"] == 0

    comparison_value["current"]["sha256"] = "different-result"
    write_json(tmp_path / "comparison.json", comparison_value)
    with pytest.raises(ValueError, match="use different results"):
        supplement.build_report(value, protocol_path)


def test_main_once_waits_and_existing_output_is_not_overwritten(
    tmp_path: Path, monkeypatch, capsys
) -> None:
    monkeypatch.setattr(supplement, "WORKSPACE_ROOT", tmp_path)
    value = protocol()
    protocol_path = tmp_path / "protocol.json"
    write_json(protocol_path, value)
    args = argparse.Namespace(
        protocol=protocol_path,
        protocol_sha256=digest(protocol_path),
        once=True,
        poll_seconds=1.0,
    )
    monkeypatch.setattr(supplement, "parse_args", lambda: args)
    supplement.main()
    assert "waiting for supplement inputs" in capsys.readouterr().out

    output = tmp_path / "supplement.json"
    output.write_text("do-not-overwrite")
    supplement.main()
    assert output.read_text() == "do-not-overwrite"
    assert "already finalized" in capsys.readouterr().out
