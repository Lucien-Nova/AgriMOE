import json
import math

import pytest
import torch

from scripts import diagnose_w35_choice_ranking_failure_v1 as diagnosis


def test_inferred_pair_margin_inverts_registered_softplus_objective():
    assert diagnosis.inferred_pair_margin(math.log(2), 0.2) == pytest.approx(0.2)
    achieved = 1.75
    loss = torch.nn.functional.softplus(torch.tensor(0.2 - achieved)).item()
    assert diagnosis.inferred_pair_margin(loss, 0.2) == pytest.approx(achieved, abs=1e-6)


def test_weighted_component_cosine_recovers_conflicting_components():
    left = torch.tensor([1.0, 0.0])
    right = torch.tensor([-0.25, 1.0])
    a, b = 0.4, 0.6
    combined = a * left + b * right
    observed = diagnosis.weighted_component_cosine(
        float(combined.norm()), float(left.norm()), float(right.norm()), a, b
    )
    expected = float(torch.nn.functional.cosine_similarity(left, right, dim=0))
    assert observed == pytest.approx(expected, abs=1e-6)


def test_letter_counts_is_explicit_and_sorted():
    rows = [
        {"target_letter": "B"},
        {"target_letter": "A"},
        {"target_letter": "B"},
    ]
    assert diagnosis.letter_counts(rows) == {"A": 1, "B": 2}


def test_choice_ce_delta_separates_content_and_eos():
    parent = {
        "means": {
            "gold_ce": 1.0,
            "content_ce": 1.8,
            "eos_ce": 0.2,
            "first_token_ce": 1.8,
        }
    }
    current = {
        "means": {
            "gold_ce": 1.1,
            "content_ce": 2.0,
            "eos_ce": 0.2,
            "first_token_ce": 2.0,
        }
    }
    result = diagnosis.ce_delta(parent, current)
    assert result["gold_ce"] == pytest.approx(0.1)
    assert result["content_contribution_to_gold_ce_delta"] == pytest.approx(0.1)
    assert result["eos_contribution_to_gold_ce_delta"] == pytest.approx(0.0)
    assert result["absolute_content_share"] == pytest.approx(1.0)


def test_choice_ce_delta_allows_float32_reduction_residual():
    parent = {
        "means": {
            "gold_ce": 1.0,
            "content_ce": 1.8,
            "eos_ce": 0.2,
            "first_token_ce": 1.8,
        }
    }
    current = {
        "means": {
            "gold_ce": 1.10000005,
            "content_ce": 2.0,
            "eos_ce": 0.2,
            "first_token_ce": 2.0,
        }
    }
    result = diagnosis.ce_delta(parent, current)
    assert result["gold_ce"] == pytest.approx(0.10000005)
    assert result["content_contribution_to_gold_ce_delta"] == pytest.approx(0.1)


def test_tensor_geometry_is_role_resolved_and_value_sensitive(monkeypatch):
    monkeypatch.setattr(diagnosis, "ROLES", ("one", "two"))
    monkeypatch.setattr(
        diagnosis,
        "role_of",
        lambda name: "one" if name.startswith("a") else "two",
    )
    left = {"a.x": torch.tensor([1.0, 0.0]), "b.x": torch.tensor([0.0, 2.0])}
    right = {"a.x": torch.tensor([1.0, 0.0]), "b.x": torch.tensor([0.0, -2.0])}
    result = diagnosis.tensor_geometry(left, right)
    assert result["one"]["cosine"] == pytest.approx(1.0)
    assert result["two"]["cosine"] == pytest.approx(-1.0)


def test_publish_refuses_to_overwrite_and_hashes_outputs(tmp_path):
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"x": 1}))
    inputs = diagnosis.Inputs()
    inputs.bind({"path": str(source), "sha256": diagnosis.sha256(source)})
    output = tmp_path / "out"
    analysis = {
        "status": "FIXTURE",
        "choice_contract": {
            "selected": [], "full_fit": [], "monitor": [],
            "selected_target_letters": {}, "full_fit_target_letters": {},
            "monitor_target_letters": {}, "selected_by_task": {},
            "full_fit_by_task": {}, "monitor_by_task": {},
        },
        "choice_monitor_ce": {
            "parent": {"means": dict.fromkeys(diagnosis.CE_KEYS, 0.0)},
            **{
                key: {
                    "means": dict.fromkeys(diagnosis.CE_KEYS, 0.0),
                    "vs_parent": {"gold_ce": 0.0, "absolute_content_share": 0.0},
                }
                for key in (
                    "control_step64", "control_step128", "generation_weight_step64",
                    "generation_weight_step128", "generation_consistency_step64",
                    "generation_consistency_step128",
                )
            },
        },
        "historical_gradient_geometry": {
            "choice_gold_vs_ranking_cosine": 1.0,
            "task8_vs_task9_total_cosine": 0.0,
            "task9_to_task8_total_norm_ratio": 1.0,
            "task9_vs_choice_total_cosine": 1.0,
            "task8_vs_choice_total_cosine": 1.0,
        },
        "training": {
            "generation_consistency": {
                "ranking_calls_by_mode": {"choice": {"count": 0}}
            }
        },
    }
    diagnosis.publish(output, analysis, inputs)
    completion = json.loads((output / "completion.json").read_text())
    assert completion["analysis_sha256"] == diagnosis.sha256(output / "analysis.json")
    assert completion["report_sha256"] == diagnosis.sha256(output / "report.md")
    with pytest.raises(FileExistsError):
        diagnosis.publish(output, analysis, inputs)
