"""CPU-only contract tests for the fixed canonical Development interface."""
from __future__ import annotations

import importlib.util
from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace

import pytest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "agrimoe_canonical_contract_dev", ROOT / "scripts/evaluate_agrimoe_canonical_contract_dev.py",
)
assert SPEC and SPEC.loader
canonical = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(canonical)


def _records(value: float = 0.5) -> list[dict[str, object]]:
    return [
        {
            "id_sha256": str(index),
            "dataset": "cddm",
            "task": 0,
            "answer_mode": "short",
            "numeric_f1": value,
            "parsedcorrect": True,
            "parsefail": False,
            "predwords": 1,
            "prediction_sha256": "prediction-sha",
        }
        for index in range(256)
    ]


def test_default_cli_is_validate_and_contract_is_non_promoting():
    args = canonical.parse_args(["--output-dir", "outputs/agrimoe_canonical_contract_dev_test"])
    assert args.mode == "validate"
    assert args.arm is None
    assert (
        canonical.CONFIG_SHA256
        == "230891d5328b0c7008fe414f762ce6f51397480d024d6ecc1a711d0826ae0a6b"
    )
    assert canonical.RESOURCE_CONTRACT["memory_fraction"] == 0.25
    assert canonical.RESOURCE_CONTRACT["load_min_free_mib"] == 14000
    assert canonical.RESOURCE_CONTRACT["resident_min_free_mib"] == 6000


def test_eval_capacity_fix_only_changes_moe_after_arm_configuration():
    @dataclass(frozen=True)
    class RouteConfig:
        capacity_factor: float = 1.25

    original = RouteConfig()
    layer = SimpleNamespace(config=original, router=SimpleNamespace(config=original))
    model = SimpleNamespace(moe_controller=SimpleNamespace(layers=[layer]))

    assert canonical.set_eval_capacity_factor(model, "token_moe") == pytest.approx(2.0)
    assert layer.config.capacity_factor == pytest.approx(2.0)
    assert layer.router.config.capacity_factor == pytest.approx(2.0)
    assert original.capacity_factor == pytest.approx(1.25)
    assert canonical.set_eval_capacity_factor(SimpleNamespace(moe_controller=None), "dense") is None


def test_summary_is_numeric_only_and_exactly_256():
    summary = canonical.summarize(_records())
    assert summary["count"] == 256
    assert summary["macro_dataset_task_answer_token_f1"] == pytest.approx(0.5)
    assert set(summary["groups"]) == {"cddm::task_0"}
    assert summary["groups"]["cddm::task_0"]["count"] == 256
    assert "prediction" not in _records()[0]
    assert isinstance(_records()[0]["prediction_sha256"], str)
    assert "reference" not in _records()[0]


def test_rawright_gate_uses_groupmeans_and_never_ci():
    new = canonical.summarize(_records(0.53))
    old = {
        "count": 256,
        "macro_dataset_task_token_f1": 0.50,
        "groups": {"cddm::task_0": {"count": 256, "token_f1": 0.50}},
    }
    delta = canonical._delta(new, old)
    assert delta["macro_answer_token_f1_delta"] == pytest.approx(0.03)
    assert delta["screen_pass"] is True
    assert delta["paired_ci"] is None


def test_score_output_uses_answer_token_f1_and_stores_no_text():
    pytest.importorskip("rasterio")
    sample = SimpleNamespace(
        stage2=SimpleNamespace(
            sample_id="cddm::numeric-fixture", semantics=SimpleNamespace(task_id=0),
        ),
        answer_mode="short",
        valid_letters=(),
        options=(),
        answer="tomato",
    )
    row = canonical.score_output(sample, "tomato")
    assert row["numeric_f1"] == pytest.approx(1.0)
    assert row["parsedcorrect"] is True
    assert row["parsefail"] is False
    assert "prediction" not in row
    assert "reference" not in row
    assert len(row["prediction_sha256"]) == 64


def test_numeric_records_reject_duplicate_ids_or_raw_text():
    rows = _records()
    rows[1]["id_sha256"] = rows[0]["id_sha256"]
    with pytest.raises(ValueError, match="duplicated"):
        canonical.summarize(rows)
    rows = _records()
    rows[0]["numeric_f1"] = float("nan")
    with pytest.raises(ValueError, match="numeric F1"):
        canonical.summarize(rows)
    rows = _records()
    rows[0]["reference"] = "private"
    with pytest.raises(ValueError, match="raw text"):
        canonical.summarize(rows)


def test_delta_rejects_same_keys_but_different_cohort_counts():
    new = canonical.summarize(_records())
    old = {
        "macro_dataset_task_token_f1": 0.5,
        "groups": {"cddm::task_0": {"count": 255, "token_f1": 0.5}},
    }
    with pytest.raises(ValueError, match="counts differ"):
        canonical._delta(new, old)


def test_resource_owner_is_not_guessed_by_default():
    assert canonical.RESOURCE_CONTRACT["approved_owner_uids"] == []
    args = canonical.parse_args(["--output-dir", "outputs/agrimoe_canonical_contract_dev_t"])
    assert args.protocol is None and args.protocol_sha256 is None
