import copy
import json
from types import SimpleNamespace

import pytest

from scripts import evaluate_w35_equal_exposure_outputs as runner


def public_cohort():
    return [
        {"sample_id": str(i), "prediction": "unchanged", "answer_mode": "numeric"}
        for i in range(332)
    ]


def setup_barrier():
    cases = [
        {"name": name}
        for name in ("parent", "accumulation_4_exposure_0064", "accumulation_32_exposure_0064")
    ]
    raw = {c["name"]: public_cohort() for c in cases}
    prepared = {
        "plans": [{"sample_id": str(i)} for i in range(332)],
        "records": [{"sample": SimpleNamespace(answer=f"ref-{i}")} for i in range(332)],
    }
    return raw, cases, prepared


def test_all_cases_and_all_samples_precede_reference_scoring_without_input_mutation():
    raw, cases, prepared = setup_barrier()
    original = copy.deepcopy(raw)
    scored = runner.attach_references(raw, cases, prepared)
    assert raw == original
    assert set(scored) == set(raw)
    assert all(len(rows) == 332 for rows in scored.values())
    for rows in scored.values():
        assert [r["reference"] for r in rows] == [f"ref-{i}" for i in range(332)]
        assert all(r["prediction"] == "unchanged" for r in rows)


@pytest.mark.parametrize(
    "fault", ["missing_case", "missing_row", "reorder", "duplicate", "reference", "answer"]
)
def test_partial_or_label_contaminated_raw_outputs_fail_before_reference_access(fault):
    raw, cases, prepared = setup_barrier()

    class NoReference:
        @property
        def answer(self):
            raise AssertionError("Reference was consulted before the complete barrier")

    prepared["records"] = [{"sample": NoReference()} for _ in range(332)]
    name = cases[-1]["name"]
    if fault == "missing_case":
        del raw[name]
    elif fault == "missing_row":
        raw[name].pop()
    elif fault == "reorder":
        raw[name].reverse()
    elif fault == "duplicate":
        raw[name][1] = raw[name][0]
    else:
        raw[name][0][fault] = "must-not-enter-public-output"
    with pytest.raises(ValueError):
        runner.attach_references(raw, cases, prepared)


def test_reference_cohort_cannot_be_truncated():
    raw, cases, prepared = setup_barrier()
    prepared["records"].pop()
    with pytest.raises(ValueError, match="reference cohort"):
        runner.attach_references(raw, cases, prepared)


def test_cpu_gpu_visibility_and_hash_fail_closed(tmp_path, monkeypatch):
    path = tmp_path / "config.json"
    path.write_text("{}")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2")
    with pytest.raises(PermissionError):
        runner.load_registration(path, "wrong", "cpu")
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    with pytest.raises(PermissionError):
        runner.load_registration(path, "wrong", "gpu")
    with pytest.raises(ValueError):
        runner.load_registration(path, "wrong", "cpu")


@pytest.mark.parametrize(
    "field,value",
    [
        ("sample_count", 331),
        ("parameter_updates", False),
        ("development_forwards", 1),
        ("test_forwards", 1),
        ("automatic_promotion", True),
        ("decoder_variant", "canonical_native"),
        ("case_policy", "best_only"),
        ("cuda_memory_fraction", 0.8),
    ],
)
def test_complete_output_contract_cannot_be_relaxed(tmp_path, monkeypatch, field, value):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    path = tmp_path / "config.json"
    path.write_text(json.dumps({**runner.FIXED, field: value}))
    with pytest.raises(ValueError, match=field):
        runner.load_registration(path, runner.sha256(path), "cpu")


def ce_example():
    policy = {
        "max_relative_regression": 0.1,
        "absolute_regression_floor": 0.02,
        "minimum_relative_improvement": 0.01,
        "patience": 2,
    }

    def report(value):
        return {
            "count": 332,
            "means": {"gold_ce": value},
            "by_task_mode": {"D::T::short": {"gold_ce": value, "content_ce": value}},
        }

    before = report(1.0)
    baseline = runner.training_runner.monitor_metrics(before)
    snapshots = [{"step": step, "exposures": step * 4} for step in (0, 16, 32, 48)]
    history = [{"step": 0, "exposures": 0, "metrics": baseline, "parent_reference": True}]
    reports = {step: report(0.95) for step in (16, 32, 48)}
    best, stale = baseline, 0
    for snapshot in snapshots[1:]:
        metrics = runner.training_runner.monitor_metrics(reports[snapshot["step"]])
        decision = runner.training_runner.early_stop_decision(
            baseline, best, metrics, stale, policy
        )
        stale = decision["stale_evaluations"]
        if decision["improved"]:
            best = metrics
        history.append(
            {**snapshot, "metrics": metrics, **decision, "best_step": 16, "snapshot": snapshot}
        )
    summary = {
        "before": {"monitor": before["means"]},
        "snapshots": snapshots,
        "monitor_history": history,
        "sample_exposures": 192,
        "accumulation": 4,
        "best_step": 16,
        "best_exposures": 64,
        "best_monitor_metrics": best,
        "stop_reason": "patience",
        "checks": {"frozen": True},
        "engineering_checks_passed": True,
        "monitor_candidate_available": True,
    }
    return summary, before, reports, policy


def test_original_ce_guard_replays_without_reading_output_metrics():
    runner.validate_ce_replay(*ce_example())


def test_cleanup_distinguishes_model_collection_from_process_allocator_residual():
    runner.validate_training_cleanup(
        {
            "legacy_reference_cleared": True,
            "model_collected": True,
            "cuda_allocated_bytes": 17,
            "cuda_reserved_bytes": 153,
        }
    )


@pytest.mark.parametrize(
    "field,value",
    [
        ("model_collected", False),
        ("legacy_reference_cleared", False),
        ("cuda_allocated_bytes", -1),
        ("cuda_allocated_bytes", True),
        ("cuda_reserved_bytes", 16),
    ],
)
def test_cleanup_never_hides_failed_model_collection_or_invalid_observation(field, value):
    cleanup = {
        "legacy_reference_cleared": True,
        "model_collected": True,
        "cuda_allocated_bytes": 17,
        "cuda_reserved_bytes": 153,
    }
    with pytest.raises(ValueError):
        runner.validate_training_cleanup({**cleanup, field: value})


@pytest.mark.parametrize(
    "fault",
    [
        "history",
        "best_step",
        "best_metrics",
        "coverage",
        "report_missing",
        "report_count",
        "snapshot",
        "stop_reason",
        "parent",
        "premature_end",
        "after_stop",
        "eligibility",
    ],
)
def test_ce_selection_cannot_be_rewritten_or_incompletely_replayed(fault):
    summary, before, reports, policy = ce_example()
    if fault == "history":
        summary["monitor_history"][2]["improved"] = True
    elif fault == "best_step":
        summary["best_step"] = 32
    elif fault == "best_metrics":
        summary["best_monitor_metrics"] = {}
    elif fault == "coverage":
        reports[32]["by_task_mode"]["E::T::numeric"] = {"gold_ce": 0.95, "content_ce": 0.95}
    elif fault == "report_missing":
        del reports[32]
    elif fault == "report_count":
        reports[32]["count"] = 331
    elif fault == "snapshot":
        summary["monitor_history"][2]["snapshot"] = {"step": 32, "exposures": 127}
    elif fault == "stop_reason":
        summary["stop_reason"] = "budget_or_unique_coverage_exhausted"
    elif fault == "parent":
        before["count"] = 331
    elif fault == "premature_end":
        summary["monitor_history"].pop()
        summary["snapshots"].pop()
        summary["sample_exposures"] = 128
        del reports[48]
    elif fault == "after_stop":
        snapshot = {"step": 64, "exposures": 256}
        summary["snapshots"].append(snapshot)
        summary["monitor_history"].append(
            {**summary["monitor_history"][-1], **snapshot, "snapshot": snapshot}
        )
        summary["sample_exposures"] = 256
        reports[64] = copy.deepcopy(reports[48])
    else:
        summary["monitor_candidate_available"] = False
    with pytest.raises(ValueError):
        runner.validate_ce_replay(summary, before, reports, policy)
