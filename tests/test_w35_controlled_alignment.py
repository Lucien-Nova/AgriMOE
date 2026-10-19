import copy

import pytest

from scripts.w35_controlled_alignment import (
    coverage_order,
    early_stop_decision,
    monitor_metrics,
    select_coverage,
)


def test_coverage_caps_without_rare_oversampling():
    items = [{"sample_id": str(i), "group_id": str(i // 2), "bucket": "a"}
             for i in range(10)]
    items.append({"sample_id": "rare", "group_id": "rare", "bucket": "b"})
    selected, audit = select_coverage(items, 3, "salt")
    assert len(selected) == 4 and len(set(selected)) == 4
    assert audit["a"]["distinct_groups"] == 5
    assert audit["b"]["selected"] == 1 and audit["b"]["capped_by_availability"]
    assert len({items[i]["group_id"] for i in selected}) == 4
    assert (selected, audit) == select_coverage(items, 3, "salt")
    with pytest.raises(ValueError):
        select_coverage(items, 0, "salt")


def test_order_covers_rare_tasks_early_without_replacement():
    buckets = ["a"] * 20 + ["b"] * 3 + ["c"]
    order = coverage_order(buckets, 17)
    assert sorted(order) == list(range(len(buckets)))
    assert {buckets[i] for i in order[:3]} == {"a", "b", "c"}
    assert order == coverage_order(buckets, 17)
    assert order != coverage_order(buckets, 18)


def metrics(gold=1., content=1.):
    return {"macro_gold_ce": gold, "macro_content_ce": content,
            "by_mode": {"short": {"gold_ce": gold, "content_ce": content}}}


POLICY = {"max_relative_regression": .1, "absolute_regression_floor": .02,
          "minimum_relative_improvement": .01, "patience": 2}


def test_early_stop_retains_parent_and_honors_patience():
    baseline = metrics()
    decision = early_stop_decision(baseline, baseline, baseline, 0, POLICY)
    assert not decision["improved"] and not decision["stop"]
    assert early_stop_decision(baseline, baseline, baseline, 1, POLICY)["stop"]
    good = early_stop_decision(baseline, baseline, metrics(.95, .96), 1, POLICY)
    assert good["improved"] and good["stale_evaluations"] == 0 and not good["stop"]


def test_global_and_mode_guards():
    baseline = metrics()
    assert early_stop_decision(baseline, baseline, metrics(1.2), 0, POLICY)["stop"]
    current = metrics(.9, .9)
    current["by_mode"]["short"]["content_ce"] = 1.5
    decision = early_stop_decision(baseline, baseline, current, 0, POLICY)
    assert not decision["improved"] and decision["regressed_modes"] == ["short"]
    assert not early_stop_decision(baseline, baseline, metrics(.9, 1.01), 0, POLICY)["improved"]
    missing = copy.deepcopy(current)
    missing["by_mode"] = {}
    with pytest.raises(ValueError):
        early_stop_decision(baseline, baseline, missing, 0, POLICY)


def test_macro_weights_tasks_equally_and_rejects_nonfinite():
    report = {"by_task_mode": {"a::x::short": {"gold_ce": 1., "content_ce": 2.},
                               "b::y::short": {"gold_ce": 3., "content_ce": 4.},
                               "c::z::generation": {"gold_ce": 5., "content_ce": 6.}}}
    result = monitor_metrics(report)
    assert result["macro_gold_ce"] == 3.
    assert result["by_mode"]["short"]["content_ce"] == 3.
    report["by_task_mode"]["a::x::short"]["gold_ce"] = float("nan")
    with pytest.raises(FloatingPointError):
        monitor_metrics(report)
