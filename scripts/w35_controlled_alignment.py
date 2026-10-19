"""Deterministic Train coverage and conservative historical-Train monitor guards."""

from __future__ import annotations

import hashlib
import math
import random
from collections import defaultdict


def select_coverage(items: list[dict], cap: int, salt: str) -> tuple[list[int], dict]:
    """One record per image/pair within a task bucket; never duplicate rare buckets."""
    if cap < 1:
        raise ValueError("Positive coverage cap required")
    buckets = defaultdict(list)
    for i, item in enumerate(items):
        buckets[item["bucket"]].append(i)
    selected, audit = [], {}
    for key, indices in sorted(buckets.items()):
        ranked = sorted(indices, key=lambda i: (
            hashlib.sha256((salt + items[i]["sample_id"]).encode()).hexdigest(),
            items[i]["sample_id"],
        ))
        seen, chosen = set(), []
        for i in ranked:
            group = items[i]["group_id"]
            if group not in seen:
                seen.add(group)
                chosen.append(i)
        selected.extend(chosen[:cap])
        audit[key] = {
            "available_records": len(indices), "distinct_groups": len(chosen),
            "selected": min(cap, len(chosen)), "capped_by_availability": len(chosen) < cap,
        }
    return selected, audit


def coverage_order(buckets: list[str], seed: int) -> list[int]:
    """Interleave task buckets without replacement; rare tasks appear early, not repeatedly."""
    groups = defaultdict(list)
    for i, key in enumerate(buckets):
        groups[key].append(i)
    rng = random.Random(seed)
    for key in sorted(groups):
        rng.shuffle(groups[key])
    order = []
    while groups:
        keys = sorted(groups)
        rng.shuffle(keys)
        for key in keys:
            order.append(groups[key].pop())
            if not groups[key]:
                del groups[key]
    return order


def monitor_metrics(report: dict) -> dict:
    """Macro task/mode CE, not sample-weighted CE or generated answer accuracy."""
    grouped = report["by_task_mode"]
    if not grouped:
        raise ValueError("Empty monitor")
    by_mode = defaultdict(list)
    for key, values in grouped.items():
        by_mode[key.rsplit("::", 1)[-1]].append(values)
        if any(not math.isfinite(values[m]) for m in ("gold_ce", "content_ce")):
            raise FloatingPointError("Nonfinite monitor CE")
    return {
        "macro_gold_ce": sum(v["gold_ce"] for v in grouped.values()) / len(grouped),
        "macro_content_ce": sum(v["content_ce"] for v in grouped.values()) / len(grouped),
        "by_mode": {
            mode: {m: sum(v[m] for v in rows) / len(rows) for m in ("gold_ce", "content_ce")}
            for mode, rows in by_mode.items()
        },
    }


def early_stop_decision(baseline: dict, best: dict, current: dict, stale: int,
                        policy: dict) -> dict:
    """Step zero is eligible; bad checkpoints are never promoted merely for lower fit loss."""
    if current["by_mode"].keys() != baseline["by_mode"].keys():
        raise ValueError("Monitor mode coverage changed")
    relative = policy["max_relative_regression"]
    absolute = policy["absolute_regression_floor"]
    def exceeds(value, ref):
        return value > ref + max(absolute, relative * ref)
    global_bad = any(exceeds(current[k], baseline[k])
                     for k in ("macro_gold_ce", "macro_content_ce"))
    mode_bad = [mode for mode, values in current["by_mode"].items()
                if any(exceeds(values[k], baseline["by_mode"][mode][k])
                       for k in ("gold_ce", "content_ce"))]
    improved = (
        not global_bad and not mode_bad
        and current["macro_gold_ce"] <= best["macro_gold_ce"]
        * (1 - policy["minimum_relative_improvement"])
        and current["macro_content_ce"] <= best["macro_content_ce"]
    )
    next_stale = 0 if improved else stale + 1
    stop = global_bad or next_stale >= policy["patience"]
    return {"improved": improved, "stale_evaluations": next_stale,
            "global_regression": global_bad, "regressed_modes": mode_bad, "stop": stop,
            "reason": "global_regression" if global_bad else "patience" if stop else "continue"}
