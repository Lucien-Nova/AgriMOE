#!/usr/bin/env python3
"""Compare frozen PDD predictions on the exact v7 retained sample set."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import score_prediction_rows

CURRENT = {
    "path": Path("outputs/uft_r2s_w24_v7_formal_v1/agromind_pdd.json"),
    "sha256": "4a0a5f63ca2859920db823595a1acdbaa8215872729e8e2641ca15f849a39322",
}
BASELINES = (
    {
        "label": "single_image_seed_20260891",
        "path": Path("outputs/uft_agromind_single_image_v1/pdd_seed_20260891.json"),
        "sha256": "8c23e64b7735e9f2b20c088fed4b6f5808cae6d82981a577ee0ba73532c9bcd1",
    },
    {
        "label": "single_image_seed_20260892",
        "path": Path("outputs/uft_agromind_single_image_v1/pdd_seed_20260892.json"),
        "sha256": "1915b04bd29e0b38a7d1c864736bb3b654bf2d33f9ecea1a55bb41d7be43d00a",
    },
    {
        "label": "single_image_seed_20260893",
        "path": Path("outputs/uft_agromind_single_image_v1/pdd_seed_20260893.json"),
        "sha256": "bfec2fc933c0c19e9041628da1a6e09d37cc1e7a0c72734e126ea07d2c957184",
    },
)
OUTPUT = Path(
    "outputs/uft_r2s_w24_v7_formal_v1/agromind_pdd_project_baseline_comparison.json"
)


def index_unique(rows: Sequence[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    indexed: dict[str, dict[str, Any]] = {}
    for row in rows:
        sample_id = str(row["sample_id"])
        if sample_id in indexed:
            raise ValueError(f"{label} contains duplicate sample_id: {sample_id}")
        indexed[sample_id] = row
    return indexed


def merge_on_current(
    current_rows: Sequence[dict[str, Any]], baseline_rows: Sequence[dict[str, Any]]
) -> list[dict[str, Any]]:
    current = index_unique(current_rows, "current")
    baseline = index_unique(baseline_rows, "baseline")
    missing = sorted(set(current) - set(baseline))
    if missing:
        raise ValueError(f"baseline misses current retained sample: {missing[0]}")
    return [
        {**row, "prediction": str(baseline[str(row["sample_id"])]["prediction"])}
        for row in current_rows
    ]


def verified_json(specification: dict[str, Any], label: str) -> dict[str, Any]:
    path = Path(specification["path"])
    observed = sha256_file(path)
    if observed != specification["sha256"]:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return json.loads(path.read_text())


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite comparison: {OUTPUT}")
    current = verified_json(CURRENT, "current PDD result")
    if (
        current.get("status") != "W24_V7_FORMAL_DATASET_COMPLETED"
        or current.get("dataset_key") != "agromind_pdd"
        or int(current.get("sample_count", -1)) != 1604
        or current.get("evaluation_role", {}).get("selection_use") != "report_only"
    ):
        raise ValueError("current PDD result has the wrong frozen identity")
    current_rows = current["predictions"]
    current_metrics = score_prediction_rows(current_rows)
    if current_metrics["micro"] != current["metrics"]["micro"]:
        raise ValueError("current PDD scorer reproduction changed")

    comparisons = []
    for specification in BASELINES:
        baseline = verified_json(specification, str(specification["label"]))
        if (
            baseline.get("dataset") != "AgroMind"
            or baseline.get("split") != "PDD"
            or int(baseline.get("sample_count", -1)) != 1980
        ):
            raise ValueError("legacy PDD baseline has the wrong identity")
        merged = merge_on_current(current_rows, baseline["predictions"])
        metrics = score_prediction_rows(merged)
        comparisons.append(
            {
                "label": specification["label"],
                "source": {
                    "path": str(Path(specification["path"]).resolve()),
                    "sha256": specification["sha256"],
                    "native_manifest_sha256": baseline["manifest_sha256"],
                    "native_sample_count": baseline["sample_count"],
                },
                "retained_intersection_count": len(merged),
                "metrics": metrics,
            }
        )

    current_score = float(current_metrics["micro"]["task_correct"])
    best_baseline = max(
        float(row["metrics"]["micro"]["task_correct"]) for row in comparisons
    )
    report = {
        "format_version": 1,
        "scope": "Project-internal PDD comparison on the exact v7 retained subset",
        "status": "W24_V7_PDD_PROJECT_BASELINE_COMPARISON_COMPLETED",
        "comparison_valid": True,
        "sample_count": len(current_rows),
        "current": {
            "path": str(CURRENT["path"].resolve()),
            "sha256": CURRENT["sha256"],
            "metrics": current_metrics,
        },
        "baselines": comparisons,
        "decision": {
            "metric": "micro.task_correct",
            "current": current_score,
            "best_frozen_project_baseline": best_baseline,
            "absolute_improvement": current_score - best_baseline,
            "current_is_project_tested_sota_on_exact_retained_subset": current_score
            > best_baseline,
        },
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "prediction_changes": 0,
            "formal_result_use": "report_only comparison",
            "external_results_read": 0,
        },
    }
    atomic_write_json(OUTPUT, report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
