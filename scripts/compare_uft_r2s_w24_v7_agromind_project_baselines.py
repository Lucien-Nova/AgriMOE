#!/usr/bin/env python3
"""Compare W24 v7 AgroMind predictions with frozen project seeds on exact subsets."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import score_prediction_rows


STATUS = "W24_V7_AGROMIND_PROJECT_BASELINE_COMPARISON_COMPLETED"
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 20260924
OUTPUT = Path(
    "outputs/uft_r2s_w24_v7_project_comparisons_v1/"
    "agromind_exact_retained.json"
)
CURRENT = {
    "VPR": {
        "path": "outputs/uft_r2s_w24_v7_formal_v1/agromind_vpr.json",
        "sha256": "57df48b783dcaf94a4f54efd22166af74593b029cba46c1bd7a42d5fe0ef8d7e",
        "sample_count": 653,
    },
    "AS": {
        "path": "outputs/uft_r2s_w24_v7_formal_v1/agromind_as.json",
        "sha256": "cd7fed6932f60fe5db440e3f861c32ca5f599ba101fa073253c9c062bf4882cc",
        "sample_count": 3176,
    },
    "CO": {
        "path": "outputs/uft_r2s_w24_v7_formal_v1/agromind_co.json",
        "sha256": "c038184329a05b16610fdfec1b6d5492fb032685e67a635c32e6d6a90e4d8482",
        "sample_count": 3030,
    },
    "OC": {
        "path": "outputs/uft_r2s_w24_v7_formal_v1/agromind_oc.json",
        "sha256": "bd05e676c9eaecd098dbe657f10bde75f58504c6c35922cfe35c0213ec818b07",
        "sample_count": 3279,
    },
    "PDD": {
        "path": "outputs/uft_r2s_w24_v7_formal_v1/agromind_pdd.json",
        "sha256": "4a0a5f63ca2859920db823595a1acdbaa8215872729e8e2641ca15f849a39322",
        "sample_count": 1604,
    },
    "PL": {
        "path": "outputs/uft_r2s_w24_v7_formal_v2/agromind_pl.json",
        "sha256": "7e3112c0da3bc8c7c7545d4559d60f625e3468ab10d8bfaed9a35112ba943928",
        "sample_count": 1141,
    },
}
BASELINES = {
    "VPR": {
        20260891: "4f21d68d69ef34e6ac420ba681a426d53683b6dfd46421bea98dbaedfda3baf8",
        20260892: "326a67196b83b893b0812bd10626c77caeac090f6fc274df04f355821a027187",
        20260893: "c624887c8d4cdc4ab7c35492c58c9075385aec304978b218211c8e43506ebe5b",
    },
    "AS": {
        20260891: "365d3c317f0dfe45a9216f2800af9f92778e7c9935e318250db848e83dafc69d",
        20260892: "be4e7eb73a7881894a09be486281b91222deaf40c769d618832c54a034b550f6",
        20260893: "24ced4bc03b1d78465098ed263b2eb60d052ce61301abb8a77e8852013cd6baa",
    },
    "CO": {
        20260891: "09000d56ea2ac318f6ec5d31c87c47a9f619ec38ddc40598636ff82fb2679687",
        20260892: "62c07703087bc3c35ded503ccbef03857ca1bede70794f466184de0487791abe",
        20260893: "466e0f09f20cad5ca12a5462b0aa9d58d845e55d90ccf0bd2011d18421ae84f3",
    },
    "OC": {
        20260891: "b8bf96103d54cf368d02d3fc60091e7a53b21030b8b7eccfdf3d6d7132c254c6",
        20260892: "c62173f4f4460d08ca2d69a395d34e8ce4bde23cdd8a2db9b16ebd4400f9c86b",
        20260893: "bb7ed2f45ae4ee286b47157611f034e2350f9eb57432c83d831f918f4739d6a3",
    },
    "PDD": {
        20260891: "8c23e64b7735e9f2b20c088fed4b6f5808cae6d82981a577ee0ba73532c9bcd1",
        20260892: "1915b04bd29e0b38a7d1c864736bb3b654bf2d33f9ecea1a55bb41d7be43d00a",
        20260893: "bfec2fc933c0c19e9041628da1a6e09d37cc1e7a0c72734e126ea07d2c957184",
    },
    "PL": {
        20260891: "9b4a6762fda0413a22018b55ef3ea748c22feb1c0d797734558dc93b10af3f9c",
        20260892: "64f2620b7c6af578fec67fbc8607b1eaf755b676c0577a8b781d4c5a4152ffbd",
        20260893: "4ddba77cef409ee3d8f92c5aa200583b0098e328fb64537db099f8e633fb93d7",
    },
}
LEGACY_NATIVE_COUNTS = {
    "VPR": 653,
    "AS": 3176,
    "CO": 3030,
    "OC": 3467,
    "PDD": 1980,
    "PL": 1141,
}


def verified_json(path: Path, expected_sha256: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return json.loads(path.read_text())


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


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: metrics[key]
        for key in ("sample_count", "micro", "macro_task", "bbox")
        if key in metrics
    }


def paired_task_correctness(
    current: dict[str, Any],
    baseline: dict[str, Any],
    *,
    seed: int,
    repeats: int,
) -> dict[str, Any]:
    current_rows = current["per_sample"]
    baseline_rows = baseline["per_sample"]
    if [row["sample_id"] for row in current_rows] != [
        row["sample_id"] for row in baseline_rows
    ]:
        raise ValueError("paired scorer rows have different sample order")
    differences = np.asarray(
        [
            float(first["task_correct"]) - float(second["task_correct"])
            for first, second in zip(current_rows, baseline_rows)
        ],
        dtype=np.float64,
    )
    generator = np.random.default_rng(seed)
    bootstrap = np.empty(repeats, dtype=np.float64)
    chunk_size = 100
    for start in range(0, repeats, chunk_size):
        size = min(chunk_size, repeats - start)
        indices = generator.integers(
            0, len(differences), size=(size, len(differences))
        )
        bootstrap[start : start + size] = differences[indices].mean(axis=1)
    lower, upper = np.quantile(bootstrap, [0.025, 0.975])
    return {
        "difference": float(differences.mean()),
        "ci95_lower": float(lower),
        "ci95_upper": float(upper),
        "current_win_rate": float(np.mean(differences > 0)),
        "tie_rate": float(np.mean(differences == 0)),
        "current_loss_rate": float(np.mean(differences < 0)),
        "repeats": repeats,
        "seed": seed,
    }


def compare_split(split: str, position: int) -> dict[str, Any]:
    specification = CURRENT[split]
    current_path = Path(specification["path"])
    current = verified_json(current_path, specification["sha256"], f"current {split}")
    if (
        current.get("status") != "W24_V7_FORMAL_DATASET_COMPLETED"
        or current.get("dataset_key") != f"agromind_{split.lower()}"
        or current.get("split") != split
        or int(current.get("sample_count", -1)) != int(specification["sample_count"])
        or current.get("evaluation_role", {}).get("selection_use") != "report_only"
    ):
        raise ValueError(f"current {split} result has the wrong frozen identity")
    current_rows = current["predictions"]
    current_metrics = score_prediction_rows(current_rows)
    if current_metrics["micro"] != current["metrics"]["micro"]:
        raise ValueError(f"current {split} scorer reproduction changed")

    baselines = []
    for baseline_position, (seed, expected_sha256) in enumerate(
        sorted(BASELINES[split].items())
    ):
        path = Path(
            f"outputs/uft_agromind_single_image_v1/"
            f"{split.lower()}_seed_{seed}.json"
        )
        baseline = verified_json(path, expected_sha256, f"{split} seed {seed}")
        if (
            baseline.get("dataset") != "AgroMind"
            or baseline.get("split") != split
            or int(baseline.get("sample_count", -1)) != LEGACY_NATIVE_COUNTS[split]
        ):
            raise ValueError(f"legacy {split} baseline has the wrong identity")
        merged = merge_on_current(current_rows, baseline["predictions"])
        metrics = score_prediction_rows(merged)
        paired = paired_task_correctness(
            current_metrics,
            metrics,
            seed=BOOTSTRAP_SEED + position * 100 + baseline_position,
            repeats=BOOTSTRAP_REPEATS,
        )
        baselines.append(
            {
                "label": f"single_image_seed_{seed}",
                "source": {
                    "path": str(path.resolve()),
                    "sha256": expected_sha256,
                    "native_manifest_sha256": baseline["manifest_sha256"],
                    "native_sample_count": baseline["sample_count"],
                },
                "retained_intersection_count": len(merged),
                "metrics": compact_metrics(metrics),
                "paired_micro_task_correct": paired,
            }
        )

    current_score = float(current_metrics["micro"]["task_correct"])
    best = max(
        baselines, key=lambda row: float(row["metrics"]["micro"]["task_correct"])
    )
    best_score = float(best["metrics"]["micro"]["task_correct"])
    best_paired = best["paired_micro_task_correct"]
    return {
        "split": split,
        "sample_count": len(current_rows),
        "current": {
            "path": str(current_path.resolve()),
            "sha256": specification["sha256"],
            "metrics": compact_metrics(current_metrics),
        },
        "baselines": baselines,
        "decision": {
            "metric": "micro.task_correct",
            "current": current_score,
            "best_frozen_project_baseline_label": best["label"],
            "best_frozen_project_baseline": best_score,
            "absolute_improvement": current_score - best_score,
            "paired_ci95_lower_vs_best": best_paired["ci95_lower"],
            "paired_ci95_upper_vs_best": best_paired["ci95_upper"],
            "current_is_project_tested_sota_on_exact_retained_subset": current_score
            > best_score,
            "current_significantly_above_best_at_paired_95ci": best_paired[
                "ci95_lower"
            ]
            > 0.0,
        },
    }


def main() -> None:
    if OUTPUT.exists():
        raise FileExistsError(f"refusing to overwrite comparison: {OUTPUT}")
    splits = {
        split: compare_split(split, position)
        for position, split in enumerate(CURRENT)
    }
    sota_splits = [
        split
        for split, result in splits.items()
        if result["decision"][
            "current_is_project_tested_sota_on_exact_retained_subset"
        ]
    ]
    significant_splits = [
        split
        for split, result in splits.items()
        if result["decision"][
            "current_significantly_above_best_at_paired_95ci"
        ]
    ]
    report = {
        "format_version": 1,
        "scope": (
            "Project-internal AgroMind comparison on each exact W24 v7 retained subset"
        ),
        "status": STATUS,
        "comparison_valid": True,
        "splits": splits,
        "summary": {
            "compared_split_count": len(splits),
            "project_tested_sota_split_count": len(sota_splits),
            "project_tested_sota_splits": sota_splits,
            "paired_95ci_significant_split_count": len(significant_splits),
            "paired_95ci_significant_splits": significant_splits,
        },
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "prediction_changes": 0,
            "formal_result_use": "report-only offline comparison",
            "result_used_for_model_prompt_scorer_or_decoder_selection": False,
            "external_results_read": 0,
            "missing_metrics_filled_with_zero": False,
        },
    }
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    atomic_write_json(OUTPUT, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
