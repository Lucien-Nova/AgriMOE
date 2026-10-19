#!/usr/bin/env python3
"""Compare the completed W24 v7 PlantExpertVQA result with frozen project runs."""

from __future__ import annotations

import argparse
import json
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from agrimoe.data.stage4_cache import atomic_write_json, sha256_file
from agrimoe.evaluation.formal_vlm import score_prediction_rows

STATUS = "W24_V7_PLANTEXPERTVQA_PROJECT_BASELINE_COMPARISON_COMPLETED"
SAMPLE_COUNT = 108865
BOOTSTRAP_REPEATS = 2000
BOOTSTRAP_SEED = 20260925
CURRENT_RESULT = Path("outputs/uft_r2s_w24_v7_formal_v1/plantexpertvqa.json")
OUTPUT = Path(
    "outputs/uft_r2s_w24_v7_project_comparisons_v1/"
    "plantexpertvqa_exact_retained.json"
)
MANIFEST = {
    "path": Path("outputs/formal_suite_v1/retained/plantexpertvqa_test_retained.json"),
    "sha256": "7047953cbfb59d39e7d9d83682ef6cd2a1ce030f70efa8877e808f5675b81154",
}
CURRENT_IDENTITY = {
    "protocol_sha256": "b448e7dcddefb9eab8cfb787fe7f951664f6ca1e9aff4d1e1a210a2819c3e5b8",
    "checkpoint_sha256": "ccffd4ecfa294fa138a3892e1027eafa25abb77940b2ae75d23536daf0ef0f65",
    "manifest_sha256": MANIFEST["sha256"],
}
BASELINES = {
    20260731: {
        "result": Path(
            "outputs/stage4_answer_mode_formal_v8/seed_20260731/" "plantexpertvqa.json"
        ),
        "result_sha256": "24a4fecf2f9f3d278cadd4003460e4bd34b644db9c0d5958d298870497debf47",
        "predictions": Path(
            "outputs/stage4_answer_mode_formal_v8/seed_20260731/"
            "plantexpertvqa.json.predictions.jsonl"
        ),
        "predictions_sha256": "6f1ce7fe902139b7fb0f3f1b29a91e3dd36d49e0236f15c7597b78630fc29832",
    },
    20260801: {
        "result": Path(
            "outputs/stage4_answer_mode_formal_v8/seed_20260801/" "plantexpertvqa.json"
        ),
        "result_sha256": "d5eeab305c0501ae325205c6b274d284711668ad759280aca54dfa21c1141f74",
        "predictions": Path(
            "outputs/stage4_answer_mode_formal_v8/seed_20260801/"
            "plantexpertvqa.json.predictions.jsonl"
        ),
        "predictions_sha256": "3aed45e6c82c7e45021138cdced8c386acd534b295e97d351257f74eea8c9b23",
    },
    20260802: {
        "result": Path(
            "outputs/stage4_answer_mode_formal_v8/seed_20260802/" "plantexpertvqa.json"
        ),
        "result_sha256": "4d8a58597068a00c4aa76bd421132ea9dcbab6ef32a258c964286528e316c99a",
        "predictions": Path(
            "outputs/stage4_answer_mode_formal_v8/seed_20260802/"
            "plantexpertvqa.json.predictions.jsonl"
        ),
        "predictions_sha256": "7a63b468f6c0a92693ffa89b84cffbc8cf4161665f7666023063290ed385cad4",
    },
}
SOURCE_FIELDS = (
    "sample_id",
    "question_id",
    "dataset",
    "split",
    "task_category",
    "question",
    "reference",
    "answer_mode",
    "options",
    "valid_letters",
)
PAIRED_METRICS = ("task_correct", "exact_match", "token_f1", "rouge_l")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--current", type=Path, default=CURRENT_RESULT)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--wait-for-current", action="store_true")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    return parser.parse_args()


def verified_json(path: Path, expected_sha256: str, label: str) -> dict[str, Any]:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    return json.loads(path.read_text())


def verified_jsonl(
    path: Path, expected_sha256: str, label: str
) -> list[dict[str, Any]]:
    observed = sha256_file(path)
    if observed != expected_sha256:
        raise ValueError(f"{label} SHA-256 mismatch: {observed}")
    with path.open() as handle:
        return [json.loads(line) for line in handle]


def manifest_ids() -> list[str]:
    manifest = verified_json(
        Path(MANIFEST["path"]), str(MANIFEST["sha256"]), "retained manifest"
    )
    records = manifest.get("records")
    if not isinstance(records, list) or len(records) != SAMPLE_COUNT:
        raise ValueError("retained manifest sample count changed")
    identifiers = [str(row["sample_id"]) for row in records]
    if len(set(identifiers)) != len(identifiers):
        raise ValueError("retained manifest contains duplicate sample_id")
    return identifiers


def validate_current(result: dict[str, Any], expected_ids: Sequence[str]) -> None:
    role = result.get("evaluation_role", {})
    policy = result.get("policy_audit", {})
    rows = result.get("predictions")
    if (
        result.get("status") != "W24_V7_FORMAL_DATASET_COMPLETED"
        or result.get("dataset_key") != "plantexpertvqa"
        or result.get("dataset") != "PlantExpertVQA"
        or result.get("split") != "test"
        or int(result.get("sample_count", -1)) != SAMPLE_COUNT
        or result.get("protocol", {}).get("sha256")
        != CURRENT_IDENTITY["protocol_sha256"]
        or result.get("manifest", {}).get("sha256")
        != CURRENT_IDENTITY["manifest_sha256"]
        or result.get("checkpoint_audit", {}).get("sha256")
        != CURRENT_IDENTITY["checkpoint_sha256"]
        or role.get("selection_use") != "report_only"
        or policy.get("result_use") != "report_only"
        or int(policy.get("optimizer_steps", -1)) != 0
        or int(policy.get("parameter_updates", -1)) != 0
        or policy.get("parameter_prompt_scorer_checkpoint_selection_from_result")
        is not False
        or not isinstance(rows, list)
        or [str(row["sample_id"]) for row in rows] != list(expected_ids)
    ):
        raise ValueError("current PlantExpertVQA result identity changed")
    reproduced = score_prediction_rows(rows)
    if reproduced["micro"] != result.get("metrics", {}).get("micro"):
        raise ValueError("current PlantExpertVQA scorer reproduction changed")


def validate_baseline_result(
    result: dict[str, Any], seed: int, predictions_path: Path
) -> None:
    policy = result.get("policy_audit", {})
    if (
        result.get("status") != "STAGE4_ANSWER_MODE_FORMAL_COMPLETED"
        or int(result.get("seed", -1)) != seed
        or result.get("dataset") != "PlantExpertVQA"
        or result.get("split") != "test"
        or int(result.get("sample_count", -1)) != SAMPLE_COUNT
        or Path(str(result.get("predictions_jsonl", ""))).resolve()
        != predictions_path.resolve()
        or int(policy.get("optimizer_steps", -1)) != 0
        or int(policy.get("parameter_updates", -1)) != 0
        or int(policy.get("formal_test_forwards", -1)) != SAMPLE_COUNT
    ):
        raise ValueError(f"frozen baseline seed {seed} identity changed")


def merge_baseline_predictions(
    current_rows: Sequence[dict[str, Any]],
    baseline_rows: Sequence[dict[str, Any]],
    expected_ids: Sequence[str],
) -> list[dict[str, Any]]:
    if len(baseline_rows) != SAMPLE_COUNT:
        raise ValueError("baseline sample count changed")
    baseline_ids = [str(row["sample_id"]) for row in baseline_rows]
    if baseline_ids != list(expected_ids):
        raise ValueError("baseline is not the exact retained sample sequence")
    merged = []
    for current, baseline in zip(current_rows, baseline_rows):
        for field in SOURCE_FIELDS:
            if current.get(field) != baseline.get(field):
                raise ValueError(
                    f"baseline source identity changed for {current['sample_id']}: {field}"
                )
        merged.append({**current, "prediction": str(baseline["prediction"])})
    return merged


def compact_metrics(metrics: dict[str, Any]) -> dict[str, Any]:
    return {
        key: metrics[key]
        for key in ("sample_count", "micro", "macro_task", "per_task", "bbox")
        if key in metrics
    }


def paired_bootstrap(
    current_metrics: dict[str, Any],
    baseline_metrics: dict[str, Any],
    *,
    seed: int,
    repeats: int,
) -> dict[str, Any]:
    current_rows = current_metrics["per_sample"]
    baseline_rows = baseline_metrics["per_sample"]
    if [row["sample_id"] for row in current_rows] != [
        row["sample_id"] for row in baseline_rows
    ]:
        raise ValueError("paired scorer rows have different sample order")
    differences = {
        metric: np.asarray(
            [
                float(current[metric]) - float(baseline[metric])
                for current, baseline in zip(current_rows, baseline_rows)
            ],
            dtype=np.float64,
        )
        for metric in PAIRED_METRICS
    }
    generator = np.random.default_rng(seed)
    bootstrap = {
        metric: np.empty(repeats, dtype=np.float64) for metric in PAIRED_METRICS
    }
    chunk_size = 50
    for start in range(0, repeats, chunk_size):
        size = min(chunk_size, repeats - start)
        indices = generator.integers(
            0, len(current_rows), size=(size, len(current_rows))
        )
        for metric, values in differences.items():
            bootstrap[metric][start : start + size] = values[indices].mean(axis=1)
    output = {}
    for metric, values in differences.items():
        lower, upper = np.quantile(bootstrap[metric], [0.025, 0.975])
        output[metric] = {
            "difference": float(values.mean()),
            "ci95_lower": float(lower),
            "ci95_upper": float(upper),
        }
    return {"metrics": output, "repeats": repeats, "seed": seed}


def build_report(current_path: Path) -> dict[str, Any]:
    expected_ids = manifest_ids()
    current = json.loads(current_path.read_text())
    validate_current(current, expected_ids)
    current_metrics = score_prediction_rows(current["predictions"])
    baselines = []
    for position, (seed, specification) in enumerate(sorted(BASELINES.items())):
        result_path = Path(specification["result"])
        predictions_path = Path(specification["predictions"])
        baseline_result = verified_json(
            result_path, str(specification["result_sha256"]), f"baseline seed {seed}"
        )
        validate_baseline_result(baseline_result, seed, predictions_path)
        baseline_rows = verified_jsonl(
            predictions_path,
            str(specification["predictions_sha256"]),
            f"baseline predictions seed {seed}",
        )
        merged = merge_baseline_predictions(
            current["predictions"], baseline_rows, expected_ids
        )
        metrics = score_prediction_rows(merged)
        baselines.append(
            {
                "label": f"stage4_answer_mode_formal_v8_seed_{seed}",
                "seed": seed,
                "source": {
                    "result_path": str(result_path.resolve()),
                    "result_sha256": specification["result_sha256"],
                    "predictions_path": str(predictions_path.resolve()),
                    "predictions_sha256": specification["predictions_sha256"],
                },
                "sample_count": SAMPLE_COUNT,
                "metrics": compact_metrics(metrics),
                "paired_current_minus_baseline": paired_bootstrap(
                    current_metrics,
                    metrics,
                    seed=BOOTSTRAP_SEED + position,
                    repeats=BOOTSTRAP_REPEATS,
                ),
            }
        )
    best = max(
        baselines, key=lambda row: float(row["metrics"]["micro"]["task_correct"])
    )
    current_score = float(current_metrics["micro"]["task_correct"])
    best_score = float(best["metrics"]["micro"]["task_correct"])
    paired = best["paired_current_minus_baseline"]["metrics"]["task_correct"]
    return {
        "format_version": 1,
        "scope": (
            "Project-internal PlantExpertVQA comparison on the exact 108865-row "
            "retained Test manifest using the current frozen scorer"
        ),
        "status": STATUS,
        "comparison_valid": True,
        "dataset": "PlantExpertVQA",
        "split": "test",
        "sample_count": SAMPLE_COUNT,
        "manifest": {
            "path": str(Path(MANIFEST["path"]).resolve()),
            "sha256": MANIFEST["sha256"],
        },
        "current": {
            "path": str(current_path.resolve()),
            "sha256": sha256_file(current_path),
            "metrics": compact_metrics(current_metrics),
        },
        "baselines": baselines,
        "decision": {
            "primary_metric": "micro.task_correct",
            "current": current_score,
            "best_frozen_project_baseline_label": best["label"],
            "best_frozen_project_baseline": best_score,
            "absolute_improvement": current_score - best_score,
            "paired_ci95_lower_vs_best": paired["ci95_lower"],
            "paired_ci95_upper_vs_best": paired["ci95_upper"],
            "current_is_project_tested_sota_on_exact_retained_subset": current_score
            > best_score,
            "current_significantly_above_best_at_paired_95ci": paired["ci95_lower"]
            > 0.0,
        },
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "prediction_changes": 0,
            "formal_result_use": "report-only offline comparison",
            "result_used_for_model_prompt_scorer_decoder_or_checkpoint_selection": False,
            "external_results_read": 0,
            "missing_metrics_filled_with_zero": False,
            "incomplete_earthvqa_legacy_runs_used_as_full_baselines": False,
        },
    }


def wait_for_current(path: Path, poll_seconds: float) -> None:
    if poll_seconds <= 0:
        raise ValueError("poll-seconds must be positive")
    while not path.exists():
        time.sleep(poll_seconds)


def main() -> None:
    args = parse_args()
    if args.output.exists():
        raise FileExistsError(f"refusing to overwrite comparison: {args.output}")
    if args.wait_for_current:
        wait_for_current(args.current, args.poll_seconds)
    report = build_report(args.current)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    report["implementation"] = {
        "path": str(Path(__file__).resolve()),
        "sha256": sha256_file(Path(__file__).resolve()),
    }
    atomic_write_json(args.output, report)
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
