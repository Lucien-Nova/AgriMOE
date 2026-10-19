"""Build a readable, CPU-only interim report from frozen external Test outputs."""

from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import math
import os
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

ROOT = Path(__file__).resolve().parents[1]
CONFIG_REL = Path(
    "configs/formal_comparisons/stage2/external_formal_test_readable_interim_v2.json"
)
OUTPUT_REL = Path("outputs/external_formal_test_metrics_readable_20260914_v2")
SCORER_REL = Path("agrimoe/evaluation/formal_vlm.py")
SCORER_SHA256 = "52e0c709a428ea4580abcccf0e0e04d512bc5044b09a71438f477cc00fa977a3"
TOTAL = 188_743
STANDARD_METRICS = (
    "task_correct",
    "exact_match",
    "token_f1",
    "rouge_l",
    "parse_failure",
)
BOX_METRICS = ("mean_iou", "accuracy_iou_0_5")
MODE_ORDER = {
    "choice": 0,
    "multi_choice": 1,
    "numeric": 2,
    "numeric_range": 3,
    "short": 4,
    "generation": 5,
    "bbox": 6,
}
DATASET_ORDER = ("AgMMU", "AgroMind", "CDDM", "EarthVQA", "PlantExpertVQA")
MODEL_ORDER = ("Qwen-VL", "LLaVA-1.5-7B")
EXPECTED_DATASET_COUNTS = {
    "AgMMU": 768,
    "AgroMind": 22_049,
    "CDDM": 1_168,
    "EarthVQA": 55_893,
    "PlantExpertVQA": 108_865,
}
EXPECTED_MODE_COUNTS = {
    "bbox": 620,
    "choice": 14_422,
    "generation": 88_624,
    "multi_choice": 1_823,
    "numeric": 3_976,
    "numeric_range": 11_683,
    "short": 67_595,
}
EXPECTED_COMPLETED_SEEDS = {"Qwen-VL": 3, "LLaVA-1.5-7B": 2}
EXPECTED_TASK_GROUPS = 34
EXPECTED_STRATA = 45
OPEN_EARTH_SHORT_TASKS = {"Comprehensive Analysis", "Object Situation Analysis"}
AGROMIND_READING_HELP = {
    "AR": "病虫害、异常区域及其关系判断",
    "AS": "面积与覆盖率估计",
    "BD": "边界框定位与边界选择",
    "CO": "对象或地块计数",
    "CTR": "植被、生态或气候类别判断",
    "GSR": "带尺寸阈值的目标计数",
    "OC": "对象类别与存在性判断",
    "PDD": "植株健康与病害诊断",
    "PL": "耕地区域及地块属性描述",
    "SC": "跨图数量或覆盖比较与对称判断",
    "SL": "空间位置定位与区域数量",
    "SR": "空间关系判断",
    "VPR": "指定网格区域目标计数",
}

REGISTERED_SOURCES = [
    {
        "name": "qwen_seed_20260911",
        "display_model": "Qwen-VL",
        "model_id": "qwen2_5_vl_3b_instruct",
        "seed": 20260911,
        "summary": {
            "path": "outputs/external_track_b_formal_test_r3/qwen/seed_20260911/formal_test_summary.json",
            "sha256": "9787299055a8cf3dbd777e9ea906f8a6abc51423121cac63561a86a7f082ab9a",
        },
        "predictions": {
            "path": "outputs/external_track_b_formal_test_r3/qwen/seed_20260911/predictions.jsonl",
            "sha256": "08ea49b1f537e76f0b52c0c003a027b8563a7649a288b8a7f5ad663351c03fe9",
        },
    },
    {
        "name": "qwen_seed_20260912",
        "display_model": "Qwen-VL",
        "model_id": "qwen2_5_vl_3b_instruct",
        "seed": 20260912,
        "summary": {
            "path": "outputs/external_track_b_gpu3_remaining_20260908_v1/qwen/seed_20260912/formal_test_summary.json",
            "sha256": "0f8ab561b447d0153000c04becd87db05b9e1d7af81661a201e40d483e9c9dc9",
        },
        "predictions": {
            "path": "outputs/external_track_b_gpu3_remaining_20260908_v1/qwen/seed_20260912/predictions.jsonl",
            "sha256": "32ce60131339defe3f04476ddd80d7771f8d4019b0b5ad50ccc5e8d4aea3bafd",
        },
    },
    {
        "name": "qwen_seed_20260913",
        "display_model": "Qwen-VL",
        "model_id": "qwen2_5_vl_3b_instruct",
        "seed": 20260913,
        "summary": {
            "path": "outputs/external_track_b_shared_test_20260908_v1/qwen/seed_20260913/formal_test_summary.json",
            "sha256": "11989fe54d66cd85680049bc794dae06edf82dc15bc7460094125924e7e6ee7d",
        },
        "predictions": {
            "path": "outputs/external_track_b_shared_test_20260908_v1/qwen/seed_20260913/predictions.jsonl",
            "sha256": "1f6e8e1e9cfc61bc4856953c1596c8fd5de46c2f11ddeb68c9a2f1240d815bae",
        },
    },
    {
        "name": "llava_seed_20260911",
        "display_model": "LLaVA-1.5-7B",
        "model_id": "llava_v1_5_7b",
        "seed": 20260911,
        "summary": {
            "path": "outputs/external_track_b_formal_test_r2/llava/seed_20260911/formal_test_summary.json",
            "sha256": "e67ef7fa644115e017e3c0a80f00e8d3912c443dbccfd6a1106e276fe72d9da3",
        },
        "predictions": {
            "path": "outputs/external_track_b_formal_test_r2/llava/seed_20260911/predictions.jsonl",
            "sha256": "3d511a48b9616f3d1412f7ad1420797f8e7cf08eb3973f7a422a042f472dc59a",
        },
    },
    {
        "name": "llava_seed_20260913",
        "display_model": "LLaVA-1.5-7B",
        "model_id": "llava_v1_5_7b",
        "seed": 20260913,
        "summary": {
            "path": "outputs/external_llava_seed13_resume_gpu4_20260910_v2/formal_test_summary.json",
            "sha256": "ea0c9c1d577216019a53c2c0e22525089a7c9d598af421c8878b20c97b565e8f",
        },
        "predictions": {
            "path": "outputs/external_llava_seed13_resume_gpu4_20260910_v2/predictions.jsonl",
            "sha256": "2cf9e9c56734772463858fcdcc7c1561d2e947298cfd57bc77c510bf3387b289",
        },
    },
]
PENDING_SOURCE = {
    "name": "llava_seed_20260912",
    "display_model": "LLaVA-1.5-7B",
    "model_id": "llava_v1_5_7b",
    "seed": 20260912,
    "status": {
        "path": "outputs/external_llava_seed12_resume_gpu4_20260914_v4/status.json"
    },
    "included_in_aggregates": False,
}
POLICY = {
    "cpu_only": True,
    "new_model_forwards": 0,
    "parameter_updates": 0,
    "prediction_modifications": 0,
    "test_based_selection": False,
    "pending_predictions_read": False,
    "sample_standard_deviation_ddof": 1,
}


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _no_duplicate_keys(pairs: Sequence[tuple[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {}
    for key, value in pairs:
        require(key not in result, f"duplicate JSON key: {key}")
        result[key] = value
    return result


def decode_json(payload: bytes, label: str) -> dict[str, Any]:
    def reject_constant(value: str) -> None:
        raise ValueError(f"non-finite JSON constant in {label}: {value}")

    value = json.loads(
        payload,
        object_pairs_hook=_no_duplicate_keys,
        parse_constant=reject_constant,
    )
    require(isinstance(value, dict), f"{label} must contain a JSON object")
    return value


def resolve_path(relative: str) -> Path:
    path = (ROOT / relative).resolve()
    require(path == ROOT / relative, f"symlink or non-canonical path is forbidden: {relative}")
    return path


def validate_cpu_only() -> None:
    require(
        os.environ.get("CUDA_VISIBLE_DEVICES") == "",
        "report generation requires CUDA_VISIBLE_DEVICES=''",
    )


def load_registration(path: Path) -> tuple[dict[str, Any], str]:
    validate_cpu_only()
    expected_path = (ROOT / CONFIG_REL).resolve()
    require(path.resolve() == expected_path, "only the registered v2 config is allowed")
    payload = path.read_bytes()
    config = decode_json(payload, str(path))
    expected_keys = {
        "schema_version",
        "status",
        "scope",
        "output",
        "scorer",
        "completed_sources",
        "pending_source",
        "expected",
        "policy",
    }
    require(set(config) == expected_keys, "registration keys changed")
    require(config["schema_version"] == 2, "registration schema changed")
    require(
        config["status"] == "EXTERNAL_FORMAL_TEST_READABLE_INTERIM_V2_REGISTERED",
        "registration status changed",
    )
    require(config["output"] == str(OUTPUT_REL), "output path changed")
    require(
        config["scorer"]
        == {
            "path": str(SCORER_REL),
            "sha256": SCORER_SHA256,
            "function": "score_prediction_rows",
        },
        "frozen scorer binding changed",
    )
    require(config["completed_sources"] == REGISTERED_SOURCES, "completed source set changed")
    require(config["pending_source"] == PENDING_SOURCE, "pending source contract changed")
    require(config["policy"] == POLICY, "CPU/report policy changed")
    require(
        config["expected"]
        == {
            "sample_count_per_completed_seed": TOTAL,
            "dataset_counts": EXPECTED_DATASET_COUNTS,
            "answer_mode_counts": EXPECTED_MODE_COUNTS,
            "dataset_task_groups": EXPECTED_TASK_GROUPS,
            "dataset_task_mode_strata": EXPECTED_STRATA,
            "completed_seed_counts": EXPECTED_COMPLETED_SEEDS,
        },
        "registered cohort counts changed",
    )
    return config, hashlib.sha256(payload).hexdigest()


def load_frozen_scorer() -> tuple[Any, str]:
    path = resolve_path(str(SCORER_REL))
    digest = sha256_file(path)
    require(digest == SCORER_SHA256, "formal_vlm.py hash changed")
    module_name = "_external_report_frozen_formal_vlm_v2"
    specification = importlib.util.spec_from_file_location(module_name, path)
    require(
        specification is not None and specification.loader is not None,
        "cannot load the frozen scorer",
    )
    scorer = importlib.util.module_from_spec(specification)
    sys.modules[module_name] = scorer
    specification.loader.exec_module(scorer)
    require(Path(scorer.__file__).resolve() == path, "imported scorer path changed")
    require(callable(scorer.score_prediction_rows), "frozen scoring function is unavailable")
    return scorer, digest


def new_accumulator() -> dict[str, Any]:
    return {
        "sample_count": 0,
        "sums": {metric: 0.0 for metric in STANDARD_METRICS},
        "bbox_count": 0,
        "bbox_iou_sum": 0.0,
        "bbox_correct_sum": 0.0,
    }


def add_scored(accumulator: dict[str, Any], row: Mapping[str, Any]) -> None:
    accumulator["sample_count"] += 1
    for metric in STANDARD_METRICS:
        value = float(row[metric])
        require(math.isfinite(value) and 0.0 <= value <= 1.0, f"invalid {metric}")
        accumulator["sums"][metric] += value
    box_iou = row["bbox_iou"]
    if box_iou is not None:
        value = float(box_iou)
        require(math.isfinite(value) and 0.0 <= value <= 1.0, "invalid bbox IoU")
        accumulator["bbox_count"] += 1
        accumulator["bbox_iou_sum"] += value
        accumulator["bbox_correct_sum"] += float(value >= 0.5)


def merge_accumulators(values: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    merged = new_accumulator()
    for value in values:
        merged["sample_count"] += int(value["sample_count"])
        for metric in STANDARD_METRICS:
            merged["sums"][metric] += float(value["sums"][metric])
        merged["bbox_count"] += int(value["bbox_count"])
        merged["bbox_iou_sum"] += float(value["bbox_iou_sum"])
        merged["bbox_correct_sum"] += float(value["bbox_correct_sum"])
    return merged


def finalize_accumulator(value: Mapping[str, Any]) -> dict[str, Any]:
    count = int(value["sample_count"])
    require(count > 0, "cannot finalize an empty metric group")
    metrics = {metric: float(value["sums"][metric]) / count for metric in STANDARD_METRICS}
    box_count = int(value["bbox_count"])
    bbox = None
    if box_count:
        bbox = {
            "sample_count": box_count,
            "mean_iou": float(value["bbox_iou_sum"]) / box_count,
            "accuracy_iou_0_5": float(value["bbox_correct_sum"]) / box_count,
        }
        metrics.update({key: bbox[key] for key in BOX_METRICS})
    return {"sample_count": count, "metrics": metrics, "bbox": bbox}


def close(left: Any, right: Any, label: str) -> None:
    require(type(left) in (int, float) and type(right) in (int, float), f"non-numeric {label}")
    require(
        math.isclose(float(left), float(right), rel_tol=1e-11, abs_tol=1e-11),
        f"frozen summary mismatch for {label}: {left} != {right}",
    )


def build_computed_metrics(
    strata_accumulators: Mapping[tuple[str, str, str], Mapping[str, Any]],
) -> dict[str, Any]:
    task_accumulators: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
    dataset_accumulators: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    mode_accumulators: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for (dataset, task, mode), accumulator in strata_accumulators.items():
        task_accumulators[(dataset, task)].append(accumulator)
        dataset_accumulators[dataset].append(accumulator)
        mode_accumulators[mode].append(accumulator)

    finalized_tasks = {
        key: finalize_accumulator(merge_accumulators(values))
        for key, values in task_accumulators.items()
    }
    overall = finalize_accumulator(merge_accumulators(strata_accumulators.values()))
    macro_task = {
        metric: statistics.fmean(
            record["metrics"][metric] for record in finalized_tasks.values()
        )
        for metric in STANDARD_METRICS
    }
    by_dataset: dict[str, Any] = {}
    for dataset, accumulators in dataset_accumulators.items():
        micro = finalize_accumulator(merge_accumulators(accumulators))
        tasks = {
            key: record
            for key, record in finalized_tasks.items()
            if key[0] == dataset
        }
        dataset_macro = {
            metric: statistics.fmean(record["metrics"][metric] for record in tasks.values())
            for metric in STANDARD_METRICS
        }
        by_dataset[dataset] = {
            "sample_count": micro["sample_count"],
            "micro": {key: micro["metrics"][key] for key in STANDARD_METRICS},
            "macro_task": dataset_macro,
            "per_task": {
                f"{key[0]}::{key[1]}": {
                    "sample_count": record["sample_count"],
                    **{metric: record["metrics"][metric] for metric in STANDARD_METRICS},
                }
                for key, record in sorted(tasks.items())
            },
            "bbox": micro["bbox"],
        }

    strata = []
    for (dataset, task, mode), accumulator in sorted(
        strata_accumulators.items(),
        key=lambda item: (
            DATASET_ORDER.index(item[0][0]),
            item[0][1],
            MODE_ORDER[item[0][2]],
        ),
    ):
        record = finalize_accumulator(accumulator)
        strata.append(
            {
                "dataset": dataset,
                "task_category": task,
                "answer_mode": mode,
                **record,
            }
        )

    return {
        "sample_count": overall["sample_count"],
        "micro": {key: overall["metrics"][key] for key in STANDARD_METRICS},
        "macro_task": macro_task,
        "per_task": {
            f"{key[0]}::{key[1]}": {
                "sample_count": record["sample_count"],
                **{metric: record["metrics"][metric] for metric in STANDARD_METRICS},
            }
            for key, record in sorted(finalized_tasks.items())
        },
        "bbox": overall["bbox"],
        "by_dataset": by_dataset,
        "by_mode": {
            mode: finalize_accumulator(merge_accumulators(values))
            for mode, values in sorted(mode_accumulators.items(), key=lambda item: MODE_ORDER[item[0]])
        },
        "strata": strata,
    }


def compare_bbox(actual: Any, expected: Any, label: str) -> None:
    require((actual is None) == (expected is None), f"bbox presence mismatch for {label}")
    if actual is None:
        return
    require(actual["sample_count"] == expected["sample_count"], f"bbox count mismatch for {label}")
    for metric in BOX_METRICS:
        close(actual[metric], expected[metric], f"{label}.{metric}")


def compare_summary(computed: Mapping[str, Any], summary_metrics: Mapping[str, Any]) -> None:
    require(computed["sample_count"] == summary_metrics["sample_count"], "summary sample count")
    for section in ("micro", "macro_task"):
        for metric in STANDARD_METRICS:
            close(computed[section][metric], summary_metrics[section][metric], f"{section}.{metric}")
    require(set(computed["per_task"]) == set(summary_metrics["per_task"]), "per-task keys")
    for task, actual in computed["per_task"].items():
        expected = summary_metrics["per_task"][task]
        require(actual["sample_count"] == expected["sample_count"], f"count for {task}")
        for metric in STANDARD_METRICS:
            close(actual[metric], expected[metric], f"{task}.{metric}")
    compare_bbox(computed["bbox"], summary_metrics["bbox"], "overall bbox")
    require(set(computed["by_dataset"]) == set(summary_metrics["by_dataset"]), "dataset keys")
    for dataset, actual in computed["by_dataset"].items():
        expected = summary_metrics["by_dataset"][dataset]
        require(actual["sample_count"] == expected["sample_count"], f"count for {dataset}")
        for section in ("micro", "macro_task"):
            for metric in STANDARD_METRICS:
                close(
                    actual[section][metric],
                    expected[section][metric],
                    f"{dataset}.{section}.{metric}",
                )
        compare_bbox(actual["bbox"], expected["bbox"], f"{dataset}.bbox")


def _validate_source_summary(entry: Mapping[str, Any], summary: Mapping[str, Any]) -> None:
    require(summary.get("status") == "EXTERNAL_TRACK_B_RETAINED_COMPLETED", "source not complete")
    require(summary.get("model_id") == entry["model_id"], "summary model identity changed")
    require(summary.get("seed") == entry["seed"], "summary seed changed")
    require(summary.get("sample_count") == TOTAL, "summary cohort is incomplete")
    require(
        summary.get("predictions_sha256") == entry["predictions"]["sha256"],
        "summary prediction binding changed",
    )
    policy = summary.get("policy_audit", {})
    require(policy.get("parameter_updates") == 0, "formal Test performed parameter updates")
    require(policy.get("test_based_selection") is False, "formal Test was used for selection")


def _score_chunk(
    scorer: Any,
    rows: list[dict[str, Any]],
    accumulators: dict[tuple[str, str, str], dict[str, Any]],
) -> None:
    if not rows:
        return
    result = scorer.score_prediction_rows(rows)
    require(result["sample_count"] == len(rows), "frozen scorer dropped rows")
    require(len(result["per_sample"]) == len(rows), "frozen scorer sample detail mismatch")
    for row in result["per_sample"]:
        key = (row["dataset"], row["task_category"], row["answer_mode"])
        if key not in accumulators:
            accumulators[key] = new_accumulator()
        add_scored(accumulators[key], row)
    rows.clear()


def score_source(entry: Mapping[str, Any], scorer: Any) -> dict[str, Any]:
    summary_path = resolve_path(entry["summary"]["path"])
    prediction_path = resolve_path(entry["predictions"]["path"])
    require(summary_path.parent == prediction_path.parent, "predictions are not adjacent to summary")
    summary_payload = summary_path.read_bytes()
    require(
        hashlib.sha256(summary_payload).hexdigest() == entry["summary"]["sha256"],
        "summary SHA mismatch",
    )
    summary = decode_json(summary_payload, str(summary_path))
    _validate_source_summary(entry, summary)

    prediction_digest = hashlib.sha256()
    cohort_digest = hashlib.sha256()
    dataset_counts: dict[str, int] = defaultdict(int)
    mode_counts: dict[str, int] = defaultdict(int)
    accumulators: dict[tuple[str, str, str], dict[str, Any]] = {}
    chunk: list[dict[str, Any]] = []
    required_fields = {
        "sample_id",
        "question_id",
        "dataset",
        "split",
        "task_category",
        "question",
        "reference",
        "image_paths",
        "prediction",
        "answer_mode",
        "options",
        "valid_letters",
        "image_labels",
        "model_id",
    }
    count = 0
    with prediction_path.open("rb") as stream:
        for position, raw_line in enumerate(stream):
            prediction_digest.update(raw_line)
            require(raw_line.endswith(b"\n") and raw_line.strip(), f"partial row at {position}")
            row = decode_json(raw_line, f"{prediction_path}:{position + 1}")
            require(required_fields <= set(row), f"prediction fields missing at row {position}")
            require(row["model_id"] == entry["model_id"], f"row model changed at {position}")
            dataset = row["dataset"]
            task = row["task_category"]
            mode = row["answer_mode"]
            require(dataset in EXPECTED_DATASET_COUNTS, f"unexpected dataset at row {position}")
            require(mode in MODE_ORDER, f"unexpected answer mode at row {position}")
            require(all(isinstance(row[key], str) for key in ("task_category", "prediction", "reference")),
                    f"invalid text field at row {position}")
            require(all(isinstance(row[key], list) for key in ("options", "valid_letters")),
                    f"invalid answer schema at row {position}")
            dataset_counts[dataset] += 1
            mode_counts[mode] += 1
            identity = {
                "position": position,
                "sample_id": row["sample_id"],
                "question_id": row["question_id"],
                "dataset": dataset,
                "split": row["split"],
                "task_category": task,
                "question": row["question"],
                "reference": row["reference"],
                "image_paths": row["image_paths"],
                "answer_mode": mode,
                "options": row["options"],
                "valid_letters": row["valid_letters"],
                "image_labels": row["image_labels"],
            }
            cohort_digest.update(
                (
                    json.dumps(identity, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
                    + "\n"
                ).encode("utf-8")
            )
            chunk.append(
                {
                    "sample_id": f"report-row-{position:09d}",
                    "dataset": dataset,
                    "task_category": task,
                    "answer_mode": mode,
                    "prediction": row["prediction"],
                    "reference": row["reference"],
                    "options": row["options"],
                    "valid_letters": row["valid_letters"],
                }
            )
            count += 1
            if len(chunk) == 4096:
                _score_chunk(scorer, chunk, accumulators)
    _score_chunk(scorer, chunk, accumulators)

    require(count == TOTAL, "prediction cohort is incomplete")
    require(prediction_digest.hexdigest() == entry["predictions"]["sha256"], "prediction SHA mismatch")
    require(dict(dataset_counts) == EXPECTED_DATASET_COUNTS, "dataset counts changed")
    require(dict(sorted(mode_counts.items())) == EXPECTED_MODE_COUNTS, "answer-mode counts changed")
    require(len(accumulators) == EXPECTED_STRATA, "dataset/task/mode strata changed")
    computed = build_computed_metrics(accumulators)
    require(len(computed["per_task"]) == EXPECTED_TASK_GROUPS, "dataset/task groups changed")
    compare_summary(computed, summary["metrics"])
    return {
        "name": entry["name"],
        "display_model": entry["display_model"],
        "model_id": entry["model_id"],
        "seed": entry["seed"],
        "availability": "COMPLETED_INCLUDED",
        "summary": entry["summary"],
        "predictions": entry["predictions"],
        "sample_count": count,
        "cohort_identity_sha256": cohort_digest.hexdigest(),
        "summary_reproduction_passed": True,
        "metrics": {
            "micro": computed["micro"],
            "macro_task": computed["macro_task"],
            "bbox": computed["bbox"],
            "by_mode": computed["by_mode"],
            "strata": computed["strata"],
        },
    }


def distribution(values: Sequence[float]) -> dict[str, Any]:
    require(bool(values), "metric distribution cannot be empty")
    numeric = [float(value) for value in values]
    require(all(math.isfinite(value) for value in numeric), "non-finite cross-seed metric")
    return {
        "mean": statistics.fmean(numeric),
        "sample_std": statistics.stdev(numeric) if len(numeric) > 1 else None,
        "n_seeds": len(numeric),
        "values": numeric,
    }


def aggregate_records(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    counts = {int(record["sample_count"]) for record in records}
    require(len(counts) == 1, "sample counts differ across seeds")
    metric_keys = [set(record["metrics"]) for record in records]
    require(all(keys == metric_keys[0] for keys in metric_keys), "metric keys differ across seeds")
    return {
        "sample_count": counts.pop(),
        "metrics": {
            metric: distribution([record["metrics"][metric] for record in records])
            for metric in sorted(metric_keys[0])
        },
    }


def aggregate_model(display_model: str, runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    require(len(runs) == EXPECTED_COMPLETED_SEEDS[display_model], "completed seed count changed")
    model_ids = {run["model_id"] for run in runs}
    require(len(model_ids) == 1, "model IDs differ within display model")
    macro = {
        metric: distribution([run["metrics"]["macro_task"][metric] for run in runs])
        for metric in STANDARD_METRICS
    }
    micro = {
        metric: distribution([run["metrics"]["micro"][metric] for run in runs])
        for metric in STANDARD_METRICS
    }
    bbox = {
        metric: distribution([run["metrics"]["bbox"][metric] for run in runs])
        for metric in BOX_METRICS
    }
    mode_names = set(runs[0]["metrics"]["by_mode"])
    require(
        all(set(run["metrics"]["by_mode"]) == mode_names for run in runs),
        "answer modes differ across seeds",
    )
    by_mode = {
        mode: aggregate_records([run["metrics"]["by_mode"][mode] for run in runs])
        for mode in sorted(mode_names, key=MODE_ORDER.get)
    }
    run_strata = []
    for run in runs:
        run_strata.append(
            {
                (row["dataset"], row["task_category"], row["answer_mode"]): row
                for row in run["metrics"]["strata"]
            }
        )
    stratum_keys = set(run_strata[0])
    require(all(set(value) == stratum_keys for value in run_strata), "strata differ across seeds")
    strata = []
    for key in sorted(
        stratum_keys,
        key=lambda value: (DATASET_ORDER.index(value[0]), value[1], MODE_ORDER[value[2]]),
    ):
        aggregate = aggregate_records([value[key] for value in run_strata])
        strata.append(
            {
                "dataset": key[0],
                "task_category": key[1],
                "answer_mode": key[2],
                **aggregate,
            }
        )
    return {
        "display_model": display_model,
        "model_id": model_ids.pop(),
        "completed_seeds": sorted(run["seed"] for run in runs),
        "completed_seed_count": len(runs),
        "expected_seed_count": 3,
        "availability": "COMPLETE_3_OF_3" if len(runs) == 3 else "INTERIM_2_OF_3",
        "sample_count_per_seed": TOTAL,
        "macro_task": macro,
        "micro": micro,
        "bbox": bbox,
        "by_mode": by_mode,
        "strata": strata,
    }


def read_pending_status(entry: Mapping[str, Any]) -> dict[str, Any]:
    require(set(entry) == {"name", "display_model", "model_id", "seed", "status", "included_in_aggregates"},
            "pending entry contains unregistered data sources")
    require(entry["included_in_aggregates"] is False, "pending seed cannot enter aggregates")
    require(set(entry["status"]) == {"path"}, "only the pending status file may be read")
    path = resolve_path(entry["status"]["path"])
    payload = path.read_bytes()
    status = decode_json(payload, str(path))
    require(status.get("identity", {}).get("job") == "llava_20260912", "pending job changed")
    require(status.get("parameter_updates") == 0, "pending Test has parameter updates")
    completed = int(status.get("completed_predictions", 0))
    total = int(status.get("total_predictions", TOTAL))
    require(0 <= completed <= total == TOTAL, "invalid pending progress")
    return {
        "name": entry["name"],
        "display_model": entry["display_model"],
        "model_id": entry["model_id"],
        "seed": entry["seed"],
        "availability": "PENDING_NOT_INCLUDED",
        "runtime_status": str(status.get("status", "UNKNOWN")),
        "completed_predictions": completed,
        "total_predictions": total,
        "progress_fraction": completed / total,
        "updated_at": status.get("updated_at"),
        "status_artifact": {
            "path": entry["status"]["path"],
            "sha256_at_snapshot": hashlib.sha256(payload).hexdigest(),
        },
        "included_in_aggregates": False,
        "predictions_read": False,
        "formal_summary_read": False,
        "exclusion_reason": "formal Test output and audited formal_test_summary are not complete",
    }


def metric_contract(dataset: str, task: str, mode: str) -> tuple[str, str, str, str]:
    if mode == "bbox":
        return "mean_iou", "mIoU ↑", "accuracy_iou_0_5", "Acc@0.5 ↑"
    if mode == "generation":
        return "token_f1", "Token F1 ↑", "rouge_l", "ROUGE-L ↑"
    if mode == "short" and dataset == "EarthVQA" and task in OPEN_EARTH_SHORT_TASKS:
        return "token_f1", "Token F1 ↑", "rouge_l", "ROUGE-L ↑"
    if mode in {"choice", "multi_choice", "numeric", "numeric_range"}:
        return "task_correct", "Task Correct ↑", "parse_failure", "Parse failure ↓"
    require(mode == "short", f"no metric contract for {mode}")
    return "task_correct", "Task Correct ↑", "token_f1", "Token F1 ↑"


def _format_distribution(value: Mapping[str, Any]) -> str:
    deviation = value["sample_std"]
    if deviation is None:
        return f"{value['mean']:.6f} (n=1)"
    return f"{value['mean']:.6f} ± {deviation:.6f}"


def _escape_markdown(value: Any) -> str:
    return str(value).replace("|", "\\|").replace("\n", " ")


def render_report(analysis: Mapping[str, Any]) -> str:
    models = {model["display_model"]: model for model in analysis["models"]}
    pending = analysis["pending"]
    lines = [
        "# 外部模型正式 Test 指标分层表（阶段性 v2）",
        "",
        "> **阶段性、非最终三种子报告。** Qwen-VL 已完成 3/3 个 seed；"
        "LLaVA-1.5-7B 仅纳入已完成的 seed 20260911、20260913。"
        "seed 20260912 标记为 pending，未读取其 predictions，未纳入任何均值或标准差。",
        "",
        "## 1. 完成状态",
        "",
        "| 模型 | 模型 ID | 已纳入 seed | 完成度 | 每 seed 样本数 | 汇总状态 |",
        "|---|---|---|---:|---:|---|",
    ]
    for name in MODEL_ORDER:
        model = models[name]
        seeds = ", ".join(str(seed) for seed in model["completed_seeds"])
        lines.append(
            f"| {name} | `{model['model_id']}` | {seeds} | "
            f"{model['completed_seed_count']}/{model['expected_seed_count']} | "
            f"{model['sample_count_per_seed']:,} | {model['availability']} |"
        )
    lines.extend(
        [
            f"| LLaVA-1.5-7B pending | `{pending['model_id']}` | {pending['seed']} | "
            f"{pending['completed_predictions']:,}/{pending['total_predictions']:,} "
            f"({pending['progress_fraction']:.1%}) | — | {pending['runtime_status']}；不纳入 |",
            "",
            "## 2. 总体导航",
            "",
            "| 模型 | Macro dataset-task Task Correct | Micro Task Correct | Overall/Micro Token F1¹ | Generation-only Token F1² | Generation-only ROUGE-L² | BBox mIoU | BBox Acc@0.5 |",
            "|---|---:|---:|---:|---:|---:|---:|---:|",
        ]
    )
    for name in MODEL_ORDER:
        model = models[name]
        generation = model["by_mode"]["generation"]["metrics"]
        lines.append(
            f"| {name} | {_format_distribution(model['macro_task']['task_correct'])} | "
            f"{_format_distribution(model['micro']['task_correct'])} | "
            f"{_format_distribution(model['micro']['token_f1'])} | "
            f"{_format_distribution(generation['token_f1'])} | "
            f"{_format_distribution(generation['rouge_l'])} | "
            f"{_format_distribution(model['bbox']['mean_iou'])} | "
            f"{_format_distribution(model['bbox']['accuracy_iou_0_5'])} |"
        )
    lines.extend(
        [
            "",
            "¹ **Overall/Micro Token F1** 在全部 188,743 条样本上计算，包含选择、数值、短答、生成和 bbox 等模式，不能称为 generation Token F1。  ",
            "² **Generation-only** 只聚合 `answer_mode=generation` 的 88,624 条样本。",
            "",
            "## 3. answer_mode 与适用指标",
            "",
            "| answer_mode | 主指标 | 辅指标 | 解释 |",
            "|---|---|---|---|",
            "| `choice` / `multi_choice` | Task Correct ↑ | Parse failure ↓ | 冻结解析后选项完全正确 |",
            "| `numeric` / `numeric_range` | Task Correct ↑ | Parse failure ↓ | 冻结数值/区间解析后完全正确 |",
            "| `generation` | Token F1 ↑ | ROUGE-L ↑ | 开放式文本重叠指标 |",
            "| `bbox` | mIoU ↑ | Acc@0.5 ↑ | 归一化框 IoU 均值与 IoU≥0.5 比例 |",
            "| `short` | Task Correct ↑ | Token F1 ↑ | 约束短答默认使用严格正确率，并辅以词元重叠 |",
            "| EarthVQA 开放式 `short` | Token F1 ↑ | ROUGE-L ↑ | Comprehensive Analysis、Object Situation Analysis 单独按开放式文本阅读 |",
            "",
            "所有指标均由绑定 SHA 的 `agrimoe/evaluation/formal_vlm.py::score_prediction_rows` 重算；"
            "表中“±”为跨已完成 seed 的**样本标准差**（ddof=1），不是标准误。",
            "",
            "## 4. 数据集结构",
            "",
            "| 数据集 | 每 seed 样本数 | task_category 数 | task×answer_mode 层数 | answer_mode |",
            "|---|---:|---:|---:|---|",
        ]
    )
    schema = analysis["dataset_schema"]
    for dataset in DATASET_ORDER:
        value = schema[dataset]
        lines.append(
            f"| {dataset} | {value['sample_count']:,} | {value['task_count']} | "
            f"{value['stratum_count']} | {', '.join(f'`{mode}`' for mode in value['answer_modes'])} |"
        )

    lines.extend(
        [
            "",
            "### 4.1 AgroMind 任务 ID 阅读辅助",
            "",
            "> **声明：** 指标表始终保留冻结数据中的官方任务 ID。下列中文仅为"
            "“按冻结题面归纳的阅读辅助”，不是官方全称，也不用于评分。",
            "",
            "| 官方任务 ID | 按冻结题面归纳的阅读辅助（非官方全称） |",
            "|---|---|",
        ]
    )
    for task_id, helper in AGROMIND_READING_HELP.items():
        lines.append(f"| `{task_id}` | {helper} |")

    for model_section, name in enumerate(MODEL_ORDER, start=5):
        model = models[name]
        seed_text = ", ".join(str(seed) for seed in model["completed_seeds"])
        strata_index = {
            (row["dataset"], row["task_category"], row["answer_mode"]): row
            for row in model["strata"]
        }
        lines.extend(
            [
                "",
                f"## {model_section}. {name}：模型→数据集→任务→模式",
                "",
                f"纳入 seed：**{seed_text}**（{model['completed_seed_count']}/3）；"
                f"状态：`{model['availability']}`。",
            ]
        )
        for dataset_index, dataset in enumerate(DATASET_ORDER, start=1):
            value = schema[dataset]
            lines.extend(
                [
                    "",
                    f"### {model_section}.{dataset_index} {dataset}",
                    "",
                    f"每 seed **{value['sample_count']:,}** 条；下表继续按 "
                    "`task_category → answer_mode` 展开。",
                    "",
                    "| task_category | answer_mode | N/seed | 主指标 | 均值 ± 样本标准差 | 辅指标 | 均值 ± 样本标准差 |",
                    "|---|---|---:|---|---:|---|---:|",
                ]
            )
            keys = [key for key in strata_index if key[0] == dataset]
            keys.sort(key=lambda key: (key[1], MODE_ORDER[key[2]]))
            for key in keys:
                _, task, mode = key
                row = strata_index[key]
                primary, primary_label, auxiliary, auxiliary_label = metric_contract(*key)
                lines.append(
                    f"| {_escape_markdown(task)} | `{mode}` | {row['sample_count']:,} | "
                    f"{primary_label} | {_format_distribution(row['metrics'][primary])} | "
                    f"{auxiliary_label} | {_format_distribution(row['metrics'][auxiliary])} |"
                )

    section = 7

    lines.extend(
        [
            "",
            f"## {section}. Macro、Micro 与阅读限制",
            "",
            "- **Micro**：在一个 seed 的全部样本上直接求均值，样本多的数据集/任务权重更大。",
            "- **Macro dataset-task**：先对 34 个 `dataset::task_category` 分组分别求值，再等权平均；不同 answer_mode 在所属任务内仍按样本数合并。",
            "- **分层表**：每行固定一个 `dataset::task_category::answer_mode`，避免把不适用的指标横向混用。",
            "- **Task Correct**：非 bbox 为冻结解析后的精确匹配；bbox 为 `IoU≥0.5`。开放式文本不应只依赖精确匹配。",
            "- **Token F1/ROUGE-L**：均经过冻结 VQA 文本归一化；不代表语义等价，也不应跨 answer_mode 直接解释优劣。",
            "- 本报告仅做描述性汇总，不进行 Test 上的模型选择或调参。",
            "",
            f"## {section + 1}. LLaVA seed12（pending）",
            "",
            f"- 状态快照：`{pending['runtime_status']}`；"
            f"{pending['completed_predictions']:,}/{pending['total_predictions']:,}（{pending['progress_fraction']:.2%}）。",
            f"- 状态更新时间：`{pending['updated_at']}`。",
            f"- 只读取状态文件：`{pending['status_artifact']['path']}`。",
            "- 未读取该 seed 的 predictions，未读取或假设 formal summary，且未纳入任何均值、标准差或排名。",
            "- 即使运行状态随后变化，本 v2 仍是该时间点的阶段性快照；须完成身份与完整性审计后另发最终 3-seed 表。",
            "",
            f"## {section + 2}. 数据来源与复现",
            "",
            "正式指标数据仅来自下列 5 份已完成 summary 及各自同目录 predictions：",
            "",
            "| 模型 | seed | summary（SHA256） | predictions（SHA256） | 冻结汇总复算 |",
            "|---|---:|---|---|---|",
        ]
    )
    for run in analysis["source_runs"]:
        lines.append(
            f"| {run['display_model']} | {run['seed']} | "
            f"`{run['summary']['path']}`<br>`{run['summary']['sha256']}` | "
            f"`{run['predictions']['path']}`<br>`{run['predictions']['sha256']}` | PASS |"
        )
    lines.extend(
        [
            "",
            f"冻结 scorer：`{analysis['scoring']['path']}`，SHA256 "
            f"`{analysis['scoring']['sha256']}`。",
            "",
            "生成命令（目标目录首次生成时）：",
            "",
            "```bash",
            "CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 python "
            "scripts/build_external_formal_test_readable_v2.py --config "
            "configs/formal_comparisons/stage2/external_formal_test_readable_interim_v2.json",
            "```",
            "",
            "配套逐 seed 长表：`metrics_long.csv`；机器可读聚合：`analysis.json`；完整性记录：`completion.json`。",
            "",
            f"CPU-only 报告动作计数：model forwards={analysis['execution']['model_forwards']}，"
            f"parameter updates={analysis['execution']['parameter_updates']}，"
            f"GPU process actions={analysis['execution']['gpu_process_actions']}，"
            f"prediction modifications={analysis['execution']['prediction_modifications']}。",
        ]
    )
    return "\n".join(lines) + "\n"


def build_dataset_schema(model: Mapping[str, Any]) -> dict[str, Any]:
    result = {}
    for dataset in DATASET_ORDER:
        rows = [row for row in model["strata"] if row["dataset"] == dataset]
        result[dataset] = {
            "sample_count": sum(row["sample_count"] for row in rows),
            "task_count": len({row["task_category"] for row in rows}),
            "stratum_count": len(rows),
            "answer_modes": sorted({row["answer_mode"] for row in rows}, key=MODE_ORDER.get),
        }
        require(result[dataset]["sample_count"] == EXPECTED_DATASET_COUNTS[dataset],
                f"schema count changed for {dataset}")
    return result


def render_csv(source_runs: Sequence[Mapping[str, Any]]) -> str:
    stream = io.StringIO(newline="")
    fields = [
        "model",
        "model_id",
        "seed",
        "dataset",
        "task_category",
        "answer_mode",
        "sample_count",
        *STANDARD_METRICS,
        *BOX_METRICS,
        "summary_path",
        "summary_sha256",
        "predictions_path",
        "predictions_sha256",
    ]
    writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
    writer.writeheader()
    for run in source_runs:
        for row in run["metrics"]["strata"]:
            output = {
                "model": run["display_model"],
                "model_id": run["model_id"],
                "seed": run["seed"],
                "dataset": row["dataset"],
                "task_category": row["task_category"],
                "answer_mode": row["answer_mode"],
                "sample_count": row["sample_count"],
                "summary_path": run["summary"]["path"],
                "summary_sha256": run["summary"]["sha256"],
                "predictions_path": run["predictions"]["path"],
                "predictions_sha256": run["predictions"]["sha256"],
            }
            for metric in STANDARD_METRICS + BOX_METRICS:
                output[metric] = row["metrics"].get(metric, "")
            writer.writerow(output)
    return stream.getvalue()


def recheck_immutable_inputs(config_path: Path, config_sha: str) -> None:
    require(sha256_file(config_path) == config_sha, "registration changed during generation")
    require(sha256_file(ROOT / SCORER_REL) == SCORER_SHA256, "scorer changed during generation")
    for entry in REGISTERED_SOURCES:
        for key in ("summary", "predictions"):
            path = resolve_path(entry[key]["path"])
            require(sha256_file(path) == entry[key]["sha256"], f"{key} changed during generation")


def write_new(path: Path, payload: bytes) -> None:
    with path.open("xb") as stream:
        stream.write(payload)


def generate(config_path: Path) -> Path:
    config, config_sha = load_registration(config_path)
    scorer, scorer_sha = load_frozen_scorer()
    output = resolve_path(config["output"])
    require(not output.exists(), f"refusing to overwrite report output: {output}")

    source_runs = []
    cohort_identity = None
    for entry in config["completed_sources"]:
        print(f"Scoring {entry['display_model']} seed {entry['seed']} on CPU", flush=True)
        run = score_source(entry, scorer)
        if cohort_identity is None:
            cohort_identity = run["cohort_identity_sha256"]
        require(run["cohort_identity_sha256"] == cohort_identity, "completed cohorts differ")
        source_runs.append(run)

    models = [
        aggregate_model(name, [run for run in source_runs if run["display_model"] == name])
        for name in MODEL_ORDER
    ]
    pending = read_pending_status(config["pending_source"])
    generated_at = datetime.now(timezone.utc).isoformat()
    analysis = {
        "schema_version": 2,
        "status": "EXTERNAL_FORMAL_TEST_READABLE_INTERIM_V2_COMPLETE",
        "scope": config["scope"],
        "generated_at": generated_at,
        "availability": {
            "Qwen-VL": "3/3 completed and included",
            "LLaVA-1.5-7B": "2/3 completed and included; seed 20260912 pending",
            "final_three_seed_report": False,
        },
        "scoring": {
            "path": str(SCORER_REL),
            "sha256": scorer_sha,
            "function": "score_prediction_rows",
            "summary_reproduction_tolerance": 1e-11,
            "sample_standard_deviation_ddof": 1,
        },
        "execution": {
            "device": "CPU-only",
            "model_forwards": 0,
            "parameter_updates": 0,
            "gpu_process_actions": 0,
            "prediction_modifications": 0,
            "test_based_selection": False,
        },
        "cohort_identity_sha256": cohort_identity,
        "dataset_schema": build_dataset_schema(models[0]),
        "source_runs": source_runs,
        "models": models,
        "pending": pending,
        "limitations": [
            "LLaVA seed 20260912 is pending and excluded from all aggregates.",
            "Overall Token F1 contains every answer mode and is not generation-only Token F1.",
            "Metrics across incompatible answer modes must not be interpreted as interchangeable.",
            "This descriptive Test report is not used for model selection or tuning.",
        ],
    }
    report = render_report(analysis).encode("utf-8")
    long_csv = render_csv(source_runs).encode("utf-8")
    analysis_payload = (
        json.dumps(analysis, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode("utf-8")

    recheck_immutable_inputs(config_path, config_sha)
    output.mkdir(parents=False)
    write_new(output / "analysis.json", analysis_payload)
    write_new(output / "metrics_long.csv", long_csv)
    write_new(output / "report.md", report)
    artifacts = {
        name: {
            "path": str(OUTPUT_REL / name),
            "sha256": sha256_file(output / name),
            "bytes": (output / name).stat().st_size,
        }
        for name in ("analysis.json", "metrics_long.csv", "report.md")
    }
    completion = {
        "schema_version": 2,
        "status": "EXTERNAL_FORMAL_TEST_READABLE_INTERIM_V2_COMPLETE",
        "generated_at": generated_at,
        "config": {"path": str(CONFIG_REL), "sha256": config_sha},
        "scorer": {"path": str(SCORER_REL), "sha256": scorer_sha},
        "completed_sources_included": 5,
        "qwen_completed_seeds": 3,
        "llava_completed_seeds": 2,
        "llava_seed_20260912": "PENDING_NOT_INCLUDED",
        "sample_count_per_completed_seed": TOTAL,
        "model_forwards": 0,
        "parameter_updates": 0,
        "gpu_process_actions": 0,
        "prediction_modifications": 0,
        "pending_predictions_read": False,
        "test_based_selection": False,
        "immutable_inputs_rechecked": True,
        "artifacts": artifacts,
    }
    completion_payload = (
        json.dumps(completion, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False)
        + "\n"
    ).encode("utf-8")
    write_new(output / "completion.json", completion_payload)
    print(json.dumps(completion, ensure_ascii=False, sort_keys=True), flush=True)
    return output


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / CONFIG_REL)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    generate(args.config)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
