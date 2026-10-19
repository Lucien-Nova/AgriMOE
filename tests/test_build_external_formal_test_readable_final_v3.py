"""Tests for the final CPU-only external formal Test report."""

import csv
import hashlib
import importlib.util
import json
import math
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/build_external_formal_test_readable_final_v3.py"
SPEC = importlib.util.spec_from_file_location(
    "build_external_formal_test_readable_final_v3", SCRIPT
)
assert SPEC is not None and SPEC.loader is not None
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)
CONFIG = ROOT / report.CONFIG_REL
OUTPUT = ROOT / report.OUTPUT_REL
EXPECTED_SEEDS = [20260911, 20260912, 20260913]


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def test_cpu_only_guard_rejects_visible_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        report.validate_cpu_only()


def test_registration_has_two_complete_three_seed_models(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config, _ = report.load_registration(CONFIG)
    assert config["completed_sources"] == report.REGISTERED_SOURCES
    assert len(config["completed_sources"]) == 6
    assert set(config) == {
        "schema_version",
        "status",
        "scope",
        "output",
        "scorer",
        "completed_sources",
        "expected",
        "policy",
    }
    by_model = {
        model: sorted(
            item["seed"]
            for item in config["completed_sources"]
            if item["display_model"] == model
        )
        for model in report.MODEL_ORDER
    }
    assert by_model == {model: EXPECTED_SEEDS for model in report.MODEL_ORDER}
    source_paths = {
        item[kind]["path"]
        for item in config["completed_sources"]
        for kind in ("summary", "predictions")
    }
    assert len(source_paths) == 12
    assert any("external_llava_seed12_resume_gpu4_20260914_v5" in path for path in source_paths)


def test_dataset_roles_are_complete_and_non_overlapping():
    datasets = [dataset for role in report.DATASET_ROLES for dataset in role["datasets"]]
    assert sorted(datasets) == sorted(report.DATASET_ORDER)
    assert len(datasets) == len(set(datasets))
    assert sum(role["sample_count_per_seed"] for role in report.DATASET_ROLES) == report.TOTAL
    for role in report.DATASET_ROLES:
        assert role["sample_count_per_seed"] == sum(
            report.EXPECTED_DATASET_COUNTS[dataset] for dataset in role["datasets"]
        )


@pytest.mark.parametrize(
    "dataset,task,mode,expected",
    [
        ("AgMMU", "species", "choice", ("task_correct", "parse_failure")),
        ("AgroMind", "BD", "bbox", ("mean_iou", "accuracy_iou_0_5")),
        ("CDDM", "disease_diagnosis", "generation", ("token_f1", "rouge_l")),
        (
            "EarthVQA",
            "Comprehensive Analysis",
            "short",
            ("token_f1", "rouge_l"),
        ),
        ("EarthVQA", "Basic Judging", "short", ("task_correct", "token_f1")),
        (
            "PlantExpertVQA",
            "General Health Assessment",
            "short",
            ("task_correct", "token_f1"),
        ),
    ],
)
def test_metric_contract_is_answer_mode_appropriate(dataset, task, mode, expected):
    primary, _, auxiliary, _ = report.metric_contract(dataset, task, mode)
    assert (primary, auxiliary) == expected


def test_distribution_uses_sample_standard_deviation():
    value = report.distribution([1.0, 2.0, 4.0])
    assert value["mean"] == pytest.approx(statistics.fmean([1.0, 2.0, 4.0]))
    assert value["sample_std"] == pytest.approx(statistics.stdev([1.0, 2.0, 4.0]))
    assert value["n_seeds"] == 3


def test_frozen_scorer_is_bound_and_used(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    scorer, scorer_sha = report.load_frozen_scorer()
    assert scorer_sha == report.SCORER_SHA256
    rows = [
        {
            "sample_id": "choice",
            "dataset": "AgMMU",
            "task_category": "species",
            "answer_mode": "choice",
            "prediction": "A",
            "reference": "A",
            "options": ["wheat", "rice"],
            "valid_letters": ["A", "B"],
        },
        {
            "sample_id": "generation",
            "dataset": "CDDM",
            "task_category": "disease_diagnosis",
            "answer_mode": "generation",
            "prediction": "apple leaf rust",
            "reference": "apple leaf rust",
            "options": [],
            "valid_letters": [],
        },
    ]
    accumulators = {}
    report._score_chunk(scorer, rows, accumulators)
    assert rows == []
    assert accumulators[("AgMMU", "species", "choice")]["sums"]["task_correct"] == 1.0
    assert (
        accumulators[("CDDM", "disease_diagnosis", "generation")]["sums"]["token_f1"]
        == 1.0
    )


def test_generated_report_contract():
    assert OUTPUT.is_dir(), "run the registered final report generator first"
    analysis = json.loads((OUTPUT / "analysis.json").read_text())
    completion = json.loads((OUTPUT / "completion.json").read_text())
    markdown = (OUTPUT / "report.md").read_text()

    assert analysis["status"] == "EXTERNAL_FORMAL_TEST_READABLE_FINAL_V3_COMPLETE"
    assert analysis["availability"]["final_three_seed_report"] is True
    assert analysis["execution"] == {
        "device": "CPU-only",
        "model_forwards": 0,
        "parameter_updates": 0,
        "gpu_process_actions": 0,
        "prediction_modifications": 0,
        "test_based_selection": False,
    }
    assert len(analysis["source_runs"]) == 6
    assert sum(run["sample_count"] for run in analysis["source_runs"]) == 6 * report.TOTAL

    models = {value["display_model"]: value for value in analysis["models"]}
    assert set(models) == set(report.MODEL_ORDER)
    for model in models.values():
        assert model["completed_seeds"] == EXPECTED_SEEDS
        assert model["completed_seed_count"] == 3
        assert model["availability"] == "COMPLETE_3_OF_3"
        assert len(model["strata"]) == report.EXPECTED_STRATA

    assert set(analysis["dataset_schema"]) == set(report.DATASET_ORDER)
    assert analysis["dataset_roles"] == list(report.DATASET_ROLES)
    assert "## 5. Qwen-VL：模型→数据集→任务→模式" in markdown
    assert "## 6. LLaVA-1.5-7B：模型→数据集→任务→模式" in markdown
    assert "Overall/Micro Token F1" in markdown
    assert "不能称为 generation Token F1" in markdown
    assert "本地适配链路 zero-shot" in markdown
    assert "不能宣称相对于所有上游语料的绝对 zero-shot" in markdown
    assert "pending" not in markdown.lower()
    assert "阶段性" not in markdown

    assert completion["completed_sources_included"] == 6
    assert completion["qwen_completed_seeds"] == 3
    assert completion["llava_completed_seeds"] == 3
    assert completion["total_predictions_scored"] == 6 * report.TOTAL
    assert completion["model_forwards"] == 0
    assert completion["parameter_updates"] == 0
    assert completion["gpu_process_actions"] == 0
    assert completion["prediction_modifications"] == 0
    for name, identity in completion["artifacts"].items():
        path = ROOT / identity["path"]
        assert path.name == name
        assert digest(path) == identity["sha256"]
        assert path.stat().st_size == identity["bytes"]


def test_generated_cross_seed_statistics_and_long_table():
    analysis = json.loads((OUTPUT / "analysis.json").read_text())
    for display_model in report.MODEL_ORDER:
        runs = [
            run for run in analysis["source_runs"] if run["display_model"] == display_model
        ]
        model = next(
            value for value in analysis["models"] if value["display_model"] == display_model
        )
        key = ("CDDM", "disease_diagnosis", "generation")

        def indexed(rows):
            return {
                (row["dataset"], row["task_category"], row["answer_mode"]): row
                for row in rows
            }

        values = [indexed(run["metrics"]["strata"])[key]["metrics"]["token_f1"] for run in runs]
        aggregate = indexed(model["strata"])[key]["metrics"]["token_f1"]
        assert aggregate["mean"] == pytest.approx(statistics.fmean(values))
        assert aggregate["sample_std"] == pytest.approx(statistics.stdev(values))
        assert aggregate["n_seeds"] == 3
        assert math.isfinite(aggregate["sample_std"])

    with (OUTPUT / "metrics_long.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 6 * report.EXPECTED_STRATA
    assert {row["model"] for row in rows} == set(report.MODEL_ORDER)
    for display_model in report.MODEL_ORDER:
        assert sorted({int(row["seed"]) for row in rows if row["model"] == display_model}) == (
            EXPECTED_SEEDS
        )


def test_generated_source_and_output_bindings_are_intact():
    analysis = json.loads((OUTPUT / "analysis.json").read_text())
    for run in analysis["source_runs"]:
        for kind in ("summary", "predictions"):
            identity = run[kind]
            path = ROOT / identity["path"]
            assert path.is_file() and path.stat().st_size > 0
            assert digest(path) == identity["sha256"]


def test_historical_reports_remain_present():
    for relative in (
        "outputs/external_formal_test_metrics_interim_20260914_v1",
        "outputs/external_formal_test_metrics_readable_20260914_v2",
    ):
        output = ROOT / relative
        assert output.is_dir()
        assert {path.name for path in output.iterdir() if path.is_file()} >= {
            "analysis.json",
            "completion.json",
            "report.md",
        }
