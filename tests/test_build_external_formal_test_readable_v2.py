"""Tests for the CPU-only readable external formal Test report."""

import csv
import hashlib
import importlib.util
import json
import math
import statistics
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/build_external_formal_test_readable_v2.py"
SPEC = importlib.util.spec_from_file_location("build_external_formal_test_readable_v2", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
report = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(report)
CONFIG = ROOT / report.CONFIG_REL
OUTPUT = ROOT / report.OUTPUT_REL


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_cpu_only_guard_rejects_visible_gpu(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    with pytest.raises(ValueError, match="CUDA_VISIBLE_DEVICES"):
        report.validate_cpu_only()


def test_registration_has_exact_completed_and_pending_sources(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    config, _ = report.load_registration(CONFIG)
    assert config["completed_sources"] == report.REGISTERED_SOURCES
    assert len(config["completed_sources"]) == 5
    assert [item["seed"] for item in config["completed_sources"][:3]] == [
        20260911,
        20260912,
        20260913,
    ]
    assert [item["seed"] for item in config["completed_sources"][3:]] == [
        20260911,
        20260913,
    ]
    source_paths = {
        item[kind]["path"]
        for item in config["completed_sources"]
        for kind in ("summary", "predictions")
    }
    assert len(source_paths) == 10
    assert all("seed12_resume_gpu4_20260914_v4" not in path for path in source_paths)
    pending = config["pending_source"]
    assert set(pending) == {
        "name",
        "display_model",
        "model_id",
        "seed",
        "status",
        "included_in_aggregates",
    }
    assert set(pending["status"]) == {"path"}
    assert pending["included_in_aggregates"] is False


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
        ("PlantExpertVQA", "General Health Assessment", "short", ("task_correct", "token_f1")),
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
    assert accumulators[("CDDM", "disease_diagnosis", "generation")]["sums"]["token_f1"] == 1.0


def test_generated_report_contract():
    assert OUTPUT.is_dir(), "run the registered report generator before the full test file"
    analysis = json.loads((OUTPUT / "analysis.json").read_text())
    completion = json.loads((OUTPUT / "completion.json").read_text())
    markdown = (OUTPUT / "report.md").read_text()

    assert analysis["status"] == "EXTERNAL_FORMAL_TEST_READABLE_INTERIM_V2_COMPLETE"
    assert analysis["execution"] == {
        "device": "CPU-only",
        "model_forwards": 0,
        "parameter_updates": 0,
        "gpu_process_actions": 0,
        "prediction_modifications": 0,
        "test_based_selection": False,
    }
    assert analysis["pending"]["seed"] == 20260912
    assert analysis["pending"]["included_in_aggregates"] is False
    assert analysis["pending"]["predictions_read"] is False
    assert analysis["pending"]["formal_summary_read"] is False

    models = {value["display_model"]: value for value in analysis["models"]}
    assert models["Qwen-VL"]["completed_seeds"] == [20260911, 20260912, 20260913]
    assert models["LLaVA-1.5-7B"]["completed_seeds"] == [20260911, 20260913]
    assert len(models["Qwen-VL"]["strata"]) == report.EXPECTED_STRATA
    assert len(models["LLaVA-1.5-7B"]["strata"]) == report.EXPECTED_STRATA
    assert set(analysis["dataset_schema"]) == set(report.DATASET_ORDER)

    agro_ids = {
        value["task_category"]
        for value in models["Qwen-VL"]["strata"]
        if value["dataset"] == "AgroMind"
    }
    assert agro_ids == set(report.AGROMIND_READING_HELP)
    assert "按冻结题面归纳的阅读辅助" in markdown
    assert "不是官方全称" in markdown
    assert "## 5. Qwen-VL：模型→数据集→任务→模式" in markdown
    assert "## 6. LLaVA-1.5-7B：模型→数据集→任务→模式" in markdown
    assert "Overall/Micro Token F1" in markdown
    assert "不能称为 generation Token F1" in markdown
    assert "seed 20260912 标记为 pending" in markdown

    assert completion["model_forwards"] == 0
    assert completion["parameter_updates"] == 0
    assert completion["pending_predictions_read"] is False
    for name, identity in completion["artifacts"].items():
        path = ROOT / identity["path"]
        assert path.name == name
        assert digest(path) == identity["sha256"]
        assert path.stat().st_size == identity["bytes"]


def test_generated_cross_seed_statistics_and_long_table():
    analysis = json.loads((OUTPUT / "analysis.json").read_text())
    qwen_runs = [run for run in analysis["source_runs"] if run["display_model"] == "Qwen-VL"]
    qwen_model = next(model for model in analysis["models"] if model["display_model"] == "Qwen-VL")
    key = ("CDDM", "disease_diagnosis", "generation")

    def indexed(rows):
        return {
            (row["dataset"], row["task_category"], row["answer_mode"]): row for row in rows
        }

    values = [indexed(run["metrics"]["strata"])[key]["metrics"]["token_f1"] for run in qwen_runs]
    aggregate = indexed(qwen_model["strata"])[key]["metrics"]["token_f1"]
    assert aggregate["mean"] == pytest.approx(statistics.fmean(values))
    assert aggregate["sample_std"] == pytest.approx(statistics.stdev(values))
    assert math.isfinite(aggregate["sample_std"])

    with (OUTPUT / "metrics_long.csv").open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 5 * report.EXPECTED_STRATA
    assert {row["model"] for row in rows} == {"Qwen-VL", "LLaVA-1.5-7B"}
    assert {int(row["seed"]) for row in rows if row["model"] == "LLaVA-1.5-7B"} == {
        20260911,
        20260913,
    }


def test_v1_report_remains_present():
    v1 = ROOT / "outputs/external_formal_test_metrics_interim_20260914_v1"
    assert {path.name for path in v1.iterdir() if path.is_file()} >= {
        "analysis.json",
        "completion.json",
        "report.md",
    }
