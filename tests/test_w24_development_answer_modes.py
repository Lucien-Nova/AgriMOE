from __future__ import annotations

import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import evaluate_uft_r2s_w24_development_answer_modes as answer_modes
from scripts.evaluate_uft_r2s_w24_development_answer_modes import (
    EXPECTED_STATUS,
    _primary_summary,
    _spectral_contract,
    grouped_metrics,
    load_development_data,
    load_protocol,
    paired_primary_comparison,
    parse_inline_choices,
    verify_spectral_sources,
)


class _Sample:
    def __init__(self, question: str) -> None:
        self.question = question


class _CachedSample:
    def __init__(self, sample_id: str) -> None:
        self.stage2 = SimpleNamespace(sample_id=sample_id)


def test_parse_inline_choices_separates_stem_and_registered_options() -> None:
    stem, options, letters = parse_inline_choices(
        "Which classes touch? a) Cropland and forest, b) Water and wetland, "
        "c) Pasture and urban, d) Bare soil and shrub"
    )

    assert stem == "Which classes touch?"
    assert options == (
        "Cropland and forest",
        "Water and wetland",
        "Pasture and urban",
        "Bare soil and shrub",
    )
    assert letters == ("A", "B", "C", "D")


def test_parse_inline_choices_rejects_noncontiguous_letters() -> None:
    with pytest.raises(ValueError, match="not contiguous"):
        parse_inline_choices("Choose one: a) first c) third")


@pytest.mark.parametrize(
    ("task_id", "expected_mode"),
    (
        (6, "generation"),
        (7, "short"),
        (10, "short"),
        (11, "numeric"),
        (12, "short"),
    ),
)
def test_spectral_contract_modes_are_task_frozen(
    task_id: int, expected_mode: str
) -> None:
    contract = _spectral_contract(_Sample("Question") , task_id)  # type: ignore[arg-type]

    assert contract.answer_mode == expected_mode
    assert contract.task_category == f"task_{task_id}"


def test_spectral_choice_contract_extracts_options() -> None:
    contract = _spectral_contract(
        _Sample("Select a relation: a) north b) south c) east d) west"),  # type: ignore[arg-type]
        8,
    )

    assert contract.question == "Select a relation"
    assert contract.answer_mode == "choice"
    assert contract.valid_letters == ("A", "B", "C", "D")
    assert contract.options == ("north", "south", "east", "west")


def test_primary_summary_uses_token_f1_only_for_generation() -> None:
    summary = _primary_summary(
        {
            "per_sample": [
                {
                    "dataset": "A",
                    "task_category": "generation",
                    "answer_mode": "generation",
                    "token_f1": 0.6,
                    "task_correct": 0.0,
                },
                {
                    "dataset": "B",
                    "task_category": "choice",
                    "answer_mode": "choice",
                    "token_f1": 0.0,
                    "task_correct": 1.0,
                },
            ]
        }
    )

    assert summary["macro_dataset_task"] == pytest.approx(0.8)
    assert summary["micro"] == pytest.approx(0.8)
    assert summary["answer_mode"] == {"choice": 1.0, "generation": 0.6}


def test_grouped_metrics_reports_choice_accuracy_and_generation_f1() -> None:
    rows = [
        {
            "sample_id": "choice",
            "dataset": "BigEarthNet-S2",
            "task_category": "task_8",
            "answer_mode": "choice",
            "prediction": "B",
            "reference": "b",
            "options": ["first", "second"],
            "valid_letters": ["A", "B"],
        },
        {
            "sample_id": "generation",
            "dataset": "CDDM",
            "task_category": "visual_description",
            "answer_mode": "generation",
            "prediction": "diseased rice leaf",
            "reference": "diseased rice leaf",
            "options": [],
            "valid_letters": [],
        },
    ]

    metrics = grouped_metrics(rows)

    assert metrics["by_answer_mode"]["choice"]["micro"]["task_correct"] == 1.0
    assert metrics["by_answer_mode"]["generation"]["micro"]["token_f1"] == 1.0
    assert metrics["primary"]["macro_dataset_task"] == 1.0


def test_paired_primary_comparison_uses_frozen_sample_identities() -> None:
    baseline_rows = [
        {
            "sample_id": "one",
            "dataset": "D",
            "task_category": "task",
            "answer_mode": "short",
            "prediction": "wrong",
            "reference": "right",
            "options": [],
            "valid_letters": [],
        },
        {
            "sample_id": "two",
            "dataset": "D",
            "task_category": "task",
            "answer_mode": "generation",
            "prediction": "crop",
            "reference": "crop disease",
            "options": [],
            "valid_letters": [],
        },
    ]
    candidate_rows = [
        {**baseline_rows[0], "prediction": "right"},
        {**baseline_rows[1], "prediction": "crop disease"},
    ]

    comparison = paired_primary_comparison(
        grouped_metrics(candidate_rows),
        grouped_metrics(baseline_rows),
        repeats=20,
        seed=7,
    )

    assert comparison["macro_dataset_task_difference"] > 0
    assert comparison["paired_macro_dataset_task_bootstrap"]["difference"] > 0


def test_protocol_rejects_any_test_forward_before_loading_artifacts(tmp_path: Path) -> None:
    protocol_path = tmp_path / "protocol.json"
    protocol_path.write_text(
        json.dumps(
            {
                "status": EXPECTED_STATUS,
                "data_boundary": {
                    "allowed_partitions": ["development"],
                    "test_forwards": 1,
                    "parameter_updates": 0,
                    "parameter_or_prompt_selection_from_test": False,
                },
            }
        )
    )
    protocol_sha = hashlib.sha256(protocol_path.read_bytes()).hexdigest()

    with pytest.raises(ValueError, match="zero Test forwards"):
        load_protocol(
            SimpleNamespace(
                protocol=protocol_path,
                protocol_sha256=protocol_sha,
                output=tmp_path / "result.json",
            )
        )


def test_spectral_source_audit_verifies_read_only_hashes(tmp_path: Path) -> None:
    source = tmp_path / "source.pt"
    source.write_bytes(b"source")
    manifest = tmp_path / "manifest.json"
    manifest.write_text("{}")
    index = tmp_path / "index.json"
    index.write_text(
        json.dumps(
            {
                "passed": True,
                "partitions": {"train": {}, "development": {}},
                "sources": {
                    str(source): {
                        "sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
                        "read_only": True,
                    }
                },
                "manifest": str(manifest),
                "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest(),
            }
        )
    )

    audit = verify_spectral_sources(index)

    assert audit["sources"][str(source)] == hashlib.sha256(source.read_bytes()).hexdigest()


def test_development_loader_never_materializes_train_shards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoded = tmp_path / "encoded"
    visual = encoded / "visual"
    visual.mkdir(parents=True)
    build_state = encoded / "build_state.json"
    build_state.write_text("{}")
    development_shard = visual / "development-00000.pt"
    train_shard = visual / "train-00000.pt"
    spectral_source = tmp_path / "bigearthnet_vlm_cache.pt"
    cache_audit = tmp_path / "cache_audit.json"
    cache_audit.write_text(
        json.dumps(
            {
                "passed": True,
                "build_state": str(build_state),
                "visual": {
                    "partition_counts": {"train": 1, "development": 1},
                    "shard_hashes": {
                        "development-00000": "development-sha",
                        "train-00000": "train-sha",
                    },
                },
            }
        )
    )
    spectral_index = tmp_path / "spectral_index.json"
    spectral_index.write_text(
        json.dumps(
            {
                "passed": True,
                "partitions": {
                    "train": {},
                    "development": {
                        "BigEarthNet-S2": [
                            {
                                "source_key": "development",
                                "source_index": 0,
                                "sample_id": "spectral-development",
                                "task_id": 6,
                            }
                        ]
                    },
                },
            }
        )
    )
    visual_sample = _CachedSample("visual-development")
    spectral_sample = _CachedSample("spectral-development")
    loaded_paths: list[Path] = []

    def fake_load(path: Path, **_: object) -> object:
        loaded_paths.append(Path(path))
        if Path(path) == development_shard:
            return {
                "partition": "development",
                "samples": [visual_sample],
                "datasets": ["CDDM"],
                "task_ids": [0],
            }
        if Path(path) == spectral_source:
            return {"development": [spectral_sample]}
        raise AssertionError(f"unexpected cache materialization: {path}")

    hashes = {development_shard: "development-sha", spectral_index: "index-sha"}
    monkeypatch.setattr(answer_modes, "sha256_file", lambda path: hashes[Path(path)])
    monkeypatch.setattr(answer_modes.torch, "load", fake_load)
    monkeypatch.setattr(
        answer_modes.v1,
        "sample_metadata",
        lambda sample, dataset, task_id: {
            "sample_id": sample.stage2.sample_id,
            "dataset": dataset,
            "task_id": task_id,
        },
    )

    samples, metadata, audit = load_development_data(
        {
            "training_inputs": {
                "stage4_cache_audit": {"path": str(cache_audit)},
                "spectral_index": {"path": str(spectral_index)},
            }
        },
        {
            "index": {"sha256": "index-sha"},
            "sources": {str(spectral_source): "spectral-sha"},
        },
    )

    assert [sample.stage2.sample_id for sample in samples] == [
        "visual-development",
        "spectral-development",
    ]
    assert [row["dataset"] for row in metadata] == ["CDDM", "BigEarthNet-S2"]
    assert loaded_paths == [development_shard, spectral_source]
    assert train_shard not in loaded_paths
    assert audit["train_shards_loaded"] == 0
    assert audit["sample_count"] == 2


def test_development_loader_rejects_a_forbidden_visual_partition(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    encoded = tmp_path / "encoded"
    encoded.mkdir()
    build_state = encoded / "build_state.json"
    build_state.write_text("{}")
    cache_audit = tmp_path / "cache_audit.json"
    cache_audit.write_text(
        json.dumps(
            {
                "passed": True,
                "build_state": str(build_state),
                "visual": {
                    "partition_counts": {"train": 0, "development": 0},
                    "shard_hashes": {"test-00000": "forbidden"},
                },
            }
        )
    )
    monkeypatch.setattr(answer_modes, "sha256_file", lambda _: "unused")

    with pytest.raises(ValueError, match="forbidden partition"):
        load_development_data(
            {
                "training_inputs": {
                    "stage4_cache_audit": {"path": str(cache_audit)},
                    "spectral_index": {"path": str(tmp_path / "spectral.json")},
                }
            },
            {"index": {"sha256": "unused"}, "sources": {}},
        )
