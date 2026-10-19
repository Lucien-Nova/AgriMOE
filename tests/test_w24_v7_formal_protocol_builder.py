from __future__ import annotations

import copy

import pytest

from scripts import build_uft_r2s_w24_v7_formal_protocols as builder


def template() -> dict:
    return {
        "scope": "template",
        "dataset_key": "agromind_pdd",
        "dataset_role": {"split": "PDD"},
        "manifest": {"path": "old", "sha256": "old", "sample_count": 1},
        "artifacts": {},
        "execution": {
            "seed": 1,
            "batch_size": 4,
            "checkpoint_interval_batches": 1,
            "output": "old",
            "progress": "old",
            "consumption_marker": "old",
            "output_overwrite": False,
        },
    }


def test_build_protocol_replaces_only_registered_dataset_fields() -> None:
    source = template()
    frozen = copy.deepcopy(source)
    registration = {
        "role": {"split": "AS", "selection_use": "report_only"},
        "manifest": {"path": "manifest", "sha256": "sha", "sample_count": 3},
        "seed": 7,
        "checkpoint_interval_batches": 9,
        "output": "output",
        "progress": "progress",
        "consumption_marker": "marker",
    }
    result = builder.build_protocol(
        source, "agromind_as", registration, builder_sha256="builder"
    )
    assert source == frozen
    assert result["dataset_key"] == "agromind_as"
    assert result["dataset_role"] == registration["role"]
    assert result["manifest"] == registration["manifest"]
    assert result["execution"] == {
        "seed": 7,
        "batch_size": 4,
        "checkpoint_interval_batches": 9,
        "output": "output",
        "progress": "progress",
        "consumption_marker": "marker",
        "output_overwrite": False,
    }
    assert result["artifacts"]["protocol_builder"]["sha256"] == "builder"


def test_build_protocol_rejects_unregistered_dataset() -> None:
    with pytest.raises(ValueError, match="not authorized"):
        builder.build_protocol(template(), "agromind_unknown", {}, builder_sha256="x")
