from __future__ import annotations

import json
from pathlib import Path

from agrimoe.data.mmap_cache import load_private_mmap_cache
from scripts import benchmark_uft_r2s_w24_v7_efficiency_v2 as efficiency_v2
from scripts import train_uft_r2s_w24_progressive_unfreeze as workspace


BASE_PROTOCOL = workspace.resolve_workspace_path(
    "实验方案/AgriMoE_UFT-R2-S_W24_v7非Test端到端效率预注册协议_v1.json"
)


def fixed_record() -> dict:
    protocol = json.loads(BASE_PROTOCOL.read_text())
    payload = load_private_mmap_cache(
        workspace.resolve_workspace_path(protocol["artifacts"]["cache"]["path"])
    )
    indices = sorted(
        payload["partitions"][protocol["execution"]["partition"]],
        key=lambda index: (
            str(payload["records"][index]["dataset"]),
            str(payload["records"][index]["task"]),
            str(payload["records"][index]["sample_id"]),
        ),
    )
    candidates = [
        index
        for index in indices
        if str(payload["records"][index]["dataset"])
        == protocol["input_contract"]["dataset"]
        and str(payload["records"][index]["task"])
        == protocol["input_contract"]["task"]
    ]
    index = candidates[int(protocol["input_contract"]["sorted_position"])]
    return payload["records"][index]


def test_fixed_real_cache_record_is_adapted_without_mutation() -> None:
    source = fixed_record()
    assert "split" not in source
    assert source["partition"] == "R2-Train-Expansion"
    adapted = efficiency_v2.online_record(source, question="fixed q", answer="fixed a")
    assert adapted["split"] == source["partition"]
    assert adapted["question"] == "fixed q"
    assert adapted["answer"] == "fixed a"
    assert "split" not in source


def test_adapter_rejects_ambiguous_or_missing_source_partition() -> None:
    for record in ({}, {"partition": ""}, {"partition": "train", "split": "train"}):
        try:
            efficiency_v2.online_record(record, question="q", answer="a")
        except ValueError as error:
            assert "source partition schema changed" in str(error)
        else:
            raise AssertionError("invalid source schema was accepted")
