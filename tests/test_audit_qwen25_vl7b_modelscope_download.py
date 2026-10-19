from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.audit_qwen25_vl7b_modelscope_download import (
    REQUIRED_METADATA,
    audit_inventory,
)


def build_fake_snapshot(root: Path) -> None:
    config = {
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "model_type": "qwen2_5_vl",
        "hidden_size": 3584,
        "num_hidden_layers": 28,
        "vision_config": {"hidden_size": 1280, "out_hidden_size": 3584},
    }
    (root / "config.json").write_text(json.dumps(config))
    shards = [f"model-{index:05d}-of-00005.safetensors" for index in range(1, 6)]
    weight_map = {f"tensor_{index}": name for index, name in enumerate(shards)}
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": weight_map})
    )
    for name in REQUIRED_METADATA - {"config.json", "model.safetensors.index.json"}:
        (root / name).write_text("fixture")
    for name in shards:
        (root / name).write_bytes(b"weights")


def test_inventory_accepts_complete_five_shard_snapshot(tmp_path: Path) -> None:
    build_fake_snapshot(tmp_path)

    audit = audit_inventory(tmp_path)

    assert len(audit["weight_shards"]) == 5
    assert audit["vision_output_size"] == 3584
    assert audit["total_audited_size_bytes"] > 0


def test_inventory_rejects_nonempty_modelscope_temporary_dir(tmp_path: Path) -> None:
    build_fake_snapshot(tmp_path)
    temporary = tmp_path / "._____temp"
    temporary.mkdir()
    (temporary / "partial.safetensors").write_bytes(b"partial")

    with pytest.raises(RuntimeError, match="temporary"):
        audit_inventory(tmp_path)
