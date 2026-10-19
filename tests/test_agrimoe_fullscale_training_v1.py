from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from agrimoe.data import AgriculturalSemantics, Stage2Sample, UnifiedAgriSample, VisionLanguageSample
from scripts import build_agrimoe_fullscale_cache_v1 as cache_builder
from scripts import train_agrimoe_fullscale_v1 as trainer


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/formal_comparisons/stage3/agrimoe_fullscale_training_gpu5_v1.json"


def test_registered_training_budget_is_internally_consistent() -> None:
    config = json.loads(CONFIG.read_text())
    trainer.validate_training_shape(config)
    assert sum(config["manifest"]["dataset_quotas"].values()) == 95_996
    assert sum(config["manifest"]["answer_mode_quotas"].values()) == 95_996
    assert sum(config["manifest"]["per_shard_dataset_quotas"].values()) == 23_999


def test_training_shape_rejects_budget_drift() -> None:
    config = json.loads(CONFIG.read_text())
    changed = copy.deepcopy(config)
    changed["training"]["gradient_accumulation_steps"] = 64
    with pytest.raises(ValueError, match="budget differs"):
        trainer.validate_training_shape(changed)


def test_execution_gpu_target_defaults_to_frozen_device(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AGRIMOE_EXECUTION_GPU_INDEX", raising=False)
    monkeypatch.delenv("AGRIMOE_EXECUTION_GPU_UUID", raising=False)
    config = json.loads(CONFIG.read_text())
    target = trainer.execution_gpu_target(config)
    assert target["physical_gpu_index"] == 5
    assert target["gpu_uuid"] == config["execution"]["gpu_uuid"]
    assert target["relocated"] is False


def test_execution_gpu_target_accepts_explicit_paired_relocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGRIMOE_EXECUTION_GPU_INDEX", "3")
    monkeypatch.setenv(
        "AGRIMOE_EXECUTION_GPU_UUID", "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"
    )
    config = json.loads(CONFIG.read_text())
    target = trainer.execution_gpu_target(config)
    assert target["physical_gpu_index"] == 3
    assert target["gpu_uuid"] == "GPU-7908f748-7881-e0b3-8f8a-2072cefa1d75"
    assert target["relocated"] is True
    assert target["configured_physical_gpu_index"] == 5


def test_execution_gpu_target_rejects_unpaired_relocation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGRIMOE_EXECUTION_GPU_INDEX", "3")
    monkeypatch.delenv("AGRIMOE_EXECUTION_GPU_UUID", raising=False)
    config = json.loads(CONFIG.read_text())
    with pytest.raises(PermissionError, match="requires both index and UUID"):
        trainer.execution_gpu_target(config)


def test_dynamic_foreign_gpu_processes_are_strict_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AGRIMOE_ALLOW_DYNAMIC_FOREIGN_GPU_PROCESSES", raising=False)
    assert trainer.dynamic_foreign_gpu_processes_allowed() is False


def test_dynamic_foreign_gpu_processes_require_explicit_valid_opt_in(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGRIMOE_ALLOW_DYNAMIC_FOREIGN_GPU_PROCESSES", "1")
    assert trainer.dynamic_foreign_gpu_processes_allowed() is True
    monkeypatch.setenv("AGRIMOE_ALLOW_DYNAMIC_FOREIGN_GPU_PROCESSES", "yes")
    with pytest.raises(PermissionError, match="must be 0 or 1"):
        trainer.dynamic_foreign_gpu_processes_allowed()


def test_foreign_gpu_memory_cap_is_enabled_by_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("AGRIMOE_DISABLE_FOREIGN_GPU_MEMORY_CAP", raising=False)
    assert trainer.foreign_gpu_memory_cap_disabled() is False


def test_foreign_gpu_memory_cap_requires_explicit_valid_disable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("AGRIMOE_DISABLE_FOREIGN_GPU_MEMORY_CAP", "1")
    assert trainer.foreign_gpu_memory_cap_disabled() is True
    monkeypatch.setenv("AGRIMOE_DISABLE_FOREIGN_GPU_MEMORY_CAP", "unlimited")
    with pytest.raises(PermissionError, match="must be 0 or 1"):
        trainer.foreign_gpu_memory_cap_disabled()


def test_phase_chunks_keep_one_optimizer_across_three_late_shards() -> None:
    config = json.loads(CONFIG.read_text())
    state = {"visual_chunks": {}}
    for shard in range(4):
        for chunk in range(188):
            count = 128 if chunk < 187 else 63
            name = f"shard_{shard:02d}-{chunk:05d}"
            state["visual_chunks"][name] = {"record_count": count}
    first = trainer.phase_chunks(config["training"]["phases"][0], state)
    second = trainer.phase_chunks(config["training"]["phases"][1], state)
    assert len(first) == 188
    assert len(second) == 564
    assert sum(row["record_count"] for _, row in second) == 71_997


def test_cache_encoding_preserves_multi_choice_contract(monkeypatch: pytest.MonkeyPatch) -> None:
    semantics = AgriculturalSemantics(task_id=6, task_description="land cover")
    image = UnifiedAgriSample(
        sample_id="group-1",
        msi=torch.zeros(12, 8, 8),
        wavelengths={"msi": torch.arange(12, dtype=torch.float32)},
        pair_id="group-1",
    )
    source = cache_builder.SourceSample(
        sample_id="sample-1",
        image=image,
        semantics=semantics,
        question="Options supplied",
        answer="A,C",
        answer_mode="multi_choice",
        options=("arable", "forest", "pasture"),
        valid_letters=("A", "B", "C"),
    )

    def fake_encode(sources, visual_tokenizer, embeddings, device):
        del visual_tokenizer, embeddings, device
        return [
            VisionLanguageSample(
                Stage2Sample(
                    sample_id=item.sample_id,
                    visual_tokens=torch.zeros(2, 4),
                    modality_ids=torch.ones(2, dtype=torch.long),
                    semantics=item.semantics,
                    text_embedding=torch.zeros(3),
                    pair_id=item.image.pair_id,
                ),
                item.question,
                item.answer,
            )
            for item in sources
        ]

    monkeypatch.setattr(cache_builder, "encode_samples", fake_encode)
    encoded = cache_builder.encode_preserving_contracts(
        [source], torch.zeros(1, 3), object(), torch.device("cpu")
    )
    assert encoded[0].answer_mode == "multi_choice"
    assert encoded[0].options == source.options
    assert encoded[0].valid_letters == source.valid_letters
