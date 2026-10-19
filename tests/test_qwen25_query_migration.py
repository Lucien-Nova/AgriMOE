from __future__ import annotations

import hashlib
from pathlib import Path

import pytest
import torch

from agrimoe.models.query_former.dynamic import DynamicQueryConfig
from agrimoe.models.query_former.migration import (
    DEFAULT_SOURCE_PREFIX,
    TEXT_WIDTH_REINITIALIZED_KEYS,
    migrate_w35_query_model,
)
from agrimoe.models.query_former.stage2_model import Stage2QueryModel


def _model(text_dim: int) -> Stage2QueryModel:
    model = Stage2QueryModel(
        visual_dim=8,
        hidden_dim=8,
        output_dim=8,
        num_tasks=3,
        concept_vocabulary_size=5,
        text_embedding_dim=text_dim,
        query_config=DynamicQueryConfig(
            base_queries=2,
            task_queries=1,
            concept_queries=1,
            text_queries=1,
        ),
        num_layers=1,
        num_heads=2,
    )
    model.enable_r2s_repair(question_queries=2)
    return model


def _checkpoint(
    path: Path,
    model: Stage2QueryModel,
    *,
    prefix: str = DEFAULT_SOURCE_PREFIX,
) -> dict[str, torch.Tensor]:
    source = {name: value.detach().clone() for name, value in model.state_dict().items()}
    torch.save(
        {
            "format_version": 1,
            "model_state": {f"{prefix}{name}": value for name, value in source.items()},
        },
        path,
    )
    return source


def test_migrates_all_compatible_tensors_and_audits_2048_to_3584(
    tmp_path: Path,
) -> None:
    torch.manual_seed(11)
    source_model = _model(2048)
    checkpoint = tmp_path / "w35.pt"
    source = _checkpoint(checkpoint, source_model)
    target = _model(3584)
    for name, parameter in target.named_parameters():
        if name in TEXT_WIDTH_REINITIALIZED_KEYS:
            parameter.data.fill_(9.0)

    report = migrate_w35_query_model(target, checkpoint)

    mismatches = {entry["key"] for entry in report["skipped_shape_mismatch"]}
    assert mismatches == TEXT_WIDTH_REINITIALIZED_KEYS
    assert set(report["reinitialized"]) == TEXT_WIDTH_REINITIALIZED_KEYS
    assert all(
        event["phases"] == ["before_load", "after_load"]
        for event in report["reinitialization_events"]
    )
    assert report["missing_in_source"] == []
    assert report["unexpected_in_source"] == []
    assert set(report["loaded"]).isdisjoint(TEXT_WIDTH_REINITIALIZED_KEYS)
    assert set(report["loaded"]) | mismatches == set(target.state_dict())

    target_state = target.state_dict()
    for name in report["loaded"]:
        assert torch.equal(target_state[name], source[name]), name
    assert torch.equal(
        target.r2s_question_queries.text_norm.weight,
        torch.ones(3584),
    )
    assert torch.equal(
        target.r2s_question_queries.text_norm.bias,
        torch.zeros(3584),
    )
    for name in TEXT_WIDTH_REINITIALIZED_KEYS:
        assert not torch.all(target_state[name] == 9), name
    assert target.use_concept_conditioning is False
    assert report["concept_conditioning"] is False


def test_configurable_prefix_and_sha256_are_audited(tmp_path: Path) -> None:
    checkpoint = tmp_path / "custom.pt"
    _checkpoint(checkpoint, _model(2048), prefix="custom.query.")
    expected_sha256 = hashlib.sha256(checkpoint.read_bytes()).hexdigest()

    report = migrate_w35_query_model(
        _model(3584),
        checkpoint,
        source_prefix="custom.query.",
        expected_sha256=expected_sha256,
    )

    assert report["checkpoint_sha256"] == expected_sha256
    assert report["source_prefix"] == "custom.query."
    assert report["source_tensor_count"] == len(report["source_keys"])
    assert report["target_tensor_count"] == len(report["target_keys"])


@pytest.mark.parametrize(
    ("payload", "message"),
    [
        ({"wrong_state": {}}, "model_state"),
        ({"model_state": {"unrelated.weight": torch.ones(1)}}, "source_prefix"),
        (
            {"model_state": {f"{DEFAULT_SOURCE_PREFIX}bad": "not-a-tensor"}},
            "not a tensor",
        ),
    ],
)
def test_rejects_malformed_or_incompatible_checkpoint(
    tmp_path: Path,
    payload: object,
    message: str,
) -> None:
    checkpoint = tmp_path / "bad.pt"
    torch.save(payload, checkpoint)

    with pytest.raises(ValueError, match=message):
        migrate_w35_query_model(_model(3584), checkpoint)


def test_rejects_wrong_checkpoint_sha_before_loading(tmp_path: Path) -> None:
    checkpoint = tmp_path / "w35.pt"
    _checkpoint(checkpoint, _model(2048))

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        migrate_w35_query_model(_model(3584), checkpoint, expected_sha256="0" * 64)
