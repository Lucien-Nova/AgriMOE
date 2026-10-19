from __future__ import annotations

from pathlib import Path

import pytest
import torch
from PIL import Image

from agrimoe.data.stage4_cache import sha256_file
from scripts.evaluate_qwen25_vl7b_native_dense_development import (
    native_replay_summary,
    prepare_native_inputs,
)
from scripts.finalize_qwen25_vl7b_native_dense_development import paired_differences
from scripts.prepare_qwen25_vl7b_native_dense_development_protocol import (
    validate_training_result,
)


def training_result(arm: str) -> dict:
    return {
        "status": "QWEN25_VL7B_RGB_PILOT_COMPLETED",
        "scope": "Train-only architecture screen; no Development/Test model selection",
        "protocol_sha256": "pilot-sha",
        "mode": "pilot",
        "arm": arm,
        "training": {"train_exposures": 768, "optimizer_updates": 96},
        "checkpoint": {"sha256": "checkpoint-sha"},
        "invariants": {
            "frozen_parameters_unchanged": True,
            "required_gradients_present": True,
            "native_dense_ffn_replacements": 0,
            "development_forwards": 0,
            "test_forwards": 0,
        },
    }


@pytest.mark.parametrize("arm", ["a0_native", "a1_dense_bridge"])
def test_equal_exposure_training_result_is_accepted(arm: str) -> None:
    validate_training_result(
        training_result(arm),
        arm=arm,
        pilot_protocol_sha256="pilot-sha",
        checkpoint_sha256="checkpoint-sha",
    )


@pytest.mark.parametrize(
    ("section", "key", "value"),
    [
        ("training", "train_exposures", 767),
        ("training", "optimizer_updates", 95),
        ("invariants", "development_forwards", 1),
        ("invariants", "test_forwards", 1),
        ("invariants", "native_dense_ffn_replacements", 1),
    ],
)
def test_training_result_rejects_budget_or_boundary_drift(
    section: str, key: str, value: object
) -> None:
    result = training_result("a0_native")
    result[section][key] = value
    with pytest.raises(ValueError, match="equal-exposure Train-only"):
        validate_training_result(
            result,
            arm="a0_native",
            pilot_protocol_sha256="pilot-sha",
            checkpoint_sha256="checkpoint-sha",
        )


def test_native_inputs_use_only_registered_qwen_image_and_support_ablation(
    tmp_path: Path,
) -> None:
    image_path = tmp_path / "sample.png"
    Image.new("RGB", (8, 8), color=(12, 34, 56)).save(image_path)
    record = {
        "qwen_image": {"path": str(image_path), "sha256": sha256_file(image_path)},
        "prompt": {"system": "system", "user": "question"},
    }

    class Processor:
        @staticmethod
        def apply_chat_template(
            message: list[dict], *, tokenize: bool, add_generation_prompt: bool
        ) -> str:
            assert not tokenize and add_generation_prompt
            assert message[1]["content"][1]["text"] == "question"
            return "rendered"

        @staticmethod
        def __call__(
            *, text: list[str], images: list[Image.Image], padding: bool, return_tensors: str
        ) -> dict[str, torch.Tensor]:
            assert text == ["rendered"] and padding and return_tensors == "pt"
            assert images[0].getpixel((0, 0)) == (0, 0, 0)
            return {
                "input_ids": torch.ones(1, 2, dtype=torch.long),
                "image_grid_thw": torch.ones(1, 3, dtype=torch.long),
            }

    result = prepare_native_inputs([record], Processor(), ablate=True)
    assert result["input_ids"].shape == (1, 2)


def scored(sample_id: str, value: float) -> dict:
    return {
        "sample_id": sample_id,
        "dataset": "dataset",
        "task_category": "task",
        "answer_mode": "short",
        "primary_score": value,
    }


def test_native_replay_and_dense_minus_native_pairing() -> None:
    full = [{"sample_id": "a", "prediction": "yes"}]
    replay = [{"sample_id": "a", "prediction": "yes"}]
    stability = native_replay_summary(full, replay)
    assert stability["exact_prediction_replay_fraction"] == 1.0
    assert stability["routing_applicable"] is False
    assert stability["maximum_routing_probability_difference"] is None

    differences = paired_differences(
        [scored("a", 1.0), scored("b", 0.5)],
        [scored("a", 0.5), scored("b", 0.25)],
    )
    assert differences["micro_mean_difference"] == pytest.approx(0.375)
    assert differences["minimum_dataset_task_difference"] == pytest.approx(0.375)


def test_pairing_rejects_identity_drift() -> None:
    with pytest.raises(ValueError, match="identities differ"):
        paired_differences([scored("a", 1.0)], [scored("b", 1.0)])
