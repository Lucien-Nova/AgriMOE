from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch
from PIL import Image

from agrimoe.data.stage4_cache import sha256_file
from scripts.evaluate_qwen25_vl7b_development import (
    choice_prefix_allowed_tokens,
    decode_new_tokens,
    evaluation_batches,
    load_visual_record,
    primary_summary,
    replay_summary,
    validate_completed_rows,
    visual_dependence_summary,
)
from scripts.prepare_qwen25_vl7b_development_manifest import (
    save_spectral_asset,
    spectral_prompt,
    temporal_mosaic,
)


def minimal_record(
    position: int,
    *,
    kind: str = "rgb_image",
    answer_mode: str = "short",
) -> dict[str, object]:
    asset: dict[str, object] = {"kind": kind}
    if kind == "tensor_asset":
        asset["modality"] = "msi"
    return {
        "sample_id": f"sample-{position}",
        "answer_mode": answer_mode,
        "agricultural_asset": asset,
    }


def scored_row(
    sample_id: str,
    prediction: str,
    reference: str,
    *,
    answer_mode: str = "short",
) -> dict[str, object]:
    return {
        "sample_id": sample_id,
        "dataset": "dataset",
        "task_category": "task",
        "answer_mode": answer_mode,
        "prediction": prediction,
        "reference": reference,
        "options": [],
        "valid_letters": [],
        "routing_probabilities": [0.6, 0.4],
    }


def test_temporal_mosaic_preserves_chronological_row_major_order() -> None:
    frames = [torch.full((3, 2, 3), float(index)) for index in range(1, 6)]
    mosaic = temporal_mosaic(frames, columns=4)
    assert mosaic.shape == (3, 4, 12)
    assert torch.equal(mosaic[:, :2, :3], frames[0])
    assert torch.equal(mosaic[:, :2, 9:12], frames[3])
    assert torch.equal(mosaic[:, 2:4, :3], frames[4])
    assert not mosaic[:, 2:4, 3:].any()


def test_spectral_prompt_keeps_registered_answer_modes() -> None:
    prompt, category = spectral_prompt(8, "Question? A. first B. second")
    assert category == "task_8"
    assert prompt.answer_mode == "choice"
    assert prompt.options == ("first", "second")
    assert prompt.valid_letters == ("A", "B")
    assert prompt.max_new_tokens == 4
    numeric, _ = spectral_prompt(11, "Which day?")
    assert numeric.answer_mode == "numeric"
    with pytest.raises(ValueError, match="unsupported spectral"):
        spectral_prompt(99, "invalid")


def test_materialized_spectral_asset_load_and_joint_ablation(tmp_path: Path) -> None:
    asset_path = tmp_path / "asset.pt"
    tensor = torch.arange(48, dtype=torch.float32).reshape(3, 4, 4) / 48
    wavelengths = torch.tensor([0.49, 0.56, 0.665])
    asset_sha = save_spectral_asset(
        path=asset_path,
        sample_id="spectral-1",
        modality="msi",
        tensor=tensor,
        wavelengths=wavelengths,
        sensor_id="sensor",
        scale_id="scale",
        pair_id="pair",
        metadata={"partition": "development"},
    )
    image_path = tmp_path / "proxy.png"
    Image.new("RGB", (4, 4), color=(12, 34, 56)).save(image_path)
    record = {
        "sample_id": "spectral-1",
        "agricultural_asset": {
            "kind": "tensor_asset",
            "path": str(asset_path),
            "sha256": asset_sha,
            "modality": "msi",
        },
        "qwen_image": {"path": str(image_path), "sha256": sha256_file(image_path)},
    }
    sample, image = load_visual_record(record, ablate=False)
    assert torch.equal(sample.msi, tensor)
    assert torch.equal(sample.wavelengths["msi"], wavelengths)
    assert image.getpixel((0, 0)) == (12, 34, 56)

    ablated, ablated_image = load_visual_record(record, ablate=True)
    assert not ablated.msi.any()
    assert torch.equal(ablated.wavelengths["msi"], wavelengths)
    assert ablated_image.getpixel((0, 0)) == (0, 0, 0)


def test_evaluation_batches_are_complete_homogeneous_and_deterministic() -> None:
    records = [
        minimal_record(0, answer_mode="short"),
        minimal_record(1, kind="tensor_asset", answer_mode="short"),
        minimal_record(2, answer_mode="generation"),
        minimal_record(3, answer_mode="short"),
        minimal_record(4, kind="tensor_asset", answer_mode="generation"),
    ]
    batches = evaluation_batches(
        records,
        list(range(len(records))),
        rgb_batch_size=2,
        spectral_batch_size=1,
    )
    assert sorted(position for batch in batches for position in batch) == list(range(5))
    for batch in batches:
        keys = {
            (
                records[position]["answer_mode"],
                records[position]["agricultural_asset"]["kind"],
            )
            for position in batch
        }
        assert len(keys) == 1
    assert batches == evaluation_batches(
        records,
        list(range(len(records))),
        rgb_batch_size=2,
        spectral_batch_size=1,
    )


def test_progress_validation_rejects_cross_phase_and_duplicate_rows() -> None:
    records = [minimal_record(0), minimal_record(1)]
    rows = [
        {"phase": "full", "position": 0, "sample_id": "sample-0"},
        {"phase": "full", "position": 1, "sample_id": "sample-1"},
    ]
    assert validate_completed_rows(rows, records, {0, 1}, "full") == {0, 1}
    with pytest.raises(ValueError, match="invalid or duplicate"):
        validate_completed_rows([rows[0], rows[0]], records, {0, 1}, "full")
    invalid = [{**rows[0], "phase": "visual_ablation"}]
    with pytest.raises(ValueError, match="invalid or duplicate"):
        validate_completed_rows(invalid, records, {0, 1}, "full")


def test_decode_new_tokens_excludes_left_padded_prompt() -> None:
    class Processor:
        @staticmethod
        def batch_decode(tokens: torch.Tensor, skip_special_tokens: bool) -> list[str]:
            assert skip_special_tokens
            return [json.dumps(row.tolist()) for row in tokens]

    sequences = torch.tensor([[0, 0, 10, 11, 91, 92], [0, 20, 21, 22, 93, 94]])
    generated, decoded = decode_new_tokens(sequences, 4, Processor())
    assert generated.tolist() == [[91, 92], [93, 94]]
    assert decoded == ["[91, 92]", "[93, 94]"]
    with pytest.raises(ValueError, match="prompt prefix"):
        decode_new_tokens(sequences, 0, Processor())


def test_choice_prefix_constraint_allows_only_registered_letters_then_eos() -> None:
    class Tokenizer:
        eos_token_id = 99

        @staticmethod
        def encode(value: str, add_special_tokens: bool) -> list[int]:
            assert not add_special_tokens
            return {"A": [1], " A": [11], "B": [2], " B": [12]}[value]

    record = {"answer_mode": "choice", "valid_letters": ["A", "B"]}
    constraint = choice_prefix_allowed_tokens([record], Tokenizer(), 5)
    assert constraint is not None
    assert constraint(0, torch.tensor([0, 0, 1, 2, 3])) == [1, 2, 11, 12]
    assert constraint(0, torch.tensor([0, 0, 1, 2, 3, 1])) == [99]
    assert choice_prefix_allowed_tokens(
        [{"answer_mode": "short", "valid_letters": []}], Tokenizer(), 5
    ) is None


def test_primary_visual_dependence_and_replay_summaries() -> None:
    full = [
        scored_row("a", "yes", "yes"),
        scored_row("b", "healthy crop", "healthy crop", answer_mode="generation"),
    ]
    ablated = [
        scored_row("a", "no", "yes"),
        scored_row("b", "unknown", "healthy crop", answer_mode="generation"),
    ]
    dependence = visual_dependence_summary(full, ablated)
    assert dependence["macro_dataset_task_drop"] > 0
    assert dependence["prediction_change_fraction"] == 1.0

    scored = [
        {
            "dataset": "dataset",
            "task_category": "task",
            "answer_mode": "short",
            "task_correct": 1.0,
            "token_f1": 0.5,
        }
    ]
    assert primary_summary(scored)["macro_dataset_task"] == 1.0
    replay = replay_summary(full, [{**row} for row in full])
    assert replay["exact_prediction_replay_fraction"] == 1.0
    assert replay["maximum_routing_probability_difference"] == 0.0


def test_replay_detects_route_drift() -> None:
    full = [scored_row("a", "yes", "yes")]
    replay = [{**full[0], "routing_probabilities": [0.5, 0.5]}]
    summary = replay_summary(full, replay)
    assert summary["exact_prediction_replay_fraction"] == 1.0
    assert summary["maximum_routing_probability_difference"] == pytest.approx(0.1)
