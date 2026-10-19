import pytest

from scripts.external_qwen_channel_recovery import (
    ChannelsLastProcessor,
    converted_rgb_layout,
    public_identity,
    require_fields,
    validate_prefix_row,
)


@pytest.mark.parametrize(
    "width,height,changed",
    [(1, 1, True), (5, 3, True), (3, 9, False), (1, 9, False), (50, 100, False)],
)
def test_hwc_ambiguity_uses_height_not_width(width, height, changed):
    assert converted_rgb_layout(width, height)["input_format_changes"] is changed


@pytest.mark.parametrize("width,height", [(0, 1), (1, 0), (-1, 5), (True, 5), (3.0, 3)])
def test_invalid_dimensions_rejected(width, height):
    with pytest.raises(ValueError):
        converted_rgb_layout(width, height)


def test_proxy_changes_only_layout_and_preserves_order_and_attributes():
    class Processor:
        image_processor = object()

        def __call__(self, *args, **kwargs):
            return args, kwargs

    original = Processor()
    proxy = ChannelsLastProcessor(original)
    images = [object(), object()]
    args, kwargs = proxy("text", images=images, return_tensors="pt")
    assert args == ("text",)
    assert kwargs == {
        "images": images,
        "return_tensors": "pt",
        "input_data_format": "channels_last",
    }
    assert kwargs["images"] is images
    assert proxy.image_processor is original.image_processor
    with pytest.raises(ValueError):
        proxy(images=images, input_data_format="channels_first")


def test_sample_image_id_can_repeat_but_question_identity_cannot():
    first = {"question_id": "q1", "sample_id": "shared_image"}
    second = {"question_id": "q2", "sample_id": "shared_image"}
    assert public_identity("D", "test", first) != public_identity("D", "test", second)


def test_prefix_checks_public_identity_and_order_not_predictions_or_answers():
    class NoGold(dict):
        def __getitem__(self, key):
            assert key not in {"prediction", "reference", "answer"}
            return super().__getitem__(key)

        def get(self, key, *args):
            assert key not in {"prediction", "reference", "answer"}
            return super().get(key, *args)

    record = {
        "dataset": "D",
        "split": "test",
        "question_id": "q",
        "sample_id": "s",
        "task_category": "t",
        "image_paths": ["two.png", "one.png"],
    }
    row = NoGold({**record, "model_id": "qwen", "grid_sha256": None})
    validate_prefix_row(row, record, model_id="qwen")
    row["image_paths"] = list(reversed(row["image_paths"]))
    with pytest.raises(ValueError):
        validate_prefix_row(row, record, model_id="qwen")


def test_strict_zero_not_boolean():
    with pytest.raises(ValueError):
        require_fields({"model_forwards": False}, {"model_forwards": 0}, "test")


def test_actual_hf_image_processor_repairs_tiny_preserves_normal_and_detects_h3():
    import numpy as np
    import torch
    from PIL import Image
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import Qwen2VLImageProcessor

    original = Qwen2VLImageProcessor(min_pixels=224 * 224, max_pixels=448 * 448)
    fixed = ChannelsLastProcessor(original)
    normal = Image.fromarray(np.arange(8 * 9 * 3, dtype=np.uint8).reshape(8, 9, 3))
    old = original(images=[normal], return_tensors="pt")
    new = fixed(images=[normal], return_tensors="pt")
    assert set(old) == set(new) and all(torch.equal(old[k], new[k]) for k in old)
    tiny = Image.new("RGB", (1, 1))
    with pytest.raises(ValueError, match="mean must have 1 elements"):
        original(images=[tiny], return_tensors="pt")
    assert torch.isfinite(fixed(images=[tiny], return_tensors="pt")["pixel_values"]).all()
    h3 = Image.fromarray(np.arange(3 * 5 * 3, dtype=np.uint8).reshape(3, 5, 3))
    old = original(images=[h3], return_tensors="pt")
    new = fixed(images=[h3], return_tensors="pt")
    assert any(not torch.equal(old[k], new[k]) for k in old)
