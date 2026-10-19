import dataclasses
import json
from types import SimpleNamespace

import pytest
from PIL import Image

from scripts.run_external_track_b_test import digest, grid_view, load_lock, validate_sample_identity


def test_multiple_questions_per_image_are_valid():
    first = SimpleNamespace(
        dataset="EarthVQA", split="val", sample_id="image.png", question_id="q1"
    )
    second = SimpleNamespace(
        dataset="EarthVQA", split="val", sample_id="image.png", question_id="q2"
    )
    validate_sample_identity([first, second], 2)
    with pytest.raises(ValueError, match="question uniqueness"):
        validate_sample_identity([first, first], 2)


def test_rejects_unsealed_holdout(tmp_path):
    path = tmp_path / "lock.json"
    path.write_text(
        json.dumps(
            {
                "state": "EXTERNAL_TRACK_B_TEST_AUTHORIZED",
                "test_allowed": True,
                "holdout_allowed": True,
            }
        )
    )
    with pytest.raises(PermissionError):
        load_lock(path, digest(path))


def test_rejects_hash_drift(tmp_path):
    path = tmp_path / "lock.json"
    path.write_text("{}")
    with pytest.raises(ValueError, match="hash mismatch"):
        load_lock(path, "invalid")


def test_grid_preserves_order_and_is_deterministic(tmp_path):
    @dataclasses.dataclass
    class Sample:
        sample_id: str
        image_paths: tuple
        image_labels: tuple

    red = tmp_path / "red.png"
    blue = tmp_path / "blue.png"
    Image.new("RGB", (100, 100), "red").save(red)
    Image.new("RGB", (100, 100), "blue").save(blue)
    sample = Sample("fixture", (red, blue), ("A", "B"))
    view, first = grid_view(sample, tmp_path / "grid")
    _, second = grid_view(sample, tmp_path / "grid")
    assert first == second
    assert sample.image_paths == (red, blue)
    with Image.open(view.image_paths[0]) as image:
        assert image.getpixel((168, 200)) == (255, 0, 0)
        assert image.getpixel((504, 200)) == (0, 0, 255)
