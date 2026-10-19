import json
import zipfile
from unittest.mock import patch

import pytest
from PIL import Image

from scripts.materialize_w35_rgb_development import (
    DevelopmentImageResolver,
    materialize,
    pixel_digest,
    validate_request,
)


def request(path, *, container=None, sample_id="fixture"):
    return {
        "sample_id": sample_id, "question_id": sample_id, "dataset": "CDDM",
        "partition": "development", "task_category": "health_assessment",
        "answer_mode": "short", "image_container": container, "image_reference": str(path),
        "prompt": {"system": "system", "user": "What is visible?", "max_new_tokens": 32},
        "options": [], "valid_letters": [],
    }


def test_file_and_zip_preserve_native_pixels_and_remove_label_paths(tmp_path):
    source = tmp_path / "tomato_blight.png"
    image = Image.new("RGB", (29, 41), (23, 44, 90))
    image.save(source)
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(source, "disease/tomato.png")
    output = tmp_path / "output"
    report = materialize([
        request(source),
        request("disease/tomato.png", container=str(archive), sample_id="zip-fixture"),
    ], output)
    assert report["unique_source_count"] == 2
    assert report["unique_rgb_image_count"] == 1
    lines = (output / "requests.jsonl").read_text()
    assert "tomato" not in lines and "blight" not in lines
    rows = [json.loads(line) for line in lines.splitlines()]
    assert rows[0]["image_paths"] == rows[1]["image_paths"]
    with Image.open(rows[0]["image_paths"][0]) as restored:
        assert restored.size == (29, 41)
        assert pixel_digest(restored) == pixel_digest(image)
    with pytest.raises(FileExistsError):
        materialize([request(source)], output)


@pytest.mark.parametrize("field", ["reference", "answer", "crop", "disease"])
def test_annotation_fields_and_non_development_are_rejected(field):
    row = request("fixture.png")
    with pytest.raises(ValueError):
        validate_request({**row, field: "forbidden"})
    with pytest.raises(PermissionError):
        validate_request({**row, "partition": "test"})


def test_pixel_identity_includes_shape():
    assert pixel_digest(Image.new("RGB", (2, 3))) != pixel_digest(Image.new("RGB", (3, 2)))


def test_zip_directory_is_parsed_only_once(tmp_path):
    source = tmp_path / "image.png"
    Image.new("RGB", (3, 3)).save(source)
    archive = tmp_path / "images.zip"
    with zipfile.ZipFile(archive, "w") as stream:
        stream.write(source, "a.png")
        stream.write(source, "b.png")
    resolver = DevelopmentImageResolver()
    with patch("scripts.materialize_w35_rgb_development.zipfile.ZipFile",
               wraps=zipfile.ZipFile) as opened:
        for name in ("a.png", "b.png", "a.png"):
            resolver.image({"image_container": str(archive), "image_reference": name}).close()
        assert opened.call_count == 1
    resolver.close()
    assert not resolver.archives
