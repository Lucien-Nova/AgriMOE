"""Isolated Qwen image-layout repair and public-only recovery checks."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE_LOCK = ROOT / "configs/formal_comparisons/stage2/track_abc_final_execution_lock_r2.json"
SOURCE_SHA = "a22c3d065299f8ccdfe31426c7503934afc22e8e7ae97e80d3cb591da31d33d8"
SEEDS = (20260911, 20260912, 20260913)
PREFIX_COUNT = 165975
TOTAL = 188743


def digest(path: Path) -> str:
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def checked(entry: dict) -> Path:
    path = (ROOT / entry["path"]).resolve()
    if not path.is_file() or digest(path) != entry["sha256"]:
        raise ValueError(f"Registered artifact changed: {path}")
    return path


def read_bound(entry: dict):
    return json.loads(checked(entry).read_text())


def require_fields(actual: dict, expected: dict, label: str) -> None:
    for name, value in expected.items():
        if type(actual.get(name)) is not type(value) or actual[name] != value:
            raise ValueError(f"{label}: missing/changed field {name}")


def converted_rgb_layout(width: int, height: int) -> dict:
    """PIL->RGB->NumPy always produces HWC; HF auto inference tests H before C."""
    if type(width) is not int or type(height) is not int or min(width, height) < 1:
        raise ValueError("Expected positive integer image dimensions")
    old = "channels_first" if height in (1, 3) else "channels_last"
    return {
        "width": width,
        "height": height,
        "rgb_shape": [height, width, 3],
        "legacy_auto_format": old,
        "fixed_format": "channels_last",
        "input_format_changes": old != "channels_last",
    }


class ChannelsLastProcessor:
    """Delegate the frozen processor unchanged except its explicit input layout."""

    def __init__(self, processor):
        self._processor = processor

    def __getattr__(self, name):
        return getattr(self._processor, name)

    def __call__(self, *args, **kwargs):
        if "input_data_format" in kwargs and kwargs["input_data_format"] != "channels_last":
            raise ValueError("Conflicting image input layout")
        kwargs["input_data_format"] = "channels_last"
        return self._processor(*args, **kwargs)


def public_identity(dataset: str, split: str, record: dict) -> tuple:
    return (str(dataset), str(split), str(record["question_id"]))


def validate_prefix_row(row: dict, record: dict, *, model_id: str) -> None:
    require_fields(
        row,
        {
            "dataset": record["dataset"],
            "split": record["split"],
            "sample_id": record["sample_id"],
            "question_id": record["question_id"],
            "task_category": record["task_category"],
            "image_paths": record["image_paths"],
            "model_id": model_id,
            "grid_sha256": None,
        },
        "Source-ordered prefix public identity",
    )


def local_output(value: str) -> Path:
    if not isinstance(value, str):
        raise ValueError("Output must be a local path string")
    path = (ROOT / value).resolve()
    if ROOT / "outputs" not in path.parents:
        raise ValueError("New output must stay within project outputs")
    return path
