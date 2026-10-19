"""Isolated runtime integrity and cleanup guards; never modify frozen model source."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from scripts.evaluate_w35_label_blind_development import checked


def verify_runtime_manifest(entry: dict) -> dict:
    manifest = json.loads(checked(entry).read_text())
    if manifest["status"] != "W35_LR_RUNTIME_DEPENDENCIES_REGISTERED":
        raise ValueError("Wrong runtime dependency manifest")
    seen = set()
    for item in manifest["files"]:
        path = checked(item).resolve()
        if path in seen:
            raise ValueError("Duplicate runtime dependency")
        seen.add(path)
    if not seen:
        raise ValueError("Empty runtime dependency manifest")
    for directory in manifest.get("directories", []):
        names = sorted(p.name for p in Path(directory["path"]).iterdir() if p.is_file())
        if names != directory["filenames"]:
            raise ValueError("Pretrained model directory file inventory changed")
    return {"manifest_sha256": entry["sha256"], "verified_file_count": len(seen)}


def release_legacy_model_reference(model) -> bool:
    module = sys.modules.get("scripts.train_uft_r2s_w24_semantic_progress_v4")
    if module is None:
        raise RuntimeError("Expected legacy model builder is not loaded")
    current = getattr(module, "_LAST_MODEL", None)
    if current is not model:
        raise RuntimeError("Legacy model reference does not match the current arm")
    module._LAST_MODEL = None
    return True


def validate_bound_artifact(entry: dict, manifest: dict) -> Path:
    path = checked(entry).resolve()
    registered = {Path(v["path"]).resolve(): v["sha256"] for v in manifest["files"]}
    if registered.get(path) != entry["sha256"]:
        raise ValueError("Model artifact is outside the registered runtime closure")
    return path
