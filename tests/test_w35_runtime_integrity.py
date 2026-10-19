import gc
import hashlib
import json
import sys
import weakref
from types import SimpleNamespace

import pytest

from scripts.w35_runtime_integrity import (
    release_legacy_model_reference,
    validate_bound_artifact,
    verify_runtime_manifest,
)


def entry(path):
    return {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def test_legacy_reference_released_without_touching_another_model(monkeypatch):
    class Model:
        pass
    model = Model()
    ref = weakref.ref(model)
    module = SimpleNamespace(_LAST_MODEL=model)
    monkeypatch.setitem(sys.modules, "scripts.train_uft_r2s_w24_semantic_progress_v4", module)
    with pytest.raises(RuntimeError):
        release_legacy_model_reference(Model())
    assert module._LAST_MODEL is model
    assert release_legacy_model_reference(model)
    del model
    gc.collect()
    assert ref() is None and module._LAST_MODEL is None


def test_missing_builder_rejected(monkeypatch):
    monkeypatch.delitem(
        sys.modules, "scripts.train_uft_r2s_w24_semantic_progress_v4", raising=False
    )
    with pytest.raises(RuntimeError):
        release_legacy_model_reference(object())


def test_manifest_verifies_transitive_file_bytes_and_artifact_membership(tmp_path):
    artifact = tmp_path / "vocab.json"
    artifact.write_text('{}')
    manifest = {"status": "W35_LR_RUNTIME_DEPENDENCIES_REGISTERED", "files": [entry(artifact)]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    binding = entry(path)
    assert verify_runtime_manifest(binding)["verified_file_count"] == 1
    assert validate_bound_artifact(entry(artifact), manifest) == artifact
    other = tmp_path / "other.json"
    other.write_text('{}')
    with pytest.raises(ValueError):
        validate_bound_artifact(entry(other), manifest)
    artifact.write_text('{"drift": true}')
    with pytest.raises(ValueError):
        verify_runtime_manifest(binding)


def test_new_pretrained_file_is_not_silently_loaded(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    config = model_dir / "config.json"
    config.write_text('{}')
    manifest = {"status": "W35_LR_RUNTIME_DEPENDENCIES_REGISTERED", "files": [entry(config)],
                "directories": [{"path": str(model_dir), "filenames": ["config.json"]}]}
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    binding = entry(path)
    assert verify_runtime_manifest(binding)["verified_file_count"] == 1
    (model_dir / "added.bin").write_bytes(b'new unregistered weights')
    with pytest.raises(ValueError):
        verify_runtime_manifest(binding)
