from __future__ import annotations

import hashlib
import json

import pytest

from scripts import wait_and_finalize_w24_v7_paper_evidence as finalizer


def digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_required_outputs_contains_formal_and_supporting_paths(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(finalizer, "WORKSPACE_ROOT", tmp_path)
    registry = {
        "required_v7_formal_results": {"formal": "formal.json"},
        "required_supporting_results": {
            "robustness": {"path": "robustness.json"},
            "efficiency": {"path": "efficiency.json"},
        },
    }
    assert finalizer.required_outputs(registry) == [
        tmp_path / "formal.json",
        tmp_path / "robustness.json",
        tmp_path / "efficiency.json",
    ]


def test_load_registry_rejects_changed_registered_implementation(
    tmp_path, monkeypatch
) -> None:
    implementation = tmp_path / "runner.py"
    implementation.write_text("frozen")
    registry_path = tmp_path / "registry.json"
    registry = {
        "status": "W24_V7_PAPER_EVIDENCE_AGGREGATION_FROZEN",
        "implementation": {
            "runner": {"path": "runner.py", "sha256": digest(implementation)}
        },
    }
    registry_path.write_text(json.dumps(registry))
    monkeypatch.setattr(finalizer, "WORKSPACE_ROOT", tmp_path)
    monkeypatch.setattr(finalizer, "REGISTRY", registry_path)
    monkeypatch.setattr(finalizer, "REGISTRY_SHA256", digest(registry_path))
    assert finalizer.load_registry() == registry
    implementation.write_text("changed")
    with pytest.raises(RuntimeError, match="implementation changed"):
        finalizer.load_registry()
