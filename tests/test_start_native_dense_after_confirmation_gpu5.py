import json
from pathlib import Path

import pytest

from scripts import run_w35_native_dense_fallback_gpu5 as native
from scripts.start_native_dense_after_confirmation_gpu5 import confirmation_gate


def registration(tmp_path: Path, passed=False):
    path = tmp_path / "confirmation_report.json"
    report = {
        "status": "PLANTDOC_FROZEN_HEAD_CONFIRMATION_COMPLETE",
        "decision": "STOP_FROZEN_HEAD_CONFIRMATION_FAILED",
        "passed_for_seed_replication": passed,
        "references_read_after_prediction_seal": True,
        "parameter_updates": 0,
    }
    path.write_text(json.dumps(report))
    marker = tmp_path / "manifest.json"
    marker.write_text(
        json.dumps({"decision": report["decision"], "files": {path.name: native.sha256_file(path)}})
    )
    return {
        "failed_confirmation": {"path": str(path), "sha256": native.sha256_file(path)},
        "failed_confirmation_manifest": {"path": str(marker), "sha256": native.sha256_file(marker)},
    }


def test_accept_failure_preserve_true_source_identity(tmp_path):
    c = registration(tmp_path)
    r, p = confirmation_gate(c)
    assert r["status"] == "PLANTDOC_FROZEN_HEAD_CONFIRMATION_COMPLETE"
    assert r["gate_origin"] == "failed_cross_source_confirmation"
    assert json.loads(p.read_text()).get("promote") is None


def test_passed_confirmation_must_not_trigger_fallback(tmp_path):
    with pytest.raises(PermissionError):
        confirmation_gate(registration(tmp_path, passed=True))


def test_changed_completion_binding_is_rejected(tmp_path):
    c = registration(tmp_path)
    p = Path(c["failed_confirmation_manifest"]["path"])
    x = json.loads(p.read_text())
    x["files"]["confirmation_report.json"] = "0" * 64
    p.write_text(json.dumps(x))
    c["failed_confirmation_manifest"]["sha256"] = native.sha256_file(p)
    with pytest.raises(ValueError, match="completion"):
        confirmation_gate(c)
