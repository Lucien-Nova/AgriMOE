import hashlib
import json

import pytest

from scripts import monitor_agrimoe_paper_goal as worker


def test_monitor_reads_predictions_not_references_and_requires_seal(tmp_path, monkeypatch):
    native = tmp_path / "native_predictions.json"
    native.write_text(json.dumps({"records": [{"sample_id": str(i)} for i in range(400)]}))
    monkeypatch.setattr(worker, "NATIVE_SHA", hashlib.sha256(native.read_bytes()).hexdigest())
    progress = tmp_path / "progress.json"
    progress.write_text(json.dumps({"phase": "PREDICT", "references_read": False}))
    (tmp_path / "references.json").write_text("Must never be parsed")
    status = worker.snapshot(tmp_path, 999999999)
    assert status["counts"]["native_predictions"] == 400
    assert status["monitor_references_opened"] is False
    assert status["worker_alive"] is False
    progress.write_text(json.dumps({"phase": "SCORE", "references_read": True}))
    with pytest.raises(PermissionError, match="before prediction seal"):
        worker.snapshot(tmp_path, 999999999)
