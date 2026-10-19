import json

from scripts.audit_w35_test_seal import build_seal, scan_consumed_markers


def test_marker_audit_does_not_open_prediction_or_progress_targets(tmp_path):
    marker = {"consumed": True, "manifest_sha256": "a" * 64, "dataset": "fixture",
              "output": str(tmp_path / "missing_predictions.json"),
              "progress": str(tmp_path / "missing_progress.pt")}
    (tmp_path / "fixture.consumed.json").write_text(json.dumps(marker))
    records, unknown = scan_consumed_markers(tmp_path)
    assert len(records) == 1 and not unknown
    assert records[0]["consumed"]
    assert "output" not in records[0] and "progress" not in records[0]


def test_incomplete_marker_coverage_never_authorizes_test(tmp_path):
    (tmp_path / "unknown.consumed.json").write_text("{}")
    (tmp_path / "large.consumed.json").write_text("x" * 65537)
    records, unknown = scan_consumed_markers(tmp_path)
    lock = {"state": "EXTERNAL_TRACK_B_TEST_AUTHORIZED", "manifests": [
        {"name": "fixture", "path": "never_opened.json", "sha256": "b" * 64,
         "records": 100, "dataset": "fixture", "split": "test"}
    ]}
    report = build_seal(records, unknown, lock, {"path": "lock.json", "sha256": "c" * 64})
    assert len(unknown) == 2
    assert report["test_allowed"] is False and not report["allowed_test_manifests"]
    assert report["used_or_reserved_manifest_sha256_denylist"] == ["b" * 64]
    assert report["audit_scope"]["global_consumption_audit_exhaustive"] is False
