"""Audit consumption metadata only and keep W35 Test sealed pending a separate protocol."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def is_sha256(value) -> bool:
    return (isinstance(value, str) and len(value) == 64
            and all(c in "0123456789abcdef" for c in value))


def scan_consumed_markers(root: Path):
    records, unknown = [], []
    for path in sorted(root.rglob("*.consumed.json")):
        if path.stat().st_size > 65536:
            unknown.append({"path": str(path), "reason": "oversized_metadata_not_read"})
            continue
        value = json.loads(path.read_text())
        if (not isinstance(value, dict) or not is_sha256(value.get("manifest_sha256"))
                or type(value.get("consumed")) is not bool):
            unknown.append({"path": str(path), "reason": "unrecognized_consumption_metadata"})
            continue
        records.append({
            "path": str(path.resolve()), "sha256": digest(path),
            "consumed": value.get("consumed") is True,
            "manifest_sha256": value["manifest_sha256"], "dataset": value.get("dataset"),
            "protocol_sha256": value.get("protocol_sha256"),
        })
    return records, unknown


def build_seal(markers, unknown, execution_lock, lock_entry):
    if execution_lock.get("state") != "EXTERNAL_TRACK_B_TEST_AUTHORIZED":
        raise ValueError("Expected the existing, separately authorized external Test lock")
    manifests = execution_lock["manifests"]
    if any(not is_sha256(entry.get("sha256")) for entry in manifests):
        raise ValueError("Existing execution lock has invalid manifest identity")
    denied = {row["manifest_sha256"] for row in markers if row["consumed"]}
    denied.update(entry["sha256"] for entry in manifests)
    return {
        "status": "W35_TEST_SEALED_AWAITING_INDEPENDENT_AUTHORIZATION",
        "registered_at": datetime.now(timezone.utc).isoformat(),
        "model_identity": {
            "paper_name": "AgriMoE", "internal_checkpoint": "W35 Train-only",
            "checkpoint_sha256": "02d0297401f3a3a5158adcfd6ec81d89010b95aa60b2a6a0182d8e1469974b01",
        },
        "test_allowed": False, "holdout_allowed": False, "w36_allowed": False,
        "allowed_test_manifests": [], "used_or_reserved_manifest_sha256_denylist": sorted(denied),
        "consumption_metadata": markers, "unknown_consumption_metadata": unknown,
        "existing_external_execution_lock": lock_entry,
        "existing_external_manifests": [{
            key: row[key] for key in ("name", "path", "sha256", "records", "dataset", "split")
        } for row in manifests],
        "audit_scope": {
            "read": "Project *.consumed.json metadata and one known external execution lock only",
            "test_prediction_files_read": 0, "test_reference_files_read": 0,
            "test_images_decoded": 0, "model_forwards": 0, "parameter_updates": 0,
            "consumption_markers_written": 0, "global_consumption_audit_exhaustive": False,
            "missing_marker_does_not_prove_unused_data": True,
            "existing_manifest_paths_not_opened": True,
        },
        "before_any_future_w35_test": [
            "Complete and review the unchanged W35 Development gates; no automatic Test promotion",
            "Name a fresh independent manifest and freeze its hash, "
            "sample/image identities and scoring rules",
            "Audit exact and perceptual image overlap plus sample/group/geographic leakage "
            "against all training, Development and consumed/reserved pools",
            "Re-audit the complete historical consumption ledger; "
            "this metadata snapshot is not exhaustive",
            "Freeze the no-reference/no-annotation inference boundary, "
            "model/runtime hashes and decoding policy",
            "Obtain separate explicit authorization before the first forward; "
            "register consumption atomically",
            "Do not select checkpoints, prompts, selectors or hyperparameters "
            "using previously observed Test outcomes",
        ],
        "decision": "No W35 Test run is authorized; no unconsumed eligible manifest is certified",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execution-lock", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Do not overwrite an independent boundary audit snapshot")
    if digest(args.execution_lock) != args.sha256:
        raise ValueError("Existing external Test lock identity drift")
    lock = json.loads(args.execution_lock.read_text())
    markers, unknown = scan_consumed_markers(ROOT / "outputs")
    report = build_seal(markers, unknown, lock, {
        "path": str(args.execution_lock.resolve()), "sha256": args.sha256,
    })
    report["implementation"] = {"path": str(Path(__file__).resolve()),
                                "sha256": digest(Path(__file__).resolve())}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps({"status": report["status"], "output": str(args.output),
                      "sha256": digest(args.output), "markers": len(markers),
                      "unknown_markers": len(unknown),
                      "denied_manifests": len(report["used_or_reserved_manifest_sha256_denylist"]),
                      "test_allowed": False}), flush=True)


if __name__ == "__main__":
    main()
