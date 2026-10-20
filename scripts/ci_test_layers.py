"""Exact, reviewed partition of portable tests and historical asset audits."""
from __future__ import annotations

import json
from pathlib import Path

MANIFEST = Path(__file__).resolve().parents[1] / ".github/historical-test-assets.json"


def load_manifest(path: Path = MANIFEST) -> dict[str, str]:
    data = json.loads(path.read_text())
    if data.get("schema") != "agrimoe.ci-assets.v1":
        raise ValueError("Unknown CI asset manifest schema")
    entries = data["tests"]
    result = {}
    for entry in entries:
        nodeid, reason = entry["nodeid"], entry["reason"]
        if not isinstance(nodeid, str) or not nodeid.startswith("tests/") or "::" not in nodeid:
            raise ValueError("Asset manifest requires exact test node IDs")
        if nodeid in result or not isinstance(reason, str) or not reason.strip():
            raise ValueError("Duplicate node ID or missing asset reason")
        result[nodeid] = reason
    if not result:
        raise ValueError("Asset audit manifest must not be empty")
    return result


def partition(nodeids: list[str], historical: dict[str, str]) -> tuple[list[str], list[str]]:
    missing = set(historical) - set(nodeids)
    if missing:
        raise ValueError("Stale asset test IDs or partial collection: " + ", ".join(sorted(missing)))
    portable = [nodeid for nodeid in nodeids if nodeid not in historical]
    audits = [nodeid for nodeid in nodeids if nodeid in historical]
    return portable, audits
