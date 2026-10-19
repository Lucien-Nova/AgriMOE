#!/usr/bin/env python3
"""Audit the authorized BigEarthNet sealed extraction before any model forward."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--manifest-sha256", required=True)
    parser.add_argument("--member-list", type=Path, required=True)
    parser.add_argument("--comparison-lock", type=Path, required=True)
    parser.add_argument("--comparison-lock-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def ordered_ids_sha256(sample_ids: list[str]) -> str:
    digest = hashlib.sha256()
    for sample_id in sample_ids:
        digest.update(sample_id.encode())
        digest.update(b"\n")
    return digest.hexdigest()


def expected_member_paths(manifest: dict[str, Any]) -> list[str]:
    members = []
    for record in manifest["patches"]:
        if record["split"] != "test":
            continue
        patch_id = str(record["patch_id"])
        # The archive groups patches by acquisition ID, not by the short MGRS tile field.
        acquisition_id = patch_id.rsplit("_", 2)[0]
        for band in manifest["bands"]:
            members.append(
                f"BigEarthNet-S2/{acquisition_id}/{patch_id}/{patch_id}_{band}.tif"
            )
    return members


def audit_extraction(manifest: dict[str, Any]) -> dict[str, Any]:
    data_root = Path(str(manifest["data_root"])).expanduser().resolve()
    records = [record for record in manifest["patches"] if record["split"] == "test"]
    patch_ids = [str(record["patch_id"]) for record in records]
    if len(patch_ids) != len(set(patch_ids)):
        raise RuntimeError("sealed manifest contains duplicate test patch IDs")
    expected_bands = tuple(str(band) for band in manifest["bands"])
    missing_directories = []
    missing_files = []
    unexpected_files = []
    empty_files = []
    total_files = 0
    total_bytes = 0
    for patch_id in patch_ids:
        patch_dir = data_root / patch_id
        if not patch_dir.is_dir():
            missing_directories.append(patch_id)
            continue
        expected_names = {f"{patch_id}_{band}.tif" for band in expected_bands}
        observed_paths = [path for path in patch_dir.iterdir() if path.is_file()]
        observed_names = {path.name for path in observed_paths}
        missing_files.extend(
            f"{patch_id}/{name}" for name in sorted(expected_names - observed_names)
        )
        unexpected_files.extend(
            f"{patch_id}/{name}" for name in sorted(observed_names - expected_names)
        )
        for path in observed_paths:
            size = path.stat().st_size
            total_files += 1
            total_bytes += size
            if size <= 0:
                empty_files.append(f"{patch_id}/{path.name}")
    passed = not any(
        (missing_directories, missing_files, unexpected_files, empty_files)
    ) and total_files == len(patch_ids) * len(expected_bands)
    audit = {
        "passed": passed,
        "data_root": str(data_root),
        "test_patch_count": len(patch_ids),
        "band_count": len(expected_bands),
        "expected_file_count": len(patch_ids) * len(expected_bands),
        "observed_file_count": total_files,
        "observed_total_bytes": total_bytes,
        "ordered_test_ids_sha256": ordered_ids_sha256(patch_ids),
        "missing_directory_count": len(missing_directories),
        "missing_file_count": len(missing_files),
        "unexpected_file_count": len(unexpected_files),
        "empty_file_count": len(empty_files),
        "examples": {
            "missing_directories": missing_directories[:10],
            "missing_files": missing_files[:10],
            "unexpected_files": unexpected_files[:10],
            "empty_files": empty_files[:10],
        },
    }
    if not passed:
        raise RuntimeError(f"BigEarthNet sealed extraction audit failed: {audit}")
    return audit


def main() -> None:
    args = parse_args()
    manifest_path = args.manifest.expanduser().resolve()
    manifest_sha256 = require_file_sha256(
        manifest_path,
        args.manifest_sha256,
        label="BigEarthNet sealed manifest",
    )
    lock_path = args.comparison_lock.expanduser().resolve()
    lock_sha256 = require_file_sha256(
        lock_path,
        args.comparison_lock_sha256,
        label="Stage 1 comparison lock",
    )
    lock = load_json(lock_path)
    if lock.get("status") != "frozen-sealed-test-authorized" or not lock.get(
        "sealed_test_allowed"
    ):
        raise PermissionError("comparison lock does not authorize sealed extraction audit")
    locked_data = lock["data"]["bigearthnet"]
    if locked_data.get("sha256") != manifest_sha256:
        raise RuntimeError("comparison lock and BigEarthNet manifest differ")
    manifest = load_json(manifest_path)
    member_list_path = args.member_list.expanduser().resolve()
    observed_members = member_list_path.read_text().splitlines()
    expected_members = expected_member_paths(manifest)
    if observed_members != expected_members:
        raise RuntimeError("sealed member list differs from manifest order or content")
    audit = audit_extraction(manifest)
    report = {
        "schema_version": 1,
        "scope": "Stage 1 BigEarthNet post-lock pre-forward sealed extraction audit",
        "formal_result": False,
        "sealed_test_forward_count": 0,
        "manifest": {"path": str(manifest_path), "sha256": manifest_sha256},
        "member_list": {
            "path": str(member_list_path),
            "sha256": file_sha256(member_list_path),
            "member_count": len(observed_members),
        },
        "comparison_lock": {"path": str(lock_path), "sha256": lock_sha256},
        "extraction": audit,
    }
    with LockedOutputDirectory(args.output_dir) as temporary:
        report_path = temporary / "report.json"
        report_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {"report.json": file_sha256(report_path)},
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps(report, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
