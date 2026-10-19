#!/usr/bin/env python3
"""Audit manually uploaded Stage-2 VLM artifacts without loading them on GPU."""

from __future__ import annotations

import argparse
import hashlib
import json
import struct
import subprocess
import zipfile
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registry", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--skip-sha256",
        action="store_true",
        help="Run a quick structure-only pass; this cannot qualify uploaded weights.",
    )
    return parser.parse_args()


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def nested_value(payload: dict[str, Any], dotted_key: str) -> Any:
    """Resolve dictionary keys and numeric list indexes from a dotted assertion path."""

    current: Any = payload
    for part in dotted_key.split("."):
        current = current[int(part)] if isinstance(current, list) else current[part]
    return current


def git_revision(path: Path) -> str | None:
    if not (path / ".git").exists():
        return None
    result = subprocess.run(
        ["git", "-C", str(path), "rev-parse", "HEAD"],
        check=False,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip() if result.returncode == 0 else None


def checkpoint_format(path: Path) -> dict[str, Any]:
    """Validate archive/header structure without deserializing third-party pickle payloads."""

    with path.open("rb") as stream:
        prefix = stream.read(64)
    if prefix.startswith(b"version https://git-lfs.github.com/spec"):
        return {"format": "git-lfs-pointer", "valid": False}
    if path.suffix == ".safetensors":
        header_length = struct.unpack("<Q", prefix[:8])[0]
        with path.open("rb") as stream:
            stream.seek(8)
            header = json.loads(stream.read(header_length))
        tensors = [value for key, value in header.items() if key != "__metadata__"]
        max_offset = max((item["data_offsets"][1] for item in tensors), default=0)
        expected_size = 8 + header_length + max_offset
        return {
            "format": "safetensors",
            "valid": expected_size == path.stat().st_size,
            "tensor_count": len(tensors),
            "header_length": header_length,
            "expected_size": expected_size,
        }
    if zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as archive:
            names = archive.namelist()
            bad_entry = archive.testzip() if path.stat().st_size < 2 * 1024**3 else None
        return {
            "format": "pytorch-zip",
            "valid": bool(names) and bad_entry is None,
            "archive_entry_count": len(names),
            "crc_scan": "complete" if path.stat().st_size < 2 * 1024**3 else "skipped-large-file",
            "bad_entry": bad_entry,
        }
    return {
        "format": "legacy-pickle" if prefix[:1] == b"\x80" else "unknown",
        "valid": prefix[:1] == b"\x80",
    }


def audit_index(workspace: Path, spec: dict[str, Any]) -> dict[str, Any]:
    path = workspace / spec["path"]
    if not path.is_file():
        return {"path": str(path), "present": False, "valid": False}
    payload = load_object(path)
    weight_map = payload.get("weight_map", {})
    referenced = sorted(set(weight_map.values()))
    missing = [name for name in referenced if not (path.parent / name).is_file()]
    keys = list(weight_map)
    fragments = spec.get("required_key_fragments", [])
    fragment_checks = {fragment: any(fragment in key for key in keys) for fragment in fragments}
    return {
        "path": str(path),
        "present": True,
        "valid": not missing and all(fragment_checks.values()),
        "tensor_key_count": len(keys),
        "referenced_shards": referenced,
        "missing_shards": missing,
        "required_key_fragments": fragment_checks,
    }


def audit_config(workspace: Path, spec: dict[str, Any]) -> dict[str, Any]:
    path = workspace / spec["path"]
    if not path.is_file():
        return {"path": str(path), "present": False, "valid": False}
    payload = load_object(path)
    checks = {}
    for key, expected in spec.get("assertions", {}).items():
        try:
            observed = nested_value(payload, key)
            checks[key] = {
                "expected": expected,
                "observed": observed,
                "passed": observed == expected,
            }
        except (KeyError, IndexError, TypeError, ValueError) as error:
            checks[key] = {"expected": expected, "error": str(error), "passed": False}
    return {
        "path": str(path),
        "present": True,
        "valid": all(item["passed"] for item in checks.values()),
        "assertions": checks,
    }


def audit_model(
    workspace: Path,
    model_name: str,
    spec: dict[str, Any],
    *,
    skip_sha256: bool,
) -> tuple[dict[str, Any], dict[str, str]]:
    file_records = []
    digest_records: dict[str, str] = {}
    for expected in spec["official_files"]:
        path = workspace / expected["path"]
        record: dict[str, Any] = {
            "path": str(path),
            "role": expected["role"],
            "expected_bytes": expected["bytes"],
            "expected_sha256": expected["sha256"],
            "present": path.is_file(),
        }
        if path.is_file():
            record["observed_bytes"] = path.stat().st_size
            record["size_match"] = path.stat().st_size == expected["bytes"]
            checkpoint_suffixes = {".bin", ".pth", ".safetensors"}
            record["format"] = (
                checkpoint_format(path) if path.suffix in checkpoint_suffixes else None
            )
            if not skip_sha256:
                observed_sha256 = file_sha256(path)
                record["observed_sha256"] = observed_sha256
                record["sha256_match"] = observed_sha256 == expected["sha256"]
                digest_records[expected["path"]] = observed_sha256
            else:
                record["sha256_match"] = None
        file_records.append(record)

    config_record = audit_config(workspace, spec["config"])
    index_record = audit_index(workspace, spec["index"]) if "index" in spec else None
    code_path = workspace / spec["code"]["path"]
    observed_revision = git_revision(code_path)
    expected_revision = spec["code"].get("revision")
    code_record = {
        "path": str(code_path),
        "present": code_path.is_dir(),
        "expected_revision": expected_revision,
        "observed_revision": observed_revision,
        "revision_match": expected_revision is None or observed_revision == expected_revision,
        "content_revision": spec["code"].get("content_revision"),
        "note": spec["code"].get("note"),
    }
    missing_dependencies = [
        {**dependency, "resolved_path": str(workspace / dependency["path"])}
        for dependency in spec.get("runtime_dependencies", [])
        if not (workspace / dependency["path"]).exists()
    ]
    official_files_present = all(
        record["present"] and record.get("size_match", False)
        for record in file_records
    )
    hash_passed = not skip_sha256 and all(record.get("sha256_match") for record in file_records)
    format_passed = all(
        record.get("format") is None or record["format"].get("valid", False)
        for record in file_records
        if record["present"]
    )
    upload_verified = (
        official_files_present
        and hash_passed
        and format_passed
        and config_record["valid"]
        and (index_record is None or index_record["valid"])
        and code_record["present"]
        and code_record["revision_match"]
    )
    if skip_sha256:
        status = "STRUCTURE_ONLY_SHA256_REQUIRED"
    elif not upload_verified:
        status = "UPLOAD_AUDIT_FAILED"
    else:
        status = spec["status_if_upload_verified"]
    report = {
        "model_name": model_name,
        "display_name": spec["display_name"],
        "comparison_priority": spec["comparison_priority"],
        "official_model_id": spec["official_model_id"],
        "official_revision": spec["official_revision"],
        "license": spec["license"],
        "status": status,
        "upload_verified": upload_verified,
        "eligible_for_formal_inference": upload_verified and not missing_dependencies,
        "official_files": file_records,
        "config": config_record,
        "index": index_record,
        "code": code_record,
        "missing_runtime_dependencies": missing_dependencies,
    }
    return report, digest_records


def audit_duplicates(
    workspace: Path,
    groups: list[dict[str, Any]],
    hashes: dict[str, str],
) -> list[dict[str, Any]]:
    records = []
    for group in groups:
        paths = [workspace / item for item in group["paths"]]
        digests = []
        for relative, path in zip(group["paths"], paths):
            digest = hashes.get(relative)
            if digest is None and path.is_file():
                digest = file_sha256(path)
                hashes[relative] = digest
            digests.append(digest)
        records.append(
            {
                "name": group["name"],
                "paths": [str(path) for path in paths],
                "sha256": digests,
                "all_present": all(path.is_file() for path in paths),
                "byte_identical": None not in digests and len(set(digests)) == 1,
            }
        )
    return records


def main() -> None:
    args = parse_args()
    registry_path = args.registry if args.registry.is_absolute() else PROJECT / args.registry
    output_dir = args.output_dir if args.output_dir.is_absolute() else PROJECT / args.output_dir
    if output_dir.exists():
        raise FileExistsError(f"Audit output already exists: {output_dir}")
    registry = load_object(registry_path)
    model_reports = {}
    checkpoint_hashes: dict[str, str] = {}
    for model_name, spec in registry["models"].items():
        report, digests = audit_model(
            WORKSPACE,
            model_name,
            spec,
            skip_sha256=args.skip_sha256,
        )
        model_reports[model_name] = report
        checkpoint_hashes.update(digests)
    duplicate_records = (
        []
        if args.skip_sha256
        else audit_duplicates(WORKSPACE, registry.get("duplicate_groups", []), checkpoint_hashes)
    )
    summary = {
        "schema_version": 1,
        "scope": registry["scope"],
        "registry": {"path": str(registry_path.resolve()), "sha256": file_sha256(registry_path)},
        "sealed_test_forward_count": 0,
        "gpu_forward_count": 0,
        "hash_mode": "skipped" if args.skip_sha256 else "full-sha256",
        "model_status": {name: record["status"] for name, record in model_reports.items()},
        "upload_verified_models": [
            name for name, record in model_reports.items() if record["upload_verified"]
        ],
        "formal_inference_ready_models": [
            name
            for name, record in model_reports.items()
            if record["eligible_for_formal_inference"]
        ],
        "models": model_reports,
        "duplicate_groups": duplicate_records,
    }
    output_dir.mkdir(parents=True)
    report_path = output_dir / "audit_report.json"
    report_path.write_text(json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n")
    (output_dir / "checkpoint_sha256.json").write_text(
        json.dumps(checkpoint_hashes, indent=2, sort_keys=True) + "\n"
    )
    model_registry = {
        "schema_version": 1,
        "source_audit": {"path": str(report_path), "sha256": file_sha256(report_path)},
        "sealed_test_allowed": False,
        "models": {
            name: {
                "display_name": record["display_name"],
                "priority": record["comparison_priority"],
                "official_model_id": record["official_model_id"],
                "official_revision": record["official_revision"],
                "status": record["status"],
                "eligible_for_formal_inference": record["eligible_for_formal_inference"],
                "missing_runtime_dependencies": record["missing_runtime_dependencies"],
            }
            for name, record in model_reports.items()
        },
    }
    registry_output_path = output_dir / "model_registry.json"
    registry_output_path.write_text(json.dumps(model_registry, indent=2, sort_keys=True) + "\n")
    artifact_hashes = {
        "audit_report.json": file_sha256(report_path),
        "checkpoint_sha256.json": file_sha256(output_dir / "checkpoint_sha256.json"),
        "model_registry.json": file_sha256(registry_output_path),
    }
    (output_dir / "artifact_sha256.json").write_text(
        json.dumps(artifact_hashes, indent=2, sort_keys=True) + "\n"
    )
    summary_keys = (
        "hash_mode",
        "model_status",
        "upload_verified_models",
        "formal_inference_ready_models",
    )
    print(json.dumps({key: summary[key] for key in summary_keys}, indent=2))


if __name__ == "__main__":
    main()
