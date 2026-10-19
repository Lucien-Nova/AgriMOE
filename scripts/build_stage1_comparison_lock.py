#!/usr/bin/env python3
"""Freeze the complete Stage 1 model registry and authorize one sealed-test run."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from agrimoe.evaluation import LockedOutputDirectory, file_sha256, require_file_sha256

PROJECT = Path(__file__).resolve().parents[1]
WORKSPACE = PROJECT.parent


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--track-v-protocol", type=Path, required=True)
    parser.add_argument("--track-v-protocol-sha256", required=True)
    parser.add_argument("--native-protocol", type=Path, required=True)
    parser.add_argument("--native-protocol-sha256", required=True)
    parser.add_argument("--common-sealed-protocol", type=Path, required=True)
    parser.add_argument("--common-sealed-protocol-sha256", required=True)
    return parser.parse_args()


def load_json(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"JSON artifact must contain an object: {path}")
    return payload


def resolve_workspace(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (WORKSPACE / candidate).resolve()


def resolve_project(path: str) -> Path:
    candidate = Path(path).expanduser()
    return candidate.resolve() if candidate.is_absolute() else (PROJECT / candidate).resolve()


def verify_artifact_directory(directory: Path, *, label: str) -> dict[str, str]:
    artifacts = load_json(directory / "artifact_sha256.json")
    for name, expected_sha256 in artifacts.items():
        require_file_sha256(
            directory / name,
            str(expected_sha256),
            label=f"{label} {name}",
        )
    return {str(name): str(digest) for name, digest in artifacts.items()}


def verify_development_reports(root: Path, *, expected_count: int, label: str) -> dict[str, Any]:
    report_paths = sorted(root.rglob("report.json"))
    if len(report_paths) != expected_count:
        raise RuntimeError(f"{label} report count changed: {len(report_paths)} != {expected_count}")
    ordered_reports = []
    for report_path in report_paths:
        directory = report_path.parent
        artifacts = verify_artifact_directory(directory, label=label)
        report = load_json(report_path)
        if report.get("formal_result") is not False or report.get("sealed_test_forward_count") != 0:
            raise RuntimeError(f"{label} is not sealed-safe: {report_path}")
        ordered_reports.append(
            {
                "path": str(report_path.relative_to(PROJECT)),
                "sha256": artifacts["report.json"],
            }
        )
    return {"report_count": len(ordered_reports), "reports": ordered_reports}


def verify_model_registry(
    path: Path,
    expected_sha256: str,
) -> tuple[dict[str, Any], dict[str, Any]]:
    observed_sha256 = require_file_sha256(path, expected_sha256, label="draft model registry")
    registry = load_json(path)
    weight_audit: dict[str, list[dict[str, str]]] = {}
    for model_code, model in registry["models"].items():
        records = model["weights"] if isinstance(model["weights"], list) else [model["weights"]]
        weight_audit[model_code] = []
        for record in records:
            weight_path = resolve_workspace(str(record["path"]))
            digest = require_file_sha256(
                weight_path,
                str(record["sha256"]),
                label=f"{model_code} frozen weight",
            )
            weight_audit[model_code].append(
                {"path": str(weight_path), "sha256": digest}
            )
    return registry, {"path": str(path), "sha256": observed_sha256, "weights": weight_audit}


def verify_common_decoder_checkpoints(protocol: dict[str, Any]) -> dict[str, dict[str, Any]]:
    registry_path = resolve_project(str(protocol["checkpoint_registry"]))
    require_file_sha256(
        registry_path,
        str(protocol["checkpoint_registry_sha256"]),
        label="Common Decoder checkpoint registry",
    )
    registry = load_json(registry_path)
    checkpoints: dict[str, dict[str, Any]] = {}
    for record in registry["records"]:
        for artifact_name, artifact in record["artifacts"].items():
            artifact_path = resolve_project(str(artifact["path"]))
            require_file_sha256(
                artifact_path,
                str(artifact["sha256"]),
                label=f"Common Decoder {artifact_name}",
            )
        checkpoint = record["artifacts"]["checkpoint_best.pt"]
        key = (
            f"{record['dataset']}/{record['modality']}/{record['model_code']}"
            f"/seed_{record['seed']}"
        )
        checkpoints[key] = {
            "path": str(checkpoint["path"]),
            "sha256": str(checkpoint["sha256"]),
            "selected_development_epoch": int(record["best_epoch"]),
        }
    expected = len(protocol["task_groups"]) * len(protocol["seeds"])
    if len(checkpoints) != expected:
        raise RuntimeError("Common Decoder checkpoint lock is incomplete")
    return checkpoints


def verify_linear_probe_checkpoints(
    protocol: dict[str, Any],
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    aggregate_dir = (
        PROJECT / "outputs/formal_comparisons_v1/track_v/development_probes_v2_aggregate"
    )
    artifacts = verify_artifact_directory(aggregate_dir, label="linear-probe aggregate")
    registry_path = aggregate_dir / "classifier_checkpoint_registry.json"
    registry = load_json(registry_path)
    if registry.get("protocol_sha256") != file_sha256(
        PROJECT / "configs/formal_comparisons/stage1/track_v_linear_probe_retrieval_v1.json"
    ):
        raise RuntimeError("classifier registry protocol SHA changed")
    checkpoints: dict[str, dict[str, Any]] = {}
    for record in registry["classifiers"]:
        classifier_path = resolve_project(str(record["classifier_path"]))
        digest = require_file_sha256(
            classifier_path,
            str(record["classifier_sha256"]),
            label="frozen linear classifier",
        )
        key = (
            f"{record['dataset']}/{record['modality']}/{record['model_code']}"
            f"/seed_{record['seed']}"
        )
        checkpoints[key] = {
            "path": str(record["classifier_path"]),
            "sha256": digest,
        }
    expected = len(protocol["task_groups"]) * len(protocol["seeds"])
    if len(checkpoints) != expected or int(registry["classifier_count"]) != expected:
        raise RuntimeError("linear-probe checkpoint lock is incomplete")
    return checkpoints, {
        "path": str(registry_path),
        "sha256": artifacts["classifier_checkpoint_registry.json"],
    }


def verify_bigearthnet_is_still_sealed(manifest_path: Path) -> dict[str, Any]:
    manifest = load_json(manifest_path)
    test_ids = [
        str(record["patch_id"])
        for record in manifest["patches"]
        if record["split"] == "test"
    ]
    data_root = Path(str(manifest["data_root"])).expanduser().resolve()
    extracted = sum((data_root / sample_id).is_dir() for sample_id in test_ids)
    if extracted:
        raise PermissionError("cannot freeze lock after BigEarthNet sealed extraction")
    return {
        "test_patch_count": len(test_ids),
        "extracted_test_directory_count_before_lock": extracted,
    }


def code_registry(
    track_v: dict[str, Any],
    native: dict[str, Any],
    common: dict[str, Any],
) -> dict[str, str]:
    paths = {
        "feature_extractor": PROJECT / "scripts/extract_track_v_probe_features.py",
        "linear_probe_evaluator": PROJECT / "scripts/evaluate_track_v_linear_probe.py",
        "retrieval_evaluator": PROJECT / "scripts/evaluate_track_v_retrieval.py",
        "native_evaluator": PROJECT / "scripts/evaluate_track_v_native_reconstruction.py",
        "common_decoder_sealed_evaluator": (
            PROJECT / "scripts/evaluate_track_a_common_decoder_sealed.py"
        ),
        "track_v_probe_scorer": PROJECT / "agrimoe/evaluation/linear_probe.py",
        "track_v_retrieval_scorer": PROJECT / "agrimoe/evaluation/track_v.py",
        "reconstruction_scorer": PROJECT / "agrimoe/evaluation/track_a.py",
    }
    expected = {
        "feature_extractor": track_v["code_sha256"]["feature_extractor"],
        "linear_probe_evaluator": track_v["code_sha256"]["linear_probe_evaluator"],
        "retrieval_evaluator": track_v["code_sha256"]["retrieval_evaluator"],
        "native_evaluator": native["code_sha256"]["evaluator"],
        "common_decoder_sealed_evaluator": common["code_sha256"]["evaluation_entrypoint"],
        "track_v_probe_scorer": track_v["code_sha256"]["probe_metrics"],
        "track_v_retrieval_scorer": track_v["code_sha256"]["retrieval_scorer"],
        "reconstruction_scorer": common["code_sha256"]["scorer"],
    }
    return {
        name: require_file_sha256(path, str(expected[name]), label=f"frozen code {name}")
        for name, path in paths.items()
    }


def main() -> None:
    args = parse_args()
    protocol_specs = (
        (args.track_v_protocol, args.track_v_protocol_sha256, "Track V protocol"),
        (args.native_protocol, args.native_protocol_sha256, "native protocol"),
        (
            args.common_sealed_protocol,
            args.common_sealed_protocol_sha256,
            "Common Decoder sealed protocol",
        ),
    )
    loaded_protocols = []
    protocol_audits = []
    for path, expected_sha256, label in protocol_specs:
        resolved = path.expanduser().resolve()
        digest = require_file_sha256(resolved, expected_sha256, label=label)
        loaded_protocols.append(load_json(resolved))
        protocol_audits.append({"path": str(resolved), "sha256": digest})
    track_v, native, common = loaded_protocols

    draft_path = resolve_workspace(str(track_v["model_registry"]))
    draft, model_audit = verify_model_registry(
        draft_path,
        str(track_v["model_registry_sha256"]),
    )
    common_checkpoints = verify_common_decoder_checkpoints(common)
    linear_checkpoints, linear_registry_audit = verify_linear_probe_checkpoints(track_v)
    development_evidence = {
        "common_decoder": verify_development_reports(
            PROJECT / "outputs/formal_comparisons_v1/track_a/development_metrics",
            expected_count=33,
            label="Common Decoder Development",
        ),
        "linear_probe": verify_development_reports(
            PROJECT / "outputs/formal_comparisons_v1/track_v/development_probes_v2",
            expected_count=33,
            label="linear-probe Development",
        ),
        "retrieval": verify_development_reports(
            PROJECT / "outputs/formal_comparisons_v1/track_v/development_retrieval",
            expected_count=3,
            label="retrieval Development",
        ),
        "native_reconstruction": verify_development_reports(
            PROJECT / "outputs/formal_comparisons_v1/track_v/native_development",
            expected_count=7,
            label="native-reconstruction Development",
        ),
    }
    feature_evidence = verify_development_reports(
        PROJECT / "outputs/formal_comparisons_v1/track_v/features",
        expected_count=22,
        label="frozen feature cache",
    )
    development_evidence["feature_cache"] = feature_evidence

    manifest_audit: dict[str, dict[str, str]] = {}
    for dataset, data in track_v["data"].items():
        manifest_path = resolve_workspace(str(data["manifest"]))
        manifest_audit[dataset] = {
            "path": str(manifest_path),
            "sha256": require_file_sha256(
                manifest_path,
                str(data["manifest_sha256"]),
                label=f"{dataset} frozen manifest",
            ),
        }
        if "labels" in data:
            labels_path = resolve_workspace(str(data["labels"]))
            manifest_audit[dataset]["labels_path"] = str(labels_path)
            manifest_audit[dataset]["labels_sha256"] = require_file_sha256(
                labels_path,
                str(data["labels_sha256"]),
                label=f"{dataset} frozen labels",
            )
    bigearthnet_audit = verify_bigearthnet_is_still_sealed(
        Path(manifest_audit["bigearthnet"]["path"])
    )
    frozen_code = code_registry(track_v, native, common)

    final_registry = {
        "schema_version": 1,
        "status": "frozen-ready-formal",
        "sealed_test_allowed": True,
        "created_at": "2026-08-02",
        "source_draft_registry": model_audit,
        "models": draft["models"],
        "code_sha256": draft["code_sha256"],
    }
    output_dir = args.output_dir.expanduser().resolve()
    with LockedOutputDirectory(output_dir) as temporary:
        registry_path = temporary / "model_registry.json"
        registry_path.write_text(
            json.dumps(final_registry, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )
        lock = {
            "schema_version": 1,
            "status": "frozen-sealed-test-authorized",
            "sealed_test_allowed": True,
            "created_at": "2026-08-02",
            "authorization": "exactly one immutable Stage 1 sealed-test campaign",
            "track_v_protocol_sha256": args.track_v_protocol_sha256,
            "native_protocol_sha256": args.native_protocol_sha256,
            "common_decoder_sealed_protocol_sha256": args.common_sealed_protocol_sha256,
            "protocols": protocol_audits,
            "model_registry": {
                "path": "model_registry.json",
                "sha256": file_sha256(registry_path),
            },
            "protocol_bound_draft_model_registry": model_audit,
            "common_decoder_checkpoints": common_checkpoints,
            "linear_probe_checkpoints": linear_checkpoints,
            "linear_probe_checkpoint_registry": linear_registry_audit,
            "code_sha256": frozen_code,
            "data": manifest_audit,
            "bigearthnet_prelock_audit": bigearthnet_audit,
            "development_zero_sealed_forward_evidence": development_evidence,
            "unavailable": {
                "V2/V7 AVIRIS HSI": (
                    "N/A: exact scene-specific authoritative wavelengths are not frozen"
                ),
                "V5 fusion native reconstruction": (
                    "N/A: no public pretrained HyperSIGMA fusion decoder"
                ),
            },
        }
        lock_path = temporary / "comparison_protocol_lock.json"
        lock_path.write_text(json.dumps(lock, indent=2, sort_keys=True, allow_nan=False) + "\n")
        (temporary / "artifact_sha256.json").write_text(
            json.dumps(
                {
                    "model_registry.json": file_sha256(registry_path),
                    "comparison_protocol_lock.json": file_sha256(lock_path),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    print(json.dumps({"output": str(output_dir), "status": lock["status"]}, indent=2))


if __name__ == "__main__":
    main()
