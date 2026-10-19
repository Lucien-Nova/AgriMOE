#!/usr/bin/env python3
"""Run the existing native-only pilot after an audited frozen-head confirmation failure."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from scripts import run_w35_native_dense_fallback_gpu5 as native


def confirmation_gate(config: dict) -> tuple[dict, Path]:
    path = native.artifact_path(config["failed_confirmation"])
    report = json.loads(path.read_text())
    if (
        report.get("status") != "PLANTDOC_FROZEN_HEAD_CONFIRMATION_COMPLETE"
        or report.get("decision") != "STOP_FROZEN_HEAD_CONFIRMATION_FAILED"
        or report.get("passed_for_seed_replication") is not False
        or report.get("references_read_after_prediction_seal") is not True
        or report.get("parameter_updates") != 0
    ):
        raise PermissionError("Native pilot requires a complete audited confirmation failure")
    manifest = json.loads(native.artifact_path(config["failed_confirmation_manifest"]).read_text())
    if manifest.get("decision") != report["decision"]:
        raise ValueError("Confirmation manifest/report decision mismatch")
    if manifest.get("files", {}).get(path.name) != native.sha256_file(path):
        raise ValueError("Confirmation report is not bound to its completion manifest")
    # Explicit compatibility fields for the reusable native runner, not a fake
    # replacement of the original successful first-fold pilot report.
    return {
        **report,
        "promote": False,
        "next_action": "NATIVE_DENSE_FALLBACK_REQUIRED",
        "gate_origin": "failed_cross_source_confirmation",
    }, path


def verify_new_fold(config: dict) -> dict:
    audit = native.verify_partition_identity(
        config, verify_images=True, defer_validation_references=True
    )
    # PlantDoc confirmation identities were consumed. They must not appear in
    # this new Train-only fit/validation experiment.
    path = native.artifact_path(config["consumed_confirmation_public"])
    rows = json.loads(path.read_text())["records"]
    consumed = {r["image_sha256"] for r in rows}
    new = {r["image_sha256"] for values in audit["fallback_records"].values() for r in values}
    if consumed & new:
        raise ValueError("Native pilot overlaps consumed confirmation images")
    return audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    parser.add_argument("--mode", choices=("check", "run"), required=True)
    args = parser.parse_args()
    config, sha = native.read_config(args.config, args.sha256)
    native.validate_config(config)
    for spec in config["implementation"]:
        native.artifact_path(spec)
    report, _ = confirmation_gate(config)
    audit = verify_new_fold(config)
    print(
        "NATIVE_PREFLIGHT_PASS",
        {
            "gate": report["gate_origin"],
            "fit": audit["fallback"]["fit"]["record_count"],
            "validation": audit["fallback"]["validation"]["record_count"],
            "validation_references_read": False,
        },
        flush=True,
    )
    if args.mode == "check":
        return
    native.load_primary_gate = confirmation_gate
    original_scorer = native._score_sealed

    def score_with_diagnostics(predictions, public, references):
        from agrimoe.evaluation.formal_vlm import score_prediction_rows

        result = original_scorer(predictions, public, references)
        scored = score_prediction_rows(
            [{**row, "reference": references[row["sample_id"]]} for row in predictions]
        )
        return {
            **result,
            "short_token_f1_diagnostic": scored["micro"]["token_f1"],
            "short_parse_failure": scored["micro"]["parse_failure"],
            "per_task": scored["per_task"],
        }

    native._score_sealed = score_with_diagnostics
    native.run_pilot(config, sha)


if __name__ == "__main__":
    main()
