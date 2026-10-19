"""Audit frozen W35 Development evidence and prepare reference-free RGB requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import torch

from agrimoe.data.stage4_cache import sha256_file
from agrimoe.evaluation.formal_vlm import build_formal_prompt
from scripts import evaluate_uft_r2s_w24_development_answer_modes as common
from scripts import evaluate_uft_r2s_w24_development_train_candidates_v7 as candidates
from scripts import evaluate_uft_r2s_w29_development_raw as raw
from scripts import evaluate_uft_r2s_w35_answer_mode_development as w35

ROOT = Path(__file__).resolve().parents[1]
DATASET_COUNTS = {
    "AgroInstruct": 1200,
    "BigEarthNet-S2": 24,
    "CDDM": 1126,
    "EarthVQA": 1200,
    "PlantExpertVQA": 1157,
    "SICKLE": 96,
    "WHU-Hi-HongHu": 64,
}
RGB_DATASETS = {"AgroInstruct", "CDDM", "EarthVQA", "PlantExpertVQA"}
W35_SHA256 = "02d0297401f3a3a5158adcfd6ec81d89010b95aa60b2a6a0182d8e1469974b01"


def checked(entry: dict[str, Any]) -> Path:
    path = Path(entry["path"])
    if not path.is_absolute():
        path = ROOT / path
    if sha256_file(path) != entry["sha256"]:
        raise ValueError(f"Frozen artifact drift: {path}")
    return path


def inspect_runtime(entry: dict[str, Any]) -> dict[str, Any]:
    """Record runtime drift without authorizing model execution or altering the source."""
    path = Path(entry["path"])
    if not path.is_absolute():
        path = ROOT / path
    actual = sha256_file(path)
    return {
        "path": str(path.resolve()),
        "registered_sha256": entry["sha256"],
        "observed_sha256": actual,
        "matches_registered": actual == entry["sha256"],
    }


def assert_same(expected: Any, observed: Any, label: str = "metrics") -> None:
    if isinstance(expected, dict):
        if not isinstance(observed, dict) or expected.keys() != observed.keys():
            raise ValueError(f"Field mismatch: {label}")
        for key in expected:
            assert_same(expected[key], observed[key], f"{label}.{key}")
    elif isinstance(expected, list):
        if not isinstance(observed, list) or len(expected) != len(observed):
            raise ValueError(f"Row count mismatch: {label}")
        for index, (left, right) in enumerate(zip(expected, observed)):
            assert_same(left, right, f"{label}[{index}]")
    elif isinstance(expected, float):
        if not isinstance(observed, (int, float)) or not math.isclose(
            expected, observed, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(f"Numeric mismatch: {label}")
    elif expected != observed:
        raise ValueError(f"Value mismatch: {label}")


def reference_free_request(
    record: dict[str, Any], frozen: dict[str, Any]
) -> dict[str, Any]:
    if record.get("partition") != "development" or record.get("dataset") not in RGB_DATASETS:
        raise PermissionError("Only the fixed RGB Development cohort may be exported")
    if (
        record["sample_id"] != frozen["sample_id"]
        or record["dataset"] != frozen["dataset"]
        or record["answer"] != frozen["reference"]
        or record["task"] != frozen["task_category"]
    ):
        raise ValueError("Frozen prediction and source record identities differ")
    prompt = build_formal_prompt(
        record["question"],
        answer_mode=frozen["answer_mode"],
        options=frozen["options"],
        valid_letters=frozen["valid_letters"],
    )
    if (
        hashlib.sha256(prompt.user.encode()).hexdigest() != frozen["prompt_sha256"]
        or prompt.max_new_tokens != frozen["max_new_tokens"]
    ):
        raise ValueError("Source question does not reproduce the frozen W35 user prompt")
    return {
        "sample_id": record["sample_id"],
        "question_id": record["question_id"],
        "dataset": record["dataset"],
        "partition": "development",
        "task_category": record["task"],
        "answer_mode": frozen["answer_mode"],
        "image_container": record["image_container"],
        "image_reference": record["image_reference"],
        "prompt": {
            "system": prompt.system,
            "user": prompt.user,
            "max_new_tokens": prompt.max_new_tokens,
        },
        "options": list(frozen["options"]),
        "valid_letters": list(frozen["valid_letters"]),
    }


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("x") as stream:
        for row in rows:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--protocol-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists():
        raise FileExistsError("Refusing to overwrite a frozen evidence audit")
    torch.set_num_threads(1)
    protocol_path = checked({"path": str(args.protocol), "sha256": args.protocol_sha256})
    protocol = json.loads(protocol_path.read_text())
    if protocol.get("status") != "W35_ANSWER_MODE_DEVELOPMENT_EVALUATION_PREREGISTERED":
        raise PermissionError("Requires the registered W35 Development evaluation protocol")
    raw.validate_boundary(protocol)
    artifacts = {name: checked(entry) for name, entry in protocol["artifacts"].items()}
    if protocol["artifacts"]["w35_checkpoint"]["sha256"] != W35_SHA256:
        raise ValueError("This goal audit is restricted to the frozen W35 identity")
    implementations = dict(protocol["implementation_sha256"])
    training = json.loads(artifacts["w35_training_result"].read_text())
    w35._validate_w35_training_result(
        training,
        protocol["artifacts"]["w35_checkpoint"],
        protocol["artifacts"]["w35_training_protocol"]["sha256"],
    )
    report_path = Path(protocol["execution"]["output"])
    report = json.loads(report_path.read_text())
    if report["status"] != w35.W35_EVALUATION_STATUS:
        raise ValueError("W35 full Development report is not complete")
    assert_same(args.protocol_sha256, report["audit"]["protocol"]["sha256"], "protocol")
    for name, entry in protocol["artifacts"].items():
        assert_same(entry["sha256"], report["audit"]["artifacts"][name]["sha256"], name)
    runtime_dependencies = []
    for audit in (training["artifact_audit"], report["training_lineage_audit"]):
        for entry in audit["implementation"].values():
            evidence = inspect_runtime(entry)
            if evidence not in runtime_dependencies:
                runtime_dependencies.append(evidence)
            if evidence["matches_registered"]:
                implementations[evidence["path"]] = entry["sha256"]
    for path, digest in implementations.items():
        checked({"path": path, "sha256": digest})
    runtime_drift = [entry for entry in runtime_dependencies if not entry["matches_registered"]]
    if runtime_drift:
        print("RUNTIME DRIFT: model replay remains unauthorized; offline prediction audit only")
    policy = report["policy_audit"]
    for key in (
        "optimizer_steps", "parameter_updates", "retained_or_test_forwards",
        "formal_test_forwards", "formal_consumption_markers",
    ):
        if policy.get(key) != 0:
            raise PermissionError(f"W35 evidence crossed its boundary: {key}")
    if (
        policy.get("partition") != "development"
        or policy.get("formal_evaluation_authorized") is not False
    ):
        raise PermissionError("W35 evidence is not Development-only")

    rows = report["composite_predictions"]
    counts = dict(Counter(row["dataset"] for row in rows))
    if counts != DATASET_COUNTS or len({r["sample_id"] for r in rows}) != 4867:
        raise ValueError("The complete seven-dataset W35 cohort has changed")
    if (
        report["sample_count"] != 4867
        or len(report["generation_predictions"]) != 4867
        or len(report["candidate_predictions"]) != 1018
    ):
        raise ValueError("Frozen generation/candidate prediction counts differ")
    recomposed = candidates.compose_rows(
        report["generation_predictions"], (report["candidate_predictions"],)
    )
    assert_same(rows, recomposed, "raw_generation_plus_train_candidates")
    metrics = common.grouped_metrics(rows)
    assert_same(report["metrics"][raw.RAW_LABEL], metrics)
    checks = raw.raw_gate_checks(
        protocol,
        {raw.RAW_LABEL: metrics, raw.W28_LABEL: report["metrics"][raw.W28_LABEL]},
        report["candidate_predictions"],
        parameters_unchanged=report["decision_checks"]["frozen_parameters_unchanged"],
    )
    assert_same(report["decision_checks"], checks, "gate_checks")
    if all(checks.values()) != report["raw_development_gate_passed"]:
        raise ValueError("Stored gate decision is inconsistent")
    print("PASS: all 4867 rows rescored; original failed gates reproduced", flush=True)

    seen = set()
    concept_counts: Counter[str] = Counter()
    for entry in report["development_loader_audit"]["visual_shards"]:
        payload = torch.load(checked(entry), map_location="cpu", weights_only=False)
        if payload["partition"] != "development":
            raise PermissionError("Only Development visual shards may be inspected")
        if len(payload["samples"]) != len(payload["datasets"]):
            raise ValueError("Development shard fields differ in length")
        for sample, dataset in zip(payload["samples"], payload["datasets"]):
            if sample.stage2.sample_id in seen:
                raise ValueError("Duplicate Development visual sample")
            seen.add(sample.stage2.sample_id)
            semantics = sample.stage2.semantics
            if semantics.crop or semantics.disease:
                concept_counts[dataset] += 1
        del payload
    generation = {row["sample_id"]: row for row in report["generation_predictions"]}
    resolved_path = checked(report["source_audit"]["resolved_records"])
    records = [json.loads(line) for line in resolved_path.read_text().splitlines() if line]
    if len(records) != 4683 or {row["sample_id"] for row in records} != seen:
        raise ValueError("Resolved RGB requests do not cover every cached RGB sample")
    for entry in report["source_audit"]["manifests"].values():
        manifest = json.loads(checked(entry).read_text())
        if manifest["partition"] != "development":
            raise PermissionError("A non-Development manifest was supplied")
    requests = [reference_free_request(row, generation[row["sample_id"]]) for row in records]
    references = [
        {
            key: generation[row["sample_id"]][key]
            for key in (
                "sample_id", "dataset", "task_category", "answer_mode", "reference",
                "options", "valid_letters",
            )
        }
        for row in records
    ]
    args.output_dir.mkdir(parents=True, exist_ok=False)
    requests_path = args.output_dir / "external_rgb_requests.jsonl"
    references_path = args.output_dir / "scoring_references.jsonl"
    write_jsonl(requests_path, requests)
    write_jsonl(references_path, references)
    summary = {
        "status": (
            "W35_IDENTITY_VERIFIED_RUNTIME_DRIFT_COMPARISON_PENDING" if runtime_drift
            else "W35_IDENTITY_AND_FULL_DEVELOPMENT_EVIDENCE_VERIFIED_COMPARISON_PENDING"
        ),
        "model_id": "AgriMoE",
        "internal_identity": "W35 Train-only Frozen; not fresh-parent Track B or repair v1/v2",
        "checkpoint": protocol["artifacts"]["w35_checkpoint"],
        "evaluation_protocol": {"path": str(protocol_path), "sha256": args.protocol_sha256},
        "original_result": {"path": str(report_path), "sha256": sha256_file(report_path)},
        "auditor_sha256": sha256_file(Path(__file__)),
        "scorer_sha256": sha256_file(ROOT / "agrimoe/evaluation/formal_vlm.py"),
        "implementation_hashes_verified": implementations,
        "runtime_dependencies": runtime_dependencies,
        "runtime_drift": runtime_drift,
        "runtime_matches_w35_training_registration": not runtime_drift,
        "current_runtime_model_replay_authorized": False,
        "dataset_counts": counts,
        "primary_metrics": metrics["primary"],
        "raw_gate_passed": all(checks.values()),
        "failed_gates": [key for key, value in checks.items() if not value],
        "rgb_with_original_crop_or_disease": dict(concept_counts),
        "original_result_is_label_blind_comparison": False if concept_counts else None,
        "model_loadability_evidence": (
            "Original complete frozen 4867-row run and current checkpoint identity are verified. "
            "Runtime dependency drift is reported separately and never treated as PASS. "
            "No new GPU replay in this audit."
        ),
        "w36_role": (
            "Development-only frozen-output selector; excluded from deployable-model comparison"
        ),
        "external_rgb_preparation": {
            "sample_count": len(requests),
            "requests": {
                "path": str(requests_path.resolve()), "sha256": sha256_file(requests_path),
            },
            "references": {
                "path": str(references_path.resolve()), "sha256": sha256_file(references_path),
            },
            "same_user_prompt_hash_and_token_cap_as_w35": True,
            "system_prompt": (
                "External shared system prompt; W35 retains its model-native system prompt. "
                "Not a claim of identical chat templates."
            ),
            "spectral_only_rows_excluded_from_rgb_common": 184,
            "image_decode_verified": False,
            "execution_authorized_by_this_audit": False,
        },
        "remaining_work": [
            (
                "Audit the recorded runtime drift against archived W35 source or an isolated "
                "compatibility replay; never silently rewrite the historical hashes."
            ),
            (
                "Validate label-blind W35 inference with frozen weights under a separately "
                "recorded Development protocol; do not replace the historical conditioned result."
            ),
            (
                "Resolve and decode all RGB image references, freeze external checkpoint/runtime "
                "identities, then run Development comparisons in separate transfer/native groups."
            ),
            (
                "Report RGB-common and full-modality separately; do not use W35 to stand in for "
                "equal-budget fresh-parent Track B."
            ),
            (
                "Keep W35 formal Test disabled unless a separate unused-data audit and protocol "
                "authorize it; raw gate currently fails."
            ),
        ],
        "audit_model_forwards": 0,
        "audit_parameter_updates": 0,
        "audit_test_forwards": 0,
        "new_formal_consumption_markers": 0,
    }
    (args.output_dir / "audit.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
