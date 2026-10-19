#!/usr/bin/env python3
"""Seal two registered isolated replay receipts without rerunning archived requests."""
from __future__ import annotations
import json
from pathlib import Path
from scripts import replay_native_resident_gpu2_isolated as replay
from scripts import register_native_gpu2_continuation as registration
from scripts.prepare_w35_candidate_head_pilot import digest
from scripts.resume_native_dense_gpu4_confirmation import atomic_json


def validate_result(arm, value, expected, fingerprint):
    if (
        value.get("arm") != arm
        or value.get("config_sha256") != registration.REPLAY_CONFIG_SHA
        or value.get("n") != 5
        or value.get("exact_matches") != 5
        or value.get("frozen_weights_unchanged") is not True
        or value.get("frozen_weight_fingerprint_sha256") != fingerprint
        or value.get("reference_answers_read") is not False
        or value.get("new_confirmation_cohort_consumed") is not False
    ):
        raise ValueError("Isolated arm receipt contract differs")
    rows = value["rows"]
    if len(rows) != 5 or [r["sample_id"] for r in rows] != list(expected):
        raise ValueError("Isolated replay sample ID/order differs")
    if any(
        r["prediction"] != expected[r["sample_id"]]
        or r["archived_prediction"] != expected[r["sample_id"]]
        or r["exact_match_to_archived"] is not True
        for r in rows
    ):
        raise ValueError("Isolated replay does not match sealed archive")


def main():
    root = replay.ROOT
    path = root / registration.REPLAY_CONFIG
    config = json.loads(
        replay.checked({"path": str(path), "sha256": registration.REPLAY_CONFIG_SHA}).read_text()
    )
    frozen = replay.validate(config)
    out = root / config["output"]
    if (out / "replay_report.json").exists():
        raise FileExistsError("Replay already sealed")
    public = json.loads(replay.checked(config["public_requests"]).read_text())["records"]
    selected = [public[i] for i in replay.archived.positions(public)]
    results = {}
    for arm in ["native", "native_lora"]:
        expected_rows = json.loads(replay.checked(config["archived_predictions"][arm]).read_text())[
            "records"
        ]
        by_id = {r["sample_id"]: r["prediction"] for r in expected_rows}
        expected = {r["sample_id"]: by_id[r["sample_id"]] for r in selected}
        result = json.loads((out / f"{arm}_replay.json").read_text())
        validate_result(
            arm, result, expected, frozen["results"][arm]["frozen_weight_fingerprint_sha256"]
        )
        results[arm] = result
    report = {
        "status": "NATIVE_RESIDENT_GPU2_ISOLATED_ENGINEERING_REPLAY_COMPLETE",
        "config_sha256": registration.REPLAY_CONFIG_SHA,
        "gpu_uuid": replay.GPU2,
        "results": results,
        "passed": True,
        "reference_answers_read": False,
        "performance_metric_computed": False,
        "new_confirmation_cohort_consumed": False,
        "parameter_updates": 0,
        "original_checkpoint_precision": "bf16, no quantization",
        "execution_device": "GPU2 only",
        "isolated_model_processes": True,
        "receipt_assembler_sha256": digest(Path(__file__)),
        "arm_receipt_sha256": {a: digest(out / f"{a}_replay.json") for a in results},
    }
    atomic_json(out / "replay_report.json", report)
    print("GPU2_ISOLATED_REPLAY_SEAL_PASS_NO_NEW_FORWARDS", flush=True)


if __name__ == "__main__":
    main()
