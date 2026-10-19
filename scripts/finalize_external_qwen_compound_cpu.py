"""CPU-only registered aggregation repair; preserve frozen predictions and scorer."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path

from scripts import external_qwen_channel_recovery as core
from scripts import run_external_qwen_channel_recovery as recovery
from scripts.external_compound_identity import for_scoring_rows

RECOVERY_PATH = (
    core.ROOT / "configs/formal_comparisons/stage2/external_qwen_channels_last_recovery_v1.json"
)
RECOVERY_SHA = "893469feb7b046fd6cbf224057a79c392f53eeabb3e317d5415480ca2b22e379"
JOB = "qwen_20260911"
FIXED = {
    "status": "EXTERNAL_QWEN_COMPOUND_AGGREGATION_REGISTERED",
    "job": JOB,
    "sample_count": core.TOTAL,
    "test_allowed": True,
    "holdout_allowed": False,
    "new_prediction_requests": 0,
    "new_model_forwards": 0,
    "parameter_updates": 0,
    "prediction_bytes_changed": 0,
    "scoring_identity": ["dataset", "split", "question_id"],
    "scorer_change": "none; sample_id replaced only in temporary scoring copies",
    "automatic_gpu_launch": False,
    "test_based_selection": False,
}


def load_registration(path: Path, digest: str) -> tuple[dict, dict, dict, dict]:
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
        raise PermissionError("Aggregation repair requires CPU-only visibility")
    config = core.read_bound({"path": str(path), "sha256": digest})
    core.require_fields(config, FIXED, "Fixed CPU aggregation repair")
    if (
        core.checked(config["recovery_lock"]).resolve() != RECOVERY_PATH
        or config["recovery_lock"]["sha256"] != RECOVERY_SHA
    ):
        raise ValueError("Only the original frozen channel recovery is permitted")
    required = {
        Path(__file__).resolve(),
        core.ROOT / "scripts/external_compound_identity.py",
        core.ROOT / "tests/test_external_compound_identity.py",
        core.ROOT / "tests/test_external_qwen_compound_finalize.py",
    }
    actual = [core.checked(entry).resolve() for entry in config["implementation"]]
    if len(actual) != len(set(actual)) or not required <= set(actual):
        raise ValueError("Complete new implementation/test binding required")
    c, source, audit = recovery.load_recovery(RECOVERY_PATH, RECOVERY_SHA)
    output = core.local_output(c["jobs"][JOB]["output"])
    if (
        core.checked(config["predictions"]).resolve() != output / "predictions.jsonl"
        or core.checked(config["execution_identity"]).resolve()
        != output / "execution_identity.json"
        or type(config["predictions_bytes"]) is not int
        or (output / "predictions.jsonl").stat().st_size != config["predictions_bytes"]
    ):
        raise ValueError("Full registered prediction/identity file differs")
    if (
        core.local_output(config["evidence_output"])
        != core.ROOT / "outputs/external_qwen_compound_finalize_20260908_v1"
    ):
        raise ValueError("Use the separate registered aggregation evidence directory")
    identity = recovery.identity_for(c, source, JOB, RECOVERY_SHA)
    if core.read_bound(config["execution_identity"]) != identity:
        raise ValueError("Original inference execution identity differs")
    return config, c, source, audit


def identity_audit(rows: list[dict], scored: list[dict], expected_count: int) -> dict:
    if len(rows) != expected_count or len(scored) != expected_count:
        raise ValueError("Only the complete source-ordered cohort can be aggregated")
    mapping = hashlib.sha256()
    seen = set()
    for position, (old, new) in enumerate(zip(rows, scored)):
        if old.keys() != new.keys() or any(old[k] != new[k] for k in old if k != "sample_id"):
            raise ValueError("Aggregation repair changed a non-identity field")
        if new["sample_id"] in seen:
            raise ValueError("Duplicate compound scoring identity")
        seen.add(new["sample_id"])
        expected = json.dumps(
            [old[k] for k in FIXED["scoring_identity"]], ensure_ascii=False, separators=(",", ":")
        )
        if new["sample_id"] != expected:
            raise ValueError("Scoring identity differs from the registered tuple encoding")
        mapping.update(
            (
                json.dumps(
                    {
                        "position": position,
                        "source_sample_id": old["sample_id"],
                        "scoring_sample_id": new["sample_id"],
                    },
                    ensure_ascii=False,
                    sort_keys=True,
                )
                + "\n"
            ).encode()
        )
    return {
        "sample_count": len(rows),
        "compound_unique_count": len(seen),
        "source_sample_id_unique_count": len({r["sample_id"] for r in rows}),
        "identity_mapping_sha256": mapping.hexdigest(),
        "source_order_preserved": True,
        "only_scoring_copy_sample_id_changed": True,
        "scorer_numeric_and_task_grouping_unchanged": True,
    }


def score_complete(scoring_rows: list[dict], scorer) -> dict:
    # Strip per-sample payload exactly as the original external runner does.
    metrics = {k: v for k, v in scorer(scoring_rows).items() if k != "per_sample"}
    metrics["by_dataset"] = {}
    for dataset in sorted({row["dataset"] for row in scoring_rows}):
        result = scorer([row for row in scoring_rows if row["dataset"] == dataset])
        metrics["by_dataset"][dataset] = {k: v for k, v in result.items() if k != "per_sample"}
    return metrics


def seal_summary(output: Path, report: dict) -> None:
    # Atomic create without replacement: an existing summary must never be silently changed.
    target = output / "formal_test_summary.json"
    temporary = output / "formal_test_summary.compound_cpu.tmp"
    if target.exists():
        raise FileExistsError("Refusing to replace an existing formal Test summary")
    try:
        with temporary.open("x") as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
    except FileExistsError:
        raise FileExistsError(
            "Partial aggregation evidence exists; inspect it before retry"
        ) from None
    # Same-directory hard link publishes the complete file and fails if target appeared.
    os.link(temporary, target)
    temporary.unlink()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--sha256", required=True)
    args = parser.parse_args()
    config, c, source, audit = load_registration(args.config, args.sha256)
    output = core.local_output(c["jobs"][JOB]["output"])
    evidence = core.local_output(config["evidence_output"])
    if evidence.exists():
        raise FileExistsError("Never overwrite prior CPU aggregation evidence")
    identity = recovery.identity_for(c, source, JOB, RECOVERY_SHA)
    from agrimoe.evaluation.formal_runner import _atomic_json
    from agrimoe.evaluation.formal_vlm import score_prediction_rows

    with (output / "execution.lock").open("a") as guard:
        fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if (output / "formal_test_summary.json").exists():
            raise FileExistsError("Existing summary is not eligible for this repair")
        recovery.verify_preflight(c, source, RECOVERY_SHA)
        recovery.verify_training(source, JOB)
        raw = core.checked(config["predictions"])
        recovery.verify_prefix_bytes(raw, c["prefix_bytes"][JOB], c["prefixes"][JOB]["sha256"])
        samples = recovery.load_samples(source, audit)
        rows = recovery.read_rows(raw, samples, core.TOTAL)
        del samples
        scoring_rows = for_scoring_rows(rows)
        identity_result = identity_audit(rows, scoring_rows, core.TOTAL)
        print(
            "Full prediction/reference integrity verified; scoring without printing Test metrics",
            flush=True,
        )
        metrics = score_complete(scoring_rows, score_prediction_rows)
        # Recheck the entire registered source/implementation closure after CPU work.
        load_registration(args.config, args.sha256)
        report = {
            "status": "EXTERNAL_TRACK_B_RETAINED_COMPLETED",
            "identity": identity,
            "model_id": recovery.MODEL_ID,
            "seed": c["jobs"][JOB]["seed"],
            "sample_count": core.TOTAL,
            "metrics": metrics,
            "predictions_sha256": config["predictions"]["sha256"],
            "policy_audit": {
                "optimizer_steps": 0,
                "parameter_updates": 0,
                "test_based_selection": False,
                "holdout_used": False,
            },
            "recovery": {
                "inherited_predictions": core.PREFIX_COUNT,
                "new_predictions_saved": core.TOTAL - core.PREFIX_COUNT,
                "internal_autoregressive_forward_calls": (
                    "not instrumented; prediction requests only"
                ),
                "source_predictions_unchanged": True,
                "only_inference_change": "Explicit channels_last for RGB-converted PIL inputs",
            },
            "aggregation_repair": {
                "config_sha256": args.sha256,
                "scoring_identity": FIXED["scoring_identity"],
                "new_prediction_requests": 0,
                "new_model_forwards": 0,
                "parameter_updates": 0,
                "prediction_bytes_changed": 0,
                **identity_result,
            },
        }
        evidence.mkdir(parents=True, exist_ok=False)
        _atomic_json(evidence / "identity_audit.json", identity_result)
        seal_summary(output, report)
        recovery.verify_completed(output, identity)
        core.checked(config["predictions"])
        _atomic_json(
            evidence / "completion.json",
            {
                "status": "COMPLETED",
                "completed_at": recovery.utc_now(),
                "config_sha256": args.sha256,
                "job": JOB,
                "sample_count": core.TOTAL,
                "formal_summary": {
                    "path": str(output / "formal_test_summary.json"),
                    "sha256": core.digest(output / "formal_test_summary.json"),
                },
                "identity_audit_sha256": core.digest(evidence / "identity_audit.json"),
                "predictions_sha256": config["predictions"]["sha256"],
                "original_completion_verifier_passed": True,
                "new_model_forwards": 0,
                "new_prediction_requests": 0,
                "parameter_updates": 0,
                "automatic_gpu_launch": False,
                "test_based_selection": False,
            },
        )
    print(f"COMPLETED CPU aggregation: {JOB}; {core.TOTAL} unchanged prediction rows", flush=True)


if __name__ == "__main__":
    main()
