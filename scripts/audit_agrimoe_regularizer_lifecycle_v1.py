"""Read-only model/data audit of the sealed regularizer development contrast."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

from scripts import tune_agrimoe_regularizer_lifecycle_v1 as runner


def validate_trace(steps: list[dict[str, Any]], ids: list[str], arm: str) -> None:
    if len(steps) != 64 or len(ids) != 32:
        raise ValueError("fixed update/Train budget mismatch")
    for update, step in enumerate(steps, 1):
        expected = [ids[index % 32] for index in range((update - 1) * 8, update * 8)]
        if step["update"] != update or step["exposures"] != update * 8 or step["sample_ids"] != expected:
            raise ValueError("actual sample trace or exposure mismatch")
        for key in ("moe_loss", "language_loss", "mean_loss", "preclip_global_norm"):
            if not math.isfinite(step[key]):
                raise ValueError("nonfinite trace")
        if arm == "original" and step["moe_loss"] != 0:
            raise ValueError("original regularizer was not zero")
        if arm == "fixed" and step["moe_loss"] <= 0:
            raise ValueError("fixed regularizer was inactive")
        if not math.isclose(step["mean_loss"], step["language_loss"] + step["moe_loss"], rel_tol=2e-5, abs_tol=2e-5):
            raise ValueError("optimization objective components differ")
        for values in step["roles"].values():
            if not math.isfinite(values["update_norm"]) or values["update_norm"] <= 0:
                raise ValueError("parameter role did not update")


def audit(config_path: Path) -> dict[str, Any]:
    config = json.loads(config_path.read_text())
    runner.validate_config(config)
    out = Path(config["output_dir"])
    if (out / "exit_code.txt").read_text().strip() != "0":
        raise ValueError("run did not exit successfully")
    if json.loads((out / "registration.json").read_text()) != config:
        raise ValueError("execution registration differs")
    seal_path = out / "prediction_seal.json"
    seal = json.loads(seal_path.read_text())
    canonical = hashlib.sha256(json.dumps(config, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()).hexdigest()
    if seal.get("sealed_before_scoring") is not True or seal["config_sha256"] != canonical:
        raise ValueError("invalid joint prediction seal")
    expected_artifacts = {f"{arm}/{name}" for arm in runner.ARMS for name in ("predictions.json", "train_predictions.json", "checkpoint_final.pt", "updates.json")}
    if set(seal["artifacts"]) != expected_artifacts:
        raise ValueError("joint seal is incomplete")
    for name, digest in seal["artifacts"].items():
        if runner.sha256_file(out / name) != digest:
            raise ValueError(f"sealed artifact changed: {name}")
    train, calibration = runner._load_selection(config)
    ids = list(map(runner._sample_id, train))
    recomputed = {}
    traces = {}
    start_audits = []
    for arm in runner.ARMS:
        folder = out / arm
        traces[arm] = json.loads((folder / "updates.json").read_text())
        validate_trace(traces[arm], ids, arm)
        start = json.loads((folder / "optimizer_start_audit.json").read_text())
        if start["fresh_optimizer_state_entries"] != 0 or start["parent_sha256"] != config["inputs"]["parent"]["sha256"]:
            raise ValueError("optimizer or parent mismatch")
        start_audits.append(start)
        scores = {}
        for split, samples, raw_name, scored_name in (
            ("calibration", calibration, "predictions.json", "predictions_scored.json"),
            ("train", train, "train_predictions.json", "train_predictions_scored.json"),
        ):
            stored = json.loads((folder / scored_name).read_text())
            if (folder / scored_name).stat().st_mtime_ns < seal_path.stat().st_mtime_ns:
                raise ValueError("scoring predates joint prediction seal")
            scores[split] = runner._score_seal(folder / raw_name, samples)
            if stored != scores[split]:
                raise ValueError("stored row scores/references differ")
        groups: dict[str, list[float]] = {}
        for row in scores["calibration"]:
            groups.setdefault(row["task"], []).append(row["token_f1"])
        recomputed[arm] = {"calibration_macro_dataset_task_token_f1": sum(sum(v) / len(v) for v in groups.values()) / len(groups),
                           "final_train_micro_token_f1": sum(row["token_f1"] for row in scores["train"]) / 32,
                           "scores": scores}
    if start_audits[0] != start_audits[1]:
        raise ValueError("initial optimizer/parameter/seed/capacity contracts differ")
    paired = [{"task": a["task"], "original_f1": a["token_f1"], "fixed_f1": b["token_f1"]}
              for a, b in zip(recomputed["original"]["scores"]["calibration"], recomputed["fixed"]["scores"]["calibration"])]
    metrics = runner.paired_macro_token_f1(paired)
    train_delta = recomputed["fixed"]["final_train_micro_token_f1"] - recomputed["original"]["final_train_micro_token_f1"]
    result = json.loads((out / "result.json").read_text())
    if result["metrics"] != metrics or result["final_train_f1_drop"] != train_delta:
        raise ValueError("paired statistics differ")
    if result["continue_gate_passed"] != runner.gate(metrics, train_delta) or result["promote"] is not False:
        raise ValueError("decision differs or attempted promotion")
    for arm in runner.ARMS:
        for key in ("calibration_macro_dataset_task_token_f1", "final_train_micro_token_f1"):
            if result["arms"][arm][key] != recomputed[arm][key]:
                raise ValueError("arm metric differs")
    current = runner.protected_assets(config)
    for name in ("protected_assets_before.json", "protected_assets_after.json"):
        if json.loads((out / name).read_text()) != current:
            raise ValueError("protected assets changed")
    report = {"status": "REGULARIZER_LIFECYCLE_AUDIT_PASS", "optimizer_updates_per_arm": 64,
              "train_exposures_per_arm": 512, "actual_sample_trace_verified": True,
              "row_scores_and_paired_bootstrap_recomputed": True, "protected_assets": len(current),
              "metrics": metrics, "continue_gate_passed": result["continue_gate_passed"], "promote": False,
              "verification_model_forwards": 0,
              "scope_limits": ["Single-seed short continuation from an already MoE-aligned parent.",
                               "Previously consumed development cohort, not independent confirmation or Test.",
                               "Teacher-forced loss and gradient values are runtime attestations, not new forwards."]}
    runner._write_json(out / "completion_audit.json", report)
    paths = [config_path, Path(__file__), out / "completion_audit.json", out / "prediction_seal.json", out / "result.json", out / "registration.json"]
    paths.extend(out / name for name in seal["artifacts"])
    paths.extend(out / arm / name for arm in runner.ARMS for name in ("predictions_scored.json", "train_predictions_scored.json", "optimizer_start_audit.json"))
    runner._write_json(out / "paper_evidence_manifest.json", {"status": "EXPLORATORY_DEVELOPMENT_ONLY", "artifacts": [{"path": str(p), "sha256": runner.sha256_file(p)} for p in paths]})
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(audit(args.config), indent=2))


if __name__ == "__main__":
    main()
