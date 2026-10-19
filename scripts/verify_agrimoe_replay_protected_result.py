"""Independent CPU completion audit; reads only result-embedded Development refs.

No evaluator/runner imports, model construction, forwards, or training. Protected
formal/native artifacts are hashed as opaque bytes, never parsed for references.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
ARMS = ("control_original_mix", "expanded_balanced_mix")
PREFIX = "configs/development/agrimoe_replay_protected_"
SCIENCE = PREFIX + "pilot_20261012_v1.json"
AMENDMENT = PREFIX + "objective_amendment_20261012_v1.json"
SEAL = PREFIX + "execution_seal_20261012_v1.json"
RESUME = PREFIX + "evaluation_resume_20261012_v1.json"
RESUME_STATUS = "outputs/agrimoe_replay_protected_contract_20261012_v1/evaluation_resume_status.json"
RESUME_V2 = PREFIX + "evaluation_resume_20261012_v2.json"
RESUME_STATUS_V2 = "outputs/agrimoe_replay_protected_contract_20261012_v1/evaluation_resume_status_v2.json"
RESULT = "outputs/agrimoe_replay_protected_development_20261012_v1/result.json"
COHORT_SHA = "c33eece9699da4f48432c26169d2b760970afd79534c55c7b7a472ad0f715921"
PARENT_PARAMETERS_SHA = "40426f8d8a137feef74c5e17571e2fd612de38efb36baac721c634f9725d19f2"


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def read_json(path: Path) -> Any:
    require(path.is_file(), f"NOT_COMPLETE: missing {path}")
    return json.loads(path.read_text())


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def checked(root: Path, spec: dict[str, Any]) -> Path:
    path = (root / spec["path"]).resolve()
    require(path.is_relative_to(root.resolve()) and path.is_file(), f"missing/unsafe artifact: {path}")
    require(sha256(path) == spec["sha256"], f"SHA drift: {spec['path']}")
    return path


def equal(actual: Any, expected: Any, label: str) -> None:
    if isinstance(expected, dict):
        require(isinstance(actual, dict) and actual.keys() == expected.keys(), f"{label}: schema drift")
        for key, value in expected.items():
            equal(actual[key], value, f"{label}.{key}")
    elif isinstance(expected, float):
        require(isinstance(actual, (int, float)) and math.isfinite(actual)
                and math.isclose(actual, expected, rel_tol=0, abs_tol=1e-12), f"{label}: numeric drift")
    else:
        require(actual == expected, f"{label}: drift")


def validate_scores(rows: Any) -> list[dict[str, Any]]:
    require(isinstance(rows, list) and bool(rows), "empty/missing score rows")
    ids = []
    for row in rows:
        require(all(isinstance(row.get(k), str) and row[k] for k in
                    ("sample_id", "dataset", "task_category", "answer_mode")), "score identity missing")
        value = row.get("token_f1")
        require(isinstance(value, (int, float)) and math.isfinite(value) and 0 <= value <= 1,
                "invalid token_f1")
        ids.append(row["sample_id"])
    require(len(set(ids)) == len(ids), "duplicate score IDs")
    return rows


def score_rows(condition: dict[str, Any], root: Path = ROOT) -> tuple[list[dict[str, Any]], str]:
    predictions = condition.get("predictions")
    if predictions:
        if all("token_f1" in row for row in predictions):
            return validate_scores(predictions), "predictions.scored"
        require(all("prediction" in row and "reference" in row for row in predictions),
                "raw Development predictions missing prediction/reference")
        # Load only the pure scorer module, bypassing evaluation package imports.
        spec = importlib.util.spec_from_file_location("_completion_pure_scorer", root / "agrimoe/evaluation/formal_vlm.py")
        require(spec is not None and spec.loader is not None, "pure scorer unavailable")
        scorer = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = scorer
        spec.loader.exec_module(scorer)
        rows = validate_scores(scorer.score_prediction_rows(predictions)["per_sample"])
        return rows, "raw Development predictions -> canonical score_prediction_rows.per_sample"
    metrics = condition.get("metrics", {})
    rows = metrics.get("per_sample") or metrics.get("overall", {}).get("per_sample")
    return validate_scores(rows), "metrics.per_sample"


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def groups(keys: tuple[str, ...]) -> dict[str, float]:
        buckets = defaultdict(list)
        for row in rows:
            buckets["::".join(row[key] for key in keys)].append(float(row["token_f1"]))
        return {key: sum(values) / len(values) for key, values in sorted(buckets.items())}
    tasks = groups(("dataset", "task_category"))
    return {"macro_dataset_task_token_f1": sum(tasks.values()) / len(tasks),
            "dataset_task": tasks, "dataset": groups(("dataset",)), "answer_mode": groups(("answer_mode",))}


def independent_bootstrap(candidate: list[dict[str, Any]], baseline: list[dict[str, Any]]) -> dict[str, Any]:
    validate_scores(candidate)
    validate_scores(baseline)
    left = {row["sample_id"]: row for row in baseline}
    require(set(left) == {row["sample_id"] for row in candidate}, "paired IDs differ")
    strata = defaultdict(list)
    # Preserve candidate insertion order, including within-stratum order: this
    # determines the RNG draw mapping in the registered common algorithm.
    for row in candidate:
        other = left[row["sample_id"]]
        require(all(row[k] == other[k] for k in ("dataset", "task_category", "answer_mode")),
                "paired stratum/mode identity drift")
        strata[(row["dataset"], row["task_category"])].append(float(row["token_f1"]) - float(other["token_f1"]))
    arrays = [np.asarray(values, dtype=np.float64) for values in strata.values()]
    rng = np.random.default_rng(20261013)
    draws = np.empty(2000, dtype=np.float64)
    for repeat in range(2000):
        draws[repeat] = np.mean([np.mean(values[rng.integers(0, len(values), size=len(values))]) for values in arrays])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    p = min(1.0, 2 * min((np.count_nonzero(draws <= 0) + 1) / 2001,
                        (np.count_nonzero(draws >= 0) + 1) / 2001))
    return {"difference": float(np.mean([np.mean(a) for a in arrays])), "ci95_lower": float(lo),
            "ci95_upper": float(hi), "two_sided_p": float(p), "repeats": 2000, "seed": 20261013,
            "stratum_keys": ["dataset", "task_category"]}


def independent_comparison(rows: dict[str, list[dict[str, Any]]], acceptance: dict[str, Any]) -> dict[str, Any]:
    left, right = [summary(rows[arm]) for arm in ARMS]
    bootstrap = independent_bootstrap(rows[ARMS[1]], rows[ARMS[0]])
    gain = right["macro_dataset_task_token_f1"] - left["macro_dataset_task_token_f1"]
    deltas = {}
    for key in ("dataset", "answer_mode"):
        require(left[key].keys() == right[key].keys(), f"paired {key} groups differ")
        deltas[key] = {name: right[key][name] - value for name, value in left[key].items()}
    require(all(name in deltas["dataset"] for name in ("CDDM", "PlantExpertVQA")), "protected dataset coverage missing")
    checks = {
        "minimum_gain": gain >= acceptance["minimum_gain_vs_control"] - 1e-12,
        "ci_lower_positive": bootstrap["ci95_lower"] > acceptance["paired_bootstrap_ci_lower_must_exceed"],
        "cddm_plant_no_large_drop": all(deltas["dataset"][name] >= -acceptance["maximum_cddm_or_plantexpert_drop"] - 1e-12 for name in ("CDDM", "PlantExpertVQA")),
        "each_mode_no_large_drop": all(v >= -acceptance["maximum_answer_mode_drop"] - 1e-12 for v in deltas["answer_mode"].values()),
    }
    return {"primary": "macro_dataset_task_token_f1_all_answer_modes", "gain": gain,
            "bootstrap": bootstrap, "deltas": deltas, "checks": checks, "passed": all(checks.values())}


def validate_updates(histories: list[list[dict[str, Any]]], arm: str) -> str:
    require(len(histories) == 2 and all(len(h) == 64 for h in histories), f"{arm}: expected 64 updates on both ranks")
    for update, pair in enumerate(zip(*histories), 1):
        for rank, row in enumerate(pair):
            require(row["arm"] == arm and row["rank"] == rank and row["update"] == update
                    and row["global_exposures"] == update * 128, f"{arm}: update/exposure budget drift")
            require(math.isfinite(row["mean_loss"]) and math.isfinite(row["preclip_global_norm"]), "nonfinite loss/gradient")
            require(row["max_grad_norm"] == 1.0 and row["clip_applied_after_ddp_sync"] is True
                    and row["ddp_sync_micro"] == 32 and row["no_sync_microbatches"] == 31, "DDP/clip drift")
            for key in ("synchronized_parameter_sha256", "synchronized_preclip_gradient_sha256"):
                require(isinstance(row[key], str) and len(row[key]) == 64
                        and all(c in '0123456789abcdef' for c in row[key]), f"invalid {key}")
            audits = row["rank_step_audits"]
            require([a["rank"] for a in audits] == [0, 1], "rank step audit missing")
            for key in ("preclip_global_norm", "clipped", "roles"):
                equal(audits[0][key], audits[1][key], f"rank step {key}")
                equal(row[key], audits[rank][key], f"local step {key}")
        for key in ("mean_loss", "preclip_global_norm", "roles", "clipped",
                    "synchronized_parameter_sha256", "synchronized_preclip_gradient_sha256"):
            equal(pair[0][key], pair[1][key], f"{arm} step {update} {key}")
    return histories[0][-1]["synchronized_parameter_sha256"]


def validate_resume_eligibility(pipeline: dict[str, Any], resume: dict[str, Any], seal_sha: str) -> None:
    """Accept only the recorded pre-evaluation CLI binding failure, never training failure."""
    require(pipeline.get("status") == "FAILED_NO_RETRY", "original pipeline is not an immutable failed record")
    stages = pipeline.get("stages", [])
    require(len(stages) >= 4 and [stage.get("name") for stage in stages[:4]] ==
            ["resource_and_parent_validate", "communication", "training", "checkpoint_binding"],
            "original pipeline stage order drift")
    require(all(stages[index].get("returncode") == 0 for index in range(3)),
            "training/validation stage failed; resume forbidden")
    binding = stages[3]
    require(binding.get("returncode") != 0 and "--checkpoint" not in binding.get("command", []),
            "resume is only allowed for the missing-checkpoint-arguments binding failure")
    require(pipeline.get("seal_sha256") == seal_sha, "original pipeline seal SHA drift")
    require(pipeline.get("automatic_retries") == 0 and pipeline.get("formal_test_forwards") == 0
            and pipeline.get("plantdoc_confirmation_forwards") == 0, "original pipeline boundary drift")
    require(resume.get("status") == "EVALUATION_ONLY_RESUME_REGISTERED"
            and resume.get("additional_training_updates") == 0
            and resume.get("additional_training_exposures") == 0
            and resume.get("gates_changed") is False and resume.get("cohort_changed") is False
            and resume.get("evaluator_changed") is False, "resume changes/training drift")
    require(resume.get("original_seal", {}).get("sha256") == seal_sha, "resume seal binding drift")


def validate_v2_recovery(v1_status: dict[str, Any], v2: dict[str, Any], v2_status: dict[str, Any],
                         *, v1_status_sha: str, seal_sha: str, failure_log: str) -> None:
    """Allow only the recorded scorer-wrapper NameError recovery, never new training."""
    require(v1_status.get("status") == "FAILED_NO_RETRY", "v1 resume is not an immutable failed record")
    require("NameError: name 'balanced' is not defined" in failure_log
            and "balanced.token_summary" in failure_log,
            "v1 failure is not the sealed balanced scorer NameError")
    require(v2.get("status") == "EVALUATION_ONLY_RECOVERY_V2_REGISTERED"
            and v2.get("additional_training_updates") == 0
            and v2.get("additional_training_exposures") == 0
            and v2.get("gates_changed") is False and v2.get("cohort_changed") is False
            and v2.get("evaluator_changed") is False, "v2 resume changes/training drift")
    require(v2.get("original_seal", {}).get("sha256") == seal_sha, "v2 seal binding drift")
    prior_sha = v2.get("prior_resume_status", {}).get("sha256")
    require(prior_sha == v1_status_sha, "v2 does not bind v1 failure status")
    wrapper = v2.get("wrapper") or v2.get("recovery_wrapper")
    require(isinstance(wrapper, dict) and wrapper.get("path", "").endswith(
        "evaluate_agrimoe_replay_protected_dev_recovery_v2.py"), "v2 wrapper identity drift")
    require(v2_status.get("status") == "COMPLETE", "evaluation-only v2 NOT_COMPLETE")
    require(v2_status.get("additional_training_updates") == 0
            and v2_status.get("additional_training_exposures") == 0
            and v2_status.get("formal_test_forwards") == 0
            and v2_status.get("plantdoc_confirmation_forwards") == 0
            and v2_status.get("protected_artifacts_unchanged") is True
            and v2_status.get("returncode") == 0, "v2 evaluation boundary drift")



def validate_preserved_control(snapshot: dict[str, Any], final_rows: list[dict[str, Any]]) -> None:
    raw_rows = snapshot.get("rows")
    require(isinstance(raw_rows, dict) and snapshot.get("next_sequence_index") == 104,
            "preserved control snapshot schema drift")
    values = list(raw_rows.values())
    require(len(values) == 104 and all(isinstance(row, dict) and isinstance(row.get("sample_id"), str)
                                       for row in values),
            "preserved control snapshot rows missing sample IDs")
    sample_ids = [row["sample_id"] for row in values]
    require(len(set(sample_ids)) == 104, "duplicate preserved control sample IDs")
    final_ids = [row.get("sample_id") for row in final_rows]
    require(len(final_rows) == 104 and all(isinstance(value, str) for value in final_ids)
            and len(set(final_ids)) == 104, "duplicate final control sample IDs")
    require({row["sample_id"]: row for row in values} == {row["sample_id"]: row for row in final_rows},
            "preserved 104 control predictions differ from final result")


def tensor_fingerprint(tensors: dict[str, Any], names: list[str]) -> str:
    import torch
    require(bool(names) and len(names) == len(set(names)) and set(names) <= tensors.keys(), "checkpoint trainable names drift")
    digest = hashlib.sha256()
    for name in sorted(names):
        tensor = tensors[name].detach().cpu().contiguous()
        require(bool(torch.isfinite(tensor).all()), f"nonfinite checkpoint tensor: {name}")
        digest.update(name.encode())
        digest.update(tensor.reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()


def validate_optimizer(audit: dict[str, Any], arm: str, science: dict[str, Any], amendment_sha: str) -> list[str]:
    require(audit["moment_entries_at_start"] == 0, "optimizer moments restored")
    require(audit["parent_sha256"] == science["parent"]["checkpoint"]["sha256"], "parent identity drift")
    require(audit["synchronized_parent_parameter_sha256"] == PARENT_PARAMETERS_SHA, "common parent parameter drift")
    masked = 0 if arm == ARMS[0] else 4096
    require(audit["task_ids_masked"] == masked and audit["fullscale_task_ids_masked"] == masked, "new task mask drift")
    require(audit["auxiliary_weight"] == 0.0 and audit["training_amendment_sha256"] == amendment_sha,
            "auxiliary/amendment drift")
    require(audit["task_id_policy"] == "formal_old_preserved_all_fullscale_new_missing_no_alias", "task policy drift")
    equal(audit["learning_rates"], science["training"]["learning_rates"], "learning rates")
    require(set(audit["trainable_roles"]) == {"bridge", "lora", "moe"}, "trainable roles drift")
    return [name for names in audit["trainable_roles"].values() for name in names]


def audit_completion(root: Path = ROOT) -> dict[str, Any]:
    # First check: never inspect caches/checkpoints or start any work if absent.
    result_path = root / RESULT
    result = read_json(result_path)
    require(result.get("status") == "REPLAY_PROTECTED_DEVELOPMENT_COMPLETE", "result NOT_COMPLETE")
    science, amendment, seal = [read_json(root / path) for path in (SCIENCE, AMENDMENT, SEAL)]
    science_sha, amendment_sha, seal_sha = [sha256(root / path) for path in (SCIENCE, AMENDMENT, SEAL)]
    require(seal["status"] == "REPLAY_PROTECTED_EXECUTION_SEALED", "execution not sealed")
    require(seal["science_config"] == SCIENCE and seal["training_amendment"] == AMENDMENT
            and seal["result_path"] == RESULT, "seal path drift")
    for spec in seal["artifacts"] + seal["protected_artifacts"]:
        checked(root, spec)
    require(science["seed"] == 20261012 and tuple(science["arms"]) == ARMS, "science arms/seed drift")
    for key, expected in {"updates_per_arm": 64, "global_train_exposures_per_arm": 8192,
                          "world_size": 2, "per_rank_micro_batch": 2, "gradient_accumulation": 32,
                          "global_effective_batch": 128}.items():
        require(science["training"][key] == expected, f"science budget drift: {key}")
    require(science["budget"]["maximum_accepted_updates_total"] == 128
            and science["budget"]["maximum_accepted_exposures_total"] == 16384, "total budget drift")
    require(science["parent"]["optimizer_policy"] == "fresh_adamw_no_moment_restore", "optimizer policy drift")
    require(amendment["config_sha256"] == science_sha and amendment["auxiliary_weight"] == 0.0
            and amendment["applies_to_both_arms"] is True, "objective amendment drift")
    registration_path = root / seal["evaluation_config"]
    registration = read_json(registration_path)
    require(result["registration_sha256"] == sha256(registration_path), "checkpoint binding SHA drift")
    checked(root, registration["science_config"])
    checked(root, registration["objective_amendment"])
    equal(result["objective_amendment"], registration["objective_amendment"], "result amendment")
    pipeline = read_json(root / seal["pipeline_dir"] / "status.json")
    resume = read_json(root / RESUME)
    validate_resume_eligibility(pipeline, resume, seal_sha)
    resume_status = read_json(root / RESUME_STATUS)
    resume_status_sha = sha256(root / RESUME_STATUS)
    resume_v2 = read_json(root / RESUME_V2)
    resume_status_v2 = read_json(root / RESUME_STATUS_V2)
    validate_v2_recovery(resume_status, resume_v2, resume_status_v2,
                         v1_status_sha=resume_status_sha, seal_sha=seal_sha,
                         failure_log=(root / RESUME_STATUS).with_name("evaluation_resume.log").read_text())
    for key in ("original_pipeline_status", "original_seal", "prior_resume_registration", "prior_resume_status", "wrapper"):
        checked(root, resume_v2[key])
    checked(root, resume["original_pipeline_status"])
    require(resume_status["resume_registration_sha256"] == sha256(root / RESUME)
            and resume_status["registration_sha256"] == sha256(registration_path), "v1 resume binding drift")
    for arm in ARMS:
        for recovery in (resume, resume_v2):
            require(recovery["checkpoints"][arm]["sha256"] == registration["checkpoints"][arm]["sha256"],
                    "resume checkpoint identity drift")
    require(resume_status_v2.get("registration_sha256") == sha256(registration_path)
            and resume_status_v2.get("result_sha256") == sha256(result_path)
            and resume_status_v2.get("resume_registration_sha256") == sha256(root / RESUME_V2)
            and resume_status_v2.get("source_control_progress_sha256"),
            "v2 evaluation SHA identity drift")
    source_spec = resume_v2.get("preserved_control_progress")
    require(isinstance(source_spec, dict), "v2 control progress snapshot binding missing")
    source_path = checked(root, source_spec)
    require(resume_status_v2["source_control_progress_sha256"] == sha256(source_path)
            == resume_v2["source_control_progress_sha256"],
            "control progress snapshot SHA drift")
    require(pipeline["automatic_retries"] == 0 and pipeline["formal_test_forwards"] == 0
            and pipeline["plantdoc_confirmation_forwards"] == 0, "pipeline boundary drift")
    run = root / science["outputs"]["run_dir"]
    complete = read_json(run / "training_complete.json")
    require(complete["status"] == "TWO_ARMS_TRAIN_COMPLETE_AWAITING_DEVELOPMENT"
            and complete["config_sha256"] == science_sha and complete["formal_test_forwards"] == 0, "training NOT_COMPLETE")
    selection = result["audit"]["selection"]
    ids = selection["ordered_sample_ids"]
    require(selection["partition"] == "development" and result["sample_count"] == 104
            and len(ids) == len(set(ids)) == 104
            and hashlib.sha256("\n".join(ids).encode()).hexdigest() == COHORT_SHA
            and selection["ordered_ids_sha256"] == COHORT_SHA, "fixed Development cohort drift")
    rows, sources, checkpoints = {}, {}, {}
    import torch
    parent = torch.load(checked(root, science["parent"]["checkpoint"]), map_location="cpu", weights_only=True)
    for arm in ARMS:
        folder = run / arm
        optimizer = read_json(folder / "optimizer_start_audit.json")
        names = validate_optimizer(optimizer, arm, science, amendment_sha)
        require(tensor_fingerprint(parent["trainable_model"], names) == PARENT_PARAMETERS_SHA, "parent tensor identity drift")
        last_sha = validate_updates([read_json(folder / f"rank_{r}_updates.json") for r in (0, 1)], arm)
        budget = read_json(folder / "summary.json")
        require(budget["status"] == "TRAIN_COMPLETE_AWAITING_DEVELOPMENT" and budget["updates"] == 64
                and budget["global_exposures"] == 8192 and budget["formal_test_forwards"] == 0, f"{arm}: summary budget drift")
        binding = registration["checkpoints"][arm]
        path = checked(root, binding)
        require(path == (folder / "checkpoint_pilot.pt").resolve(), "checkpoint path drift")
        payload = torch.load(path, map_location="cpu", weights_only=True)
        require(payload["arm"] == arm and payload["seed"] == 20261012 and payload["pilot_updates"] == 64
                and payload["config_sha256"] == science_sha and payload["training_amendment_sha256"] == amendment_sha
                and payload["auxiliary_weight"] == 0.0, "checkpoint science/amendment identity drift")
        require(binding["arm"] == arm and binding["science_sha256"] == science_sha
                and binding["training_amendment_sha256"] == amendment_sha
                and binding["seed"] == 20261012 and binding["updates"] == 64, "checkpoint binding drift")
        require(tensor_fingerprint(payload["trainable_model"], names) == last_sha, "checkpoint final parameter hash drift")
        checkpoints[arm] = {"sha256": binding["sha256"], "final_parameter_sha256": last_sha}
        del payload
        rows[arm], sources[arm] = score_rows(result["conditions"][arm], root)
        require([r["sample_id"] for r in rows[arm]] == ids, "prediction cohort/order drift")
        equal(result["conditions"][arm]["primary"], summary(rows[arm]), f"{arm} primary")
    snapshot = torch.load(source_path, map_location="cpu", weights_only=False)
    validate_preserved_control(snapshot, result["conditions"][ARMS[0]]["predictions"])
    progress = result["conditions"][ARMS[0]]["progress"]
    require(progress["sample_count"] == 104 and progress["resume_count"] >= 1
            and progress["sha256"] == source_spec["sha256"], "control progress reuse drift")
    checked(root, {"path": progress["path"], "sha256": source_spec["sha256"]})
    comparison = independent_comparison(rows, science["acceptance"])
    equal(result["comparison"], comparison, "comparison")
    acceptance = {"pass": comparison["passed"], "STOP_ON_FAIL": not comparison["passed"],
                  "checks": comparison["checks"], "automatic_extra_training": False}
    equal(result["acceptance_result"], acceptance, "acceptance_result")
    require(result["pass"] == comparison["passed"] and result["STOP_ON_FAIL"] == (not comparison["passed"])
            and resume_status_v2.get("gate_passed") == comparison["passed"], "gate drift")
    return {"status": "COMPLETE", "result_sha256": sha256(result_path), "science_sha256": science_sha,
            "objective_amendment_sha256": amendment_sha, "execution_seal_sha256": seal_sha,
            "checkpoint_binding_sha256": sha256(registration_path), "checkpoints": checkpoints,
            "evaluation_resume_v2_sha256": sha256(root / RESUME_V2),
            "preserved_control_predictions_match": True,
            "source_control_progress_sha256": sha256(source_path),
            "cohort_count": 104, "ordered_ids_sha256": COHORT_SHA, "score_sources": sources,
            "independent_comparison": comparison, "protected_artifacts_unchanged": True,
            "sealed_artifacts_unchanged": True, "device": "cpu", "model_forwards": 0,
            "references": "result-embedded Development only; protected artifacts hashed without parsing",
            "caveat": "Reused Development screening; not independent confirmation or formal Test/SOTA evidence. May be reported as Development ablation evidence."}


def freeze_audit(path: Path, value: dict[str, Any]) -> None:
    content = (json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n").encode()
    try:
        with path.open("xb") as stream:
            stream.write(content)
    except FileExistsError:
        require(read_json(path) == value, f"refusing to overwrite different completion audit: {path}")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    try:
        audit = audit_completion()
        path = ROOT / RESULT
        freeze_audit(path.with_name("completion_audit.json"), audit)
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
        print(json.dumps({"status": "NOT_COMPLETE", "error": str(error)}, ensure_ascii=False), file=sys.stderr)
        return 1
    print(json.dumps({"status": "COMPLETE", "audit": str(path.with_name("completion_audit.json")),
                      "gate_passed": audit["independent_comparison"]["passed"]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
