import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location(
    "verify_replay", Path(__file__).parents[1] / "scripts/verify_agrimoe_replay_protected_result.py"
)
assert SPEC and SPEC.loader
verify = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(verify)


def row(sample_id, dataset="CDDM", task="health", mode="generation", score=None):
    value = 0.5 if score is None else score
    return {"sample_id": sample_id, "dataset": dataset, "task_category": task,
            "answer_mode": mode, "token_f1": value}


def test_summary_is_all_mode_dataset_task_macro():
    rows = [row("a", score=0.2), row("b", score=0.8), row("c", task="yield", mode="choice", score=0.4)]
    result = verify.summary(rows)
    assert result["macro_dataset_task_token_f1"] == pytest.approx(0.45)
    assert set(result["dataset_task"]) == {"CDDM::health", "CDDM::yield"}


def test_independent_bootstrap_rejects_alignment_or_budget_like_duplicates():
    baseline = [row("a", score=0.2), row("b", score=0.2)]
    candidate = [row("b", score=0.4), row("c", score=0.4)]
    with pytest.raises(ValueError, match="paired IDs differ"):
        verify.independent_bootstrap(candidate, baseline)
    with pytest.raises(ValueError, match="duplicate score IDs"):
        verify.validate_scores([row("a"), row("a")])


def test_bootstrap_is_seeded_and_stratified_by_dataset_task():
    baseline = [row("a", dataset="CDDM", task="x", score=0.0), row("b", dataset="CDDM", task="x", score=0.0),
                row("c", dataset="PlantExpertVQA", task="y", score=0.0)]
    candidate = [row("a", dataset="CDDM", task="x", score=0.2), row("b", dataset="CDDM", task="x", score=0.4),
                row("c", dataset="PlantExpertVQA", task="y", score=0.6)]
    result = verify.independent_bootstrap(candidate, baseline)
    assert result["difference"] == pytest.approx((0.3 + 0.6) / 2)
    assert result["repeats"] == 2000 and result["seed"] == 20261013
    assert result["stratum_keys"] == ["dataset", "task_category"]


def test_raw_prediction_rows_are_scored_without_forward(monkeypatch):
    rows = [{"sample_id": "a", "dataset": "CDDM", "task_category": "health", "answer_mode": "generation",
             "prediction": "healthy crop", "reference": "healthy crop", "options": [], "valid_letters": []}]
    monkeypatch.setattr(verify, "ROOT", Path(__file__).parents[1])
    scored, source = verify.score_rows({"predictions": rows})
    assert source.startswith("raw Development predictions")
    assert scored[0]["token_f1"] == pytest.approx(1.0)


def test_checkpoint_final_hash_and_optimizer_contract_drift():
    science = {"parent": {"checkpoint": {"sha256": "parent"}}, "training": {"learning_rates": {"bridge": 1e-5, "lora": 1e-5, "moe": 1e-4}}}
    audit = {"moment_entries_at_start": 1, "parent_sha256": "parent",
             "synchronized_parent_parameter_sha256": verify.PARENT_PARAMETERS_SHA,
             "task_ids_masked": 0, "fullscale_task_ids_masked": 0, "auxiliary_weight": 0.0,
             "training_amendment_sha256": "amend", "task_id_policy": "formal_old_preserved_all_fullscale_new_missing_no_alias",
             "learning_rates": science["training"]["learning_rates"],
             "trainable_roles": {"bridge": [], "lora": [], "moe": []}}
    with pytest.raises(ValueError, match="moments"):
        verify.validate_optimizer(audit, verify.ARMS[0], science, "amend")


def _step(rank, update, parameter_hash="a" * 64, gradient_hash="b" * 64):
    audit = {"rank": rank, "input_visual_tokens": 1, "elapsed_seconds": 1.0,
             "preclip_global_norm": 1.0, "clipped": False, "roles": {"x": {"n": 1}}}
    return {"arm": verify.ARMS[0], "update": update, "global_exposures": update * 128,
            "rank": rank, "mean_loss": 1.0, "preclip_global_norm": 1.0,
            "max_grad_norm": 1.0, "clipped": False, "clip_applied_after_ddp_sync": True,
            "ddp_sync_micro": 32, "no_sync_microbatches": 31,
            "synchronized_parameter_sha256": parameter_hash,
            "synchronized_preclip_gradient_sha256": gradient_hash,
            "rank_step_audits": [dict(audit, rank=0), dict(audit, rank=1)],
            "roles": {"x": {"n": 1}}}


def test_update_budget_and_per_step_hash_drift_are_rejected():
    histories = [[_step(rank, update) for update in range(1, 65)] for rank in (0, 1)]
    assert verify.validate_updates(histories, verify.ARMS[0]) == "a" * 64
    histories[1][10]["synchronized_preclip_gradient_sha256"] = "c" * 64
    with pytest.raises(ValueError, match="synchronized_preclip_gradient_sha256"):
        verify.validate_updates(histories, verify.ARMS[0])
    histories = [[_step(rank, update) for update in range(1, 64)] for rank in (0, 1)]
    with pytest.raises(ValueError, match="64 updates"):
        verify.validate_updates(histories, verify.ARMS[0])


def test_known_binding_failure_is_resumable_but_training_failure_is_not():
    seal = "seal-sha"
    resume = {"status": "EVALUATION_ONLY_RESUME_REGISTERED",
              "additional_training_updates": 0, "additional_training_exposures": 0,
              "gates_changed": False, "cohort_changed": False, "evaluator_changed": False,
              "original_seal": {"sha256": seal}}
    stages = [{"name": name, "returncode": 0, "command": []} for name in
              ("resource_and_parent_validate", "communication", "training")]
    stages.append({"name": "checkpoint_binding", "returncode": 1, "command": ["--evaluation-config"]})
    pipeline = {"status": "FAILED_NO_RETRY", "stages": stages, "seal_sha256": seal,
                "automatic_retries": 0, "formal_test_forwards": 0, "plantdoc_confirmation_forwards": 0}
    verify.validate_resume_eligibility(pipeline, resume, seal)
    stages[2]["returncode"] = 1
    with pytest.raises(ValueError, match="training/validation stage failed"):
        verify.validate_resume_eligibility(pipeline, resume, seal)


def test_v2_recovery_accepts_only_balanced_scorer_nameerror():
    v1 = {"status": "FAILED_NO_RETRY", "error": "NameError: name 'balanced' is not defined; balanced.token_summary"}
    v2 = {"status": "EVALUATION_ONLY_RECOVERY_V2_REGISTERED", "additional_training_updates": 0,
          "additional_training_exposures": 0, "gates_changed": False, "cohort_changed": False,
          "evaluator_changed": False, "original_seal": {"sha256": "seal"},
          "prior_resume_status": {"sha256": "v1sha"},
          "wrapper": {"path": "scripts/evaluate_agrimoe_replay_protected_dev_recovery_v2.py"}}
    status = {"status": "COMPLETE", "additional_training_updates": 0,
              "additional_training_exposures": 0, "formal_test_forwards": 0,
              "plantdoc_confirmation_forwards": 0, "protected_artifacts_unchanged": True,
              "returncode": 0, "v1_status_sha256": "v1sha"}
    log = "balanced.token_summary\nNameError: name 'balanced' is not defined"
    verify.validate_v2_recovery(v1, v2, status, v1_status_sha="v1sha", seal_sha="seal", failure_log=log)
    log = "NameError in unrelated training code"
    with pytest.raises(ValueError, match="balanced scorer"):
        verify.validate_v2_recovery(v1, v2, status, v1_status_sha="v1sha", seal_sha="seal", failure_log=log)


def test_preserved_control_matches_all_prediction_fields_and_rejects_drift():
    rows = [{"sample_id": str(i), "prediction": "healthy", "reference": "healthy"} for i in range(104)]
    snapshot = {"next_sequence_index": 104, "rows": {str(i): dict(r) for i, r in enumerate(rows)}}
    verify.validate_preserved_control(snapshot, rows)
    rows[0]["prediction"] = "changed"
    with pytest.raises(ValueError, match="preserved 104 control predictions differ"):
        verify.validate_preserved_control(snapshot, rows)


def test_preserved_control_rejects_duplicate_snapshot_sample_ids():
    rows = [{"sample_id": str(i), "prediction": "x"} for i in range(104)]
    rows[-1]["sample_id"] = rows[0]["sample_id"]
    with pytest.raises(ValueError, match="duplicate preserved control sample IDs"):
        verify.validate_preserved_control({"next_sequence_index": 104, "rows": {str(i): dict(r) for i, r in enumerate(rows)}}, rows)
