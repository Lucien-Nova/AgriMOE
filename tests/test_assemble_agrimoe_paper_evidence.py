import importlib.util
import json
import os
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts/assemble_agrimoe_paper_evidence.py"
SPEC = importlib.util.spec_from_file_location("assemble_paper_evidence_under_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
worker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(worker)

SEED = 20261004

THRESHOLDS = {
    "macro_delta_vs_native": 0.05,
    "bootstrap95_lower": 0.0,
    "maximum_task_drop": 0.02,
    "image_control_min_drop": 0.02,
}


def report():
    arms = {}
    for name, value in [
        ("native", 0.3),
        ("adapted", 0.7),
        ("adapted_no_image", 0.4),
        ("adapted_wrong_image", 0.4),
    ]:
        arms[name] = {
            "semantic_micro": value,
            "semantic_macro": value,
            "per_task": {task: value for task in ["health", "direct", "named"]},
        }
    return {
        "metrics": {
            "arms": arms,
            "semantic_delta_vs_native": 0.4,
            "no_image_drop": 0.3,
            "wrong_image_drop": 0.3,
            "paired_bootstrap": {
                "difference": 0.4,
                "seed": SEED,
                "two_sided_p": 0.01,
                "ci95_lower": 0.2,
                "ci95_upper": 0.6,
                "repeats": 2000,
                "stratum_keys": ["public_subtype"],
            },
        }
    }


def test_partial_confirmation_cannot_be_paper_result(tmp_path, monkeypatch):
    (tmp_path / "progress.json").write_text(json.dumps({"references_read": False}))

    def forbidden_read_or_hash(path):
        pytest.fail(f"Partial confirmation must reject before reading or hashing: {path.name}")

    monkeypatch.setattr(worker, "read", forbidden_read_or_hash)
    monkeypatch.setattr(worker, "sha", forbidden_read_or_hash)
    with pytest.raises(RuntimeError, match="incomplete"):
        worker.validate_confirmation(tmp_path, {}, "sha")


def test_gates_recomputed_from_registered_thresholds():
    result = worker.registered_gates(report(), THRESHOLDS, seed=SEED)
    assert len(result) == 5 and all(result.values())
    r = report()
    r["metrics"]["paired_bootstrap"]["ci95_lower"] = -0.01
    gates = worker.registered_gates(r, THRESHOLDS, seed=SEED)
    assert gates["paired_bootstrap_low_positive"] is False


def test_metrics_effect_or_macro_inconsistency_is_rejected():
    r = report()
    r["metrics"]["no_image_drop"] = 0.9
    with pytest.raises(ValueError, match="effect differs"):
        worker.registered_gates(r, THRESHOLDS, seed=SEED)
    r = report()
    r["metrics"]["arms"]["adapted"]["per_task"]["health"] = 0.1
    with pytest.raises(ValueError, match="macro does not match"):
        worker.registered_gates(r, THRESHOLDS, seed=SEED)


def test_altered_bootstrap_contract_is_rejected():
    r = report()
    r["metrics"]["paired_bootstrap"]["repeats"] = 10
    with pytest.raises(ValueError, match="Bootstrap contract"):
        worker.registered_gates(r, THRESHOLDS, seed=SEED)


@pytest.fixture
def complete_confirmation(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    implementation = tmp_path / "implementation.py"
    implementation.write_text("# synthetic registered implementation\n")
    source = tmp_path / "source"
    source.mkdir()
    (source / "donors.json").write_text(json.dumps({"donor_ids": list(range(400))}))
    (tmp_path / "donors.json").write_bytes((source / "donors.json").read_bytes())
    registration = tmp_path / "replay_registration.json"
    registration.write_text(json.dumps({"scope": "synthetic engineering replay"}))
    replay = {
        "status": "NATIVE_BF16_STREAM_ENGINEERING_REPLAY_COMPLETE",
        "passed": True,
        "config_sha256": worker.sha(registration),
        "reference_answers_read": False,
        "new_confirmation_cohort_consumed": False,
        "parameter_updates": 0,
        "results": {
            arm: {
                "n": 5,
                "exact_matches": 5,
                "frozen_weights_unchanged": True,
                "frozen_weight_fingerprint_sha256": "a" * 64,
            }
            for arm in ("native", "native_lora")
        },
    }
    replay_path = tmp_path / "replay_report.json"
    replay_path.write_text(json.dumps(replay))
    config = {
        "seed": SEED,
        "implementation": [{"path": "implementation.py", "sha256": worker.sha(implementation)}],
        "source_output": "source",
        "source_files": {"donors.json": worker.sha(source / "donors.json")},
        "engineering_replay": {"path": "replay_report.json", "sha256": worker.sha(replay_path)},
        "engineering_replay_registration": {
            "path": str(registration),
            "sha256": worker.sha(registration),
        },
        "hardware_amendment": {"same_gpu4_only_confirmation": False},
        "gate_thresholds": THRESHOLDS,
    }
    for arm in worker.ARMS:
        payload = {
            "status": "SEALED_REFERENCE_FREE",
            "records": [{"sample_id": str(i), "prediction": "opaque"} for i in range(400)],
        }
        if arm != "native":
            payload["frozen_weight_fingerprint_sha256"] = "a" * 64
        (tmp_path / f"{arm}_predictions.json").write_text(json.dumps(payload))
    seal = {
        "status": "ALL_FOUR_ARMS_SEALED",
        "sha256": {
            f"{a}_predictions.json": worker.sha(tmp_path / f"{a}_predictions.json")
            for a in worker.ARMS
        },
    }
    (tmp_path / "prediction_seal.json").write_text(json.dumps(seal))
    (tmp_path / "scoring_started.json").write_text(json.dumps({"config_sha256": "cfg"}))
    r = report()
    r.update(
        {
            "status": "NATIVE_DENSE_GPU3_CONTINUATION_CONFIRMATION_COMPLETE",
            "config_sha256": "cfg",
            "sample_count": 400,
            "parameter_updates": 0,
            "test_forwards": 0,
            "development_forwards": 0,
            "references_read_after_four_arm_seal": True,
            "confirmation_only_not_sota": True,
            "candidate_only_not_final_model": True,
            "original_gpu4_only_confirmation_completed": False,
            "hardware_amendment": config["hardware_amendment"],
            "gates": worker.registered_gates(r, THRESHOLDS, seed=SEED),
            "passed": True,
            "next_action": "INDEPENDENT_MULTI_SEED_REPLICATION",
        }
    )
    (tmp_path / "confirmation_report.json").write_text(json.dumps(r))
    (tmp_path / "progress.json").write_text(
        json.dumps({"phase": "FINISHED", "references_read": True})
    )
    (tmp_path / "references.json").write_text("Never parse or hash this file")
    native_sha = worker.sha(tmp_path / "native_predictions.json")
    # Use explicit timestamps: filesystem write resolution must not determine the test result.
    for timestamp, name in enumerate(
        ("prediction_seal.json", "scoring_started.json", "confirmation_report.json"), start=1
    ):
        os.utime(tmp_path / name, ns=(timestamp, timestamp))
    return tmp_path, config, native_sha, r


def test_complete_four_arm_evidence_is_validated_without_raw_references(
    complete_confirmation, monkeypatch
):
    tmp_path, config, native_sha, r = complete_confirmation
    original_open = Path.open

    def reference_free_open(path, *args, **kwargs):
        assert path.name != "references.json", "Raw references must never be opened or hashed"
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", reference_free_open)
    assert worker.validate_confirmation(tmp_path, config, "cfg", native_sha=native_sha) == r
    r["gates"]["no_image_macro_drop_ge_0_02"] = False
    (tmp_path / "confirmation_report.json").write_text(json.dumps(r))
    with pytest.raises(ValueError, match="gate decision differs"):
        worker.validate_confirmation(tmp_path, config, "cfg", native_sha=native_sha)


@pytest.mark.parametrize("key", ["difference", "ci95_lower", "ci95_upper", "two_sided_p"])
@pytest.mark.parametrize("value", [float("nan"), float("inf"), -float("inf"), "0.4", True])
def test_nonfinite_or_nonnumeric_bootstrap_is_rejected(key, value):
    r = report()
    r["metrics"]["paired_bootstrap"][key] = value
    with pytest.raises(ValueError, match="bootstrap numeric"):
        worker.registered_gates(r, THRESHOLDS, seed=SEED)


@pytest.mark.parametrize(
    "key,value",
    [
        ("difference", 1.01),
        ("ci95_lower", -1.01),
        ("ci95_upper", 1.01),
        ("two_sided_p", -0.01),
        ("two_sided_p", 1.01),
    ],
)
def test_out_of_range_bootstrap_is_rejected(key, value):
    r = report()
    r["metrics"]["paired_bootstrap"][key] = value
    with pytest.raises(ValueError, match="bootstrap numeric"):
        worker.registered_gates(r, THRESHOLDS, seed=SEED)


@pytest.mark.parametrize(
    "key,value",
    [
        ("seed", SEED + 1),
        ("seed", float(SEED)),
        ("stratum_keys", ["task"]),
        ("ci95_lower", 0.8),
        ("repeats", 2000.0),
    ],
)
def test_bootstrap_registration_drift_is_rejected(key, value):
    r = report()
    r["metrics"]["paired_bootstrap"][key] = value
    with pytest.raises(ValueError, match="Bootstrap contract"):
        worker.registered_gates(r, THRESHOLDS, seed=SEED)


@pytest.mark.parametrize("key", ["semantic_delta_vs_native", "no_image_drop", "wrong_image_drop"])
def test_nan_reported_effect_is_rejected(key):
    r = report()
    r["metrics"][key] = float("nan")
    with pytest.raises(ValueError, match="effect differs"):
        worker.registered_gates(r, THRESHOLDS, seed=SEED)


@pytest.mark.parametrize(
    "name",
    [
        "implementation.py",
        "source/donors.json",
        "donors.json",
        "replay_report.json",
        "replay_registration.json",
    ],
)
def test_registered_artifact_drift_is_rejected(complete_confirmation, name):
    output, config, native_sha, _ = complete_confirmation
    with (output / name).open("a") as stream:
        stream.write("\nchanged")
    with pytest.raises(ValueError, match="Evidence artifact changed"):
        worker.validate_confirmation(output, config, "cfg", native_sha=native_sha)


def test_matching_three_arm_fingerprints_must_match_registered_replay(complete_confirmation):
    output, config, native_sha, _ = complete_confirmation
    seal = worker.read(output / "prediction_seal.json")
    for arm in worker.ARMS[1:]:
        path = output / f"{arm}_predictions.json"
        payload = worker.read(path)
        payload["frozen_weight_fingerprint_sha256"] = "b" * 64
        path.write_text(json.dumps(payload))
        seal["sha256"][path.name] = worker.sha(path)
    (output / "prediction_seal.json").write_text(json.dumps(seal))
    with pytest.raises(ValueError, match="registered native_lora replay"):
        worker.validate_confirmation(output, config, "cfg", native_sha=native_sha)


@pytest.fixture
def comparison_sources(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    registration = tmp_path / worker.EXTERNAL_CONFIG
    registration.parent.mkdir(parents=True)
    registration.write_text(json.dumps({"model_ids": ["geochat_7b"]}))
    monkeypatch.setattr(worker, "EXTERNAL_CONFIG_SHA", worker.sha(registration))
    sources = {}
    formal_shas = {}
    for seed in worker.EXPECTED_FORMAL_SHA:
        folder = tmp_path / "outputs/agrimoe_track_b_formal_test_v1" / f"seed_{seed}"
        folder.mkdir(parents=True)
        prediction = folder / "predictions.jsonl"
        prediction.write_text(json.dumps({"prediction": f"synthetic {seed}"}) + "\n")
        summary = folder / "formal_test_summary.json"
        summary.write_text(json.dumps({"sample_count": 188743}))
        formal_shas[seed] = worker.sha(prediction)
        sources[f"agrimoe_seed_{seed}"] = {
            "prediction_sha256": formal_shas[seed],
            "report_sha256": worker.sha(summary),
        }
    monkeypatch.setattr(worker, "EXPECTED_FORMAL_SHA", formal_shas)
    external = tmp_path / "outputs/external_single_run_formal_test_v1/geochat_7b"
    external.mkdir(parents=True)
    prediction = external / "predictions.jsonl"
    prediction.write_text(json.dumps({"prediction": "synthetic external"}) + "\n")
    prediction_sha = worker.sha(prediction)
    summary = external / "formal_test_summary.json"
    seal = external / "predictions_complete.json"
    for path in (summary, seal):
        path.write_text(json.dumps({"predictions_sha256": prediction_sha}))
    sources["geochat_7b"] = {
        "prediction_sha256": prediction_sha,
        "report_sha256": worker.sha(summary),
        "seal_sha256": worker.sha(seal),
    }
    return {"sources": sources}, external


def test_comparison_sources_validate_actual_artifacts(comparison_sources):
    comparison, _ = comparison_sources
    worker.validate_comparison_sources(comparison)


@pytest.mark.parametrize(
    "name", ["predictions.jsonl", "formal_test_summary.json", "predictions_complete.json",]
)
def test_external_source_artifact_drift_is_rejected(comparison_sources, name):
    comparison, external = comparison_sources
    with (external / name).open("a") as stream:
        stream.write("\nchanged")
    with pytest.raises(ValueError, match="Evidence artifact changed"):
        worker.validate_comparison_sources(comparison)


@pytest.mark.parametrize("name", ["predictions.jsonl", "formal_test_summary.json"])
def test_formal_source_artifact_drift_is_rejected(comparison_sources, name):
    comparison, external = comparison_sources
    folder = external.parents[1] / "agrimoe_track_b_formal_test_v1/seed_20260911"
    with (folder / name).open("a") as stream:
        stream.write("\nchanged")
    with pytest.raises(ValueError, match="Evidence artifact changed"):
        worker.validate_comparison_sources(comparison)


def test_self_consistent_formal_sha_rewrite_cannot_replace_registered_prediction(
    comparison_sources,
):
    comparison, external = comparison_sources
    prediction = (
        external.parents[1] / "agrimoe_track_b_formal_test_v1/seed_20260911/predictions.jsonl"
    )
    prediction.write_text("synthetic replacement\n")
    comparison["sources"]["agrimoe_seed_20260911"]["prediction_sha256"] = worker.sha(prediction)
    with pytest.raises(ValueError, match="Evidence artifact changed"):
        worker.validate_comparison_sources(comparison)


def test_external_report_seal_binding_is_checked_even_with_updated_source_sha(comparison_sources):
    comparison, external = comparison_sources
    summary = external / "formal_test_summary.json"
    summary.write_text(json.dumps({"predictions_sha256": "b" * 64}))
    comparison["sources"]["geochat_7b"]["report_sha256"] = worker.sha(summary)
    with pytest.raises(ValueError, match="binding differs"):
        worker.validate_comparison_sources(comparison)


@pytest.mark.parametrize("change", ["missing_formal", "unknown_source", "missing_seal"])
def test_comparison_source_identity_schema_is_not_relaxed(comparison_sources, change):
    comparison, _ = comparison_sources
    if change == "missing_formal":
        del comparison["sources"]["agrimoe_seed_20260911"]
    elif change == "unknown_source":
        comparison["sources"]["../references.json"] = {}
    else:
        del comparison["sources"]["geochat_7b"]["seal_sha256"]
    with pytest.raises(ValueError, match="Comparison source"):
        worker.validate_comparison_sources(comparison)


def test_confirmation_bootstrap_seed_is_bound_to_config(complete_confirmation):
    output, config, native_sha, _ = complete_confirmation
    config["seed"] += 1
    with pytest.raises(ValueError, match="Bootstrap contract"):
        worker.validate_confirmation(output, config, "cfg", native_sha=native_sha)


@pytest.mark.parametrize(
    "key,value",
    [
        ("config_sha256", "b" * 64),
        ("passed", False),
        ("reference_answers_read", True),
        ("new_confirmation_cohort_consumed", True),
    ],
)
def test_replay_internal_registration_contract_is_checked(complete_confirmation, key, value):
    output, config, native_sha, _ = complete_confirmation
    replay_path = output / "replay_report.json"
    replay = worker.read(replay_path)
    replay[key] = value
    replay_path.write_text(json.dumps(replay))
    config["engineering_replay"]["sha256"] = worker.sha(replay_path)
    with pytest.raises(ValueError, match="Registered engineering replay"):
        worker.validate_confirmation(output, config, "cfg", native_sha=native_sha)


def test_in_range_bootstrap_difference_must_match_observed_effect():
    r = report()
    r["metrics"]["paired_bootstrap"]["difference"] = 0.41
    with pytest.raises(ValueError, match="Bootstrap effect differs"):
        worker.registered_gates(r, THRESHOLDS, seed=SEED)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_valid_bootstrap_range_endpoints_are_allowed(p):
    r = report()
    r["metrics"]["paired_bootstrap"].update(
        {"ci95_lower": -1.0, "ci95_upper": 1.0, "two_sided_p": p,}
    )
    gates = worker.registered_gates(r, THRESHOLDS, seed=SEED)
    assert gates["paired_bootstrap_low_positive"] is False


def test_external_seal_binding_is_checked_with_updated_source_sha(comparison_sources):
    comparison, external = comparison_sources
    seal = external / "predictions_complete.json"
    seal.write_text(json.dumps({"predictions_sha256": "b" * 64}))
    comparison["sources"]["geochat_7b"]["seal_sha256"] = worker.sha(seal)
    with pytest.raises(ValueError, match="binding differs"):
        worker.validate_comparison_sources(comparison)


def test_source_symlink_to_references_is_rejected_before_hashing(comparison_sources, monkeypatch):
    comparison, external = comparison_sources
    prediction = external / "predictions.jsonl"
    prediction.unlink()
    reference = external / "references.json"
    reference.write_text("Synthetic forbidden reference sentinel")
    prediction.symlink_to(reference)
    original_sha = worker.sha

    def reference_free_sha(path):
        assert path != prediction and path != reference
        return original_sha(path)

    monkeypatch.setattr(worker, "sha", reference_free_sha)
    with pytest.raises(ValueError, match="Evidence artifact changed"):
        worker.validate_comparison_sources(comparison)


def test_explicit_registration_requires_path_and_sha_pair(tmp_path):
    with pytest.raises(ValueError, match="supplied together"):
        worker.assemble(tmp_path / "result", config_path=tmp_path / "config.json")
    with pytest.raises(ValueError, match="supplied together"):
        worker.assemble(tmp_path / "result", config_sha="sha")


def test_latest_comparison_is_the_completed_five_baseline_snapshot():
    assert worker.LATEST_COMPARISON.endswith(
        "agrimoe_formal_comparison_audit_20261010_v2/comparison_report.json"
    )
    assert (
        worker.LATEST_COMPARISON_SHA
        == "550e8b39c58d491f1c881608b879ad803f92defcfb089aad2010f821ba3f077c"
    )


def test_gpu2_snapshot_binds_original169_prefix(complete_confirmation):
    folder, config, native_sha, r = complete_confirmation
    config["status"] = "NATIVE_DENSE_GPU2_RESIDENT_CONTINUATION_REGISTERED"
    config["gpu_uuid"] = "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0"
    config["source_adapted_count"] = 169
    replay_path = folder / config["engineering_replay"]["path"]
    replay = json.loads(replay_path.read_text())
    replay["status"] = "NATIVE_RESIDENT_GPU2_ISOLATED_ENGINEERING_REPLAY_COMPLETE"
    replay["gpu_uuid"] = config["gpu_uuid"]
    replay_path.write_text(json.dumps(replay))
    config["engineering_replay"]["sha256"] = worker.sha(replay_path)
    records = json.loads((folder / "adapted_predictions.json").read_text())["records"]
    original = folder / "source/adapted_checkpoint.json"
    original.write_text(json.dumps({"records": records[:169]}))
    config["source_files"]["adapted_checkpoint.json"] = worker.sha(original)
    r["status"] = "NATIVE_DENSE_GPU2_RESIDENT_CONTINUATION_CONFIRMATION_COMPLETE"
    (folder / "confirmation_report.json").write_text(json.dumps(r))
    os.utime(folder / "confirmation_report.json", ns=(3, 3))
    worker.validate_confirmation(folder, config, "cfg", native_sha=native_sha)
    value = json.loads((folder / "adapted_predictions.json").read_text())
    value["records"][0]["prediction"] = "changed prefix"
    (folder / "adapted_predictions.json").write_text(json.dumps(value))
    seal = json.loads((folder / "prediction_seal.json").read_text())
    seal["sha256"]["adapted_predictions.json"] = worker.sha(folder / "adapted_predictions.json")
    (folder / "prediction_seal.json").write_text(json.dumps(seal))
    os.utime(folder / "prediction_seal.json", ns=(1, 1))
    with pytest.raises(ValueError, match="migrated adapted prefix"):
        worker.validate_confirmation(folder, config, "cfg", native_sha=native_sha)
