import hashlib
import json
from pathlib import Path

import pytest

from scripts import resume_native_dense_gpu3_confirmation as worker


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


@pytest.fixture
def registration(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "ROOT", tmp_path)
    monkeypatch.setattr(worker.core, "ROOT", tmp_path)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", worker.GPU3)
    parent = {
        "status": "NATIVE_DENSE_GPU4_CONFIRMATION_REGISTERED",
        "test_allowed": False,
        "gpu_uuid": worker.core.original.GPU4,
        "output": "source",
        "seed": 42,
        "shared_gpu_allowed": True,
        "loader_policy": "original GPU4",
        "implementation": [],
        "memory_fraction": 0.4,
        "minimum_free_mib": 30000,
        "gate_thresholds": {"delta": 0.05},
    }
    parent_path = tmp_path / worker.PARENT_PATH
    write(parent_path, parent)
    monkeypatch.setattr(worker, "PARENT_SHA", sha(parent_path))
    source = tmp_path / "source"
    source.mkdir()
    rows = [
        {"sample_id": str(i), "image_sha256": str(i), "public_subtype": "health"}
        for i in range(400)
    ]
    native = [{"sample_id": r["sample_id"], "prediction": "archived"} for r in rows]
    write(
        source / "native_predictions.json", {"status": "SEALED_REFERENCE_FREE", "records": native}
    )
    donors = worker.core.original.blind_donors(rows, 42)
    write(
        source / "donors.json",
        {
            "recipient_ids": [r["sample_id"] for r in rows],
            "donor_ids": [rows[i]["sample_id"] for i in donors],
        },
    )
    write(source / "inference_started.json", {"config_sha256": worker.PARENT_SHA})
    write(
        source / "progress.json",
        {"phase": "FROZEN_CONFIRM_PREDICT", "arm": "native", "references_read": False,},
    )
    initial = {name: sha(source / name) for name in worker.core.INITIAL}
    monkeypatch.setattr(worker.core, "INITIAL", initial)
    monkeypatch.setattr(worker.core, "INITIAL_PROGRESS_SHA", sha(source / "progress.json"))
    files = {**initial, "progress.json": sha(source / "progress.json")}
    monkeypatch.setattr(worker, "SOURCE_FILES", files)
    replay_path = tmp_path / "replay.json"
    replay = {
        "passed": True,
        "gpu_uuid": worker.GPU3,
        "config_sha256": worker.REPLAY_CONFIG_SHA,
        "reference_answers_read": False,
        "new_confirmation_cohort_consumed": False,
        "results": {
            a: {"n": 5, "exact_matches": 5, "frozen_weights_unchanged": True}
            for a in ("native", "native_lora")
        },
    }
    write(replay_path, replay)
    config = {
        **parent,
        "status": "NATIVE_DENSE_GPU3_CONTINUATION_REGISTERED",
        "gpu_uuid": worker.GPU3,
        "output": "continuation",
        "shared_gpu_allowed": False,
        "loader_policy": "registered BF16 streaming GPU3 execution",
        "source_config_sha256": worker.PARENT_SHA,
        "source_output": "source",
        "source_files": files,
        "parent_registration": {"path": worker.PARENT_PATH, "sha256": worker.PARENT_SHA},
        "engineering_replay": {"path": "replay.json", "sha256": sha(replay_path)},
        "hardware_amendment": {
            "arm_gpu_uuids": {
                a: parent["gpu_uuid"] if a == "native" else worker.GPU3 for a in worker.core.ARMS
            },
            "same_gpu4_only_confirmation": False,
            "native_predictions_reused_without_generation": True,
            "reference_answers_opened_at_registration": False,
        },
    }
    config_path = tmp_path / "registration.json"
    write(config_path, config)
    return config, config_path, rows, source, replay_path


def test_valid_registration_and_explicit_mixed_gpu_identity(registration):
    config, path, _, _, _ = registration
    assert worker.validate_registration(path, sha(path)) == config
    before = worker.core.CONFIG_SHA
    with worker.configured_core(config, path, sha(path)):
        identity = worker.core.recovery_identity()
        assert identity["config_sha256"] == sha(path)
        assert identity["source_config_sha256"] == worker.PARENT_SHA
        assert identity["arm_gpu_uuids"]["adapted"] == worker.GPU3
        assert "GPU3" in identity["weight_storage"]
    assert worker.core.CONFIG_SHA == before


@pytest.mark.parametrize(
    "key,value", [("seed", 99), ("memory_fraction", 0.8), ("gate_thresholds", {"delta": 0.0})]
)
def test_frozen_contract_changes_rejected(registration, key, value):
    config, path, _, _, _ = registration
    config[key] = value
    write(path, config)
    with pytest.raises(ValueError, match="Frozen confirmation contract changed"):
        worker.validate_registration(path, sha(path))


def test_gpu3_required_before_any_artifact_access(registration, monkeypatch):
    _, path, _, _, _ = registration
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-other")
    monkeypatch.setattr(worker, "artifact", lambda spec: pytest.fail("Artifact read"))
    with pytest.raises(PermissionError):
        worker.validate_registration(path, sha(path))


@pytest.mark.parametrize("damage", ["failed", "refs", "matches", "wrong_gpu"])
def test_replay_must_pass_without_references(registration, damage):
    config, path, _, _, replay_path = registration
    replay = json.loads(replay_path.read_text())
    if damage == "failed":
        replay["passed"] = False
    elif damage == "refs":
        replay["reference_answers_read"] = True
    elif damage == "matches":
        replay["results"]["native_lora"]["exact_matches"] = 4
    else:
        replay["gpu_uuid"] = "GPU-other"
    write(replay_path, replay)
    config["engineering_replay"]["sha256"] = sha(replay_path)
    write(path, config)
    with pytest.raises(PermissionError, match="must PASS"):
        worker.validate_registration(path, sha(path))


def test_source_cannot_be_output_and_hardware_cannot_be_misrepresented(registration):
    config, path, _, _, _ = registration
    config["output"] = "source"
    write(path, config)
    with pytest.raises(PermissionError, match="original GPU4"):
        worker.validate_registration(path, sha(path))
    config["output"] = "continuation"
    config["hardware_amendment"]["same_gpu4_only_confirmation"] = True
    write(path, config)
    with pytest.raises(PermissionError, match="mixed hardware"):
        worker.validate_registration(path, sha(path))


def test_initialization_copies_native_bytes_without_touching_source(registration):
    config, path, rows, source, _ = registration
    before = {p.name: p.read_bytes() for p in source.iterdir()}
    with worker.configured_core(config, path, sha(path)):
        worker.initialize(config, rows)
        worker.initialize(config, rows)
        out, _, predictions = worker.core.validate_state(config, rows)
        assert set(predictions) == {"native"}
        assert len(predictions["native"]) == 400
        assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    assert {p.name: p.read_bytes() for p in source.iterdir()} == before


def test_source_tampering_or_extra_artifacts_fail_closed(registration):
    config, _, rows, source, _ = registration
    write(source / "unexpected.json", {})
    with pytest.raises(ValueError, match="exactly"):
        worker.initialize(config, rows)
    (source / "unexpected.json").unlink()
    (source / "native_predictions.json").write_text("tampered")
    with pytest.raises(ValueError, match="changed"):
        worker.initialize(config, rows)
    assert not (source.parent / "continuation").exists()


def test_continuation_report_declares_hardware_and_candidate_status(registration, monkeypatch):
    config, path, _, _, _ = registration
    monkeypatch.setattr(worker.core, "confirmation_result", lambda *args: {"passed": False})
    with worker.configured_core(config, path, sha(path)):
        report = worker.core.confirmation_result()
    assert report["status"] == "NATIVE_DENSE_GPU3_CONTINUATION_CONFIRMATION_COMPLETE"
    assert report["original_gpu4_only_confirmation_completed"] is False
    assert report["candidate_only_not_final_model"] is True
    assert report["passed"] is False


def test_gpu3_gate_rejects_foreign_processes(registration, monkeypatch):
    from scripts import run_w35_native_dense_fallback_gpu5 as resources

    config, _, _, _, _ = registration
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    def occupied(config):
        assert resources.GPU5_UUID == worker.GPU3
        assert config["shared_gpu_allowed"] is False
        raise RuntimeError("GPU5 has foreign processes: [123]")

    monkeypatch.setattr(resources, "require_gpu5", occupied)
    with pytest.raises(worker.core.original.ResourceUnavailable, match="GPU3"):
        worker.resource_gate(config)
