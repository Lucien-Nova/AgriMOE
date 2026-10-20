from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_external_extended_formal_train.py"
LOCK = (
    ROOT
    / "configs/formal_comparisons/stage2/external_extended_formal_training_lock_v1.json"
)
LOCK_SHA256 = "58a11f410bee84dd08ea7b0b5ae67a0bd8970c609960508555ac37654d298f30"

SPEC = importlib.util.spec_from_file_location("run_external_extended_formal_train", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_lock(tmp_path: Path, payload: dict) -> tuple[Path, str]:
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path, MODULE.file_sha256(path)


def test_frozen_extended_formal_training_lock_passes() -> None:
    assert MODULE.file_sha256(LOCK) == LOCK_SHA256
    lock, observed = MODULE.load_training_lock(LOCK, LOCK_SHA256)

    assert observed == LOCK_SHA256
    assert lock["formal_seeds"] == [20260911, 20260912, 20260913]
    assert lock["sealed_test_allowed"] is False
    assert set(lock["recipes"]) == {
        "rs_llava",
        "agrillava_reproduction_decontaminated",
    }
    assert all(recipe["selected_epoch"] == 4 for recipe in lock["recipes"].values())


def test_lock_refuses_test_authorization(tmp_path: Path) -> None:
    payload = json.loads(LOCK.read_text())
    payload["authorization"]["sealed_test_forward_allowed"] = True
    path, digest = write_lock(tmp_path, payload)

    with pytest.raises(PermissionError, match="must not authorize Test"):
        MODULE.load_training_lock(path, digest)


def test_lock_rejects_candidate_test_history(tmp_path: Path) -> None:
    payload = json.loads(LOCK.read_text())
    payload["candidate_sealed_test_forward_count_at_freeze"] = 1
    path, digest = write_lock(tmp_path, payload)

    with pytest.raises(PermissionError, match="consumed Test"):
        MODULE.load_training_lock(path, digest)


def test_lock_rejects_calibration_winner_epoch_drift(tmp_path: Path, synthetic_formal_lock) -> None:
    fixture_path, _, root = synthetic_formal_lock(MODULE, LOCK)
    payload = json.loads(fixture_path.read_text())
    payload["recipes"]["rs_llava"]["selected_epoch"] = 3
    path, digest = write_lock(tmp_path, payload)

    with pytest.raises(ValueError, match="selected epoch drifted"):
        MODULE.load_training_lock(path, digest, root=root)


def test_lock_rejects_model_identity_drift(tmp_path: Path) -> None:
    payload = json.loads(LOCK.read_text())
    payload["recipes"]["rs_llava"]["loader_kind"] = "agrillava_reproduction"
    path, digest = write_lock(tmp_path, payload)

    with pytest.raises(ValueError, match="loader identity drifted"):
        MODULE.load_training_lock(path, digest)


def test_run_request_rejects_unregistered_seed(synthetic_formal_lock) -> None:
    path, digest, root = synthetic_formal_lock(MODULE, LOCK)
    lock, _ = MODULE.load_training_lock(path, digest, root=root)
    output = ROOT / "outputs/formal_comparisons_v1/track_c_formal/invalid"

    with pytest.raises(ValueError, match="unregistered formal seed"):
        MODULE.validate_run_request(lock, "rs_llava", 20260914, output)


def test_run_request_rejects_output_drift(tmp_path: Path, synthetic_formal_lock) -> None:
    path, digest, root = synthetic_formal_lock(MODULE, LOCK)
    lock, _ = MODULE.load_training_lock(path, digest, root=root)

    with pytest.raises(ValueError, match="output directory drifted"):
        MODULE.validate_run_request(
            lock,
            "agrillava_reproduction_decontaminated",
            20260911,
            tmp_path / "wrong",
        )


def test_lock_hash_is_immutable(tmp_path: Path) -> None:
    payload = copy.deepcopy(json.loads(LOCK.read_text()))
    payload["scope"] += " drift"
    path, _ = write_lock(tmp_path, payload)

    with pytest.raises(ValueError, match="lock SHA-256 mismatch"):
        MODULE.load_training_lock(path, LOCK_SHA256)


def test_resource_policy_requires_exclusive_uuid_lanes() -> None:
    assert MODULE.file_sha256(LOCK) == LOCK_SHA256
    lock = json.loads(LOCK.read_text())
    policy = lock["resource_policy"]
    assert policy["require_exclusive_gpu"] is True
    assert policy["foreign_gpu_processes_allowed"] is False
    assert policy["signals_to_other_processes"] is False
    assert policy["required_consecutive_idle_checks"] == 10
    assert {
        value["gpu_index"]: value["gpu_uuid"] for value in policy["lanes"].values()
    } == {
        2: "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
        4: "GPU-a680361b-b871-e0f3-0e03-2e317749d1b6",
    }


def test_synthetic_lock_passes_full_metadata_validation(synthetic_formal_lock) -> None:
    path, digest, root = synthetic_formal_lock(MODULE, LOCK)
    lock, observed = MODULE.load_training_lock(path, digest, root=root)
    assert observed == digest
    assert lock["sealed_test_allowed"] is False
    model_id = MODULE.REGISTERED_MODELS[0]
    seed = MODULE.REGISTERED_SEEDS[0]
    output = root / lock["recipes"][model_id]["outputs"][str(seed)]
    assert MODULE.validate_run_request(lock, model_id, seed, output, root=root) == lock["recipes"][model_id]


def test_synthetic_selection_hash_is_enforced(synthetic_formal_lock) -> None:
    path, digest, root = synthetic_formal_lock(MODULE, LOCK)
    lock = json.loads(path.read_text())
    entry = lock["recipes"][MODULE.REGISTERED_MODELS[0]]["calibration_selection"]
    Path(entry["path"]).write_text("{}")
    with pytest.raises(ValueError, match="Calibration selection SHA-256 mismatch"):
        MODULE.load_training_lock(path, digest, root=root)
