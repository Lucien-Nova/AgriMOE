from __future__ import annotations

import copy
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_track_b_external_formal_train.py"
LOCK = ROOT / "configs/formal_comparisons/stage2/track_b_external_formal_training_lock_v1.json"
LOCK_SHA256 = "521bc3e224f2150ccc1b47647cb1bcd8adb2880e336387ee2cddcf96be420de3"

SPEC = importlib.util.spec_from_file_location("run_track_b_external_formal_train", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_lock(tmp_path: Path, payload: dict) -> tuple[Path, str]:
    path = tmp_path / "lock.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path, MODULE.file_sha256(path)


def test_frozen_external_formal_training_lock_passes() -> None:
    assert MODULE.file_sha256(LOCK) == LOCK_SHA256
    lock, observed = MODULE.load_training_lock(LOCK, LOCK_SHA256)

    assert observed == LOCK_SHA256
    assert lock["formal_seeds"] == [20260911, 20260912, 20260913]
    assert lock["sealed_test_allowed"] is False


def test_lock_refuses_test_authorization(tmp_path: Path) -> None:
    payload = json.loads(LOCK.read_text())
    payload["authorization"]["sealed_test_forward_allowed"] = True
    path, digest = write_lock(tmp_path, payload)

    with pytest.raises(PermissionError, match="must not authorize Test"):
        MODULE.load_training_lock(path, digest)


def test_lock_rejects_calibration_winner_epoch_drift(tmp_path: Path, synthetic_formal_lock) -> None:
    fixture_path, _, root = synthetic_formal_lock(MODULE, LOCK)
    payload = json.loads(fixture_path.read_text())
    payload["recipes"]["qwen2_5_vl_3b_instruct"]["selected_epoch"] = 3
    path, digest = write_lock(tmp_path, payload)

    with pytest.raises(ValueError, match="selected epoch drifted"):
        MODULE.load_training_lock(path, digest, root=root)


def test_run_request_rejects_unregistered_seed(synthetic_formal_lock) -> None:
    path, digest, root = synthetic_formal_lock(MODULE, LOCK)
    lock, _ = MODULE.load_training_lock(path, digest, root=root)
    output = ROOT / "outputs/formal_comparisons_v1/track_b/invalid"

    with pytest.raises(ValueError, match="unregistered formal seed"):
        MODULE.validate_run_request(lock, "qwen2_5_vl_3b_instruct", 20260914, output)


def test_run_request_rejects_output_drift(tmp_path: Path, synthetic_formal_lock) -> None:
    path, digest, root = synthetic_formal_lock(MODULE, LOCK)
    lock, _ = MODULE.load_training_lock(path, digest, root=root)

    with pytest.raises(ValueError, match="output directory drifted"):
        MODULE.validate_run_request(lock, "llava_v1_5_7b", 20260911, tmp_path / "wrong")


def test_lock_hash_is_immutable(tmp_path: Path) -> None:
    payload = copy.deepcopy(json.loads(LOCK.read_text()))
    payload["scope"] += " drift"
    path, _ = write_lock(tmp_path, payload)

    with pytest.raises(ValueError, match="lock SHA-256 mismatch"):
        MODULE.load_training_lock(path, LOCK_SHA256)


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
