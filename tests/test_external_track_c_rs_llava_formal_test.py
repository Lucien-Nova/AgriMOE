from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/run_external_track_c_formal_test.py"
CONFIG = (
    ROOT
    / "configs/formal_comparisons/stage2/external_track_c_rs_llava_formal_test_v1.json"
)
CONFIG_SHA256 = "ca48d7ad38af036f2e7560781a567b6abbc53ecd2f7aade44f94c3256ab440a7"

SPEC = importlib.util.spec_from_file_location("run_external_track_c_formal_test", SCRIPT)
assert SPEC is not None and SPEC.loader is not None
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)


def write_config(tmp_path: Path, payload: dict) -> tuple[Path, str]:
    path = tmp_path / "config.json"
    path.write_text(json.dumps(payload, indent=2) + "\n")
    return path, MODULE.digest(path)


def test_registered_three_seed_test_passes() -> None:
    assert MODULE.digest(CONFIG) == CONFIG_SHA256
    config = MODULE.load_registration(CONFIG, CONFIG_SHA256)
    assert config["formal_seeds"] == [20260911, 20260912, 20260913]
    assert config["sample_count"] == 188743
    assert sum(row["records"] for row in config["manifests"]) == 188743
    assert MODULE.job_for(config, 20260912)["gpu"]["physical_gpu_index"] == 3


def test_registration_rejects_test_boundary_drift(tmp_path: Path) -> None:
    payload = json.loads(CONFIG.read_text())
    payload["holdout_allowed"] = True
    path, digest = write_config(tmp_path, payload)
    with pytest.raises(PermissionError, match="Test/Holdout boundary"):
        MODULE.load_registration(path, digest)


def test_registration_rejects_seed_output_drift(tmp_path: Path) -> None:
    payload = json.loads(CONFIG.read_text())
    payload["outputs"]["20260912"] = "outputs/wrong"
    path, digest = write_config(tmp_path, payload)
    config = MODULE.load_registration(path, digest)
    with pytest.raises(ValueError, match="job path changed"):
        MODULE.job_for(config, 20260912)


def test_registration_rejects_unregistered_seed() -> None:
    config = MODULE.load_registration(CONFIG, CONFIG_SHA256)
    with pytest.raises(ValueError, match="unregistered RS-LLaVA formal seed"):
        MODULE.job_for(config, 20260914)


def test_shared_gpu_policy_never_signals_cotenants() -> None:
    config = MODULE.load_registration(CONFIG, CONFIG_SHA256)
    policy = config["resource_policy"]
    assert policy["shared_gpu_allowed"] is True
    assert policy["dynamic_foreign_processes_allowed"] is True
    assert policy["foreign_memory_cap_mib"] is None
    assert policy["signals_to_other_processes"] is False

