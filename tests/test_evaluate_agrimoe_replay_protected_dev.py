from __future__ import annotations

import json
import importlib.util
from pathlib import Path

import pytest

SPEC = importlib.util.spec_from_file_location("replay_eval", Path(__file__).resolve().parents[1] / "scripts/evaluate_agrimoe_replay_protected_dev.py")
assert SPEC and SPEC.loader
dev = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(dev)


def test_science_schema_and_registration_constants():
    science, digest = dev.load_science()
    assert science["status"] == dev.SCIENCE_STATUS
    assert science["training"]["updates_per_arm"] == 64
    assert science["training"]["task_id_policy"] == "unsupported_as_missing_no_alias"
    assert digest == dev.sha256_file(dev.SCIENCE_CONFIG)
    assert science["outputs"]["run_dir"] == dev.RUN_DIR
    assert science["outputs"]["data_dir"] == dev.DATA_DIR


def test_dict_metadata_is_required_for_dataset_normalization():
    assert dev.dataset_map(["x"], [{"dataset": "CDDM"}]) == {"x": "CDDM"}
    with pytest.raises(ValueError, match="missing dataset"):
        dev.dataset_map(["x"], [{}])
    with pytest.raises(ValueError, match="metadata length"):
        dev.dataset_map(["x"], [])


def test_id_normalization_and_audit_is_not_content_claim():
    assert dev.normalize_stage4_id("cddm::formal-1", "CDDM") == "stage4-CDDM-formal-1"
    assert dev.normalize_stage4_id("plantexpertvqa::formal-2", "PlantExpertVQA") == "stage4-PlantExpertVQA-formal-2"
    assert dev.normalize_stage4_id("stage4-cddm-formal-1", "CDDM") == "stage4-CDDM-formal-1"
    audit = dev.id_leakage_audit(["cddm::formal-1", "stage4-CDDM-formal-1"], ["CDDM", "CDDM"])
    assert audit["unique_normalized"] == 1
    assert audit["content_near_duplicate_check"] == "not_performed"
    with pytest.raises(ValueError, match="length mismatch"):
        dev.id_leakage_audit(["cddm::x"], [])


def test_registration_drift_and_checkpoint_requirements(tmp_path, monkeypatch):
    science, _ = dev.load_science()
    with pytest.raises(ValueError, match="checkpoint missing"):
        dev.bind_checkpoints(tmp_path / "eval.json", {}, dev.SCIENCE_CONFIG)


def test_amendment_is_bound_and_science_drift_rejected(tmp_path):
    amendment, amendment_sha = dev.load_amendment(science_sha=dev.sha256_file(dev.SCIENCE_CONFIG))
    assert amendment["auxiliary_weight"] == 0.0
    assert amendment_sha == dev.sha256_file(dev.AMENDMENT_CONFIG)
    assert dev.make_registration(dev.SCIENCE_CONFIG, dev.sha256_file(dev.SCIENCE_CONFIG),
                                 {arm: {"path": "x", "sha256": "y", "arm": arm,
                                        "science_sha256": dev.sha256_file(dev.SCIENCE_CONFIG),
                                        "training_amendment_sha256": amendment_sha,
                                        "seed": dev.SEED, "updates": dev.UPDATES} for arm in dev.ARMS})["objective_amendment"]["sha256"] == amendment_sha


def test_compare_delegation_is_explicit(monkeypatch):
    sentinel = {"passed": True, "checks": {}}
    class FakeBalanced:
        @staticmethod
        def compare(metrics, acceptance):
            return sentinel
    import sys
    monkeypatch.setitem(sys.modules, "scripts.evaluate_agrimoe_balanced_expansion_dev", FakeBalanced)
    assert dev.compare({}, {}) is sentinel
