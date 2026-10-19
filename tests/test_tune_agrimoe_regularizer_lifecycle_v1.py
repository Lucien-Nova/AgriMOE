"""CPU contract tests; never builds a Qwen model or starts a GPU job."""
from __future__ import annotations

import hashlib
import json
from copy import deepcopy
from pathlib import Path

import pytest
import torch
from types import SimpleNamespace

import importlib.util

_spec = importlib.util.spec_from_file_location("lifecycle_runner", Path(__file__).parents[1] / "scripts/tune_agrimoe_regularizer_lifecycle_v1.py")
runner = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(runner)


def test_fixed_contract_and_real_metric():
    assert runner.ARMS == ("original", "fixed")
    assert runner.TRAINING["updates"] == 64
    assert runner.TRAINING["micro_batch"] == 2
    assert runner.TRAINING["accumulation"] == 4
    assert runner.FINAL["calibration_examples"] == 256
    assert "answer_token_f1" in Path(runner.__file__).read_text()


def test_ordered_id_hash_is_newline_hash():
    rows = [{"id": "a"}, {"id": "b"}]
    expected = hashlib.sha256(b"a\nb").hexdigest()
    assert runner.ordered_id_hash(rows) == expected


def test_bootstrap_is_dataset_task_macro_and_deterministic():
    rows = [
        {"task": "CDDM::task0", "original_f1": 0.2, "fixed_f1": 0.3},
        {"task": "CDDM::task1", "original_f1": 0.2, "fixed_f1": 0.3},
        {"task": "PlantExpertVQA::task0", "original_f1": 0.2, "fixed_f1": 0.3},
    ]
    a = runner.paired_macro_token_f1(rows, repeats=2000, seed=20261013)
    b = runner.paired_macro_token_f1(rows, repeats=2000, seed=20261013)
    assert a == b
    assert a["gain"] == pytest.approx(0.1)
    assert set(a["task_gains"]) == {"CDDM::task0", "CDDM::task1", "PlantExpertVQA::task0"}


def test_gate_is_continue_only_and_requires_all_thresholds():
    metrics = {"gain": .01, "ci_lower": .0001, "max_task_drop": -.02}
    assert runner.gate(metrics, -.02)
    assert not runner.gate({**metrics, "ci_lower": 0.0}, -.02)
    assert runner.gate(metrics, -.02) is True


def test_draft_is_not_executable_without_hashing_files():
    config = {"schema": runner.SCHEMA, "seed": runner.SEED, "inputs": {}, "qwen": {}, "selection": {}, "training": {}, "final": {}, "resource": {}, "output_dir": ".", "code_sha256": {}, "acceptance": {"promote": False}, "scope": {"candidate_only": True}, "registration_status": "DRAFT_NOT_EXECUTABLE"}
    with pytest.raises(ValueError, match="DRAFT_NOT_EXECUTABLE"):
        runner.validate_config(config, mode="prepare")


def test_resource_cpu_injected_gate():
    resource = {"gpu_uuid": "GPU-01234567-89ab-cdef-0123-456789abcdef", "min_free_bytes": 30000 * 1024 * 1024, "require_no_compute_apps": True}
    runner.check_gpu_resource(resource, query=lambda: {"uuid": resource["gpu_uuid"], "free_bytes": resource["min_free_bytes"], "compute_apps": []})
    with pytest.raises(RuntimeError, match="compute"):
        runner.check_gpu_resource(resource, query=lambda: {"uuid": resource["gpu_uuid"], "free_bytes": resource["min_free_bytes"], "compute_apps": ["1"]})


def test_fixed_train_pack_is_not_old_4096_order(tmp_path, monkeypatch):
    from scripts import tune_agrimoe_adaptation_warmup_dev as warmup
    from agrimoe.data import mmap_cache
    def sample(name):
        return SimpleNamespace(stage2=SimpleNamespace(sample_id=name))
    train = [sample(f"Train::{i}") for i in range(32)]
    calibration = [sample(f"Calibration::{i}") for i in range(256)]
    pack = tmp_path / "pack.pt"
    torch.save(train, pack)
    old = tmp_path / "old.json"
    old.write_text(json.dumps({"calibration_id_sha256": [warmup.id_digest(s) for s in calibration]}))
    cache = {"train": train + [sample("Train::other")], "calibration": calibration}
    monkeypatch.setattr(mmap_cache, "load_private_mmap_cache", lambda path: cache)
    monkeypatch.setattr(warmup, "select_data", lambda value: (train[:4], calibration))
    monkeypatch.setattr(runner, "_path", lambda value, name: (Path(value["path"]), "unused"))
    config = {"inputs": {"cache": {"path": str(tmp_path / "cache.pt")}, "train_pack": {"path": str(pack)}, "old_public_registration": {"path": str(old)}},
              "selection": {"train_id_sha256": runner.ordered_id_hash(train, runner._sample_id), "calibration_id_sha256": runner.ordered_id_hash(calibration, runner._sample_id)}}
    actual_train, actual_calibration = runner._load_selection(config)
    assert list(map(runner._sample_id, actual_train)) == list(map(runner._sample_id, train))
    assert actual_calibration == calibration
    old.write_text(json.dumps({"calibration_id_sha256": list(reversed([warmup.id_digest(s) for s in calibration]))}))
    with pytest.raises(ValueError, match="old public registration"):
        runner._load_selection(config)


def test_macro_gain_and_task_category_guard_are_distinct():
    rows = [{"task": "A::task0", "original_f1": .5, "fixed_f1": .2},
            {"task": "B::task0", "original_f1": .1, "fixed_f1": .8},
            {"task": "A::task1", "original_f1": .3, "fixed_f1": .4}]
    metric = runner.paired_macro_token_f1(rows)
    assert metric["task_category_gains"]["task0"] == pytest.approx(.2)
    assert metric["max_task_drop"] == pytest.approx(.1)
    assert metric["task_gains"]["A::task0"] == pytest.approx(-.3)


def test_scoring_rejects_unsealed_or_reordered_predictions(tmp_path):
    path = tmp_path / "predictions.json"
    sample = SimpleNamespace(stage2=SimpleNamespace(sample_id="A::1"), answer="rice blast")
    path.write_text(json.dumps({"status": "SEALED", "rows": [{"sample_id": "A::1", "prediction": "rice blast", "task": "A::task0"}]}))
    assert runner._score_seal(path, [sample])[0]["token_f1"] == 1
    path.write_text(json.dumps({"status": "PENDING", "rows": []}))
    with pytest.raises(ValueError, match="seal/order"):
        runner._score_seal(path, [sample])


def test_inventory_does_not_treat_other_gpus_as_occupied(monkeypatch):
    uuid = "GPU-01234567-89ab-cdef-0123-456789abcdef"
    monkeypatch.setattr(runner.shutil, "which", lambda value: "/usr/bin/nvidia-smi")
    def output(command, **kwargs):
        if "--query-gpu=uuid,memory.free" in command:
            return f"{uuid}, 45000\n"
        return "GPU-ffffffff-ffff-ffff-ffff-ffffffffffff, 1234\n"
    monkeypatch.setattr(runner.subprocess, "check_output", output)
    assert runner._nvidia_info(uuid)["compute_apps"] == []
