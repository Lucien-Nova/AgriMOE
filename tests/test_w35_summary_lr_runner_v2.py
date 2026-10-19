import ast
import copy
import json
import os
from pathlib import Path

import pytest

from scripts import run_w35_summary_lr_gpu2_v2 as runner
from scripts import w35_summary_lr_resource_v2 as resource


SUITE_BINDING = {
    "root_pid": 1346050,
    "root_start_ticks": 362382778,
    "root_argv_sha256": "70cf6a84fdaaef2efe306e674036bb15d8c78c8ca811c6de3da447c1fbf1c6fa",
    "owner_uid": 1010,
    "queue_script": "/tmp/a1a3_3seed_queue.sh",
    "queue_script_sha256": "2da31d839e2719a73e31c4d5623de37883751d33270094c9224a7e08c7fbd932",
    "compute_script": (
        "/home/kuromi88/.virtualenvs/Zclcode/"
        "hierarchical_rgb_temperature_upload_20260910/src/legacy/train_baseline_v.py"
    ),
    "result_dir_prefix": (
        "/home/kuromi88/.virtualenvs/Zclcode/"
        "hierarchical_rgb_temperature_upload_20260910/results1/"
        "a1_a3_3seed_single_gpu/suite_20260911_100308/"
    ),
}


def fixed_contract():
    return {
        "status": "TRAIN_SUMMARY_LR_CONTROLLED_REGISTERED",
        "source_partition": "train",
        "test_allowed": False,
        "development_forwards": 0,
        "automatic_full_finetune": False,
        "automatic_model_replacement": False,
        "arms": list(runner.ARMS),
        "seed": 20260907,
        "micro_batch": 1,
        "accumulations": dict(runner.ACCUMULATION),
        "exposure_cap": 320,
        "evaluation_exposures": [64, 128, 192, 256, 320],
        "maximum_optimizer_updates": 160,
        "fit_probe_samples_per_group": 2,
        "fit_samples_per_group": 64,
        "monitor_samples_per_group": 16,
        "minimum_free_mib_at_launch": 24000,
        "minimum_free_mib_runtime": 3072,
        "target_length_policy": "native_128_prefix_for_generation_only_no_sample_reselection",
        "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
        "cuda_memory_fraction": 0.45,
        "persistent_buffers_unchanged_required": True,
        "generated_output_promotion": False,
        "audit_output": "outputs/w35_summary_lr_audit_20260911_v2",
        "output": "outputs/w35_summary_lr_gpu2_20260911_v2",
        "logdir": "logs/w35_summary_lr_gpu2_20260911_v2",
        "gpu_lock": "logs/w35_summary_lr_gpu2_20260911_v2/run.lock",
        "early_stopping": {
            "max_relative_regression": 0.10,
            "absolute_regression_floor": 0.02,
            "minimum_relative_improvement": 0.01,
            "patience": 2,
        },
        "allowed_cotenant_suite": dict(SUITE_BINDING),
    }


def save(tmp_path, value):
    path = tmp_path / "config.json"
    path.write_text(json.dumps(value))
    return path, runner.sha256(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("test_allowed", True),
        ("source_partition", "development"),
        ("development_forwards", False),
        ("micro_batch", 2),
        ("accumulations", {arm: 32 for arm in runner.ARMS}),
        ("exposure_cap", 321),
        ("evaluation_exposures", [40, 80]),
        ("maximum_optimizer_updates", 161),
        ("minimum_free_mib_at_launch", 12000),
        ("minimum_free_mib_runtime", 0),
        ("cuda_memory_fraction", 0.8),
        ("generated_output_promotion", True),
    ],
)
def test_scientific_contract_drift_rejected_before_bound_inputs(tmp_path, field, value):
    path, digest = save(tmp_path, {**fixed_contract(), field: value})
    with pytest.raises(PermissionError, match="fixed contract"):
        runner.verify_config(path, digest)


def test_suite_binding_drift_rejected_before_bound_inputs(tmp_path):
    changed = dict(SUITE_BINDING)
    changed["root_pid"] += 1
    path, digest = save(tmp_path, {**fixed_contract(), "allowed_cotenant_suite": changed})
    with pytest.raises(PermissionError, match="suite binding"):
        runner.verify_config(path, digest)


def test_configuration_sha_checked_first(tmp_path):
    path, _ = save(tmp_path, fixed_contract())
    with pytest.raises(ValueError, match="registration changed"):
        runner.verify_config(path, "wrong")


def _arm_loop(path):
    tree = ast.parse(path.read_text())
    loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "arm"
        and isinstance(node.iter, ast.Subscript)
    ]
    assert len(loops) == 1
    return ast.dump(copy.deepcopy(loops[0]), include_attributes=False)


def test_full_training_arm_loop_matches_failed_v1_exactly():
    source = runner.ROOT / "scripts/run_w35_summary_lr_gpu2.py"
    assert _arm_loop(source) == _arm_loop(Path(runner.__file__))


@pytest.mark.parametrize(
    "starting,free,ready",
    [(True, 24000, True), (True, 23999, False), (False, 3072, True), (False, 3071, False)],
)
def test_runner_uses_v2_resource_guard(monkeypatch, starting, free, ready):
    config = fixed_contract()
    replies = iter([f"{config['gpu_uuid']}, {free}\n", f"{config['gpu_uuid']}, {os.getpid()}\n"])
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: next(replies))
    monkeypatch.setattr(resource, "process_with_ancestry", lambda pid: {"pid": pid})
    monkeypatch.setattr(resource, "root_identity", lambda binding: {"valid": False})
    if ready:
        assert runner.ensure_gpu(config, starting=starting)["ready"] is True
    else:
        with pytest.raises(RuntimeError, match="safely available"):
            runner.ensure_gpu(config, starting=starting)
