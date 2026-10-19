import ast
import copy
import json
import os
from pathlib import Path

import pytest

from scripts import run_w35_summary_lr_gpu2 as runner
from scripts import w35_summary_lr as summary_lr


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
        "audit_output": "outputs/w35_summary_lr_audit_20260911_v1",
        "output": "outputs/w35_summary_lr_gpu2_20260911_v1",
        "logdir": "logs/w35_summary_lr_gpu2_20260911_v1",
        "gpu_lock": "logs/w35_summary_lr_gpu2_20260911_v1/run.lock",
        "early_stopping": {
            "max_relative_regression": 0.10,
            "absolute_regression_floor": 0.02,
            "minimum_relative_improvement": 0.01,
            "patience": 2,
        },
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
def test_fixed_contract_drift_rejected_before_bound_inputs(tmp_path, field, value):
    path, digest = save(tmp_path, {**fixed_contract(), field: value})
    with pytest.raises(PermissionError, match="fixed contract"):
        runner.verify_config(path, digest)


def test_configuration_sha_checked_first(tmp_path):
    path, _ = save(tmp_path, fixed_contract())
    with pytest.raises(ValueError, match="registration changed"):
        runner.verify_config(path, "wrong")


def micro_loop(path):
    tree = ast.parse(path.read_text())
    loops = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.For)
        and isinstance(node.target, ast.Name)
        and node.target.id == "micro"
    ]
    assert len(loops) == 1
    return ast.dump(copy.deepcopy(loops[0]), include_attributes=False)


def test_training_kernel_matches_completed_fresh_global_clip_source():
    source = runner.ROOT / "scripts/run_w35_role_clip_gpu2_v2.py"
    assert micro_loop(source) == micro_loop(Path(runner.__file__))


def resource_config():
    return {
        **fixed_contract(),
        "allowed_cotenant": {
            "pid": 99999999,
            "start_ticks": 123,
            "script": "fixture.py",
            "argv_sha256": summary_lr.argv_sha256(["python", "fixture.py"]),
        },
    }


@pytest.mark.parametrize(
    "starting,free,ready",
    [(True, 24000, True), (True, 23999, False), (False, 3072, True), (False, 3071, False)],
)
def test_launch_and_runtime_memory_guards(monkeypatch, starting, free, ready):
    config = resource_config()
    replies = iter([f"{config['gpu_uuid']}, {free}\n", ""])
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: next(replies))
    if ready:
        assert runner.ensure_gpu(config, starting=starting)["ready"] is True
    else:
        with pytest.raises(RuntimeError, match="safely available"):
            runner.ensure_gpu(config, starting=starting)


def test_unknown_process_blocks_but_own_process_does_not(monkeypatch):
    config = resource_config()
    for pid, ready in ((os.getpid(), True), (99999998, False)):
        replies = iter([f"{config['gpu_uuid']}, 45000\n", f"{config['gpu_uuid']}, {pid}\n"])
        monkeypatch.setattr(
            runner.subprocess, "check_output", lambda *args, **kwargs: next(replies)
        )
        if ready:
            assert runner.ensure_gpu(config, starting=False)["ready"] is True
        else:
            with pytest.raises(RuntimeError, match="safely available"):
                runner.ensure_gpu(config, starting=False)
