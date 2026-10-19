import ast
import copy
import json
import os
from pathlib import Path

import pytest

from scripts import run_w35_accum32_horizon128_generation_consistency_gpu2_v3 as runner
from scripts.w35_accum32_horizon128_generation_consistency import CLIPPING, MODE_WEIGHTS
from scripts.w35_lr_control import RECENT


def fixed_contract():
    return {
        "status": "TRAIN_ACCUM32_HORIZON128_GENERATION_CONSISTENCY_REGISTERED",
        "source_partition": "train",
        "test_allowed": False,
        "development_forwards": 0,
        "automatic_full_finetune": False,
        "automatic_model_replacement": False,
        "arms": list(runner.ARMS),
        "seed": 20260907,
        "micro_batch": 1,
        "accumulations": dict(runner.ACCUMULATION),
        "exposure_cap": 128,
        "evaluation_exposures": [64, 128],
        "maximum_optimizer_updates": 4,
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
        "scientific_variable": "generation_parent_token_logit_consistency:0.0_to_1.0",
        "audit_output": "outputs/w35_accum32_horizon128_generation_consistency_gpu2_audit_20260914_v3",
        "output": "outputs/w35_accum32_horizon128_generation_consistency_gpu2_20260914_v3",
        "logdir": "logs/w35_accum32_horizon128_generation_consistency_gpu2_20260914_v3",
        "gpu_lock": "logs/w35_accum32_horizon128_generation_consistency_gpu2_20260914_v3/run.lock",
        "allowed_cotenant_suite": {
            "root_pid": 2883125,
            "root_start_ticks": 389885702,
            "root_argv_sha256": "55f410905a5c74635e7c04fc87e0793cf787b6d21bf1152546c10d7cc922a010",
            "owner_uid": 1010,
            "queue_script": "/home/kuromi88/.virtualenvs/Zclcode/run_mbconv_se_gpu2_dual.sh",
            "queue_script_sha256": "428e75fdcfa58f9b40ca3f3c0d95804a44b72109901f202582785cf1a838e54d",
            "compute_script": "/home/kuromi88/.virtualenvs/Zclcode/mbconv_se_fusion_upload_20260914/src/legacy/train_baseline_v.py",
            "result_dir_prefix": "/home/kuromi88/.virtualenvs/Zclcode/mbconv_se_fusion_upload_20260914/results1/mbconv_se_fusion/suite_20260914_142658/",
        },
        "answer_mode_weights": dict(MODE_WEIGHTS),
        "early_stopping": {
            "max_relative_regression": 0.10,
            "absolute_regression_floor": 0.02,
            "minimum_relative_improvement": 0.01,
            "patience": 2,
        },
        "clipping": dict(CLIPPING),
        "conservative_learning_rates": {
            "w25_summary_adapter": 2e-5,
            "bridge": 2e-6,
            "residual": 2e-6,
            "lora": 1e-6,
            "expert_adapter": 2e-6,
        },
        "train_phase": {
            "name": "adapter_only_small_fit",
            "train_roles": list(RECENT),
            "top_decoder_layer_count": 0,
            "learning_rates": dict(RECENT),
        },
        "source_equal_exposure_config": {
            "path": "configs/formal_comparisons/stage3/w35_equal_exposure_gpu2_v1.json",
            "sha256": "d84d9a7e74c933fcc4580b15010c3e1969a5727e55aad86c80334f8ab989c25b",
        },
        "resource_policy": {
            "user_authorization": "GPU2用于AgriMoE受控优化；不停止外部实验",
            "physical_gpu_index": 2,
            "allowed_cotenant_only": True,
            "cotenant_identity": "stable root pid/start/uid/root argv/queue script sha plus descendant chain/uid/compute script/result-dir prefix",
            "launch_min_free_mib": 24000,
            "runtime_min_free_mib": 3072,
            "allocator_fraction": 0.45,
            "checks": "before model loading, every optimizer update, every25 CE monitor samples",
            "failure": "Fail only this experiment on an unknown process or insufficient memory; no signals, automatic retry, resume, budget reduction, or science change",
            "external_tasks_untouched": True,
        },
        "generation_parent_consistency": {
            "enabled_modes": ["generation"],
            "teacher": "fresh_frozen_parent_before_any_optimizer_update",
            "distribution": "top32_plus_gold_plus_residual_mass",
            "top_k": 32,
            "weight": 1.0,
            "temperature": 1.0,
            "answer_positions": "content_plus_terminal_eos",
            "teacher_targets_detached": True,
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
        ("micro_batch", 2),
        ("accumulations", {runner.ARMS[0]: 16}),
        ("exposure_cap", 320),
        ("maximum_optimizer_updates", 10),
        ("minimum_free_mib_at_launch", 12000),
        ("generated_output_promotion", True),
        ("scientific_variable", "something_else"),
    ],
)
def test_fixed_contract_drift_rejected_before_bound_inputs(tmp_path, field, value):
    path, digest = save(tmp_path, {**fixed_contract(), field: value})
    with pytest.raises(PermissionError, match="fixed contract"):
        runner.verify_config(path, digest)


def test_only_registered_mode_weight_is_accepted(tmp_path):
    config = fixed_contract()
    config["answer_mode_weights"]["generation"] = 1.25
    path, digest = save(tmp_path, config)
    with pytest.raises(PermissionError, match="generation mode weight"):
        runner.verify_config(path, digest)


def test_valid_front_contract_reaches_registered_source(tmp_path, monkeypatch):
    def reached(_):
        raise RuntimeError("registered source reached")

    monkeypatch.setattr(runner, "checked", reached)
    path, digest = save(tmp_path, fixed_contract())
    with pytest.raises(RuntimeError, match="registered source reached"):
        runner.verify_config(path, digest)


def _micro_loop(path):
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


def test_training_micro_loop_retains_exact_registered_order_and_adds_only_consistency():
    source = Path(runner.__file__).read_text()
    loop = _micro_loop(Path(runner.__file__))
    assert "Name(id='records'" in loop
    assert "Constant(value='fit')" in loop
    assert "Name(id='order'" in loop
    assert "answer_token_logit_distillation" in source
    assert "parent_token_kl=parent_token_kl" in source


def test_runner_imports_treatment_objective_not_frozen_source():
    source = Path(runner.__file__).read_text()
    assert "from scripts.w35_accum32_horizon128_generation_consistency import (" in source
    alignment_import = source.split("from scripts.w35_training_alignment import (", 1)[1].split(")", 1)[0]
    assert "weighted_objective" not in alignment_import
    assert "MODE_WEIGHTS" not in alignment_import


@pytest.mark.parametrize(
    "starting,free,foreign,ready",
    [
        (True, 24000, [], True),
        (True, 23999, [], False),
        (False, 3072, [], True),
        (False, 3071, [], False),
        (True, 46000, [999], False),
    ],
)
def test_gpu_guard_rejects_unknown_gpu2_processes(monkeypatch, starting, free, foreign, ready):
    config = fixed_contract()
    process_rows = [f"{config['gpu_uuid']}, {os.getpid()}"] + [
        f"{config['gpu_uuid']}, {pid}" for pid in foreign
    ]
    replies = iter([f"{config['gpu_uuid']}, {free}\n", "\n".join(process_rows) + "\n"])
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: next(replies))
    if ready:
        assert runner.ensure_gpu(config, starting=starting)["ready"] is True
    else:
        with pytest.raises(RuntimeError, match="safely available"):
            runner.ensure_gpu(config, starting=starting)


def test_gpu_guard_accepts_registered_suite_descendant(monkeypatch):
    from scripts import w35_summary_lr_resource_v2 as resource

    config = fixed_contract()
    pid = 43210
    process_rows = f"{config['gpu_uuid']}, {os.getpid()}\n{config['gpu_uuid']}, {pid}\n"
    replies = iter([f"{config['gpu_uuid']}, 36000\n", process_rows])
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *args, **kwargs: next(replies))
    monkeypatch.setattr(resource, "root_identity", lambda binding: {"valid": True})
    monkeypatch.setattr(
        resource,
        "process_with_ancestry",
        lambda observed_pid: {
            "pid": observed_pid,
            "owner_uid": config["allowed_cotenant_suite"]["owner_uid"],
            "ancestor_pids": [config["allowed_cotenant_suite"]["root_pid"]],
            "argv": [
                "python",
                config["allowed_cotenant_suite"]["compute_script"],
                "--result_dir",
                config["allowed_cotenant_suite"]["result_dir_prefix"] + "case",
            ],
        },
    )
    snapshot = runner.ensure_gpu(config, starting=True)
    assert snapshot["ready"] is True
    assert snapshot["accepted_cotenant_pids"] == [pid]
