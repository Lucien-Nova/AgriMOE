import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import (
    run_w35_accum32_horizon128_generation4_choice1_consistency_gpu5_v1 as runner,
)
from scripts.w35_accum32_horizon128_generation4_choice1_consistency import (
    CLIPPING,
    CONSISTENCY_WEIGHTS,
    MODE_WEIGHTS,
)
from scripts.w35_lr_control import RECENT


def fixed_contract():
    return {
        "status": "TRAIN_ACCUM32_HORIZON128_GENERATION4_CHOICE1_CONSISTENCY_REGISTERED",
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
        "minimum_free_mib_at_launch": 28000,
        "minimum_free_mib_runtime": 8192,
        "target_length_policy": "native_128_prefix_for_generation_only_no_sample_reselection",
        "gpu_uuid": "GPU-6277c062-34f6-99c8-c94b-728ea2a63b82",
        "cuda_memory_fraction": 0.45,
        "persistent_buffers_unchanged_required": True,
        "generated_output_promotion": False,
        "scientific_variable": (
            "generation_parent_token_logit_consistency_weight:1.0_to_4.0"
        ),
        "parent_teacher_sample_counts": {"generation": 59, "choice": 10},
        "audit_output": (
            "outputs/w35_accum32_horizon128_generation4_choice1_consistency_"
            "gpu5_audit_20260914_v1"
        ),
        "output": (
            "outputs/w35_accum32_horizon128_generation4_choice1_consistency_"
            "gpu5_20260914_v1"
        ),
        "logdir": (
            "logs/w35_accum32_horizon128_generation4_choice1_consistency_"
            "gpu5_20260914_v1"
        ),
        "gpu_lock": (
            "logs/w35_accum32_horizon128_generation4_choice1_consistency_"
            "gpu5_20260914_v1/run.lock"
        ),
        "foreign_compute_policy": (
            "observe_and_never_signal; "
            "readiness_depends_only_on_registered_free_memory_margin"
        ),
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
            "user_authorization": "GPU5用于AgriMoE正式单变量受控优化；不停止外部实验",
            "physical_gpu_index": 5,
            "foreign_compute_allowed": True,
            "foreign_process_action": "observe_only_never_signal",
            "launch_min_free_mib": 28000,
            "runtime_min_free_mib": 8192,
            "allocator_fraction": 0.45,
            "checks": "before model loading, every optimizer update, every25 CE monitor samples",
            "failure": (
                "Fail only this experiment when the free-memory margin is violated; no "
                "signals, automatic retry, resume, budget reduction, or science change"
            ),
            "external_tasks_untouched": True,
        },
        "answer_parent_consistency": {
            "enabled_modes": ["generation", "choice"],
            "teacher": "fresh_frozen_parent_before_any_optimizer_update",
            "distribution": "top32_plus_gold_plus_residual_mass",
            "top_k": 32,
            "mode_weights": dict(CONSISTENCY_WEIGHTS),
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
        ("exposure_cap", 320),
        ("minimum_free_mib_at_launch", 12000),
        ("parent_teacher_sample_counts", {"generation": 59}),
        ("scientific_variable", "choice_weight:1.0_to_4.0"),
    ],
)
def test_fixed_contract_drift_rejected_before_bound_inputs(tmp_path, field, value):
    path, digest = save(tmp_path, {**fixed_contract(), field: value})
    with pytest.raises(PermissionError, match="fixed contract"):
        runner.verify_config(path, digest)


def test_only_registered_mode_specific_consistency_weights_are_accepted(tmp_path):
    config = fixed_contract()
    config["answer_parent_consistency"]["mode_weights"]["choice"] = 4.0
    path, digest = save(tmp_path, config)
    with pytest.raises(PermissionError, match="parent-consistency contract"):
        runner.verify_config(path, digest)


def test_valid_front_contract_reaches_registered_source(tmp_path, monkeypatch):
    def reached(_):
        raise RuntimeError("registered source reached")

    monkeypatch.setattr(runner, "checked", reached)
    path, digest = save(tmp_path, fixed_contract())
    with pytest.raises(RuntimeError, match="registered source reached"):
        runner.verify_config(path, digest)


def test_training_loop_applies_teacher_to_both_registered_modes():
    tree = ast.parse(Path(runner.__file__).read_text())
    comparisons = [
        ast.dump(node, include_attributes=False)
        for node in ast.walk(tree)
        if isinstance(node, ast.Compare)
    ]
    assert sum("Name(id='CONSISTENCY_MODES'" in value for value in comparisons) >= 3
    source = Path(runner.__file__).read_text()
    assert "answer_token_logit_distillation" in source
    assert '"mode_weights": dict(CONSISTENCY_WEIGHTS)' in source
    assert '"sample_counts_by_mode"' in source


@pytest.mark.parametrize(
    "starting,free,ready",
    [(True, 28000, True), (True, 27999, False), (False, 8192, True), (False, 8191, False)],
)
@pytest.mark.parametrize("foreign_uid", [None, 1001])
def test_gpu_guard_allows_cotenant_but_keeps_memory_margin(
    monkeypatch, starting, free, ready, foreign_uid
):
    config = fixed_contract()
    own_pid = 1234
    monkeypatch.setattr(runner, "os", SimpleNamespace(getpid=lambda: own_pid))
    proc_reads = []

    def fake_proc_path(path):
        assert path == "/proc/999"
        proc_reads.append(path)

        def stat():
            if foreign_uid is None:
                raise FileNotFoundError("synthetic missing process")
            return SimpleNamespace(st_uid=foreign_uid)

        return SimpleNamespace(stat=stat)

    monkeypatch.setattr(runner, "Path", fake_proc_path)
    replies = iter(
        [
            f"{config['gpu_uuid']}, {free}\n",
            f"{config['gpu_uuid']}, 999\n{config['gpu_uuid']}, {own_pid}\n",
        ]
    )
    monkeypatch.setattr(
        runner.subprocess,
        "check_output",
        lambda *args, **kwargs: next(replies),
    )
    if ready:
        snapshot = runner.ensure_gpu(config, starting=starting)
        assert snapshot["own_pid"] == own_pid
        assert snapshot["ready"] is True
        assert snapshot["foreign_processes_observed_not_signaled"] == [
            {"pid": 999, "uid": foreign_uid}
        ]
    else:
        with pytest.raises(RuntimeError, match="free-memory margin"):
            runner.ensure_gpu(config, starting=starting)
    assert proc_reads == ["/proc/999"]
