import ast
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_w35_accum32_horizon128_gpu2 as runner
from scripts import w35_summary_lr_resource_v2 as resource
from scripts.w35_accum32_horizon128 import CLIPPING
from scripts.w35_lr_control import RECENT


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
        "status": "TRAIN_ACCUM32_HORIZON128_REGISTERED",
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
        "audit_output": "outputs/w35_accum32_horizon128_audit_20260911_v1",
        "output": "outputs/w35_accum32_horizon128_gpu2_20260911_v1",
        "logdir": "logs/w35_accum32_horizon128_gpu2_20260911_v1",
        "gpu_lock": "logs/w35_accum32_horizon128_gpu2_20260911_v1/run.lock",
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
        "allowed_cotenant_suite": dict(SUITE_BINDING),
        "source_equal_exposure_config": {
            "path": "configs/formal_comparisons/stage3/w35_equal_exposure_gpu2_v1.json",
            "sha256": "d84d9a7e74c933fcc4580b15010c3e1969a5727e55aad86c80334f8ab989c25b",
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
        ("accumulations", {runner.ARMS[0]: 16}),
        ("exposure_cap", 320),
        ("evaluation_exposures", [128]),
        ("maximum_optimizer_updates", 10),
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


def test_configuration_sha_checked_first(tmp_path):
    path, _ = save(tmp_path, fixed_contract())
    with pytest.raises(ValueError, match="registration changed"):
        runner.verify_config(path, "wrong")


def test_complete_fixed_contract_reaches_registered_source(tmp_path, monkeypatch):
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


def test_exact_equal_exposure_micro_training_kernel_is_preserved():
    source = runner.ROOT / "scripts/run_w35_equal_exposure_gpu2.py"
    assert _micro_loop(source) == _micro_loop(Path(runner.__file__))


def test_runner_is_single_arm_and_has_no_second_arm_branches():
    source = Path(runner.__file__).read_text()
    assert runner.ARMS == ("accumulation_32_horizon128",)
    assert "ARMS[1]" not in source
    assert "paired_update_cosines" not in source


def _schedule_fixture(tmp_path):
    class PublicSample:
        def __init__(self, index):
            self.stage2 = SimpleNamespace(sample_id=str(index))
            self.answer_mode = "numeric"

        @property
        def answer(self):
            raise AssertionError("Scheduling must not consult labels")

    records = {
        "fit": [
            {
                "sample": PublicSample(index),
                "metadata": {"dataset": "fixture", "task_category": f"task_{index % 4}"},
            }
            for index in range(320)
        ]
    }
    order = runner.coverage_order(
        [f"fixture::task_{index % 4}::numeric" for index in range(320)], 20260907
    )
    full_ids = [str(index) for index in order]
    grouping = {
        "profiles": {
            "32": {
                "updates_at_cap": 10,
                "batches": [
                    {"sample_ids": full_ids[index : index + 32]}
                    for index in range(0, 320, 32)
                ],
            }
        }
    }
    path, digest = save(tmp_path, grouping)
    config = {
        "seed": 20260907,
        "batch_grouping_plan": {"path": str(path), "sha256": digest},
    }
    return records, config, full_ids


def test_schedule_replays_first_128_source_exposures_as_four_updates(tmp_path):
    records, config, full_ids = _schedule_fixture(tmp_path)
    schedules = runner.prepare_schedules(records, config)
    plan = schedules[runner.ARMS[0]]
    assert plan["ordered_sample_ids"] == full_ids[:128]
    assert plan["optimizer_update_budget"] == 4
    assert plan["checkpoints"] == [
        {"exposures": 64, "step": 2},
        {"exposures": 128, "step": 4},
    ]


def test_schedule_rejects_drift_within_first_128_source_exposures(tmp_path):
    records, config, _ = _schedule_fixture(tmp_path)
    path = Path(config["batch_grouping_plan"]["path"])
    changed = json.loads(path.read_text())
    changed["profiles"]["32"]["batches"][0]["sample_ids"].reverse()
    path.write_text(json.dumps(changed))
    config["batch_grouping_plan"]["sha256"] = runner.sha256(path)
    with pytest.raises(ValueError, match="exposure order"):
        runner.prepare_schedules(records, config)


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
