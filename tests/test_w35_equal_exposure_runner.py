import ast
import copy
import json
import os
from pathlib import Path
from types import SimpleNamespace

import pytest

from scripts import run_w35_equal_exposure_gpu2 as runner


def contract():
    return {
        "status": "TRAIN_EQUAL_EXPOSURE_CONTROLLED_REGISTERED",
        "test_allowed": False,
        "source_partition": "train",
        "development_forwards": 0,
        "arms": list(runner.ARMS),
        "seed": 20260907,
        "micro_batch": 1,
        "accumulations": dict(runner.ACCUMULATION),
        "exposure_cap": 320,
        "evaluation_exposures": [64, 128, 192, 256, 320],
        "minimum_free_mib_at_launch": 24000,
        "minimum_free_mib_runtime": 3072,
        "fit_probe_samples_per_group": 2,
        "fit_samples_per_group": 64,
        "monitor_samples_per_group": 16,
        "automatic_full_finetune": False,
        "automatic_model_replacement": False,
        "target_length_policy": "native_128_prefix_for_generation_only_no_sample_reselection",
        "gpu_uuid": "GPU-dbb4587e-0877-e8d9-dd1c-a1745db5d1f0",
        "cuda_memory_fraction": 0.45,
        "persistent_buffers_unchanged_required": True,
        "maximum_optimizer_updates": 90,
        "generated_output_promotion": False,
        "early_stopping": {
            "max_relative_regression": 0.10,
            "absolute_regression_floor": 0.02,
            "minimum_relative_improvement": 0.01,
            "patience": 2,
        },
        "implementation": [],
        "tokenizer_artifacts": [],
        "controlled_parent_config": {},
    }


def save(tmp_path, value):
    path = tmp_path / "fixture.json"
    path.write_text(json.dumps(value))
    return path, runner.sha256(path)


@pytest.mark.parametrize(
    "field,value",
    [
        ("test_allowed", True),
        ("source_partition", "test"),
        ("development_forwards", False),
        ("micro_batch", 2),
        ("accumulations", {"accumulation_4": 4, "accumulation_32": 64}),
        ("exposure_cap", 321),
        ("evaluation_exposures", [40, 80]),
        ("cuda_memory_fraction", 0.8),
        ("minimum_free_mib_at_launch", 12000),
        ("minimum_free_mib_runtime", 0),
        ("maximum_optimizer_updates", 160),
        ("persistent_buffers_unchanged_required", False),
        ("generated_output_promotion", True),
    ],
)
def test_science_and_resource_contract_drift_rejected_before_inputs(tmp_path, field, value):
    path, digest = save(tmp_path, {**contract(), field: value})
    with pytest.raises(PermissionError, match="fixed contract"):
        runner.verify_config(path, digest)


def test_old_monitor_guard_thresholds_are_not_relaxed(tmp_path):
    config = contract()
    config["early_stopping"]["patience"] = 10
    path, digest = save(tmp_path, config)
    with pytest.raises(PermissionError, match="stopping"):
        runner.verify_config(path, digest)


def test_configuration_sha_is_checked_first(tmp_path):
    path, _ = save(tmp_path, contract())
    with pytest.raises(ValueError, match="configuration changed"):
        runner.verify_config(path, "wrong")


def test_complete_contract_reaches_bound_input_validation(tmp_path, monkeypatch):
    def expected(_):
        raise RuntimeError("Bound inputs reached")

    monkeypatch.setattr(runner, "checked", expected)
    path, digest = save(tmp_path, contract())
    with pytest.raises(RuntimeError, match="Bound inputs reached"):
        runner.verify_config(path, digest)


class NormalizeAccumulation(ast.NodeTransformer):
    def visit_Subscript(self, node):
        node = self.generic_visit(node)
        if ast.dump(node, include_attributes=False) == ast.dump(
            ast.parse('config["accumulation"]', mode="eval").body, include_attributes=False
        ):
            return ast.Name(id="accumulation", ctx=ast.Load())
        return node


def micro_loop(path):
    tree = ast.parse(path.read_text())
    loops = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.For) and isinstance(n.target, ast.Name) and n.target.id == "micro"
    ]
    assert len(loops) == 1
    return ast.dump(
        NormalizeAccumulation().visit(copy.deepcopy(loops[0])), include_attributes=False
    )


def test_exact_original_micro_training_kernel_except_accumulation_binding():
    # This checks loss/negative selection/backward code, not just final metric fixtures.
    old = runner.ROOT / "scripts/run_w35_lr_control_gpu2_v3.py"
    new = Path(runner.__file__)
    assert micro_loop(old) == micro_loop(new)


def resource_config():
    return {
        **contract(),
        "allowed_cotenant": {
            "pid": 99999999,
            "start_ticks": 123,
            "script": "scripts/run_external_track_b_test.py",
            "job": "llava_20260911",
        },
    }


def test_gpu_uuid_checked_before_admission(monkeypatch):
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: "wrong, 45000\n")
    with pytest.raises(PermissionError, match="physical GPU2"):
        runner.ensure_gpu(resource_config(), starting=True)


@pytest.mark.parametrize(
    "starting,free,ready",
    [(True, 24000, True), (True, 23999, False), (False, 3072, True), (False, 3071, False)],
)
def test_launch_and_runtime_memory_guards(monkeypatch, starting, free, ready):
    config = resource_config()
    replies = iter([f"{config['gpu_uuid']}, {free}\n", ""])
    monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: next(replies))
    if ready:
        assert runner.ensure_gpu(config, starting=starting)["ready"] is True
    else:
        with pytest.raises(RuntimeError, match="safely available"):
            runner.ensure_gpu(config, starting=starting)


def test_own_process_does_not_block_runtime_but_unknown_process_does(monkeypatch):
    config = resource_config()
    for pid, ready in [(os.getpid(), True), (99999998, False)]:
        replies = iter([f"{config['gpu_uuid']}, 45000\n", f"{config['gpu_uuid']}, {pid}\n"])
        monkeypatch.setattr(runner.subprocess, "check_output", lambda *a, **k: next(replies))
        if ready:
            assert runner.ensure_gpu(config, starting=False)["ready"] is True
        else:
            with pytest.raises(RuntimeError, match="safely available"):
                runner.ensure_gpu(config, starting=False)


def schedule_fixture(tmp_path):
    class PublicSample:
        def __init__(self, index):
            self.stage2 = SimpleNamespace(sample_id=str(index))
            self.answer_mode = "numeric"

        @property
        def answer(self):
            raise AssertionError("Scheduling must not consult the answer")

    records = {
        "fit": [
            {
                "sample": PublicSample(i),
                "metadata": {
                    "dataset": "fixture",
                    "task_category": f"task_{i % 4}",
                },
            }
            for i in range(320)
        ]
    }
    order = runner.coverage_order([f"fixture::task_{i % 4}::numeric" for i in range(320)], 20260907)
    ids = [str(i) for i in order]
    profiles = {
        str(n): {
            "updates_at_cap": 320 // n,
            "batches": [{"sample_ids": ids[i : i + n]} for i in range(0, 320, n)],
        }
        for n in (4, 32)
    }
    path, digest = save(tmp_path, {"profiles": profiles})
    return (
        records,
        {"seed": 20260907, "batch_grouping_plan": {"path": str(path), "sha256": digest}},
        ids,
    )


def test_cpu_schedule_replays_evidence_without_answers(tmp_path):
    records, config, ids = schedule_fixture(tmp_path)
    schedules = runner.prepare_schedules(records, config)
    assert all(s["ordered_sample_ids"] == ids for s in schedules.values())
    assert [s["optimizer_update_budget"] for s in schedules.values()] == [80, 10]


def test_schedule_evidence_drift_is_not_silently_replanned(tmp_path):
    records, config, _ = schedule_fixture(tmp_path)
    path = Path(config["batch_grouping_plan"]["path"])
    changed = json.loads(path.read_text())
    changed["profiles"]["32"]["batches"][0]["sample_ids"].reverse()
    path.write_text(json.dumps(changed))
    config["batch_grouping_plan"]["sha256"] = runner.sha256(path)
    with pytest.raises(ValueError, match="exposure order"):
        runner.prepare_schedules(records, config)


@pytest.mark.parametrize(
    "change", ["value", "dtype", "add", "remove", "make_persistent", "unpersist"]
)
def test_persistent_buffer_guard_detects_values_inventory_and_flags(change):
    import torch

    model = torch.nn.Module()
    model.register_buffer("kept", torch.tensor([1.0]))
    model.register_buffer("cache", torch.tensor([2.0]), persistent=False)
    before = runner.persistent_buffer_snapshot(model)
    assert set(before) == {"kept"}
    runner.assert_persistent_buffers_unchanged(model, before, torch)
    if change == "value":
        model.kept.add_(1)
    elif change == "dtype":
        model.kept = model.kept.to(torch.float64)
    elif change == "add":
        model.register_buffer("added", torch.tensor([3.0]))
    elif change == "remove":
        del model.kept
    elif change == "make_persistent":
        model._non_persistent_buffers_set.remove("cache")
    else:
        model._non_persistent_buffers_set.add("kept")
    with pytest.raises(RuntimeError, match="Persistent buffers"):
        runner.assert_persistent_buffers_unchanged(model, before, torch)


def test_nonpersistent_cache_is_not_mistaken_for_unsaved_model_state():
    import torch

    model = torch.nn.Module()
    model.register_buffer("cache", torch.tensor([2.0]), persistent=False)
    before = runner.persistent_buffer_snapshot(model)
    model.cache.add_(1)
    runner.assert_persistent_buffers_unchanged(model, before, torch)
