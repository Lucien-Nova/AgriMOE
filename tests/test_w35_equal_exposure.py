"""Synthetic-only coverage of equal-exposure schedules and resource admission."""

import copy

import pytest

from scripts.w35_equal_exposure import (
    ACCUMULATION,
    ARMS,
    CHECK_EXPOSURES,
    EXPOSURE_CAP,
    common_exposure_snapshots,
    exposure_schedule,
    is_monitor_step,
    paired_pack,
    phase_for_profile,
    resource_readiness,
)
from scripts.w35_lr_control import ORIGINAL, RECENT, phase_for_arm


@pytest.fixture
def sample_ids():
    return [f"sample-{index:03d}" for index in range(319, -1, -1)]


@pytest.fixture
def source_phase():
    return {
        "name": "adapter_only_small_fit",
        "train_roles": list(RECENT),
        "top_decoder_layer_count": 0,
        "learning_rates": dict(RECENT),
        "metadata": {"tags": ["synthetic"]},
    }


@pytest.fixture
def summaries():
    return {
        "accumulation_4": {
            "snapshots": [
                {"exposures": 0, "step": 0},
                {"exposures": 64, "step": 16},
                {"exposures": 128, "step": 32},
            ]
        },
        "accumulation_32": {
            "snapshots": [
                {"exposures": 0, "step": 0},
                {"exposures": 64, "step": 2},
                {"exposures": 128, "step": 4},
            ]
        },
    }


@pytest.fixture
def resource_config():
    return {
        "allowed_cotenant": {
            "pid": 12,
            "start_ticks": 123,
            "script": "scripts/synthetic_llava.py",
            "job": "synthetic-llava",
        },
        "minimum_free_mib_at_launch": 24000,
        "minimum_free_mib_runtime": 3072,
    }


@pytest.fixture
def cotenant():
    return {
        "pid": 12,
        "start_ticks": "123",
        "argv": ["python", "scripts/synthetic_llava.py", "--job", "synthetic-llava"],
    }


def test_registered_constants():
    assert ARMS == ("accumulation_4", "accumulation_32")
    assert ACCUMULATION == {"accumulation_4": 4, "accumulation_32": 32}
    assert EXPOSURE_CAP == 320
    assert CHECK_EXPOSURES == (64, 128, 192, 256, 320)


def test_both_profiles_use_identical_registered_low_lr_and_deep_copy(source_phase):
    before = copy.deepcopy(source_phase)
    profiles = [phase_for_profile(source_phase, arm) for arm in ARMS]
    expected = phase_for_arm(source_phase, "original_adapter_lr")
    assert profiles[0] == profiles[1] == expected
    assert all(profile["learning_rates"] == ORIGINAL for profile in profiles)
    assert source_phase == before
    profiles[0]["learning_rates"]["lora"] = 999
    profiles[0]["train_roles"].append("synthetic-role")
    profiles[0]["metadata"]["tags"].append("changed")
    assert profiles[1] == expected
    assert source_phase == before


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("drift", ["rates", "roles", "decoder"])
def test_profile_reuses_source_registration_validation(source_phase, arm, drift):
    if drift == "rates":
        source_phase["learning_rates"]["lora"] = 1e-4
    elif drift == "roles":
        source_phase["train_roles"].append("router")
    else:
        source_phase["top_decoder_layer_count"] = 1
    before = copy.deepcopy(source_phase)
    with pytest.raises(PermissionError):
        phase_for_profile(source_phase, arm)
    assert source_phase == before


def test_unknown_arm_is_rejected_by_each_arm_api(sample_ids, source_phase):
    with pytest.raises(ValueError):
        phase_for_profile(source_phase, "original_adapter_lr")
    with pytest.raises(ValueError):
        exposure_schedule(sample_ids, "unregistered")
    with pytest.raises(ValueError):
        is_monitor_step(1, "unregistered")


def test_paired_pack_preserves_payload_and_context_identity_without_mutation():
    payload = {"fit": ["fit-0"], "monitor": ["monitor-0"], "fit_probe": ["probe-0"]}
    pack = {
        "config_sha256": "synthetic-source",
        "context": {"nested": ["context-0"]},
        "arms": {"format_aligned": payload, "unused": {"fit": ["other-0"]}},
    }
    before = copy.deepcopy(pack)
    paired = paired_pack(pack, "synthetic-source", "synthetic-config")
    assert paired["config_sha256"] == "synthetic-config"
    assert set(paired["arms"]) == set(ARMS)
    assert paired["arms"][ARMS[0]] is paired["arms"][ARMS[1]] is payload
    assert paired["context"] is pack["context"]
    assert pack == before
    with pytest.raises(ValueError):
        paired_pack(pack, "changed-source", "synthetic-config")
    assert pack == before


@pytest.mark.parametrize("missing", ["config_sha256", "context", "format_aligned"])
def test_incomplete_pack_is_rejected(missing):
    pack = {"config_sha256": "source", "context": {}, "arms": {"format_aligned": {}}}
    if missing == "format_aligned":
        del pack["arms"][missing]
    else:
        del pack[missing]
    with pytest.raises(KeyError):
        paired_pack(pack, "source", "config")


@pytest.mark.parametrize(
    "arm, accumulation, budget, checkpoint_steps",
    [
        ("accumulation_4", 4, 80, [16, 32, 48, 64, 80]),
        ("accumulation_32", 32, 10, [2, 4, 6, 8, 10]),
    ],
)
def test_schedule_preserves_exact_order_and_full_budget(
    sample_ids, arm, accumulation, budget, checkpoint_steps
):
    before = list(sample_ids)
    schedule = exposure_schedule(sample_ids, arm)
    assert schedule == {
        "accumulation": accumulation,
        "optimizer_update_budget": budget,
        "ordered_sample_ids": before,
        "checkpoints": [
            {"exposures": exposure, "step": step}
            for exposure, step in zip((64, 128, 192, 256, 320), checkpoint_steps)
        ],
    }
    assert budget * accumulation == len(sample_ids) == 320
    assert [step for step in range(1, budget + 1) if is_monitor_step(step, arm)] == (
        checkpoint_steps
    )
    schedule["ordered_sample_ids"][0] = "changed"
    assert sample_ids == before


def test_both_schedules_use_identical_original_sample_plan(sample_ids):
    schedules = [exposure_schedule(sample_ids, arm) for arm in ARMS]
    assert schedules[0]["ordered_sample_ids"] == schedules[1]["ordered_sample_ids"] == sample_ids
    assert exposure_schedule(tuple(sample_ids), ARMS[0])["ordered_sample_ids"] == sample_ids


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("count", [0, 64, 319, 321, 640])
def test_schedule_requires_exactly_320_samples(arm, count):
    with pytest.raises(ValueError):
        exposure_schedule([f"sample-{index}" for index in range(count)], arm)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("invalid_id", ["", "   ", None, 12, True, b"sample", [], {}])
def test_schedule_requires_nonempty_string_ids(sample_ids, arm, invalid_id):
    sample_ids[-1] = invalid_id
    with pytest.raises(ValueError):
        exposure_schedule(sample_ids, arm)


@pytest.mark.parametrize("arm", ARMS)
def test_schedule_rejects_duplicate_ids_even_with_320_entries(sample_ids, arm):
    sample_ids[-1] = sample_ids[0]
    with pytest.raises(ValueError, match="unique"):
        exposure_schedule(sample_ids, arm)


@pytest.mark.parametrize("container", [set, frozenset, dict.fromkeys, iter])
def test_schedule_rejects_unordered_or_nonsequence_plans(sample_ids, container):
    with pytest.raises(ValueError):
        exposure_schedule(container(sample_ids), ARMS[0])


@pytest.mark.parametrize("invalid_plan", [None, 320, "a" * 320, b"a" * 320])
def test_schedule_rejects_non_plan_values(invalid_plan):
    with pytest.raises(ValueError):
        exposure_schedule(invalid_plan, ARMS[0])


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("step", [0, -1, True, False, 1.0, "1", None])
def test_monitor_step_requires_positive_int(arm, step):
    with pytest.raises(ValueError):
        is_monitor_step(step, arm)


@pytest.mark.parametrize("arm, over_budget", [("accumulation_4", 81), ("accumulation_32", 11)])
def test_monitor_step_rejects_updates_past_budget(arm, over_budget):
    with pytest.raises(ValueError):
        is_monitor_step(over_budget, arm)


def test_common_snapshots_compare_exposures_instead_of_optimizer_steps(summaries):
    before = copy.deepcopy(summaries)
    assert common_exposure_snapshots(summaries) == [64, 128]
    assert summaries == before


def test_common_snapshots_use_actual_intersection_ignore_metrics_and_sort(summaries):
    summaries[ARMS[0]]["snapshots"] = [
        {"exposures": 320, "step": 80, "metrics": {"synthetic_loss": 0}},
        {"exposures": 192, "step": 48, "metrics": {"synthetic_loss": 999}},
        {"exposures": 0, "step": 0},
        {"exposures": 128, "step": 32},
        {"exposures": 64, "step": 16},
    ]
    summaries[ARMS[1]]["snapshots"] = [
        {"exposures": 192, "step": 6, "metrics": {"synthetic_loss": 999}},
        {"exposures": 64, "step": 2},
        {"exposures": 0, "step": 0},
        {"exposures": 256, "step": 8, "metrics": {"synthetic_loss": 0}},
    ]
    before = copy.deepcopy(summaries)
    assert common_exposure_snapshots(summaries) == [64, 192]
    assert summaries == before


def test_common_snapshots_allow_early_stop_at_first_checkpoint(summaries):
    summaries[ARMS[1]]["snapshots"].pop()
    assert common_exposure_snapshots(summaries) == [64]


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("required", [0, 64])
def test_each_arm_requires_initial_and_first_exposure_snapshots(summaries, arm, required):
    summaries[arm]["snapshots"] = [
        snapshot for snapshot in summaries[arm]["snapshots"] if snapshot["exposures"] != required
    ]
    with pytest.raises(ValueError, match="0 and 64"):
        common_exposure_snapshots(summaries)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("index", [0, 1, 2])
def test_snapshots_reject_all_duplicate_exposures(summaries, arm, index):
    summaries[arm]["snapshots"].append(dict(summaries[arm]["snapshots"][index]))
    with pytest.raises(ValueError, match="Duplicate"):
        common_exposure_snapshots(summaries)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("exposures", [-64, 4, 32, 96, 384])
def test_snapshots_reject_unregistered_exposure_boundaries(summaries, arm, exposures):
    summaries[arm]["snapshots"].append(
        {"exposures": exposures, "step": exposures // ACCUMULATION[arm]}
    )
    with pytest.raises(ValueError):
        common_exposure_snapshots(summaries)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize(
    "snapshot",
    [
        {"exposures": 64, "step": 1},
        {"exposures": 64, "step": 64},
        {"exposures": 64, "step": -16},
        {"exposures": 64, "step": 16.0},
        {"exposures": 64.0, "step": 16},
        {"exposures": "64", "step": 16},
        {"exposures": 0, "step": 1},
        {"exposures": 0, "step": False},
        {"exposures": False, "step": 0},
        {"exposures": 64},
        {"step": 16},
        None,
    ],
)
def test_snapshots_reject_mismatched_or_noninteger_steps_and_exposures(summaries, arm, snapshot):
    summaries[arm]["snapshots"][1] = snapshot
    with pytest.raises(ValueError):
        common_exposure_snapshots(summaries)


@pytest.mark.parametrize("arm", ARMS)
def test_snapshots_require_both_registered_arms(summaries, arm):
    del summaries[arm]
    with pytest.raises(ValueError):
        common_exposure_snapshots(summaries)


def test_snapshots_reject_an_extra_arm(summaries):
    summaries["unregistered"] = {"snapshots": []}
    with pytest.raises(ValueError):
        common_exposure_snapshots(summaries)


@pytest.mark.parametrize("invalid", [None, {}, [], {"snapshots": ()}, {"snapshots": None}])
def test_snapshots_require_a_list_in_each_summary(summaries, invalid):
    summaries[ARMS[1]] = invalid
    with pytest.raises(ValueError):
        common_exposure_snapshots(summaries)


@pytest.mark.parametrize("starting, threshold", [(True, 24000), (False, 3072)])
@pytest.mark.parametrize("with_cotenant", [False, True])
def test_resource_thresholds_allow_absent_or_exact_cotenant(
    resource_config, cotenant, starting, threshold, with_cotenant
):
    processes = [cotenant] if with_cotenant else []
    before = copy.deepcopy((resource_config, processes))
    assert resource_readiness(resource_config, threshold, processes, starting=starting) == {
        "ready": True,
        "free_mib": threshold,
        "unknown_pids": [],
        "active_pids": [12] if with_cotenant else [],
    }
    below = resource_readiness(resource_config, threshold - 1, processes, starting=starting)
    assert below["ready"] is False
    assert below["free_mib"] == threshold - 1
    assert (resource_config, processes) == before


def test_resource_default_is_launch_threshold(resource_config):
    assert resource_readiness(resource_config, 24000, [])["ready"] is True
    assert resource_readiness(resource_config, 23999, [])["ready"] is False
    assert resource_readiness(resource_config, 3072, [])["ready"] is False


@pytest.mark.parametrize("ticks", [123, "123"])
def test_resource_accepts_proc_start_ticks_as_text_or_integer(resource_config, cotenant, ticks):
    cotenant["start_ticks"] = ticks
    assert resource_readiness(resource_config, 24000, [cotenant])["ready"] is True


@pytest.mark.parametrize("starting", [True, False])
@pytest.mark.parametrize(
    "change",
    [
        {"pid": 13},
        {"pid": "12"},
        {"pid": 12.0},
        {"start_ticks": "124"},
        {"start_ticks": None},
        {"argv": ["python", "scripts/other_llava.py", "--job", "synthetic-llava"]},
        {"argv": ["python", "scripts/synthetic_llava.py.bak", "--job", "synthetic-llava"]},
        {"argv": ["python", "scripts/synthetic_llava.py", "--job", "wrong"]},
        {"argv": ["python", "scripts/synthetic_llava.py", "--job", "wrong", "synthetic-llava"]},
        {"argv": ["python", "scripts/synthetic_llava.py", "synthetic-llava", "--job"]},
        {"argv": ["python", "scripts/synthetic_llava.py", "--job=synthetic-llava"]},
        {"argv": ["python", "scripts/synthetic_llava.py", "--job"]},
        {"argv": "python scripts/synthetic_llava.py --job synthetic-llava"},
        {"argv": []},
        {"argv": None},
    ],
)
def test_resource_rejects_pid_reuse_and_any_identity_drift(
    resource_config, cotenant, starting, change
):
    cotenant.update(change)
    result = resource_readiness(resource_config, 100000, [cotenant], starting=starting)
    assert result == {
        "ready": False,
        "free_mib": 100000,
        "unknown_pids": [cotenant["pid"]],
        "active_pids": [cotenant["pid"]],
    }


@pytest.mark.parametrize("starting", [True, False])
def test_resource_allows_only_own_pid_exception_and_reports_all_active_pids(
    resource_config, cotenant, starting
):
    own = {"pid": 77, "start_ticks": "456", "argv": ["python", "synthetic_runner.py"]}
    unknown = {"pid": 99, "start_ticks": "789", "argv": ["python", "other.py"]}
    result = resource_readiness(
        resource_config, 100000, [own, cotenant, unknown], own_pid=77, starting=starting
    )
    assert result["ready"] is False
    assert result["unknown_pids"] == [99]
    assert result["active_pids"] == [77, 12, 99]
    assert resource_readiness(
        resource_config, 24000, [own, cotenant], own_pid=77, starting=starting
    )["ready"] is True
    assert resource_readiness(
        resource_config, 24000, [own], own_pid=77, starting=starting
    )["ready"] is True
    assert resource_readiness(resource_config, 100000, [own])["unknown_pids"] == [77]
    assert resource_readiness(
        resource_config, 100000, [own], own_pid=78
    )["unknown_pids"] == [77]


@pytest.mark.parametrize("starting", [True, False])
def test_unknown_process_blocks_even_after_cotenant_exits(resource_config, starting):
    processes = [{"pid": 99, "start_ticks": None, "argv": []}]
    result = resource_readiness(resource_config, 100000, processes, starting=starting)
    assert result["ready"] is False
    assert result["unknown_pids"] == result["active_pids"] == [99]


@pytest.mark.parametrize("own_pid", [True, False, 0, -1, "77", 77.0])
def test_resource_own_pid_must_be_a_positive_integer(resource_config, own_pid):
    with pytest.raises(ValueError):
        resource_readiness(resource_config, 100000, [], own_pid=own_pid)
