import copy

import pytest
import torch

from scripts import w35_summary_lr as summary_lr
from scripts.w35_lr_control import RECENT


def phase():
    return {
        "name": "adapter_only_small_fit",
        "train_roles": list(RECENT),
        "top_decoder_layer_count": 0,
        "learning_rates": dict(RECENT),
    }


def fixture_model():
    return torch.nn.ParameterDict(
        {role: torch.nn.Parameter(torch.tensor([1.0, 2.0])) for role in summary_lr.ROLES}
    )


def test_only_summary_learning_rate_changes():
    source = phase()
    before = copy.deepcopy(source)
    control = summary_lr.phase_for_arm(source, summary_lr.ARMS[0])
    treatment = summary_lr.phase_for_arm(source, summary_lr.ARMS[1])
    assert source == before
    assert control["learning_rates"] == summary_lr.CONTROL_RATES
    assert treatment["learning_rates"] == summary_lr.LOW_SUMMARY_RATES
    changed = {
        role
        for role in summary_lr.ROLES
        if control["learning_rates"][role] != treatment["learning_rates"][role]
    }
    assert changed == {"w25_summary_adapter"}
    assert control["learning_rates"]["w25_summary_adapter"] == pytest.approx(2e-5)
    assert treatment["learning_rates"]["w25_summary_adapter"] == pytest.approx(2e-6)


@pytest.mark.parametrize("arm", ["unknown", "global_clip", "role_clip"])
def test_unknown_arm_rejected(arm):
    with pytest.raises(ValueError, match="Unregistered"):
        summary_lr.phase_for_arm(phase(), arm)


def test_both_arms_share_identical_records_and_schedule():
    records = {"fit": [object()], "monitor": [object()], "fit_probe": [object()]}
    source = {
        "config_sha256": "source",
        "context": object(),
        "arms": {"format_aligned": records},
    }
    paired = summary_lr.paired_train_pack(source, "source", "new")
    assert all(paired["arms"][arm] is records for arm in summary_lr.ARMS)
    ids = [str(index) for index in range(320)]
    schedules = [summary_lr.exposure_schedule(ids, arm) for arm in summary_lr.ARMS]
    assert schedules[0] == schedules[1]
    assert schedules[0]["optimizer_update_budget"] == 80


def test_global_clip_is_identical_for_both_arms_and_rng_neutral():
    models = [fixture_model(), fixture_model()]
    for model in models:
        for index, parameter in enumerate(model.values()):
            parameter.grad = torch.tensor([index + 1.0, 0.1])
    state = torch.get_rng_state().clone()
    audits = [
        summary_lr.clip_global(model, lambda name: name, arm, torch)[1]
        for model, arm in zip(models, summary_lr.ARMS)
    ]
    assert torch.equal(state, torch.get_rng_state())
    assert audits[0]["after"] == audits[1]["after"]
    assert all(audit["total_after"] <= 1.00001 for audit in audits)
    assert all(audit["global_budget"] == 1.0 for audit in audits)


def test_cotenant_requires_exact_process_identity_and_argv():
    argv = ["python", "/tmp/existing.py", "--seed", "42"]
    config = {
        "allowed_cotenant": {
            "pid": 123,
            "start_ticks": 456,
            "script": "/tmp/existing.py",
            "argv_sha256": summary_lr.argv_sha256(argv),
        },
        "minimum_free_mib_at_launch": 24000,
        "minimum_free_mib_runtime": 3072,
    }
    exact = [{"pid": 123, "start_ticks": "456", "argv": argv}]
    assert summary_lr.resource_readiness(config, 30000, exact)["ready"] is True
    changed = [{**exact[0], "argv": [*argv, "--changed"]}]
    result = summary_lr.resource_readiness(config, 30000, changed)
    assert result["ready"] is False and result["unknown_pids"] == [123]


def test_snapshot_intersection_uses_exposure_not_optimizer_selection():
    summaries = {
        summary_lr.ARMS[0]: {
            "snapshots": [
                {"step": 0, "exposures": 0},
                {"step": 16, "exposures": 64},
                {"step": 32, "exposures": 128},
            ]
        },
        summary_lr.ARMS[1]: {
            "snapshots": [
                {"step": 0, "exposures": 0},
                {"step": 16, "exposures": 64},
                {"step": 32, "exposures": 128},
                {"step": 48, "exposures": 192},
            ]
        },
    }
    assert summary_lr.common_exposure_snapshots(summaries) == [64, 128]
