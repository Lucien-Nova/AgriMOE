import copy

import pytest
import torch

from scripts import w35_accum32_horizon128 as horizon
from scripts.w35_lr_control import ORIGINAL, RECENT


def phase():
    return {
        "name": "adapter_only_small_fit",
        "train_roles": list(RECENT),
        "top_decoder_layer_count": 0,
        "learning_rates": dict(RECENT),
    }


def test_only_training_horizon_changes_from_accumulation32_source():
    source = phase()
    before = copy.deepcopy(source)
    result = horizon.phase_for_arm(source, horizon.ARMS[0])
    assert source == before
    assert result["learning_rates"] == ORIGINAL
    assert horizon.ACCUMULATION == {horizon.ARMS[0]: 32}
    assert horizon.EXPOSURE_CAP == 128
    assert horizon.CHECK_EXPOSURES == (64, 128)


def test_pack_uses_exact_format_aligned_objects():
    records = {"fit": [object()], "monitor": [object()], "fit_probe": [object()]}
    source = {"config_sha256": "source", "context": object(), "arms": {"format_aligned": records}}
    result = horizon.single_train_pack(source, "source", "new")
    assert result["arms"][horizon.ARMS[0]] is records
    with pytest.raises(ValueError):
        horizon.single_train_pack(source, "wrong", "new")


def test_schedule_is_four_updates_with_two_boundaries():
    ids = [f"sample-{index}" for index in range(128)]
    plan = horizon.exposure_schedule(ids, horizon.ARMS[0])
    assert plan["optimizer_update_budget"] == 4
    assert plan["checkpoints"] == [{"exposures": 64, "step": 2}, {"exposures": 128, "step": 4}]
    assert horizon.is_monitor_step(2, horizon.ARMS[0])
    assert horizon.is_monitor_step(4, horizon.ARMS[0])


@pytest.mark.parametrize("ids", [["x"] * 128, [str(i) for i in range(127)], "not-a-list"])
def test_invalid_schedule_rejected(ids):
    with pytest.raises(ValueError):
        horizon.exposure_schedule(ids, horizon.ARMS[0])


def test_terminal_snapshots_require_full_horizon():
    complete = {
        horizon.ARMS[0]: {
            "snapshots": [
                {"step": 0, "exposures": 0},
                {"step": 2, "exposures": 64},
                {"step": 4, "exposures": 128},
            ]
        }
    }
    assert horizon.completed_exposure_snapshots(complete) == [64, 128]
    complete[horizon.ARMS[0]]["snapshots"].pop()
    with pytest.raises(ValueError):
        horizon.completed_exposure_snapshots(complete)


def test_global_clip_is_unit_l2():
    model = torch.nn.ParameterDict(
        {role: torch.nn.Parameter(torch.tensor([1.0, 2.0])) for role in RECENT}
    )
    for index, parameter in enumerate(model.values()):
        parameter.grad = torch.tensor([index + 1.0, 0.25])
    _, audit = horizon.clip_global(model, lambda name: name, horizon.ARMS[0], torch)
    assert audit["total_after"] <= 1.00001
    assert audit["any_clipped"]
