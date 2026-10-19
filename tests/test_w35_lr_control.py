import copy

import pytest

from scripts.w35_lr_control import ARMS, ORIGINAL, RECENT, paired_train_pack, phase_for_arm


def phase():
    return {"name": "adapter_only_small_fit", "train_roles": list(RECENT),
            "top_decoder_layer_count": 0, "learning_rates": dict(RECENT)}


def test_only_rates_change_without_mutating_source():
    source = phase()
    before = copy.deepcopy(source)
    control = phase_for_arm(source, ARMS[0])
    conservative = phase_for_arm(source, ARMS[1])
    assert control == source == before
    assert conservative.pop("learning_rates") == ORIGINAL
    assert conservative == {k: v for k, v in source.items() if k != "learning_rates"}
    assert RECENT["w25_summary_adapter"] == ORIGINAL["w25_summary_adapter"]
    for role in set(RECENT) - {"w25_summary_adapter"}:
        assert RECENT[role] / ORIGINAL[role] == pytest.approx(10)


@pytest.mark.parametrize("change", ["roles", "decoder", "rates", "arm"])
def test_contract_drift_rejected(change):
    source = phase()
    arm = ARMS[0]
    if change == "roles":
        source["train_roles"].append("router")
    elif change == "decoder":
        source["top_decoder_layer_count"] = 1
    elif change == "rates":
        source["learning_rates"]["lora"] = 1e-4
    else:
        arm = "unregistered"
    with pytest.raises((ValueError, PermissionError)):
        phase_for_arm(source, arm)


def test_pack_preserves_same_train_objects_and_parent_identity():
    source = {"fit": [object()], "monitor": [object()], "fit_probe": [object()]}
    pack = {"config_sha256": "source", "context": object(),
            "arms": {"format_aligned": source}}
    paired = paired_train_pack(pack, "source", "new")
    assert paired["context"] is pack["context"]
    assert all(paired["arms"][arm] is source for arm in ARMS)
    assert pack["config_sha256"] == "source"
    with pytest.raises(ValueError):
        paired_train_pack(pack, "wrong", "new")
