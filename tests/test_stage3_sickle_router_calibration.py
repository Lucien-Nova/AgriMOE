from torch import nn

from scripts.calibrate_stage3_sickle_router import (
    routing_calibration_checks,
    set_router_only_trainable,
)


class TinyBridge(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.language_model = nn.Module()
        layer = nn.Module()
        layer.mlp = nn.Module()
        layer.mlp.router = nn.Module()
        layer.mlp.router.projection = nn.Linear(4, 3)
        layer.mlp.condition_encoder = nn.Linear(4, 4)
        self.language_model.layer = layer
        self.other = nn.Linear(4, 4)


def _domain(loss: float, load: list[float], entropy: float = 0.9) -> dict:
    return {
        "loss": loss,
        "routing": {"expert_load": load, "normalized_entropy": entropy},
    }


def test_router_calibration_freezes_every_unrelated_parameter() -> None:
    bridge = TinyBridge()

    names = set_router_only_trainable(bridge)

    assert names
    for name, parameter in bridge.named_parameters():
        assert parameter.requires_grad == (name in names)


def test_calibration_gate_requires_one_candidate_for_both_tasks() -> None:
    domains = {
        "crop_rgb": _domain(1.0, [0.4, 0.3, 0.2, 0.1]),
        "crop_msi": _domain(1.0, [0.2, 0.3, 0.4, 0.1]),
        "transplant_rgb": _domain(1.0, [0.4, 0.3, 0.2, 0.1]),
        "transplant_msi": _domain(1.0, [0.2, 0.3, 0.4, 0.1]),
    }

    identity, checks = routing_calibration_checks(1.0, 0.9, domains)

    assert identity["candidate_expert"] == 2
    assert all(checks.values())
