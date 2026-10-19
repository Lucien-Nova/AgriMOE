from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

from scripts import evaluate_uft_r2s_w28_formal as formal_w28


class FakeBridge:
    def __init__(self) -> None:
        self.adapter = torch.nn.Identity()
        self.decoder_visual_summary_adapter = self.adapter
        self.adapter_states: list[bool] = []

    def __call__(self, batch: object) -> dict[str, object]:
        self.adapter_states.append(self.decoder_visual_summary_adapter is self.adapter)
        return {"batch": batch}

    def score_candidate_first_tokens(self, batch: object, candidates: object) -> list:
        self.adapter_states.append(self.decoder_visual_summary_adapter is self.adapter)
        return [[-2.0, -1.0]]

    def score_candidate_answers(self, batch: object, candidates: object) -> list:
        self.adapter_states.append(self.decoder_visual_summary_adapter is self.adapter)
        return [[0.0, -0.1]]

    def generate(self, batch: object, *, max_new_tokens: int) -> list[str]:
        self.adapter_states.append(self.decoder_visual_summary_adapter is self.adapter)
        return ["generated"]


def source(*, letters: tuple[str, ...] = ()) -> SimpleNamespace:
    return SimpleNamespace(valid_letters=letters)


def test_candidate_decoder_enables_w25_and_applies_prior() -> None:
    bridge = FakeBridge()
    output = formal_w28.decode_stage2_batch(
        bridge=bridge,
        adapter=bridge.adapter,
        stage2_batch=object(),
        sources=[source()],
        prompts=[SimpleNamespace(max_new_tokens=32)],
        decoder="train_candidate_likelihood",
        group_key="group",
        candidate_groups={
            "group": {
                "train_candidates": [
                    {"answer": "rare", "count": 1},
                    {"answer": "common", "count": 9},
                ]
            }
        },
        selector={"group": "0.5"},
    )

    assert output[1] == ["common"]
    assert output[4:] == ("0.5", True)
    assert bridge.adapter_states == [True, True]
    assert bridge.decoder_visual_summary_adapter is bridge.adapter


@pytest.mark.parametrize("decoder", ["constrained_first_token", "greedy_generation"])
def test_base_decoders_disable_w25_and_restore_it(decoder: str) -> None:
    bridge = FakeBridge()
    result = formal_w28.decode_stage2_batch(
        bridge=bridge,
        adapter=bridge.adapter,
        stage2_batch=object(),
        sources=[source(letters=("A", "B"))],
        prompts=[SimpleNamespace(max_new_tokens=32)],
        decoder=decoder,
        group_key=None,
        candidate_groups={},
        selector={},
    )

    assert result[-1] is False
    assert not any(bridge.adapter_states)
    assert bridge.decoder_visual_summary_adapter is bridge.adapter


def test_majority_selector_uses_train_counts() -> None:
    bridge = FakeBridge()
    result = formal_w28.decode_stage2_batch(
        bridge=bridge,
        adapter=bridge.adapter,
        stage2_batch=object(),
        sources=[source()],
        prompts=[SimpleNamespace(max_new_tokens=32)],
        decoder="train_candidate_likelihood",
        group_key="group",
        candidate_groups={
            "group": {
                "train_candidates": [
                    {"answer": "low", "count": 2},
                    {"answer": "high", "count": 8},
                ]
            }
        },
        selector={"group": "majority"},
    )

    assert result[1] == ["high"]
    assert result[3] == [None]


def test_development_gate_requires_selector_for_every_group() -> None:
    result = {
        "status": formal_w28.EXPECTED_DEVELOPMENT_STATUS,
        "paper_gate_passed": True,
        "sample_count": 1018,
        "decision_checks": {"all": True},
        "policy_audit": {
            "model_forwards": 0,
            "parameter_updates": 0,
            "retained_or_test_forwards": 0,
            "formal_test_forwards": 0,
        },
        "calibration": {"weight_grid": ["0.0", "majority"]},
        "final_selector": {"group": "0.0"},
    }
    assert formal_w28.validate_development_gate(result, {"group": {}}) == {
        "group": "0.0"
    }

    result["final_selector"] = {}
    with pytest.raises(ValueError, match="frozen passing Development gate"):
        formal_w28.validate_development_gate(result, {"group": {}})
