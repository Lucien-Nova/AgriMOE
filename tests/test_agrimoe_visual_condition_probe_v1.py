from contextlib import contextmanager
from copy import deepcopy
from types import SimpleNamespace

import pytest

from scripts import agrimoe_visual_condition_probe_v1 as probe


def rows(value=2.0):
    return [{"matrix": [[value, 8.0], [9.0, value]]} for _ in range(2)]


class Bridge:
    _suppress_visual_prefix = False
    moe_controller = None

    @contextmanager
    def without_visual_prefix(self):
        previous = self._suppress_visual_prefix
        self._suppress_visual_prefix = True
        try:
            yield
        finally:
            self._suppress_visual_prefix = previous


def test_order_views_and_prefix_state_are_fixed():
    model = Bridge()
    calls = []

    def evaluate(view):
        calls.append((view, model._suppress_visual_prefix))
        return rows(1.0 if model._suppress_visual_prefix else 2.0)

    result = probe.collect_conditions(model, evaluate)
    assert calls == [("correct", False), ("correct", False), ("zero_visual", False),
                     ("wrong_visual", False), ("correct", True)]
    assert result["measurement_order"] == list(probe.CONDITIONS)
    assert result["callback_calls"] == 5
    summary = probe.summarize_conditions(result["measurements"])
    assert summary["alternative_minus_correct"]["no_prefix"] == -1.0
    assert model._suppress_visual_prefix is False


def test_summary_has_per_pair_values_and_no_promotion():
    values = {name: rows() for name in probe.CONDITIONS}
    values["wrong_visual"][0]["matrix"][0][0] = 4.0
    result = probe.summarize_conditions(values)
    assert result["mean_crop_ce"]["wrong_visual"] == 2.5
    assert result["per_pair_alternative_minus_correct"]["wrong_visual"] == [1.0, 0.0]
    for key in ("promote", "claim_sota", "independent_confirmation"):
        assert result[key] is False
    assert "not model-wide text-only" in result["no_prefix_interpretation"]


def test_replay_cannot_hide_canceling_cell_errors_or_callback_aliases():
    shared = rows()
    calls = []

    def evaluate(view):
        calls.append(view)
        if len(calls) == 2:
            shared[0]["matrix"][0][0] += 0.1
            shared[0]["matrix"][1][1] -= 0.1
        return shared

    with pytest.raises(ValueError, match="replay differs at a matrix cell"):
        probe.collect_conditions(Bridge(), evaluate)
    assert len(calls) == 2


def test_off_diagonal_replay_is_checked():
    values = {name: rows() for name in probe.CONDITIONS}
    values["correct_replay"][0]["matrix"][0][1] += 1.0
    with pytest.raises(ValueError, match="replay differs"):
        probe.summarize_conditions(values)


def test_replay_uses_registered_additive_tolerance():
    values = {name: rows(2.0) for name in probe.CONDITIONS}
    values["correct_replay"][0]["matrix"][0][0] += 2.5e-5
    probe.summarize_conditions(values)
    with pytest.raises(ValueError, match="replay differs"):
        probe.summarize_conditions(values, atol=0.0, rtol=0.0)


@pytest.mark.parametrize("value", [True, False, float("nan"), float("inf"), -0.1, "2", None])
def test_invalid_nll_is_rejected(value):
    values = rows()
    values[0]["matrix"][0][0] = value
    with pytest.raises(ValueError, match="finite nonnegative"):
        probe.normalize_rows(values)


@pytest.mark.parametrize("value", [None, [], rows()[:1], [{"matrix": [[1.0]]}] * 2,
                                   [{"matrix": [[1.0, 2.0], [3.0, 4.0]], "extra": 0}] * 2])
def test_shape_or_extra_fields_rejected(value):
    with pytest.raises(ValueError):
        probe.normalize_rows(value)


def test_missing_and_extra_conditions_rejected():
    values = {name: rows() for name in probe.CONDITIONS}
    for name in probe.CONDITIONS:
        broken = deepcopy(values)
        del broken[name]
        with pytest.raises(ValueError, match="five fixed"):
            probe.summarize_conditions(broken)
    with pytest.raises(ValueError, match="five fixed"):
        probe.summarize_conditions({**values, "after_update": rows()})


@pytest.mark.parametrize("value", [True, float("inf"), -1.0, "0.1"])
def test_invalid_replay_tolerance_fails_before_callback(value):
    with pytest.raises(ValueError, match="Replay atol"):
        probe.collect_conditions(Bridge(), lambda view: pytest.fail("callback reached"), atol=value)


def test_no_prefix_exception_restores_state_without_retry():
    model = Bridge()
    calls = []

    def evaluate(view):
        calls.append(view)
        if model._suppress_visual_prefix:
            raise RuntimeError("synthetic decoder failure")
        return rows()

    with pytest.raises(RuntimeError, match="synthetic decoder failure"):
        probe.collect_conditions(model, evaluate)
    assert len(calls) == 5
    assert model._suppress_visual_prefix is False


def test_suppressed_start_and_missing_interface_fail_before_callback():
    model = Bridge()
    model._suppress_visual_prefix = True
    for invalid in (model, SimpleNamespace(_suppress_visual_prefix=False), SimpleNamespace()):
        with pytest.raises(ValueError):
            probe.collect_conditions(invalid, lambda view: pytest.fail("callback reached"))
    assert model._suppress_visual_prefix is True


def test_callback_mutation_is_rejected_and_flag_restored():
    model = Bridge()

    def evaluate(view):
        model._suppress_visual_prefix = True
        return rows()

    with pytest.raises(ValueError, match="changed prefix suppression"):
        probe.collect_conditions(model, evaluate)
    assert model._suppress_visual_prefix is False


def test_broken_context_is_rejected_before_its_callback():
    class BrokenBridge(Bridge):
        @contextmanager
        def without_visual_prefix(self):
            yield

    calls = []
    with pytest.raises(ValueError, match="did not suppress"):
        probe.collect_conditions(BrokenBridge(), lambda view: calls.append(view) or rows())
    assert len(calls) == 4


def test_visual_side_channels_are_reported_not_claimed_removed():
    model = Bridge()
    model.decoder_visual_summary_adapter = object()
    model.decoder_expert_feature_adapter = object()
    model.moe_controller = object()
    result = probe.collect_conditions(model, lambda view: rows())
    assert result["visual_side_channels"] == {
        "decoder_visual_summary_adapter_present": True,
        "decoder_expert_feature_adapter_present": True,
        "moe_controller_present": True,
        "model_wide_text_only_verified": False,
    }


def test_huge_scalar_rejected_and_large_finite_means_do_not_overflow():
    with pytest.raises(ValueError, match="finite nonnegative"):
        probe.normalize_rows(rows(10 ** 1000))
    values = {name: rows(1e308) for name in probe.CONDITIONS}
    assert probe.summarize_conditions(values)["mean_crop_ce"]["correct"] == 1e308
    with pytest.raises(ValueError, match="tolerance overflow"):
        probe.summarize_conditions(values, rtol=1e308)


def test_visual_side_channel_identity_cannot_change_between_conditions():
    model = Bridge()

    def evaluate(view):
        model.moe_controller = object()
        return rows()

    with pytest.raises(ValueError, match="changed a visual side-channel"):
        probe.collect_conditions(model, evaluate)
    assert model._suppress_visual_prefix is False


def test_malformed_measurement_container_rejected():
    with pytest.raises(ValueError, match="five fixed"):
        probe.summarize_conditions(None)


def test_actual_bridge_context_supports_the_measurement_helper():
    from types import MethodType

    from agrimoe.models.language.qwen_bridge import QwenVisionLanguageBridge

    model = SimpleNamespace(_suppress_visual_prefix=False)
    model.without_visual_prefix = MethodType(QwenVisionLanguageBridge.without_visual_prefix, model)
    result = probe.collect_conditions(model, lambda view: rows())
    assert result["callback_calls"] == 5
    assert model._suppress_visual_prefix is False


def test_collection_does_not_summarize_before_outer_sealing(monkeypatch):
    monkeypatch.setattr(probe, "summarize_conditions", lambda *args, **kwargs:
                        pytest.fail("summary before outer measurement seal"))
    result = probe.collect_conditions(Bridge(), lambda view: rows())
    assert "summary" not in result
    assert set(result["measurements"]) == set(probe.CONDITIONS)
