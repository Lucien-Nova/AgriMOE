"""CPU-only serialization repair tests."""

import copy
from pathlib import Path

import pytest

from scripts import audit_w35_role_clip_outputs_v2 as repair


def analysis():
    return {"pairs": {"64": {"value": 1}, "128": {}, "192": {}}, "cases": {}}


def test_only_analysis_pair_keys_are_canonicalized():
    value = analysis()
    fixed = repair.canonical_analysis_json(
        copy.deepcopy(value), repair.ROOT / repair.v1.runner.OUTPUT / "analysis.json"
    )
    assert fixed == {"pairs": {64: {"value": 1}, 128: {}, 192: {}}, "cases": {}}
    assert value["pairs"].keys() == {"64", "128", "192"}
    other = {"pairs": {"64": {}}}
    assert repair.canonical_analysis_json(other, Path("/different/result.json")) is other


@pytest.mark.parametrize(
    "pairs",
    [None, {}, {"64": {}, "128": {}}, {"64": {}, "128": {}, "256": {}}, {64: {}, 128: {}, 192: {}}],
)
def test_unknown_serialization_shape_rejected(pairs):
    with pytest.raises(ValueError, match="serialized"):
        repair.canonical_analysis_json(
            {"pairs": pairs}, repair.ROOT / repair.v1.runner.OUTPUT / "analysis.json"
        )


def test_registration_closes_automatic_actions():
    value = repair.registration_template()
    assert value["repair"] == "json_integer_exposure_keys_only"
    assert not value["automatic_promotion"] and not value["automatic_training"]
    assert all(value[key] == 0 for key in repair.v1.ZERO)
    assert value["source_registration"] == repair.V1_REGISTRATION
