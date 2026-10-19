"""Synthetic metadata only: no checkpoint loading, model execution or dataset access."""

import copy
from pathlib import Path

import pytest

from scripts.w35_equal_exposure import ACCUMULATION, ARMS, CHECK_EXPOSURES
from scripts.w35_equal_exposure_outputs import build_output_cases, validate_snapshot_header

TRAIN_SHA = "a" * 64
SCOPE = "Train-only equal-exposure diagnostic; not deployable"


@pytest.fixture
def output_path(tmp_path):
    return tmp_path / "synthetic-output"


@pytest.fixture
def training(output_path):
    return {
        "status": "TRAIN_EQUAL_EXPOSURE_CONTROLLED_COMPLETED",
        "config_sha256": TRAIN_SHA,
        "development_forwards": 0,
        "test_forwards": 0,
        "automatic_model_replacement": False,
        "common_exposures": list(CHECK_EXPOSURES),
        "arms": {
            arm: {
                "checks": {
                    "frozen_parameters_unchanged": True,
                    "persistent_buffers_unchanged": True,
                },
                "snapshots": [
                    {
                        "exposures": exposure,
                        "step": exposure // ACCUMULATION[arm],
                        "path": str(
                            (output_path / (
                                f"{arm}_step_{exposure // ACCUMULATION[arm]:04d}_delta.pt"
                            )).resolve()
                        ),
                        "sha256": f"{(index + 1) * 1000 + exposure:064x}",
                    }
                    for exposure in (0, *CHECK_EXPOSURES)
                ],
            }
            for index, arm in enumerate(ARMS)
        },
    }


@pytest.fixture
def parent():
    return {"path": "/synthetic/parent.pt", "sha256": "b" * 64}


@pytest.fixture
def header_args(parent):
    return {"arm": ARMS[0], "step": 16, "exposures": 64, "train_sha": TRAIN_SHA, "parent": parent}


@pytest.fixture
def payload(parent):
    return {
        "format_version": 1,
        "scope": SCOPE,
        "config_sha256": TRAIN_SHA,
        "parent": copy.deepcopy(parent),
        "arm": ARMS[0],
        "optimizer_updates": 16,
        "sample_exposures": 64,
        "model_state": {"synthetic_weight": "tensor validation is deliberately external"},
    }


def test_cases_include_parent_and_every_fixed_boundary_in_exposure_arm_order(training, output_path):
    before = copy.deepcopy(training)
    cases = build_output_cases(training, TRAIN_SHA, output_path)
    assert cases[0] == {
        "name": "parent", "arm": None, "sample_exposures": 0, "optimizer_updates": 0, "delta": None,
    }
    expected_order = [
        ("accumulation_4", 64, 16), ("accumulation_32", 64, 2),
        ("accumulation_4", 128, 32), ("accumulation_32", 128, 4),
        ("accumulation_4", 192, 48), ("accumulation_32", 192, 6),
        ("accumulation_4", 256, 64), ("accumulation_32", 256, 8),
        ("accumulation_4", 320, 80), ("accumulation_32", 320, 10),
    ]
    assert [(case["arm"], case["sample_exposures"], case["optimizer_updates"])
            for case in cases[1:]] == expected_order
    for case, (arm, exposure, step) in zip(cases[1:], expected_order):
        snapshot = next(s for s in training["arms"][arm]["snapshots"] if s["exposures"] == exposure)
        assert case == {
            "name": f"{arm}_exposure_{exposure:04d}",
            "arm": arm,
            "sample_exposures": exposure,
            "optimizer_updates": step,
            "delta": {
                "path": str((output_path / f"{arm}_step_{step:04d}_delta.pt").resolve()),
                "sha256": snapshot["sha256"],
            },
        }
    cases[1]["delta"]["sha256"] = "changed"
    assert training == before
    assert not output_path.exists()


@pytest.mark.parametrize(
    "key, value",
    [
        ("status", "COMPLETED"), ("status", "TRAIN_EQUAL_EXPOSURE_CONTROLLED_RUNNING"),
        ("status", True), ("status", None), ("config_sha256", "c" * 64),
        ("config_sha256", None), ("automatic_model_replacement", True),
        ("automatic_model_replacement", 0), ("automatic_model_replacement", None),
        ("automatic_model_replacement", "False"),
    ],
)
def test_cases_reject_false_completion_or_registration_drift(training, output_path, key, value):
    training[key] = value
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize("key", ["development_forwards", "test_forwards"])
@pytest.mark.parametrize("value", [False, True, 0.0, "0", None, -1, 1])
def test_forward_counts_must_be_integer_zero(training, output_path, key, value):
    training[key] = value
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize(
    "key",
    ["status", "config_sha256", "development_forwards", "test_forwards",
     "automatic_model_replacement", "arms", "common_exposures"],
)
def test_cases_reject_missing_required_training_fields(training, output_path, key):
    del training[key]
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize(
    "invalid", [None, [], {"status": "TRAIN_EQUAL_EXPOSURE_CONTROLLED_COMPLETED"}]
)
def test_status_alone_cannot_claim_completed_training(output_path, invalid):
    with pytest.raises(ValueError):
        build_output_cases(invalid, TRAIN_SHA, output_path)


@pytest.mark.parametrize("arm", ARMS)
def test_cases_require_both_arms(training, output_path, arm):
    del training["arms"][arm]
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


def test_cases_reject_unregistered_arm(training, output_path):
    training["arms"]["unregistered"] = copy.deepcopy(training["arms"][ARMS[0]])
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("key", ["frozen_parameters_unchanged", "persistent_buffers_unchanged"])
@pytest.mark.parametrize("value", [False, 0, 1, None, "True"])
def test_frozen_state_checks_require_literal_true(training, output_path, arm, key, value):
    training["arms"][arm]["checks"][key] = value
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize(
    "key", ["checks", "frozen_parameters_unchanged", "persistent_buffers_unchanged"]
)
def test_frozen_state_checks_cannot_be_omitted(training, output_path, key):
    if key == "checks":
        del training["arms"][ARMS[1]][key]
    else:
        del training["arms"][ARMS[1]]["checks"][key]
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize(
    "declared",
    [[], None, (64, 128, 192, 256, 320), [64, 128], [320, 256, 192, 128, 64],
     [0, 64, 128, 192, 256, 320], [64, 64, 128, 192, 256, 320],
     [64.0, 128, 192, 256, 320], [True, 128, 192, 256, 320]],
)
def test_declared_common_exposures_must_exactly_match_actual_boundaries(
    training, output_path, declared
):
    training["common_exposures"] = declared
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("exposure", [0, 64, 128])
def test_missing_required_or_declared_snapshot_is_rejected(training, output_path, arm, exposure):
    training["arms"][arm]["snapshots"] = [
        s for s in training["arms"][arm]["snapshots"] if s["exposures"] != exposure
    ]
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize("index", [0, 1, 2])
def test_duplicate_snapshots_are_rejected(training, output_path, index):
    snapshots = training["arms"][ARMS[1]]["snapshots"]
    snapshots.append(dict(snapshots[index]))
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize(
    "key, value",
    [("step", 2), ("step", 16.0), ("step", True), ("exposures", 128),
     ("exposures", 64.0), ("exposures", True), ("exposures", 96)],
)
def test_cases_reuse_snapshot_step_and_exposure_validation(training, output_path, key, value):
    training["arms"][ARMS[0]]["snapshots"][1][key] = value
    with pytest.raises(ValueError):
        build_output_cases(training, TRAIN_SHA, output_path)


def test_unequal_final_updates_use_only_actual_shared_exposures(training, output_path):
    training["arms"][ARMS[0]]["snapshots"].reverse()
    training["arms"][ARMS[1]]["snapshots"] = [
        s for s in reversed(training["arms"][ARMS[1]]["snapshots"]) if s["exposures"] <= 128
    ]
    training["common_exposures"] = [64, 128]
    cases = build_output_cases(training, TRAIN_SHA, output_path)
    assert [(c["arm"], c["sample_exposures"], c["optimizer_updates"]) for c in cases[1:]] == [
        (ARMS[0], 64, 16), (ARMS[1], 64, 2), (ARMS[0], 128, 32), (ARMS[1], 128, 4),
    ]


def test_metrics_and_failed_ce_never_filter_diagnostic_cases(training, output_path):
    expected = build_output_cases(training, TRAIN_SHA, output_path)
    for summary in training["arms"].values():
        summary.update({
            "engineering_checks_passed": False,
            "monitor_candidate_available": False,
            "ce_accepted": False,
            "before": object(), "after": object(), "best_monitor_metrics": object(),
            "best_step": 1, "best_exposures": 4,
            "best_checkpoint": {"path": "best_monitor_delta.pt", "sha256": "c" * 64},
        })
        for snapshot in summary["snapshots"]:
            snapshot["metrics"] = object()
            snapshot["ce_accepted"] = False
    assert build_output_cases(training, TRAIN_SHA, output_path) == expected


@pytest.mark.parametrize(
    "replacement",
    ["best_monitor_delta.pt", "accumulation_4_diagnostic_delta.pt",
     "accumulation_4_step_0032_delta.pt", "accumulation_32_step_0016_delta.pt",
     "other/accumulation_4_step_0016_delta.pt"],
)
def test_cases_reject_alternative_checkpoint_paths(training, output_path, replacement):
    training["arms"][ARMS[0]]["snapshots"][1]["path"] = str(output_path / replacement)
    with pytest.raises(ValueError, match="path"):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize("kind", ["relative", "path_object", "alias", "missing", "none"])
def test_snapshot_path_must_be_the_exact_resolved_string(training, output_path, kind):
    snapshot = training["arms"][ARMS[0]]["snapshots"][1]
    if kind == "relative":
        snapshot["path"] = "accumulation_4_step_0016_delta.pt"
    elif kind == "path_object":
        snapshot["path"] = Path(snapshot["path"])
    elif kind == "alias":
        snapshot["path"] = str(output_path / ".." / output_path.name / Path(snapshot["path"]).name)
    elif kind == "missing":
        del snapshot["path"]
    else:
        snapshot["path"] = None
    with pytest.raises(ValueError, match="path"):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize("sha", [None, True, 64, "", "a" * 63, "a" * 65, "A" * 64,
                                 "g" * 64, "a" * 63 + "\n", b"a" * 64])
def test_snapshot_hash_requires_exact_lowercase_sha256(training, output_path, sha):
    training["arms"][ARMS[1]]["snapshots"][1]["sha256"] = sha
    with pytest.raises(ValueError, match="SHA256"):
        build_output_cases(training, TRAIN_SHA, output_path)


def test_missing_snapshot_hash_cannot_fall_back_to_best_checkpoint(training, output_path):
    summary = training["arms"][ARMS[0]]
    del summary["snapshots"][1]["sha256"]
    summary["best_checkpoint"] = {"path": "best_monitor_delta.pt", "sha256": "a" * 64}
    with pytest.raises(ValueError, match="SHA256"):
        build_output_cases(training, TRAIN_SHA, output_path)


@pytest.mark.parametrize("arm", ARMS)
@pytest.mark.parametrize("exposures", [0, *CHECK_EXPOSURES])
def test_header_accepts_all_registered_boundaries_without_tensor_validation(
    payload, header_args, arm, exposures
):
    step = exposures // ACCUMULATION[arm]
    header_args.update(arm=arm, step=step, exposures=exposures)
    payload.update(arm=arm, optimizer_updates=step, sample_exposures=exposures)
    before = copy.deepcopy((payload, header_args))
    assert validate_snapshot_header(payload, **header_args) is None
    assert (payload, header_args) == before


@pytest.mark.parametrize(
    "key, value",
    [("format_version", True), ("format_version", 1.0), ("format_version", "1"),
     ("format_version", 2), ("config_sha256", "c" * 64), ("config_sha256", None),
     ("arm", ARMS[1]), ("arm", "unregistered"),
     ("optimizer_updates", 2), ("optimizer_updates", 16.0), ("optimizer_updates", "16"),
     ("sample_exposures", 128), ("sample_exposures", 64.0), ("sample_exposures", "64")],
)
def test_header_rejects_identity_drift_and_numeric_coercion(payload, header_args, key, value):
    payload[key] = value
    with pytest.raises(ValueError):
        validate_snapshot_header(payload, **header_args)


@pytest.mark.parametrize("key", ["optimizer_updates", "sample_exposures"])
@pytest.mark.parametrize("value", [False, 0.0])
def test_zero_snapshot_header_rejects_bool_and_float_zero(payload, header_args, key, value):
    header_args.update(step=0, exposures=0)
    payload.update(optimizer_updates=0, sample_exposures=0)
    payload[key] = value
    with pytest.raises(ValueError):
        validate_snapshot_header(payload, **header_args)


@pytest.mark.parametrize(
    "step, exposures",
    [(False, 0), (0, False), (0.0, 0), (0, 0.0), ("16", 64), (16, "64"),
     (2, 64), (16, 128), (1, 4), (24, 96), (-16, -64), (96, 384)],
)
def test_expected_header_boundary_must_also_be_valid(payload, header_args, step, exposures):
    header_args.update(step=step, exposures=exposures)
    payload.update(optimizer_updates=step, sample_exposures=exposures)
    with pytest.raises(ValueError):
        validate_snapshot_header(payload, **header_args)


def test_header_rejects_unregistered_expected_arm(payload, header_args):
    header_args["arm"] = payload["arm"] = "unregistered"
    with pytest.raises(ValueError):
        validate_snapshot_header(payload, **header_args)


@pytest.mark.parametrize(
    "scope",
    [None, "", "Train-only controlled diagnostic final state, not deployable",
     "Train-only equal-exposure diagnostic; not deployable ", "best_monitor_delta",
     "Train-only equal-exposure diagnostic, not deployable"],
)
def test_header_requires_exact_training_snapshot_scope(payload, header_args, scope):
    payload["scope"] = scope
    with pytest.raises(ValueError, match="scope"):
        validate_snapshot_header(payload, **header_args)


@pytest.mark.parametrize("change", ["missing_key", "extra_key", "path", "sha", "not_dict"])
def test_header_parent_must_match_entire_registered_dict(payload, header_args, change):
    if change == "missing_key":
        del payload["parent"]["sha256"]
    elif change == "extra_key":
        payload["parent"]["extra"] = True
    elif change == "not_dict":
        payload["parent"] = list(payload["parent"].items())
    else:
        payload["parent"]["path" if change == "path" else "sha256"] = "changed"
    with pytest.raises(ValueError, match="parent"):
        validate_snapshot_header(payload, **header_args)


@pytest.mark.parametrize("parent", [None, [], "parent"])
def test_expected_parent_must_be_a_dict(payload, header_args, parent):
    header_args["parent"] = payload["parent"] = parent
    with pytest.raises(ValueError, match="parent"):
        validate_snapshot_header(payload, **header_args)


@pytest.mark.parametrize("state", [None, {}, [], "tensor", False])
def test_header_requires_nonempty_model_state_dict(payload, header_args, state):
    payload["model_state"] = state
    with pytest.raises(ValueError, match="model_state"):
        validate_snapshot_header(payload, **header_args)


@pytest.mark.parametrize(
    "key",
    ["format_version", "scope", "config_sha256", "parent", "arm", "optimizer_updates",
     "sample_exposures", "model_state"],
)
def test_header_requires_every_registered_field(payload, header_args, key):
    del payload[key]
    with pytest.raises(ValueError):
        validate_snapshot_header(payload, **header_args)


@pytest.mark.parametrize("payload", [None, [], "payload"])
def test_header_requires_dict_payload(header_args, payload):
    with pytest.raises(ValueError):
        validate_snapshot_header(payload, **header_args)
