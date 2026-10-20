"""Independent CPU recomputation of sealed prefix-ablation scalars and operation trace.

No worker/probe summary import, tensor deserialization or GPU replay. Frozen full
weights are supported by runtime fingerprints, not independently checked here.
"""

from __future__ import annotations

import json
import math
import os
from numbers import Real

from scripts import agrimoe_prefix_probe_protocol_v1 as p


def _number(value, *, nonnegative=False):
    p.require(isinstance(value, Real) and not isinstance(value, bool), "Invalid audit number")
    try:
        value = float(value)
    except (ValueError, OverflowError):
        raise ValueError("Invalid audit number") from None
    p.require(math.isfinite(value) and (not nonnegative or value >= 0), "Nonfinite/negative number")
    return value


def _compare(actual, expected):
    if isinstance(expected, dict):
        p.require(
            isinstance(actual, dict) and actual.keys() == expected.keys(), "Summary keys differ"
        )
        for key in expected:
            _compare(actual[key], expected[key])
    elif isinstance(expected, list):
        p.require(
            isinstance(actual, list) and len(actual) == len(expected), "Summary shape differs"
        )
        for a, b in zip(actual, expected):
            _compare(a, b)
    elif isinstance(expected, float):
        p.require(
            math.isclose(_number(actual), expected, rel_tol=1e-12, abs_tol=1e-12),
            "Summary scalar differs",
        )
    else:
        p.require(type(actual) is type(expected) and actual == expected, "Summary claim differs")


def recompute(raw):
    """Rebuild all summaries from cell values without the worker's summary function."""
    names = ("correct", "correct_replay", "zero_visual", "wrong_visual", "no_prefix")
    p.require(isinstance(raw, dict) and set(raw) == set(names), "Audit conditions differ")
    matrices, pair_means, means = {}, {}, {}
    for name in names:
        rows = raw[name]
        p.require(isinstance(rows, list) and len(rows) == 2, "Audit pair count differs")
        converted = []
        for row in rows:
            p.require(isinstance(row, dict) and set(row) == {"matrix"}, "Audit row fields differ")
            matrix = row["matrix"]
            p.require(
                isinstance(matrix, list)
                and len(matrix) == 2
                and all(isinstance(cells, list) and len(cells) == 2 for cells in matrix),
                "Audit matrix shape differs",
            )
            converted.append(
                [[_number(cell, nonnegative=True) for cell in cells] for cells in matrix]
            )
        matrices[name] = converted
        pair_means[name] = [math.fsum((m[0][0] / 2, m[1][1] / 2)) for m in converted]
        means[name] = math.fsum(m[i][i] / 4 for m in converted for i in (0, 1))
    for pair_index in (0, 1):
        for i in (0, 1):
            for j in (0, 1):
                a = matrices["correct"][pair_index][i][j]
                b = matrices["correct_replay"][pair_index][i][j]
                p.require(abs(a - b) <= 1e-5 + 1e-5 * abs(a), "Audit cell replay differs")
    alternatives = ("zero_visual", "wrong_visual", "no_prefix")
    return {
        "mean_crop_ce": means,
        "per_pair_crop_ce": pair_means,
        "alternative_minus_correct": {
            name: means[name] - means["correct"] for name in alternatives
        },
        "per_pair_alternative_minus_correct": {
            name: [pair_means[name][i] - pair_means["correct"][i] for i in (0, 1)]
            for name in alternatives
        },
        "difference_sign": "positive means correct-image crop NLL is lower",
        "no_prefix_interpretation": "prefix_ablation_only; not model-wide text-only",
        "independent_confirmation": False,
        "promote": False,
        "claim_sota": False,
    }


def audit(config, config_sha256):
    p.require(
        os.environ.get("CUDA_VISIBLE_DEVICES", "") == "", "CPU-only audit visibility required"
    )
    out = p.validate(config, ready=True)
    p.require(not (out / "failure.json").exists(), "Failed run cannot pass completion audit")
    p.require(p.read(out / "registration.json") == config, "Sealed registration differs")
    seal = p.read(out / "measurement_seal.json")
    names = {
        "registration.json",
        "provenance.json",
        "measurements.json",
        "actual_budget.json",
        "runtime_audit.json",
        "forward_trace.json",
    }
    p.require(
        set(seal) == {"sealed_before_summary", "artifacts"}
        and seal["sealed_before_summary"] is True
        and set(seal["artifacts"]) == names,
        "Measurement seal differs",
    )
    for name, sha in seal["artifacts"].items():
        p.require(p.sha(sha) and p.digest(out / name) == sha, "Sealed artifact hash differs")
    provenance = p.read(out / "provenance.json")
    p.require(
        provenance["config_sha256"] == config_sha256
        and provenance["source_tree_sha256"] == config["source_tree_sha256"],
        "Provenance binding differs",
    )
    for key in ("project_commit", "controller_commit"):
        value = provenance[key]
        p.require(
            isinstance(value, str)
            and len(value) == 40
            and all(c in "0123456789abcdef" for c in value),
            "Missing runtime commit",
        )
    folder = p.ROOT / "outputs/agrimoe_campaign_budget_research_campaign_20261020_v1"
    trial = config["experiment_id"]
    reservations = sorted(folder.glob("*.reservation.json"))
    p.require(1 <= len(reservations) <= 8, "Campaign reservation count differs")
    reserved_seconds = 0
    for reservation_file in reservations:
        item = p.read(reservation_file)
        p.require(
            type(item.get("reserved_seconds")) is int
            and item["reserved_seconds"] == 1800
            and p.sha(item.get("config_sha256")),
            "Campaign ledger differs",
        )
        reserved_seconds += item["reserved_seconds"]
    p.require(reserved_seconds <= 14400, "Campaign total reservation exceeded")
    reservation_path = folder / (trial + ".reservation.json")
    p.require(p.digest(reservation_path) == provenance["reservation_sha256"], "Reservation changed")
    reservation = p.read(reservation_path)
    receipt_path = folder / (trial + ".completion.json")
    receipt = p.read(receipt_path)
    for record in (reservation, receipt):
        p.require(
            record["trial_id"] == trial
            and record["config_sha256"] == config_sha256
            and type(record["reserved_seconds"]) is int
            and record["reserved_seconds"] == 1800,
            "Campaign receipt differs",
        )
    p.require(
        receipt["launcher_succeeded"] is True
        and _number(receipt["elapsed_seconds"], nonnegative=True) <= 1800,
        "Failed/over-budget launcher",
    )
    p.require(not (folder / "budget_overrun.json").exists(), "Campaign budget overrun recorded")
    budget = {
        "optimizer_updates": 0,
        "backward_calls": 0,
        "training_stage2_sample_forwards": 0,
        "training_teacher_forced_sample_forwards": 0,
        "pair_evaluation_stage2_sample_forwards": 20,
        "pair_evaluation_teacher_forced_sample_forwards": 40,
        "fresh_generations": 0,
    }
    p.exact(p.read(out / "actual_budget.json"), budget, "Audit operation budget")
    trace = p.read(out / "forward_trace.json")
    p.require(isinstance(trace, list) and len(trace) == 60, "Audit trace length differs")
    for index, event in enumerate(trace):
        condition = ("correct", "correct_replay", "zero_visual", "wrong_visual", "no_prefix")[
            index // 12
        ]
        p.exact(
            event,
            {
                "index": index,
                "condition": condition,
                "kind": ("stage2", "lm", "lm")[index % 3],
                "batch_size": 1,
                "prefix_suppressed": condition == "no_prefix",
                "grad_enabled": False,
            },
            "Audit forward trace",
        )
    runtime = p.read(out / "runtime_audit.json")
    p.require(runtime["device_uuid"] == config["resource"]["gpu_uuid"], "Runtime GPU UUID differs")
    p.require(
        p.sha(runtime["before_state_dict_sha256"])
        and runtime["before_state_dict_sha256"] == runtime["after_state_dict_sha256"],
        "Runtime frozen-state fingerprints differ",
    )
    p.require(
        runtime["setup_forwards_forbidden"] is True
        and runtime["all_gradients_none"] is True
        and runtime["prefix_restored"] is True,
        "Runtime gradient/prefix state differs",
    )
    p.require(
        json.dumps(runtime["controls_before"], sort_keys=True)
        == json.dumps(runtime["controls_after"], sort_keys=True),
        "Execution controls changed",
    )
    controls = runtime["controls_before"]
    p.require(
        controls["any_training"] is False
        and controls["any_requires_grad"] is False
        and controls["auxiliary_weight"] == 0.0
        and controls["layers"],
        "Frozen/eval controls differ",
    )
    for layer in controls["layers"]:
        p.require(
            layer["active_noise"] == 0.0 and layer["config"]["capacity_factor"] == 2.0,
            "Router controls differ",
        )
    allocated, reserved = runtime["cuda_max_memory_allocated"], runtime["cuda_max_memory_reserved"]
    p.require(
        type(allocated) is int
        and type(reserved) is int
        and 0 <= allocated <= reserved <= p.RESOURCE["cuda_allocator_cap_bytes"],
        "Recorded allocator budget differs",
    )
    measurements = p.read(out / "measurements.json")
    p.require(
        set(measurements)
        == {"measurement_order", "callback_calls", "measurements", "visual_side_channels"},
        "Measurement fields differ",
    )
    p.require(
        measurements["measurement_order"] == list(p.CONDITIONS)
        and type(measurements["callback_calls"]) is int
        and measurements["callback_calls"] == 5,
        "Measurement order differs",
    )
    channels = measurements["visual_side_channels"]
    p.require(
        set(channels)
        == {
            "decoder_visual_summary_adapter_present",
            "decoder_expert_feature_adapter_present",
            "moe_controller_present",
            "model_wide_text_only_verified",
        }
        and all(type(v) is bool for v in channels.values())
        and channels["model_wide_text_only_verified"] is False,
        "Invalid text-only claim",
    )
    computed = recompute(measurements["measurements"])
    _compare(p.read(out / "result.json"), computed)
    for name, expected in config["parent_replay_ce"].items():
        p.require(
            abs(computed["mean_crop_ce"][name] - expected) <= 1e-5 + 1e-5 * abs(expected),
            "Historical parent replay differs in audit",
        )
    p.write(
        out / "completion_audit.json",
        {
            "status": "CPU_AUDIT_PASS",
            "gpu_replayed": False,
            "full_weights_independently_verified": False,
            "runtime_frozen_fingerprints_only": True,
            "independent_scalar_and_trace_recomputation": True,
            "campaign_reserved_seconds": reserved_seconds,
            "campaign_reservation_count": len(reservations),
            "measurement_seal_sha256": p.digest(out / "measurement_seal.json"),
            "completion_receipt_sha256": p.digest(receipt_path),
            "auditor_code_sha256": p.digest(__file__),
            "promote": False,
            "claim_sota": False,
        },
    )
