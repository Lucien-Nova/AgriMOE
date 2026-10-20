"""Post-seal descriptive Train mechanism gate, not a model promotion criterion."""

from __future__ import annotations

import math

from scripts import agrimoe_grounding_step_protocol_v1 as p
from scripts import agrimoe_visual_condition_probe_v1 as probe


def describe(values, names):
    p.require(set(values) == set(names), "Measurement conditions differ")
    data = {name: probe.normalize_rows(values[name]) for name in names}
    pairs = {
        name: [(row["matrix"][0][0] + row["matrix"][1][1]) / 2 for row in rows]
        for name, rows in data.items()
    }
    return {
        "ce": {name: math.fsum(x) / 2 for name, x in pairs.items()},
        "per_pair_ce": pairs,
        "interaction": [
            (r["matrix"][0][1] - r["matrix"][0][0]) - (r["matrix"][1][1] - r["matrix"][1][0])
            for r in data["correct"]
        ],
    }


def summarize(measurements):
    p.require(set(measurements) == set(p.ARMS), "Arm set differs")
    result = {
        arm: {
            phase: describe(measurements[arm][phase], names)
            for phase, names in (("before", p.BEFORE), ("after", p.AFTER))
        }
        for arm in p.ARMS
    }
    for arm in p.ARMS:
        before = measurements[arm]["before"]
        probe._verify_replay(
            probe.normalize_rows(before["correct"]),
            probe.normalize_rows(before["correct_replay"]),
            1e-5,
            1e-5,
        )
        for name, expected in p.PARENT_REPLAY_CE.items():
            p.require(
                abs(result[arm]["before"]["ce"][name] - expected) <= 1e-5 + 1e-5 * abs(expected),
                "Parent baseline differs",
            )
    for name in p.BEFORE:
        left, right = (probe.normalize_rows(measurements[arm]["before"][name]) for arm in p.ARMS)
        probe._verify_replay(left, right, 1e-5, 1e-5)
    control, candidate = (result[arm]["after"] for arm in p.ARMS)
    before = result["candidate"]["before"]
    tolerance = 1e-5 + 1e-5 * before["ce"]["correct"]
    gains = {
        name: (candidate["ce"][name] - candidate["ce"]["correct"])
        - (control["ce"][name] - control["ce"]["correct"])
        for name in ("zero_visual", "wrong_visual")
    }
    checks = {
        "candidate_own_ce_decreases": candidate["ce"]["correct"]
        < before["ce"]["correct"] - tolerance,
        "candidate_ce_not_worse_than_control": candidate["ce"]["correct"]
        <= control["ce"]["correct"] + tolerance,
        "both_visual_advantages_improve": all(value > tolerance for value in gains.values()),
        "neither_source_regresses": all(
            a <= b + 1e-5 + 1e-5 * abs(b)
            for a, b in zip(candidate["per_pair_ce"]["correct"], before["per_pair_ce"]["correct"])
        ),
        "both_interaction_margins_improve": all(
            a > b + tolerance for a, b in zip(candidate["interaction"], control["interaction"])
        ),
    }
    return {
        "arms": result,
        "visual_advantage_gain_vs_control": gains,
        "diagnostic_effect_gate": {"passed": all(checks.values()), "checks": checks},
        "interpretation": (
            "One-step, four consumed Train examples only; no-prefix is prefix "
            "ablation, not verified model-wide text-only"
        ),
        "promote": False,
        "claim_sota": False,
        "independent_confirmation": False,
    }
