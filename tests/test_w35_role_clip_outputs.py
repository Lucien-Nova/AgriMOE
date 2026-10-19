"""Synthetic CPU-only role-clip output topology and unchanged screen tests."""

import hashlib
from collections import defaultdict
from copy import deepcopy

import pytest

from scripts import audit_w35_role_clip_terminal as terminal
from scripts import w35_role_clip_outputs as contract


def digest(value):
    return hashlib.sha256(str(value).encode()).hexdigest()


@pytest.fixture
def evidence():
    parent = {"path": "/synthetic/parent.pt", "sha256": digest("parent")}
    summaries, snapshots, audited = {}, {}, {}
    for arm, final, best in (("global_clip", 48, 16), ("role_clip", 64, 32)):
        rows, snapshot_map, history = [], {}, []
        for step in range(0, final + 1, 16):
            checkpoint = {"path": f"/synthetic/{arm}_{step}.pt", "sha256": digest((arm, step))}
            rows.append(dict(step=step, exposures=step * 4, **checkpoint))
            snapshot_map[step] = dict(
                checkpoint=checkpoint, weight_identity=digest((arm, step, "state"))
            )
            history.append(
                dict(
                    step=step,
                    exposures=step * 4,
                    improved=step == best,
                    global_regression=False,
                    regressed_modes=[],
                )
            )
        summaries[arm] = dict(
            best_step=best,
            optimizer_updates=final,
            best_exposures=best * 4,
            sample_exposures=final * 4,
            snapshots=rows,
            monitor_history=history,
            engineering_checks_passed=True,
            monitor_candidate_available=True,
        )
        snapshots[arm] = snapshot_map
        audited[arm] = dict(
            optimizer_updates=final, sample_exposures=final * 4, ce_best_exposures=best * 4
        )
    proposal = terminal.proposed_cases(parent, snapshots, summaries)
    training = dict(
        status="TRAIN_ROLE_CLIP_CONTROLLED_COMPLETED",
        config_sha256=contract.TRAIN_SHA,
        common_exposures=[64, 128, 192],
        arms=summaries,
        development_forwards=0,
        test_forwards=0,
    )
    audit = dict(
        status="TRAIN_ROLE_CLIP_TERMINAL_AUDIT_PASS",
        scope="Train-only",
        training_config_sha256=contract.TRAIN_SHA,
        automatic_promotion=False,
        common_exposures=[64, 128, 192],
        arms=audited,
        **terminal.ZERO,
    )
    return proposal, audit, training


def metrics(improved=False):
    modes = [
        m
        for m, count in zip(contract.original.ANSWER_MODES, (178, 109, 4, 25, 16))
        for _ in range(count)
    ]
    rows, grouped, scores = (
        [],
        {key: defaultdict(list) for key in ("dataset_task", "dataset", "answer_mode")},
        [],
    )
    for i, mode in enumerate(modes):
        row = dict(
            sample_id=f"s{i}",
            dataset=f"d{(i % 22) // 2}",
            task_category=f"t{i % 2}",
            answer_mode=mode,
            token_f1=0.6 if improved else 0.4,
            task_correct=int(improved or i % 3 == 0),
        )
        score = row["token_f1"] if mode == "generation" else row["task_correct"]
        rows.append(row)
        scores.append(score)
        grouped["dataset_task"][f"{row['dataset']}::{row['task_category']}"].append(score)
        grouped["dataset"][row["dataset"]].append(score)
        grouped["answer_mode"][mode].append(score)
    primary = {
        k: {name: sum(v) / len(v) for name, v in groups.items()} for k, groups in grouped.items()
    }
    primary.update(
        macro_dataset_task=sum(primary["dataset_task"].values()) / 22,
        micro=sum(scores) / 332,
        macro_answer_mode=sum(primary["answer_mode"].values()) / 5,
    )
    return dict(primary=primary, overall=dict(per_sample=rows))


def full_metrics(proposal):
    return {c["name"]: metrics(c["name"] != "parent") for c in proposal["cases"]}


def test_case_topology(evidence):
    proposal, audit, training = evidence
    aliases = contract.validate_cases(*evidence)
    assert len(proposal["cases"]) == 8
    assert aliases["global_clip:ce_best"] == "global_clip_exposure_0064"
    assert aliases["role_clip:final"] == "role_clip_exposure_0256"
    assert audit["common_exposures"] == training["common_exposures"] == [64, 128, 192]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda p, a, t: p["cases"].pop(),
        lambda p, a, t: p["cases"].append(deepcopy(p["cases"][1])),
        lambda p, a, t: p["cases"][1]["aliases"].pop(),
        lambda p, a, t: p["cases"][1]["aliases"].append("role_clip:unexpected"),
        lambda p, a, t: p["cases"][1]["checkpoint"].update(sha256="bad"),
        lambda p, a, t: p["cases"][1]["checkpoint"].update(path="/wrong.pt"),
        lambda p, a, t: p["cases"][1].update(weight_identity="bad"),
        lambda p, a, t: p["cases"][0].update(weight_identity="parent:" + "a" * 64),
        lambda p, a, t: p["cases"][1].update(optimizer_updates=True),
        lambda p, a, t: p["cases"][1].update(sample_exposures=128),
        lambda p, a, t: p.update(development_or_test=True),
        lambda p, a, t: p.update(automatic_promotion=True),
        lambda p, a, t: a.update(status="RUNNING"),
        lambda p, a, t: a.update(test_forwards=False),
        lambda p, a, t: a.update(common_exposures=[64]),
        lambda p, a, t: a["arms"]["role_clip"].update(ce_best_exposures=64),
        lambda p, a, t: t.update(config_sha256="a" * 64),
        lambda p, a, t: t.update(status="RUNNING"),
        lambda p, a, t: t.update(test_forwards=1),
        lambda p, a, t: t["arms"]["role_clip"].update(best_step=63),
    ],
)
def test_invalid_case_evidence_rejected(evidence, mutation):
    mutation(*evidence)
    with pytest.raises(ValueError):
        contract.validate_cases(*evidence)


def test_only_final_ce_best_common_cases_can_qualify(evidence):
    proposal, audit, training = evidence
    result = contract.analyze_cases(full_metrics(proposal), *evidence)
    assert result["candidates_for_development_registration"] == [
        "global_clip_exposure_0064",
        "role_clip_exposure_0128",
    ]
    assert set(result["pairs"]) == {64, 128, 192}
    assert not result["automatic_promotion"] and not result["automatic_training"]
    assert not result["final_development_gate"]
    assert not result["cases"]["role_clip_exposure_0256"]["ce_selected_eligible"]


@pytest.mark.parametrize(
    "change",
    [
        lambda summary: summary.update(engineering_checks_passed=False),
        lambda summary: summary.update(monitor_candidate_available=False),
        lambda summary: summary["monitor_history"][2].update(improved=False),
        lambda summary: summary["monitor_history"][2].update(global_regression=True),
        lambda summary: summary["monitor_history"][2].update(regressed_modes=["choice"]),
        lambda summary: summary["monitor_history"][2].update(exposures=64),
    ],
)
def test_ce_ineligibility_is_not_overridden_by_outputs(evidence, change):
    proposal, audit, training = evidence
    change(training["arms"]["role_clip"])
    result = contract.analyze_cases(full_metrics(proposal), *evidence)
    assert result["candidates_for_development_registration"] == ["global_clip_exposure_0064"]


@pytest.mark.parametrize(
    "mutation",
    [
        lambda m: m.pop("parent"),
        lambda m: m["parent"]["overall"]["per_sample"].pop(),
        lambda m: m["parent"]["overall"]["per_sample"][0].update(token_f1=float("nan")),
        lambda m: m["parent"]["overall"]["per_sample"][0].update(sample_id="wrong"),
        lambda m: m["parent"]["primary"]["answer_mode"].pop("short"),
    ],
)
def test_metrics_fail_closed(evidence, mutation):
    values = full_metrics(evidence[0])
    mutation(values)
    with pytest.raises(ValueError):
        contract.analyze_cases(values, *evidence)


def test_no_output_gain_has_no_candidates(evidence):
    values = {c["name"]: metrics() for c in evidence[0]["cases"]}
    result = contract.analyze_cases(values, *evidence)
    assert result["candidates_for_development_registration"] == []


def test_screen_policy_is_unchanged():
    assert {
        k: v for k, v in contract.OUTPUT_REVIEW_POLICY.items() if k != "case_policy"
    } == contract.original.OUTPUT_REVIEW_POLICY


@pytest.mark.parametrize(
    "group",
    ["macro_dataset_task", "micro", "macro_answer_mode", "dataset_task", "answer_mode", "dataset"],
)
def test_fabricated_summary_rejected(evidence, group):
    values = full_metrics(evidence[0])
    primary = values["global_clip_exposure_0064"]["primary"]
    if isinstance(primary[group], dict):
        first = next(iter(primary[group]))
        primary[group][first] -= 0.1
    else:
        primary[group] -= 0.1
    with pytest.raises(ValueError, match="does not reproduce"):
        contract.analyze_cases(values, *evidence)


def test_summary_recompute_accepts_roundoff(evidence):
    values = full_metrics(evidence[0])
    values["parent"]["primary"]["macro_dataset_task"] += 1e-15
    contract.analyze_cases(values, *evidence)


def test_tolerance_cannot_manufacture_strict_improvement(evidence):
    values = {c["name"]: metrics() for c in evidence[0]["cases"]}
    values["global_clip_exposure_0064"]["primary"]["macro_dataset_task"] += 1e-15
    result = contract.analyze_cases(values, *evidence)
    assert result["candidates_for_development_registration"] == []
    assert result["cases"]["global_clip_exposure_0064"]["vs_parent"]["macro_dataset_task"] == 0
