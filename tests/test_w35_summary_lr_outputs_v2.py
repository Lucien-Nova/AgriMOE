"""Synthetic output-contract tests; no live Train/Development/Test artifacts."""

from collections import defaultdict

import pytest

from scripts import audit_w35_summary_lr_terminal_v2 as terminal
from scripts import w35_summary_lr_outputs_v2 as contract


def evidence(parent_best=False):
    parent = {"path": "parent", "sha256": "a" * 64}
    summaries, snapshots, audited = {}, {}, {}
    for index, arm in enumerate(contract.ARMS):
        best = 0 if parent_best and index == 0 else 16 + 16 * index
        final = 48
        rows = []
        snapshot_map = {}
        history = [{"step": 0, "exposures": 0, "parent_reference": True}]
        for step in (0, 16, 32, 48):
            checkpoint = {"path": f"{arm}-{step}", "sha256": f"{index + 1}" * 64}
            rows.append({"step": step, "exposures": step * 4, **checkpoint})
            snapshot_map[step] = {
                "checkpoint": checkpoint,
                "weight_identity": f"{index + 3}" * 64,
            }
            if step:
                history.append(
                    {
                        "step": step,
                        "exposures": step * 4,
                        "improved": step == best,
                        "global_regression": False,
                        "regressed_modes": [],
                    }
                )
        summaries[arm] = {
            "best_step": best,
            "optimizer_updates": final,
            "best_exposures": best * 4,
            "sample_exposures": final * 4,
            "snapshots": rows,
            "monitor_history": history,
            "engineering_checks_passed": True,
            "monitor_candidate_available": best > 0,
        }
        snapshots[arm] = snapshot_map
        audited[arm] = {
            "optimizer_updates": final,
            "sample_exposures": final * 4,
            "ce_best_exposures": best * 4,
        }
    proposal = terminal.proposed_cases(parent, snapshots, summaries)
    training = {
        "status": "TRAIN_SUMMARY_LR_CONTROLLED_COMPLETED",
        "config_sha256": contract.TRAIN_SHA,
        "common_exposures": [64, 128, 192],
        "arms": summaries,
        "development_forwards": 0,
        "test_forwards": 0,
    }
    audit = {
        "status": "TRAIN_SUMMARY_LR_TERMINAL_AUDIT_PASS",
        "scope": "Train-only",
        "training_config_sha256": contract.TRAIN_SHA,
        "automatic_promotion": False,
        "common_exposures": [64, 128, 192],
        "arms": audited,
        **terminal.ZERO,
    }
    return proposal, audit, training


def metrics(case_value=0.4):
    modes = [
        mode
        for mode, count in zip(contract.original.ANSWER_MODES, (178, 109, 4, 25, 16))
        for _ in range(count)
    ]
    rows = []
    grouped = {key: defaultdict(list) for key in ("dataset_task", "dataset", "answer_mode")}
    scores = []
    for index, mode in enumerate(modes):
        value = case_value
        row = {
            "sample_id": f"s{index}",
            "dataset": f"d{(index % 22) // 2}",
            "task_category": f"t{index % 2}",
            "answer_mode": mode,
            "token_f1": value if mode == "generation" else 0.0,
            "task_correct": int(index % 10 < round(value * 10)) if mode != "generation" else 0,
        }
        score = row["token_f1"] if mode == "generation" else row["task_correct"]
        rows.append(row)
        scores.append(score)
        grouped["dataset_task"][f"{row['dataset']}::{row['task_category']}"].append(score)
        grouped["dataset"][row["dataset"]].append(score)
        grouped["answer_mode"][mode].append(score)
    primary = {
        key: {name: sum(values) / len(values) for name, values in groups.items()}
        for key, groups in grouped.items()
    }
    primary.update(
        macro_dataset_task=sum(primary["dataset_task"].values()) / 22,
        micro=sum(scores) / 332,
        macro_answer_mode=sum(primary["answer_mode"].values()) / 5,
    )
    return {"primary": primary, "overall": {"per_sample": rows}}


def full_metrics(proposal, values):
    return {case["name"]: metrics(values.get(case["name"], 0.4)) for case in proposal["cases"]}


def test_topology_accepts_parent_and_two_ce_best():
    proposal, audit, training = evidence()
    aliases = contract.validate_cases(proposal, audit, training)
    assert len(proposal["cases"]) == 3
    assert aliases[f"{contract.ARMS[0]}:ce_best"].endswith("0064")
    assert aliases[f"{contract.ARMS[1]}:ce_best"].endswith("0128")


def test_parent_best_is_deduplicated_and_never_qualified():
    proposal, audit, training = evidence(parent_best=True)
    assert len(proposal["cases"]) == 2
    values = full_metrics(proposal, {proposal["cases"][1]["name"]: 0.6})
    result = contract.analyze_cases(values, proposal, audit, training)
    assert result["candidates_for_development_registration"] == [proposal["cases"][1]["name"]]
    assert not result["cases"]["parent"]["ce_selected_eligible"]


def test_pre_registered_ranking_selects_one_winner():
    proposal, audit, training = evidence()
    names = [case["name"] for case in proposal["cases"]]
    values = full_metrics(proposal, {names[1]: 0.6, names[2]: 0.7})
    result = contract.analyze_cases(values, proposal, audit, training)
    assert result["qualified_candidates"] == names[1:]
    assert result["candidate_ranking"] == [names[2], names[1]]
    assert result["candidates_for_development_registration"] == [names[2]]
    assert not result["automatic_promotion"] and not result["final_development_gate"]


def test_no_output_gain_has_no_candidate():
    proposal, audit, training = evidence()
    values = {case["name"]: metrics() for case in proposal["cases"]}
    result = contract.analyze_cases(values, proposal, audit, training)
    assert result["candidates_for_development_registration"] == []


@pytest.mark.parametrize(
    "mutation",
    [
        lambda proposal, audit, training: proposal["cases"].pop(),
        lambda proposal, audit, training: proposal["cases"][1]["aliases"].append("unexpected"),
        lambda proposal, audit, training: proposal["cases"][1].update(
            optimizer_updates=48, sample_exposures=192
        ),
        lambda proposal, audit, training: audit.update(test_forwards=False),
        lambda proposal, audit, training: training.update(development_forwards=1),
        lambda proposal, audit, training: training["arms"][contract.ARMS[1]].update(best_step=16),
    ],
)
def test_invalid_evidence_rejected(mutation):
    values = list(evidence())
    mutation(*values)
    with pytest.raises(ValueError):
        contract.validate_cases(*values)


@pytest.mark.parametrize(
    "mutation",
    [
        lambda metrics: metrics.pop("parent"),
        lambda metrics: metrics["parent"]["overall"]["per_sample"].pop(),
        lambda metrics: metrics["parent"]["overall"]["per_sample"][0].update(token_f1=float("nan")),
        lambda metrics: metrics["parent"]["primary"].update(macro_dataset_task=0.9),
    ],
)
def test_incomplete_or_fabricated_metrics_rejected(mutation):
    proposal, audit, training = evidence()
    values = full_metrics(proposal, {})
    mutation(values)
    with pytest.raises(ValueError):
        contract.analyze_cases(values, proposal, audit, training)


def test_screen_thresholds_are_not_changed():
    assert {
        key: value
        for key, value in contract.OUTPUT_REVIEW_POLICY.items()
        if key not in {"case_policy", "winner_policy", "ce_eligibility"}
    } == {
        key: value
        for key, value in contract.original.OUTPUT_REVIEW_POLICY.items()
        if key != "ce_eligibility"
    }
    assert contract.OUTPUT_REVIEW_POLICY["ce_eligibility"] == "each_arm_audited_ce_best_only"
