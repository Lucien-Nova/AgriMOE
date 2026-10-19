from __future__ import annotations

from scripts.aggregate_stage3_revision1_comparisons import assess_formal_gate


def metric(values: list[float]) -> dict:
    return {"values": values, "mean": sum(values) / len(values)}


def test_formal_gate_uses_paired_macro_scores_and_router_evidence() -> None:
    aggregate = {
        "M2": {
            "routing": {
                "task_expert_mutual_information": metric([0.01, 0.01, 0.01]),
            }
        },
        "M4": {
            "routing": {
                "normalized_entropy": metric([0.9, 0.9, 0.9]),
                "task_expert_mutual_information": metric([0.03, 0.03, 0.03]),
            }
        },
        "paired_M4_minus_M0": {"mean": 0.02, "wins": 3},
        "paired_M4_minus_M2": {"mean": 0.01, "wins": 2},
    }

    assert assess_formal_gate(aggregate)["passed"]
