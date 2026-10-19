from scripts.aggregate_stage3_revision2_formal import assess_formal_gate


def make_aggregate(*, paired_mean: float, wins: int, task_mi: float) -> dict:
    """Create the smallest aggregate needed to exercise the frozen formal gate."""

    return {
        "M2": {"routing": {"task_expert_mutual_information": {"mean": 0.1}}},
        "M4": {
            "routing": {
                "normalized_entropy": {"mean": 0.9},
                "task_expert_mutual_information": {"mean": task_mi},
            }
        },
        "paired_M4_minus_M0": {"mean": 0.01},
        "paired_M4_minus_M2": {"mean": paired_mean, "wins": wins},
    }


def test_revision2_formal_gate_requires_all_registered_checks() -> None:
    assert assess_formal_gate(
        make_aggregate(paired_mean=0.01, wins=2, task_mi=0.2)
    )["passed"]
    assert not assess_formal_gate(
        make_aggregate(paired_mean=-0.01, wins=2, task_mi=0.2)
    )["passed"]
    assert not assess_formal_gate(
        make_aggregate(paired_mean=0.01, wins=1, task_mi=0.2)
    )["passed"]
    assert not assess_formal_gate(
        make_aggregate(paired_mean=0.01, wins=2, task_mi=0.05)
    )["passed"]
