from scripts.aggregate_stage3_revision2_candidates import select_candidate


def metric(mean: float) -> dict[str, object]:
    return {"mean": mean, "values": [mean, mean, mean]}


def test_revision2_selection_requires_performance_and_task_relation() -> None:
    aggregate = {
        "B0": {
            "routing": {
                "task_expert_mutual_information": metric(0.01),
            }
        }
    }
    for candidate_id, paired_mean, wins, task_mi in (
        ("C1", 0.02, 3, 0.03),
        ("C2", 0.03, 1, 0.04),
        ("C3", -0.01, 2, 0.05),
    ):
        aggregate[candidate_id] = {
            "routing": {
                "normalized_entropy": metric(0.9),
                "task_expert_mutual_information": metric(task_mi),
            }
        }
        aggregate[f"paired_{candidate_id}_minus_B0"] = {
            "mean": paired_mean,
            "wins": wins,
        }

    selection = select_candidate(aggregate)

    assert selection["passed"]
    assert selection["selected_candidate"] == "C1"
    assert not selection["assessments"]["C2"]["passed"]
    assert not selection["assessments"]["C3"]["passed"]
