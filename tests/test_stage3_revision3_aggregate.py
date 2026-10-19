from scripts.aggregate_stage3_revision3_candidates import select_candidate


def candidate_metrics(f1: list[float], entropy: float, task_mi: float) -> dict:
    return {
        "metrics": {"macro_dataset_task_token_f1": {"values": f1}},
        "routing": {
            "normalized_entropy": {"mean": entropy},
            "task_expert_mutual_information": {"mean": task_mi},
        },
    }


def paired(mean: float, wins: int, bucket_value: float) -> dict:
    buckets = {
        f"{dataset}::task_{task}": {"mean": bucket_value}
        for dataset in ("CDDM", "PlantExpertVQA")
        for task in range(6)
    }
    return {
        "mean": mean,
        "wins": wins,
        "dataset_task_differences": buckets,
    }


def test_revision3_selection_requires_performance_and_semantic_gates() -> None:
    aggregate = {
        "B0": candidate_metrics([0.7, 0.7, 0.7], 0.9, 0.01),
        "S1": candidate_metrics([0.71, 0.71, 0.69], 0.8, 0.02),
        "S2": candidate_metrics([0.72, 0.69, 0.69], 0.8, 0.03),
        "paired_S1_minus_B0": paired(0.003, 2, -0.001),
        "paired_S2_minus_B0": paired(-0.003, 1, -0.001),
    }

    selection = select_candidate(aggregate)

    assert selection["passed"]
    assert selection["selected_candidate"] == "S1"
    assert not selection["assessments"]["S2"]["passed"]


def test_revision3_selection_rejects_critical_task_regression() -> None:
    aggregate = {
        "B0": candidate_metrics([0.7, 0.7, 0.7], 0.9, 0.01),
        "S1": candidate_metrics([0.71, 0.71, 0.71], 0.8, 0.02),
        "S2": candidate_metrics([0.71, 0.71, 0.71], 0.8, 0.02),
        "paired_S1_minus_B0": paired(0.01, 3, -0.006),
        "paired_S2_minus_B0": paired(0.01, 3, -0.006),
    }

    selection = select_candidate(aggregate)

    assert not selection["passed"]
    assert selection["selected_candidate"] is None
