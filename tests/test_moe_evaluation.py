import torch

from agrimoe.evaluation import (
    concept_expert_mutual_information,
    expert_load_statistics,
    group_expert_mutual_information,
    routing_stability,
    summarize_routing_records,
)


def test_load_statistics_detect_balanced_and_collapsed_routes() -> None:
    balanced = expert_load_statistics(torch.ones(4))
    collapsed = expert_load_statistics(torch.tensor([1.0, 0.0, 0.0, 0.0]))

    assert balanced["load_cv"] == 0.0
    assert balanced["normalized_entropy"] == 1.0
    assert collapsed["load_cv"] > 1.0
    assert collapsed["normalized_entropy"] == 0.0


def test_group_expert_mutual_information_increases_with_specialization() -> None:
    groups = torch.tensor([0, 0, 1, 1])
    specialized = torch.tensor(
        [[1.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.0, 1.0]]
    )
    uniform = torch.full((4, 2), 0.5)

    assert group_expert_mutual_information(groups, specialized) > 0.99
    assert group_expert_mutual_information(groups, uniform) == 0.0
    assert group_expert_mutual_information(torch.zeros(4, dtype=torch.long), specialized) == 0.0


def test_routing_summary_averages_layers() -> None:
    records = [
        {"per_sample_load": [[1.0, 0.0], [0.0, 1.0]]},
        {"per_sample_load": [[0.8, 0.2], [0.2, 0.8]]},
    ]
    summary = summarize_routing_records(
        records,
        task_ids=torch.tensor([0, 1]),
        modality_ids=torch.tensor([0, 1]),
    )

    assert summary["expert_load"] == [0.5, 0.5]
    assert summary["task_expert_mutual_information"] > 0.5


def test_concept_mi_and_trace_stability() -> None:
    loads = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    targets = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    mask = torch.ones(2, 2, dtype=torch.bool)

    assert concept_expert_mutual_information(targets, mask, loads) > 0.99
    assert routing_stability(loads, loads) > 0.99
