import torch

from scripts.train_select_uft_r2s_local_entity_probes import (
    deterministic_inner_split,
    pair_marginals,
    same_task_cyclic_permutation,
)


def test_deterministic_inner_split_keeps_singletons_in_fit() -> None:
    partition = {
        "count": 7,
        "crop_targets": torch.tensor([0, 0, 0, 1, 1, 2, -1]),
        "disease_targets": torch.tensor([0, 0, 0, 1, 1, 2, 3]),
        "pair_ids": tuple(f"pair-{index}" for index in range(7)),
    }
    fit, validation, audit = deterministic_inner_split(partition, 0.25, 17)
    assert len(fit) + len(validation) == partition["count"]
    assert 5 in fit
    assert 6 in fit
    assert audit["singleton_pairs_fit_only"] == 1
    repeated = deterministic_inner_split(partition, 0.25, 17)
    assert torch.equal(validation, repeated[1])


def test_pair_marginals_match_manual_logsumexp() -> None:
    logits = torch.tensor([[1.0, 2.0, 3.0]])
    pairs = ((0, 0), (0, 1), (1, 1))
    crop, disease = pair_marginals(logits, pairs, 2, 2)
    assert torch.allclose(crop[0, 0], torch.logsumexp(logits[0, :2], dim=0))
    assert crop[0, 1] == logits[0, 2]
    assert disease[0, 0] == logits[0, 0]
    assert torch.allclose(disease[0, 1], torch.logsumexp(logits[0, 1:], dim=0))


def test_same_task_permutation_is_a_groupwise_derangement() -> None:
    task_ids = torch.tensor([0, 0, 0, 1, 1, 2, 2])
    permutation = same_task_cyclic_permutation(task_ids)
    assert torch.equal(task_ids[permutation], task_ids)
    assert not torch.any(permutation == torch.arange(len(task_ids)))
