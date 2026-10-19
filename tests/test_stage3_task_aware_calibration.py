import pytest
import torch

from scripts.calibrate_stage3_sickle_task_aware import (
    contiguous_layer_groups,
    counterfactual_dual_utility_targets,
    expert_utility_targets,
    internal_protocol_samples,
    intervention_superiority_loss,
    pair_utility_targets,
    paired_rehearsal_samples,
)


def test_expert_utility_targets_prefer_larger_route_zero_damage() -> None:
    baseline = torch.tensor([1.0, 2.0])
    ablated = torch.tensor([[1.1, 1.8, 1.4, 1.0], [2.0, 2.2, 2.1, 2.8]])
    prior = torch.full((2, 4), 0.25)

    targets, damage = expert_utility_targets(
        baseline,
        ablated,
        prior,
        temperature=0.25,
        modality_anchor_weight=0.25,
    )

    assert targets[0].argmax().item() == 1
    assert targets[1].argmax().item() == 3
    torch.testing.assert_close(targets.sum(dim=-1), torch.ones(2))
    torch.testing.assert_close(damage, ablated - baseline[:, None])


def test_expert_utility_targets_validate_protocol_parameters() -> None:
    baseline = torch.ones(1)
    ablated = torch.ones(1, 4)
    prior = torch.ones(1, 4)

    with pytest.raises(ValueError, match="temperature"):
        expert_utility_targets(
            baseline,
            ablated,
            prior,
            temperature=0.0,
            modality_anchor_weight=0.25,
        )


def test_grouped_expert_utility_targets_preserve_depth_dimension() -> None:
    baseline = torch.tensor([1.0, 2.0])
    ablated = torch.ones(3, 2, 4) + baseline[None, :, None]
    ablated[0, :, 0] += 1.0
    ablated[1, :, 1] += 1.0
    ablated[2, :, 2] += 1.0
    prior = torch.full_like(ablated, 0.25)

    targets, _ = expert_utility_targets(
        baseline,
        ablated,
        prior,
        temperature=0.25,
        modality_anchor_weight=0.25,
    )

    assert targets.shape == (3, 2, 4)
    assert targets[:, 0].argmax(dim=-1).tolist() == [0, 1, 2]


def test_contiguous_layer_groups_cover_each_layer_once() -> None:
    groups = contiguous_layer_groups(12, 3)

    assert groups == ((0, 1, 2, 3), (4, 5, 6, 7), (8, 9, 10, 11))


def test_pair_utility_targets_preserve_pair_interactions() -> None:
    pairs = ((0, 1), (0, 2), (1, 2))
    losses = torch.tensor([[[2.0, 0.1, 1.0]]])
    prior = torch.full((1, 1, 3), 1 / 3)

    targets = pair_utility_targets(
        losses,
        pairs,
        prior,
        temperature=0.1,
        modality_anchor_weight=0.0,
    )

    assert targets.shape == (1, 1, 3)
    assert targets[0, 0, 0] > targets[0, 0, 1]
    assert targets[0, 0, 2] > targets[0, 0, 1]
    torch.testing.assert_close(targets.sum(dim=-1), torch.ones(1, 1))


def test_counterfactual_targets_separate_paired_rgb_and_msi() -> None:
    pair_targets = torch.full((1, 3, 4), 0.25)
    baseline = torch.tensor([1.0, 1.0, 1.0])
    ablated = baseline[None, :, None].expand(1, 3, 4).clone()
    # Expert 2 is harmless on RGB but causally important on the paired MSI view.
    ablated[0, 2, 2] += 1.0
    prior = torch.full_like(pair_targets, 0.25)

    targets, specificity = counterfactual_dual_utility_targets(
        pair_targets,
        baseline,
        ablated,
        prior,
        temperature=0.25,
        modality_anchor_weight=0.0,
    )

    assert specificity[0].argmax().item() == 2
    assert targets[0, 2].argmax().item() == 2
    assert targets[0, 1].argmin().item() == 2
    torch.testing.assert_close(targets.sum(dim=-1), torch.ones(1, 3))


def test_intervention_superiority_uses_strongest_msi_alternative() -> None:
    semantic = torch.tensor([1.0, 0.8, 0.7], requires_grad=True)
    alternatives = torch.tensor([[1.0, 0.9, 0.6], [0.9, 0.7, 0.65]])

    loss = intervention_superiority_loss(semantic, alternatives, margin=0.02)
    loss.backward()

    assert loss.item() == pytest.approx(0.12)
    assert semantic.grad is not None
    assert semantic.grad.tolist() == [0.0, 0.0, 1.0]


def test_rehearsal_pool_cycles_without_dropping_sickle_pairs() -> None:
    grouped = paired_rehearsal_samples(
        ["control-0", "control-1"],
        ["rgb-0", "rgb-1", "rgb-2"],
        ["msi-0", "msi-1", "msi-2"],
    )

    assert grouped == [
        "control-0",
        "rgb-0",
        "msi-0",
        "control-1",
        "rgb-1",
        "msi-1",
        "control-0",
        "rgb-2",
        "msi-2",
    ]


def test_internal_protocol_never_falls_back_to_official_validation() -> None:
    cache = {
        "audit": {
            "protocol": "official-train-plot-disjoint-60-20-20-v1",
            "passed": True,
        },
        "train_rgb": ["train-rgb"],
        "train_msi": ["train-msi"],
        "calibration_rgb": ["cal-rgb"],
        "calibration_msi": ["cal-msi"],
        "internal_test_rgb": ["test-rgb"],
        "internal_test_msi": ["test-msi"],
        "sealed_official_val_rgb": ["forbidden-rgb"],
        "sealed_official_val_msi": ["forbidden-msi"],
    }

    samples = internal_protocol_samples(cache, "internal_test")

    assert samples == (["train-rgb"], ["train-msi"], ["test-rgb"], ["test-msi"])


def test_internal_protocol_rejects_legacy_cache() -> None:
    cache = {"audit": {"validation": {"passed": True}}, "val_rgb": [], "val_msi": []}

    with pytest.raises(ValueError, match="plot-disjoint"):
        internal_protocol_samples(cache, "calibration")
