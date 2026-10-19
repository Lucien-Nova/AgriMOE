import pytest
import torch

from agrimoe.evaluation.linear_probe import (
    majority_patch_label,
    multilabel_probe_metrics,
    normalize_probe_features,
    ordered_ids_sha256,
    single_label_probe_metrics,
)


def test_normalize_probe_features_produces_unit_rows() -> None:
    normalized = normalize_probe_features(torch.tensor([[3.0, 4.0], [0.0, 2.0]]))
    assert torch.allclose(normalized.norm(dim=1), torch.ones(2))


def test_majority_patch_label_has_deterministic_tie_break() -> None:
    assert majority_patch_label({"8": 12, "3": 12, "1": 4}) == 3
    assert majority_patch_label({}) is None


def test_multilabel_probe_metrics_scores_perfect_predictions() -> None:
    targets = torch.tensor([[1, 0], [0, 1], [1, 1]], dtype=torch.float32)
    probabilities = targets * 0.8 + 0.1
    metrics = multilabel_probe_metrics(targets, probabilities)
    assert all(value == pytest.approx(1.0) for value in metrics.values())


def test_single_label_probe_metrics_uses_observed_classes_for_aa() -> None:
    targets = torch.tensor([0, 0, 2, 2])
    predictions = torch.tensor([0, 1, 2, 2])
    metrics = single_label_probe_metrics(targets, predictions, class_count=4)
    assert metrics["oa"] == pytest.approx(0.75)
    assert metrics["aa"] == pytest.approx(0.75)
    assert metrics["observed_class_ids"] == [1, 3]


def test_single_label_probe_marks_single_class_kappa_undefined() -> None:
    metrics = single_label_probe_metrics(
        torch.tensor([2, 2]), torch.tensor([2, 2]), class_count=4
    )
    assert metrics["kappa"] is None
    assert metrics["kappa_defined"] is False


def test_ordered_ids_hash_rejects_duplicates() -> None:
    with pytest.raises(ValueError, match="unique"):
        ordered_ids_sha256(["same", "same"])
