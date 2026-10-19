import pytest
import torch

from agrimoe.losses import (
    CrossModalInfoNCELoss,
    MaskedReconstructionLoss,
    OptionalClassificationLoss,
    SpectralAngleLoss,
    Stage1LossComposer,
)


def test_masked_reconstruction_uses_only_masked_pixels() -> None:
    prediction = torch.tensor([[[[1.0, 100.0], [3.0, 100.0]]]], requires_grad=True)
    target = torch.zeros_like(prediction)
    mask = torch.tensor([[[True, False], [True, False]]])
    loss = MaskedReconstructionLoss("mse")(prediction, target, mask)
    torch.testing.assert_close(loss, torch.tensor(5.0))
    loss.backward()
    assert prediction.grad[0, 0, 0, 1] == 0


def test_masked_reconstruction_all_zero_mask_is_differentiable_zero() -> None:
    prediction = torch.randn(2, 3, 4, 4, requires_grad=True)
    mask = torch.zeros(2, 4, 4, dtype=torch.bool)
    loss = MaskedReconstructionLoss()(prediction, torch.zeros_like(prediction), mask)
    assert loss.item() == 0.0
    loss.backward()
    assert torch.count_nonzero(prediction.grad) == 0


def test_spectral_angle_identical_and_zero_vectors_are_finite() -> None:
    spectra = torch.randn(2, 8, 3, 3, requires_grad=True)
    loss = SpectralAngleLoss()(spectra, spectra.detach())
    assert torch.isfinite(loss)
    assert loss.item() < 0.01
    zero_loss = SpectralAngleLoss()(torch.zeros_like(spectra), torch.zeros_like(spectra))
    assert torch.isfinite(zero_loss)


def test_spectral_angle_all_zero_mask_returns_zero() -> None:
    prediction = torch.randn(1, 8, 2, 2, requires_grad=True)
    mask = torch.zeros(1, 2, 2, dtype=torch.bool)
    loss = SpectralAngleLoss()(prediction, torch.randn_like(prediction), mask)
    assert loss.item() == 0.0


def test_info_nce_uses_only_explicit_pairs_and_prefers_aligned_features() -> None:
    aligned = torch.eye(4)
    pair_ids = ["a", "b", "c", "d"]
    criterion = CrossModalInfoNCELoss(temperature=0.1)
    aligned_loss = criterion(aligned, aligned, pair_ids, pair_ids)
    shuffled_loss = criterion(aligned, aligned.flip(0), pair_ids, pair_ids)
    assert aligned_loss < shuffled_loss
    missing_loss = criterion(aligned, aligned, [None] * 4, [None] * 4)
    assert missing_loss.item() == 0.0


def test_info_nce_is_stable_for_zero_half_precision_features() -> None:
    features = torch.zeros(3, 8, dtype=torch.float16, requires_grad=True)
    loss = CrossModalInfoNCELoss()(features, features, ["a", "b", None], ["a", "b", None])
    assert torch.isfinite(loss)
    loss.backward()
    assert torch.isfinite(features.grad).all()


def test_optional_classification_handles_missing_labels() -> None:
    logits = torch.randn(3, 5, requires_grad=True)
    targets = torch.tensor([2, -100, 1])
    loss = OptionalClassificationLoss()(logits, targets, torch.tensor([True, True, False]))
    expected = torch.nn.functional.cross_entropy(logits[:1], targets[:1])
    torch.testing.assert_close(loss, expected)


def test_stage1_composer_returns_components_and_weighted_total() -> None:
    reconstruction = torch.tensor(2.0, requires_grad=True)
    spectral_angle = torch.tensor(3.0, requires_grad=True)
    output = Stage1LossComposer({"reconstruction": 1.0, "spectral_angle": 0.5})(
        {"reconstruction": reconstruction, "spectral_angle": spectral_angle}
    )
    assert set(output) == {"reconstruction", "spectral_angle", "total"}
    torch.testing.assert_close(output["total"], torch.tensor(3.5))


def test_losses_reject_invalid_shapes() -> None:
    with pytest.raises(ValueError):
        MaskedReconstructionLoss()(torch.randn(2, 3), torch.randn(2, 4), None)
