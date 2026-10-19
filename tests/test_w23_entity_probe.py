import torch

from scripts.train_uft_r2s_w23_entity_probe import DualEntityProbe, visual_statistics


def test_visual_statistics_respects_mask_and_empty_rows() -> None:
    payload = {
        "visual_tokens": torch.tensor(
            [
                [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]],
                [[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]],
            ]
        ),
        "visual_mask": torch.tensor([[True, False, True], [False, False, False]]),
    }

    features = visual_statistics(payload, [0, 1])

    assert features.shape == (2, 6)
    assert torch.allclose(features[0], torch.tensor([3.0, 4.0, 2.0, 2.0, 5.0, 6.0]))
    assert torch.equal(features[1], torch.zeros(6))


def test_dual_entity_probe_returns_crop_and_disease_logits() -> None:
    probe = DualEntityProbe(
        feature_dim=6, crop_classes=4, disease_classes=5, hidden_dim=8, dropout=0.0
    )

    crop_logits, disease_logits = probe(torch.randn(3, 6))

    assert crop_logits.shape == (3, 4)
    assert disease_logits.shape == (3, 5)
    assert torch.isfinite(crop_logits).all()
    assert torch.isfinite(disease_logits).all()
