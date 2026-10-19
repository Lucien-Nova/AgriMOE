import pytest
import torch

from agrimoe.models.heads import LinearProbeHead


def test_linear_probe_output_shape() -> None:
    head = LinearProbeHead(feature_dim=32, num_classes=21)
    logits = head(torch.randn(4, 32))
    assert logits.shape == (4, 21)


def test_linear_probe_rejects_invalid_feature_shape() -> None:
    head = LinearProbeHead(feature_dim=32, num_classes=21)
    with pytest.raises(ValueError, match="feature dimension"):
        head(torch.randn(4, 16))


@pytest.mark.parametrize(("feature_dim", "num_classes"), [(0, 21), (32, 1)])
def test_linear_probe_rejects_invalid_configuration(feature_dim: int, num_classes: int) -> None:
    with pytest.raises(ValueError):
        LinearProbeHead(feature_dim=feature_dim, num_classes=num_classes)

