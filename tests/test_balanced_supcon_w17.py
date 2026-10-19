import torch

from agrimoe.models.language.contrastive_entity_probe import (
    class_balanced_supervised_contrastive_loss,
    forward_with_disease_hidden,
)
from agrimoe.models.language.local_entity_probe import DualLocalEntityProbe
from scripts.train_select_uft_r2s_balanced_supcon_w17 import build_positive_lookup


def test_exposed_hidden_preserves_native_logits() -> None:
    model = DualLocalEntityProbe(
        8,
        3,
        4,
        crop_pooling="global",
        disease_pooling="global",
        pair_classes=5,
        pair_pooling="fused",
        hidden_dim=12,
        attention_hidden_dim=6,
        attention_heads=2,
        dropout=0.1,
    ).eval()
    tokens = torch.randn(4, 7, 8)
    mask = torch.ones(4, 7, dtype=torch.bool)

    native = model(tokens, mask)
    exposed, hidden = forward_with_disease_hidden(model, tokens, mask)

    assert hidden.shape == (4, 12)
    for name in ("crop_logits", "disease_logits", "pair_logits"):
        assert torch.allclose(native[name], exposed[name])


def test_balanced_supcon_prefers_same_class_clusters() -> None:
    labels = torch.tensor([0, 0, 1, 1])
    clustered = torch.tensor([[1.0, 0.0], [0.9, 0.1], [-1.0, 0.0], [-0.9, -0.1]])
    mixed = torch.tensor([[1.0, 0.0], [-1.0, 0.0], [0.9, 0.1], [-0.9, -0.1]])

    clustered_loss = class_balanced_supervised_contrastive_loss(clustered, labels)
    mixed_loss = class_balanced_supervised_contrastive_loss(mixed, labels)

    assert torch.isfinite(clustered_loss)
    assert clustered_loss < mixed_loss


def test_positive_lookup_uses_support_only_and_skips_singletons() -> None:
    targets = torch.tensor([0, 0, 1, 1, 1, 2, 2])
    support = torch.tensor([0, 1, 2, 3, 5])

    lookup = build_positive_lookup(targets, support)

    assert lookup[0] == 1 and lookup[1] == 0
    assert lookup[2] == 3 and lookup[3] == 2
    assert lookup[5] == -1
    assert lookup[4] == -1 and lookup[6] == -1
