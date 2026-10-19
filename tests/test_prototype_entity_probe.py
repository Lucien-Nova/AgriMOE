import torch

from agrimoe.models.language.local_entity_probe import DualLocalEntityProbe
from agrimoe.models.language.prototype_entity_probe import (
    DiseasePrototypeBranch,
    PrototypeResidualEntityProbe,
    add_prototype_residual,
    standardized_class_scores,
)


def test_prototype_branch_returns_finite_class_scores() -> None:
    branch = DiseasePrototypeBranch(4, 3, hidden_dim=8, embedding_dim=5)
    tokens = torch.randn(2, 6, 4)
    mask = torch.tensor([[True] * 6, [True, True, False, False, False, False]])
    logits = branch(tokens, mask)
    assert logits.shape == (2, 3)
    assert torch.isfinite(logits).all()


def test_residual_zero_preserves_logits_and_non_finite_scores_are_safe() -> None:
    disease = torch.tensor([[2.0, 1.0, -torch.inf]])
    prototype = torch.tensor([[0.0, 1.0, 2.0]])
    assert torch.equal(add_prototype_residual(disease, prototype, 0), disease)
    fused = add_prototype_residual(disease, prototype, 0.25)
    assert torch.isfinite(fused).all()
    assert torch.isfinite(standardized_class_scores(disease)).all()
    expected = 0.75 * standardized_class_scores(disease) + 0.25 * standardized_class_scores(
        prototype
    )
    assert torch.allclose(fused, expected)


def test_wrapper_can_skip_unused_control_prototype_branch() -> None:
    base = DualLocalEntityProbe(
        4,
        2,
        3,
        crop_pooling="global",
        disease_pooling="global",
        pair_classes=2,
        hidden_dim=8,
        attention_hidden_dim=4,
        attention_heads=2,
    )
    model = PrototypeResidualEntityProbe(
        base, 4, 3, hidden_dim=8, embedding_dim=5
    )
    output = model(
        torch.randn(2, 6, 4),
        torch.ones(2, 6, dtype=torch.bool),
        compute_prototypes=False,
    )
    assert output["prototype_logits"] is None
    assert output["disease_logits"].shape == (2, 3)
