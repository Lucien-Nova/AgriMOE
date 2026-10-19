import torch

from agrimoe.models.language.role_gated_hierarchical_entity_probe import (
    RoleGatedConditionalDiseaseResidual,
    finite_support_kl_divergence,
)


def make_model() -> RoleGatedConditionalDiseaseResidual:
    return RoleGatedConditionalDiseaseResidual(
        token_dim=8,
        crop_classes=3,
        disease_classes=5,
        question_task_classes=4,
        hidden_dim=16,
        context_dim=6,
        crop_adapter_rank=3,
        dropout=0.0,
        maximum_residual=1.5,
    )


def inputs() -> tuple[torch.Tensor, ...]:
    return (
        torch.randn(4, 7, 8),
        torch.ones(4, 7, dtype=torch.bool),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([0, 1, 2, 3]),
        torch.tensor([-1, 0, -1, -1]),
        torch.randn(4, 5),
        torch.tensor([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0], [0.1, 0.8, 0.1], [0.3, 0.3, 0.4]]),
    )


def test_zero_initialization_is_exact_baseline_for_every_role() -> None:
    model = make_model().eval()
    values = inputs()
    output = model(*values)

    assert torch.count_nonzero(output["residual_logits"]) == 0
    assert torch.allclose(output["disease_log_probs"], values[-2].log_softmax(-1))


def test_comparison_and_ambiguous_roles_remain_frozen_after_branch_updates() -> None:
    model = make_model().eval()
    torch.nn.init.normal_(model.implicit_branch.residual_classifier.weight, std=0.5)
    torch.nn.init.normal_(model.explicit_branch.residual_classifier.weight, std=0.5)
    values = inputs()
    output = model(*values)

    assert torch.count_nonzero(output["residual_logits"][0]) > 0
    assert torch.count_nonzero(output["residual_logits"][1]) > 0
    assert torch.count_nonzero(output["residual_logits"][2:]) == 0
    assert torch.equal(output["disease_log_probs"][2:], values[-2][2:].log_softmax(-1))


def test_role_gated_branches_receive_separate_gradients() -> None:
    model = make_model().train()
    values = list(inputs())
    values[3] = torch.tensor([0, 0, 2, 3])
    output = model(*values)
    output["disease_log_probs"].square().mean().backward()

    assert model.implicit_branch.residual_classifier.weight.grad is not None
    explicit_gradient = model.explicit_branch.residual_classifier.weight.grad
    assert explicit_gradient is None or torch.count_nonzero(explicit_gradient) == 0


def test_explicit_loss_does_not_update_implicit_branch() -> None:
    model = make_model().train()
    values = list(inputs())
    values[3] = torch.tensor([1, 1, 2, 3])
    output = model(*values)
    output["disease_log_probs"].square().mean().backward()

    assert model.explicit_branch.residual_classifier.weight.grad is not None
    implicit_gradient = model.implicit_branch.residual_classifier.weight.grad
    assert implicit_gradient is None or torch.count_nonzero(implicit_gradient) == 0


def test_finite_support_kl_handles_negative_infinity_control_logits() -> None:
    control = torch.tensor([[2.0, -torch.inf, 0.5], [-torch.inf, 1.0, -1.0]])
    candidate = control.log_softmax(dim=-1).detach().clone().requires_grad_(True)

    loss = finite_support_kl_divergence(candidate, control)
    loss.backward()

    assert torch.isfinite(loss)
    assert loss.item() == 0.0
    assert candidate.grad is not None
    assert torch.isfinite(candidate.grad).all()


def test_sparse_control_support_has_finite_end_to_end_gradients() -> None:
    model = make_model().train()
    values = list(inputs())
    values[-2][:, 4] = -torch.inf
    output = model(*values)
    loss = -output["disease_log_probs"][0, 0] - output["disease_log_probs"][1, 1]
    loss = loss + finite_support_kl_divergence(output["disease_log_probs"][:1], values[-2][:1])
    loss.backward()

    assert torch.isneginf(output["disease_log_probs"][:, 4]).all()
    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
