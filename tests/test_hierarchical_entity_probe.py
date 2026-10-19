import torch

from agrimoe.models.language.hierarchical_entity_probe import (
    FactorizedConditionalEntityProbe,
)


def make_model() -> FactorizedConditionalEntityProbe:
    return FactorizedConditionalEntityProbe(
        token_dim=8,
        crop_classes=3,
        disease_classes=5,
        question_task_classes=4,
        hidden_dim=16,
        context_dim=6,
        crop_adapter_rank=3,
        dropout=0.0,
    )


def test_factorized_probe_returns_normalized_soft_marginal() -> None:
    model = make_model().eval()
    tokens = torch.randn(4, 7, 8)
    mask = torch.ones(4, 7, dtype=torch.bool)
    output = model(tokens, mask, torch.tensor([0, 1, 2, 3]), torch.tensor([-1, 0, 2, 4]))

    assert output["crop_logits"].shape == (4, 3)
    assert output["conditional_disease_logits"].shape == (4, 3, 5)
    assert output["disease_log_probs"].shape == (4, 5)
    assert torch.allclose(output["crop_posterior"].sum(-1), torch.ones(4))
    assert torch.allclose(
        output["disease_log_probs"].logsumexp(-1), torch.zeros(4), atol=1e-6
    )


def test_true_crop_posterior_selects_matching_conditional_distribution() -> None:
    model = make_model().eval()
    tokens = torch.randn(2, 5, 8)
    mask = torch.ones(2, 5, dtype=torch.bool)
    crop = torch.tensor([0, 2])
    posterior = torch.nn.functional.one_hot(crop, num_classes=3).float()
    output = model(
        tokens,
        mask,
        torch.tensor([1, 1]),
        torch.tensor([-1, -1]),
        crop_posterior=posterior,
    )
    selected = output["conditional_disease_logits"][torch.arange(2), crop]

    assert torch.allclose(output["disease_log_probs"], selected.log_softmax(-1))


def test_soft_crop_posterior_matches_manual_probability_mixture() -> None:
    model = make_model().eval()
    tokens = torch.randn(1, 6, 8)
    mask = torch.ones(1, 6, dtype=torch.bool)
    posterior = torch.tensor([[0.2, 0.3, 0.5]])
    output = model(
        tokens,
        mask,
        torch.tensor([2]),
        torch.tensor([1]),
        crop_posterior=posterior,
    )
    conditional = output["conditional_disease_logits"].softmax(-1)
    expected = (posterior[:, :, None] * conditional).sum(1).log()

    assert torch.allclose(output["disease_log_probs"], expected, atol=1e-6)


def test_factorized_probe_has_finite_gradients() -> None:
    model = make_model().train()
    tokens = torch.randn(3, 5, 8)
    mask = torch.ones(3, 5, dtype=torch.bool)
    output = model(tokens, mask, torch.tensor([0, 1, 2]), torch.tensor([-1, 1, 3]))
    loss = output["crop_logits"].square().mean() + output["disease_log_probs"].square().mean()

    loss.backward()

    gradients = [parameter.grad for parameter in model.parameters() if parameter.grad is not None]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
